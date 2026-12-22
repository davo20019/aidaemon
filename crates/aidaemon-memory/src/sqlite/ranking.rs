//! Recall picks a few rows out of thousands. Ranking reads only ids and
//! counts (each table has an index that holds them) and the vectors the
//! embedding index keeps in memory; the winners alone are read whole. Read
//! whole, the tables are tens of megabytes of text and stored vectors, which
//! every turn waited for (live 2026-12-21: 2-16 s on a busy disk).

use std::collections::HashMap;

use super::*;

/// Ids per `IN (...)` list, under SQLite's bound-variable limit.
const CHUNK: usize = 500;

/// The least score a procedure or an error solution is recalled at.
const LEARNED_MIN_SCORE: f32 = 0.4;

/// The least score an episode is recalled at, its recall boost included.
const EPISODE_MIN_SCORE: f32 = 0.25;

const EPISODE_COLUMNS: &str = "SELECT id, session_id, summary, topics, emotional_tone, outcome, importance, recall_count, last_recalled_at, message_count, start_time, end_time, created_at, channel_id FROM episodes";

// What each ranking reads of every row. A column added here belongs in the
// table's `idx_*_rank` index too, or the whole table is read again.
pub(super) const EPISODE_CANDIDATES: &str = "SELECT id, COALESCE(recall_count, 0) FROM episodes";
pub(super) const CHANNEL_EPISODE_CANDIDATES: &str =
    "SELECT id, COALESCE(recall_count, 0), channel_id FROM episodes";
pub(super) const PROCEDURE_CANDIDATES: &str =
    "SELECT id FROM procedures WHERE success_count > failure_count
     ORDER BY success_count DESC, failure_count LIMIT 100";
pub(super) const ERROR_SOLUTION_CANDIDATES: &str =
    "SELECT id FROM error_solutions WHERE success_count > failure_count
     ORDER BY (success_count - failure_count) DESC, COALESCE(last_used_at, created_at) DESC
     LIMIT 1000";

/// Where a ranked table keeps what its rows are matched by.
pub(super) struct RankedTable {
    pub table: &'static str,
    /// The column of the row's own stored vector.
    pub vector: &'static str,
    /// The column matched as text when a row has no vector.
    pub text: &'static str,
    /// The rows' owner type and purpose in the embedding index.
    pub owner_type: &'static str,
    pub purpose: &'static str,
}

/// `scored`, best first (ties keep their order), cut to `limit` ids.
fn best_ids(mut scored: Vec<(i64, f32)>, limit: usize) -> Vec<i64> {
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    scored.into_iter().take(limit).map(|(id, _)| id).collect()
}

impl SqliteMemory {
    /// The rows of `select` with these ids, in the ids' order.
    pub(super) async fn rows_in_order(
        &self,
        select: &'static str,
        ids: &[i64],
    ) -> anyhow::Result<Vec<sqlx::sqlite::SqliteRow>> {
        let mut found = HashMap::with_capacity(ids.len());
        for chunk in ids.chunks(CHUNK) {
            let mut builder = sqlx::QueryBuilder::<sqlx::Sqlite>::new(select);
            builder.push(" WHERE id IN (");
            let mut separated = builder.separated(", ");
            for id in chunk {
                separated.push_bind(*id);
            }
            separated.push_unseparated(")");
            for row in builder.build().fetch_all(&self.pool).await? {
                found.insert(row.get::<i64, _>("id"), row);
            }
        }
        Ok(ids.iter().filter_map(|id| found.remove(id)).collect())
    }

    /// Each of `ids`' own stored vector and match text: for the few rows the
    /// embedding index does not hold yet.
    async fn unindexed_rows(
        &self,
        table: &RankedTable,
        ids: &[i64],
    ) -> anyhow::Result<HashMap<i64, (Option<Vec<u8>>, String)>> {
        let mut rows = HashMap::with_capacity(ids.len());
        for chunk in ids.chunks(CHUNK) {
            let mut builder = sqlx::QueryBuilder::<sqlx::Sqlite>::new("SELECT id, ");
            builder
                .push(table.vector)
                .push(", ")
                .push(table.text)
                .push(" FROM ")
                .push(table.table)
                .push(" WHERE id IN (");
            let mut separated = builder.separated(", ");
            for id in chunk {
                separated.push_bind(*id);
            }
            separated.push_unseparated(")");
            for row in builder.build().fetch_all(&self.pool).await? {
                rows.insert(row.get(0), (row.get(1), row.get(2)));
            }
        }
        Ok(rows)
    }

    /// The `limit` ids of `candidates` closest to `query`; the first ones
    /// when there is no query, or no embedding of it, to rank by.
    pub(super) async fn best_rows(
        &self,
        query: &str,
        limit: usize,
        mut candidates: Vec<i64>,
        table: &RankedTable,
    ) -> anyhow::Result<Vec<i64>> {
        let query_vec = if candidates.is_empty() || query.trim().is_empty() {
            None
        } else {
            self.embedding_service.embed(query.to_string()).await.ok()
        };
        let Some(query_vec) = query_vec else {
            candidates.truncate(limit);
            return Ok(candidates);
        };
        let indexed: HashMap<i64, f32> = self
            .search_embedding_owners(&query_vec, table.owner_type, table.purpose, usize::MAX)
            .await
            .unwrap_or_default()
            .into_iter()
            .filter_map(|hit| Some((hit.owner.owner_id.parse().ok()?, hit.score)))
            .collect();
        let missing: Vec<i64> = candidates
            .iter()
            .copied()
            .filter(|id| !indexed.contains_key(id))
            .collect();
        let unindexed = self.unindexed_rows(table, &missing).await?;
        let needle = query.to_lowercase();
        let score = |id: i64| match (indexed.get(&id), unindexed.get(&id)) {
            (Some(score), _) => *score,
            (None, Some((Some(blob), _))) => self
                .embedding_service
                .decode(blob)
                .map_or(0.0, |vector| cosine_similarity(&query_vec, &vector)),
            // A row with no vector yet: fall back to text matching. Kept:
            // error text is external tool output with no structured signal,
            // and the row gets a vector on the next backfill.
            (None, Some((None, text))) if text.to_lowercase().contains(&needle) => 0.5,
            _ => 0.0,
        };
        let scored = candidates
            .into_iter()
            .map(|id| (id, score(id)))
            .filter(|(_, score)| *score > LEARNED_MIN_SCORE)
            .collect();
        Ok(best_ids(scored, limit))
    }

    /// The `limit` episodes closest to `query` among `candidates` (each an
    /// id and its recall count), with memory decay.
    pub(super) async fn best_episodes(
        &self,
        query: &str,
        limit: usize,
        mut candidates: Vec<(i64, i32)>,
    ) -> anyhow::Result<Vec<Episode>> {
        if candidates.is_empty() {
            return Ok(Vec::new());
        }
        // Newest first, which is what a tie keeps.
        candidates.sort_by_key(|(id, _)| std::cmp::Reverse(*id));
        let query_vec = self.embedding_service.embed(query.to_string()).await.ok();
        // The index is global: every span is asked for, so better matches
        // elsewhere never hide the candidates.
        let indexed = match query_vec.as_ref() {
            Some(query_vec) => self
                .episode_embedding_scores(query_vec, usize::MAX)
                .await
                .unwrap_or_default(),
            None => {
                tracing::warn!(
                    "Episode embedding unavailable; using explicit lexical degraded mode"
                );
                HashMap::new()
            }
        };
        let missing: Vec<i64> = candidates
            .iter()
            .map(|(id, _)| *id)
            .filter(|id| !indexed.contains_key(id))
            .collect();
        let unindexed = self
            .unindexed_rows(
                &RankedTable {
                    table: "episodes",
                    vector: "embedding",
                    text: "summary",
                    owner_type: "span",
                    purpose: "recall",
                },
                &missing,
            )
            .await?;
        let similarity = |id: i64| {
            if let Some(score) = indexed.get(&id) {
                return *score;
            }
            let Some((blob, summary)) = unindexed.get(&id) else {
                return 0.0;
            };
            query_vec
                .as_ref()
                .zip(blob.as_ref())
                .and_then(|(query_vec, blob)| {
                    let vector = self.embedding_service.decode(blob).ok()?;
                    Some(cosine_similarity(query_vec, &vector))
                })
                // A just-created or partially repaired legacy episode can
                // briefly lack both embedding projections. Keep it
                // discoverable in an explicit lexical degraded mode.
                .unwrap_or_else(|| crate::word_overlap(query, summary))
        };
        let scored = candidates
            .into_iter()
            .map(|(id, recalls)| (id, episode_search_score(similarity(id), recalls)))
            .filter(|(_, score)| *score > EPISODE_MIN_SCORE)
            .collect();
        self.episodes_in_order(&best_ids(scored, limit)).await
    }

    /// The episodes with these ids, in the ids' order.
    pub(super) async fn episodes_in_order(&self, ids: &[i64]) -> anyhow::Result<Vec<Episode>> {
        self.rows_in_order(EPISODE_COLUMNS, ids)
            .await?
            .iter()
            .map(|row| self.row_to_episode(row))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn recall_reads_use_their_indexes() {
        let pool = SqlitePool::connect("sqlite::memory:").await.unwrap();
        crate::sqlite::migrate(&pool).await.unwrap();
        for select in [
            EPISODE_CANDIDATES,
            CHANNEL_EPISODE_CANDIDATES,
            PROCEDURE_CANDIDATES,
            ERROR_SOLUTION_CANDIDATES,
        ] {
            let mut explain = sqlx::QueryBuilder::<sqlx::Sqlite>::new("EXPLAIN QUERY PLAN ");
            explain.push(select);
            let plan: Vec<String> = explain
                .build()
                .fetch_all(&pool)
                .await
                .unwrap()
                .iter()
                .map(|row| row.get("detail"))
                .collect();
            assert!(
                plan.iter().any(|step| step.contains("COVERING INDEX")),
                "{select}: {plan:?}"
            );
        }
        let plan = sqlx::query(
            "EXPLAIN QUERY PLAN SELECT value FROM facts
             WHERE LOWER(TRIM(category)) = LOWER(TRIM(?))
               AND superseded_at IS NULL AND archived_at IS NULL ORDER BY updated_at DESC",
        )
        .bind("family")
        .fetch_one(&pool)
        .await
        .unwrap();
        let step: String = plan.get("detail");
        assert!(step.contains("idx_facts_active_category"), "{step}");
    }
}

//! SQLite implementation of [`OriginStore`] over `memory_origin_tags`.
//!
//! Works transparently on both the SDK [`crate::SqliteMemoryStore`] schema
//! (`memory_facts`, `memory_episodes`) and the daemon's [`crate::sqlite::SqliteMemory`]
//! schema (`facts`, `episodes`, `person_facts`, `user_profile`), checking table
//! presence inside the purge transaction so either database layout works cleanly.

use std::collections::HashSet;

use async_trait::async_trait;
use chrono::{DateTime, Duration, SecondsFormat, Utc};
use sqlx::{Row, Sqlite, SqlitePool, Transaction};

use crate::origin::{
    OriginPurgeReport, OriginRecordKind, OriginStore, OriginTag,
    REDACTED_EXTERNAL_CONNECTOR_PLACEHOLDER,
};

/// SQLite-backed [`OriginStore`] working on a pool whose schema includes
/// `memory_origin_tags`.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct SqliteOriginStore {
    pool: SqlitePool,
}

impl SqliteOriginStore {
    /// Wrap an existing SQLite pool.
    pub fn new(pool: SqlitePool) -> Self {
        Self { pool }
    }

    /// The underlying SQLite pool.
    pub fn pool(&self) -> &SqlitePool {
        &self.pool
    }
}

#[derive(Debug, Default)]
struct AvailableTables {
    memory_facts: bool,
    memory_facts_fts: bool,
    memory_episodes: bool,
    memory_episodes_fts: bool,
    facts: bool,
    episodes: bool,
    person_facts: bool,
    user_profile: bool,
    memory_entity_facts: bool,
    memory_relationships: bool,
    memory_claims: bool,
    memory_edges: bool,
    memory_spans: bool,
    memory_overlap_reviews: bool,
    memory_embeddings: bool,
    goals_with_source_episode: bool,
    messages: bool,
    events: bool,
    history_message_fts: bool,
}

async fn table_exists(tx: &mut Transaction<'_, Sqlite>, name: &str) -> Result<bool, String> {
    let count: i64 =
        sqlx::query_scalar("SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = ?")
            .bind(name)
            .fetch_one(&mut **tx)
            .await
            .map_err(|e| format!("failed to inspect sqlite_master for {name}: {e}"))?;
    Ok(count > 0)
}

async fn table_has_column(
    tx: &mut Transaction<'_, Sqlite>,
    table: &str,
    column: &str,
) -> Result<bool, String> {
    if !table_exists(tx, table).await? {
        return Ok(false);
    }
    let rows = sqlx::query(sqlx::AssertSqlSafe(format!("PRAGMA table_info({table})")))
        .fetch_all(&mut **tx)
        .await
        .map_err(|e| format!("failed to inspect columns of {table}: {e}"))?;
    Ok(rows
        .iter()
        .any(|row| row.get::<String, _>("name") == column))
}

impl AvailableTables {
    async fn inspect(tx: &mut Transaction<'_, Sqlite>) -> Result<Self, String> {
        Ok(Self {
            memory_facts: table_exists(tx, "memory_facts").await?,
            memory_facts_fts: table_exists(tx, "memory_facts_fts").await?,
            memory_episodes: table_exists(tx, "memory_episodes").await?,
            memory_episodes_fts: table_exists(tx, "memory_episodes_fts").await?,
            facts: table_exists(tx, "facts").await?,
            episodes: table_exists(tx, "episodes").await?,
            person_facts: table_exists(tx, "person_facts").await?,
            user_profile: table_exists(tx, "user_profile").await?,
            memory_entity_facts: table_exists(tx, "memory_entity_facts").await?,
            memory_relationships: table_exists(tx, "memory_relationships").await?,
            memory_claims: table_exists(tx, "memory_claims").await?,
            memory_edges: table_exists(tx, "memory_edges").await?,
            memory_spans: table_exists(tx, "memory_spans").await?,
            memory_overlap_reviews: table_exists(tx, "memory_overlap_reviews").await?,
            memory_embeddings: table_exists(tx, "memory_embeddings").await?,
            goals_with_source_episode: table_has_column(tx, "goals", "source_episode_id").await?,
            messages: table_exists(tx, "messages").await?,
            events: table_exists(tx, "events").await?,
            history_message_fts: table_exists(tx, "history_message_fts").await?,
        })
    }
}

async fn delete_fact_record(
    tx: &mut Transaction<'_, Sqlite>,
    tables: &AvailableTables,
    record_id: &str,
) -> Result<u64, String> {
    let mut deleted = 0u64;

    if tables.memory_facts {
        let res = sqlx::query("DELETE FROM memory_facts WHERE id = ?")
            .bind(record_id)
            .execute(&mut **tx)
            .await
            .map_err(|e| format!("failed to delete from memory_facts: {e}"))?;
        deleted += res.rows_affected();
        if tables.memory_facts_fts {
            sqlx::query("DELETE FROM memory_facts_fts WHERE fact_id = ?")
                .bind(record_id)
                .execute(&mut **tx)
                .await
                .map_err(|e| format!("failed to delete from memory_facts_fts: {e}"))?;
        }
    }

    if tables.facts
        && let Ok(numeric_id) = record_id.parse::<i64>()
    {
        if tables.memory_entity_facts {
            sqlx::query(
                "UPDATE memory_entity_facts SET supersedes_fact_id = NULL
                 WHERE supersedes_fact_id IN (
                     SELECT id FROM memory_entity_facts WHERE source_fact_id = ?
                 )",
            )
            .bind(numeric_id)
            .execute(&mut **tx)
            .await
            .map_err(|e| format!("failed to clear supersedes_fact_id: {e}"))?;
            sqlx::query("DELETE FROM memory_entity_facts WHERE source_fact_id = ?")
                .bind(numeric_id)
                .execute(&mut **tx)
                .await
                .map_err(|e| format!("failed to delete from memory_entity_facts: {e}"))?;
        }
        if tables.memory_relationships {
            sqlx::query(
                "UPDATE memory_relationships SET inverse_relationship_id = NULL
                 WHERE inverse_relationship_id IN (
                     SELECT id FROM memory_relationships WHERE source_fact_id = ?
                 )",
            )
            .bind(numeric_id)
            .execute(&mut **tx)
            .await
            .map_err(|e| format!("failed to clear inverse_relationship_id: {e}"))?;
            sqlx::query("DELETE FROM memory_relationships WHERE source_fact_id = ?")
                .bind(numeric_id)
                .execute(&mut **tx)
                .await
                .map_err(|e| format!("failed to delete from memory_relationships: {e}"))?;
        }
        if tables.memory_claims {
            if tables.memory_edges {
                sqlx::query(
                    "DELETE FROM memory_edges WHERE source_claim_id IN (
                         SELECT id FROM memory_claims WHERE source_fact_id = ?
                     )",
                )
                .bind(numeric_id)
                .execute(&mut **tx)
                .await
                .map_err(|e| format!("failed to delete from memory_edges: {e}"))?;
            }
            sqlx::query(
                "UPDATE memory_claims SET superseded_by_claim_id = NULL
                 WHERE superseded_by_claim_id IN (
                     SELECT id FROM memory_claims WHERE source_fact_id = ?
                 )",
            )
            .bind(numeric_id)
            .execute(&mut **tx)
            .await
            .map_err(|e| format!("failed to clear superseded_by_claim_id: {e}"))?;
            sqlx::query("DELETE FROM memory_claims WHERE source_fact_id = ?")
                .bind(numeric_id)
                .execute(&mut **tx)
                .await
                .map_err(|e| format!("failed to delete from memory_claims: {e}"))?;
        }
        if tables.memory_overlap_reviews {
            sqlx::query("DELETE FROM memory_overlap_reviews WHERE fact_a_id = ? OR fact_b_id = ?")
                .bind(numeric_id)
                .bind(numeric_id)
                .execute(&mut **tx)
                .await
                .map_err(|e| format!("failed to delete from memory_overlap_reviews: {e}"))?;
        }
        if tables.memory_embeddings {
            sqlx::query("DELETE FROM memory_embeddings WHERE owner_type = 'fact' AND owner_id = ?")
                .bind(record_id)
                .execute(&mut **tx)
                .await
                .map_err(|e| format!("failed to delete fact embeddings: {e}"))?;
        }
        let res = sqlx::query("DELETE FROM facts WHERE id = ?")
            .bind(numeric_id)
            .execute(&mut **tx)
            .await
            .map_err(|e| format!("failed to delete from facts: {e}"))?;
        deleted += res.rows_affected();
    }

    Ok(deleted)
}

async fn delete_episode_record(
    tx: &mut Transaction<'_, Sqlite>,
    tables: &AvailableTables,
    record_id: &str,
) -> Result<u64, String> {
    let mut deleted = 0u64;

    if tables.memory_episodes {
        let res = sqlx::query("DELETE FROM memory_episodes WHERE id = ?")
            .bind(record_id)
            .execute(&mut **tx)
            .await
            .map_err(|e| format!("failed to delete from memory_episodes: {e}"))?;
        deleted += res.rows_affected();
        if tables.memory_episodes_fts {
            sqlx::query("DELETE FROM memory_episodes_fts WHERE episode_id = ?")
                .bind(record_id)
                .execute(&mut **tx)
                .await
                .map_err(|e| format!("failed to delete from memory_episodes_fts: {e}"))?;
        }
    }

    if tables.episodes
        && let Ok(numeric_id) = record_id.parse::<i64>()
    {
        if tables.goals_with_source_episode {
            sqlx::query("UPDATE goals SET source_episode_id = NULL WHERE source_episode_id = ?")
                .bind(numeric_id)
                .execute(&mut **tx)
                .await
                .map_err(|e| format!("failed to detach goals from episode: {e}"))?;
        }
        if tables.memory_spans {
            if tables.memory_claims {
                sqlx::query(
                    "UPDATE memory_claims SET source_span_id = NULL
                     WHERE source_span_id IN (
                         SELECT id FROM memory_spans WHERE source_episode_id = ?
                     )",
                )
                .bind(numeric_id)
                .execute(&mut **tx)
                .await
                .map_err(|e| format!("failed to detach memory_claims from span: {e}"))?;
            }
            if tables.memory_embeddings {
                sqlx::query(
                    "DELETE FROM memory_embeddings
                     WHERE owner_type = 'span'
                       AND owner_id IN (
                           SELECT CAST(id AS TEXT) FROM memory_spans WHERE source_episode_id = ?
                       )",
                )
                .bind(numeric_id)
                .execute(&mut **tx)
                .await
                .map_err(|e| format!("failed to delete span embeddings: {e}"))?;
            }
            sqlx::query("DELETE FROM memory_spans WHERE source_episode_id = ?")
                .bind(numeric_id)
                .execute(&mut **tx)
                .await
                .map_err(|e| format!("failed to delete from memory_spans: {e}"))?;
        }
        if tables.memory_embeddings {
            sqlx::query(
                "DELETE FROM memory_embeddings WHERE owner_type = 'episode' AND owner_id = ?",
            )
            .bind(record_id)
            .execute(&mut **tx)
            .await
            .map_err(|e| format!("failed to delete episode embeddings: {e}"))?;
        }
        let res = sqlx::query("DELETE FROM episodes WHERE id = ?")
            .bind(numeric_id)
            .execute(&mut **tx)
            .await
            .map_err(|e| format!("failed to delete from episodes: {e}"))?;
        deleted += res.rows_affected();
    }

    Ok(deleted)
}

async fn delete_people_fact_record(
    tx: &mut Transaction<'_, Sqlite>,
    tables: &AvailableTables,
    record_id: &str,
) -> Result<u64, String> {
    if !tables.person_facts {
        return Ok(0);
    }
    let Ok(numeric_id) = record_id.parse::<i64>() else {
        return Ok(0);
    };
    let res = sqlx::query("DELETE FROM person_facts WHERE id = ?")
        .bind(numeric_id)
        .execute(&mut **tx)
        .await
        .map_err(|e| format!("failed to delete from person_facts: {e}"))?;
    Ok(res.rows_affected())
}

async fn delete_profile_record(
    tx: &mut Transaction<'_, Sqlite>,
    tables: &AvailableTables,
    record_id: &str,
) -> Result<u64, String> {
    if !tables.user_profile {
        return Ok(0);
    }
    let Ok(numeric_id) = record_id.parse::<i64>() else {
        return Ok(0);
    };
    let res = sqlx::query("DELETE FROM user_profile WHERE id = ?")
        .bind(numeric_id)
        .execute(&mut **tx)
        .await
        .map_err(|e| format!("failed to delete from user_profile: {e}"))?;
    Ok(res.rows_affected())
}

async fn redact_history_record(
    tx: &mut Transaction<'_, Sqlite>,
    tables: &AvailableTables,
    record_id: &str,
) -> Result<u64, String> {
    let mut redacted = 0u64;

    if tables.messages {
        let res = sqlx::query("UPDATE messages SET content = ? WHERE id = ?")
            .bind(REDACTED_EXTERNAL_CONNECTOR_PLACEHOLDER)
            .bind(record_id)
            .execute(&mut **tx)
            .await
            .map_err(|e| format!("failed to redact messages row: {e}"))?;
        redacted += res.rows_affected();
    }

    if tables.events {
        let numeric_id = record_id.parse::<i64>().ok();
        let rows = sqlx::query(
            "SELECT id, event_type, data
             FROM events
             WHERE event_type IN ('user_message', 'assistant_response', 'tool_result')
               AND (
                   CAST(json_extract(data, '$.message_id') AS TEXT) = ?1
                   OR (?2 IS NOT NULL AND id = ?2)
               )",
        )
        .bind(record_id)
        .bind(numeric_id)
        .fetch_all(&mut **tx)
        .await
        .map_err(|e| format!("failed to query events for redaction: {e}"))?;

        for row in rows {
            let event_id: i64 = row.get("id");
            let event_type: String = row.get("event_type");
            let raw: String = row.get("data");
            let mut data: serde_json::Value = match serde_json::from_str(&raw) {
                Ok(val) => val,
                Err(_) => serde_json::json!({}),
            };
            if let Some(obj) = data.as_object_mut() {
                match event_type.as_str() {
                    "tool_result" => {
                        obj.insert(
                            "result".to_string(),
                            serde_json::Value::String(
                                REDACTED_EXTERNAL_CONNECTOR_PLACEHOLDER.to_string(),
                            ),
                        );
                        if obj.contains_key("content") {
                            obj.insert(
                                "content".to_string(),
                                serde_json::Value::String(
                                    REDACTED_EXTERNAL_CONNECTOR_PLACEHOLDER.to_string(),
                                ),
                            );
                        }
                    }
                    _ => {
                        obj.insert(
                            "content".to_string(),
                            serde_json::Value::String(
                                REDACTED_EXTERNAL_CONNECTOR_PLACEHOLDER.to_string(),
                            ),
                        );
                    }
                }
            }
            let updated = serde_json::to_string(&data)
                .map_err(|e| format!("failed to serialize redacted event data: {e}"))?;
            let res = sqlx::query("UPDATE events SET data = ? WHERE id = ?")
                .bind(updated)
                .bind(event_id)
                .execute(&mut **tx)
                .await
                .map_err(|e| format!("failed to update redacted event: {e}"))?;
            redacted += res.rows_affected();
            if tables.history_message_fts {
                let _ = sqlx::query("DELETE FROM history_message_fts WHERE rowid = ?")
                    .bind(event_id)
                    .execute(&mut **tx)
                    .await;
            }
        }
    }

    Ok(redacted)
}

async fn purge_matched_tags(
    tx: &mut Transaction<'_, Sqlite>,
    report_origin: String,
    matched: Vec<(String, String, String)>,
) -> Result<OriginPurgeReport, String> {
    let mut report = OriginPurgeReport::new(report_origin);
    if matched.is_empty() {
        return Ok(report);
    }

    let tables = AvailableTables::inspect(tx).await?;
    let mut processed_records: HashSet<(String, String)> = HashSet::new();

    for (kind_raw, record_id, _origin) in &matched {
        if !processed_records.insert((kind_raw.clone(), record_id.clone())) {
            continue;
        }
        match OriginRecordKind::from_str(kind_raw) {
            Some(OriginRecordKind::Fact) => {
                report.facts_deleted += delete_fact_record(tx, &tables, record_id).await?;
            }
            Some(OriginRecordKind::Episode) => {
                report.episodes_deleted += delete_episode_record(tx, &tables, record_id).await?;
            }
            Some(OriginRecordKind::PeopleFact) => {
                report.people_facts_deleted +=
                    delete_people_fact_record(tx, &tables, record_id).await?;
            }
            Some(OriginRecordKind::Profile) => {
                let _ = delete_profile_record(tx, &tables, record_id).await?;
            }
            Some(OriginRecordKind::HistoryMessage) => {
                report.history_redacted += redact_history_record(tx, &tables, record_id).await?;
            }
            None => {}
        }
    }

    for (kind_raw, record_id, tag_origin) in &matched {
        let res = sqlx::query(
            "DELETE FROM memory_origin_tags
             WHERE record_kind = ? AND record_id = ? AND origin = ?",
        )
        .bind(kind_raw)
        .bind(record_id)
        .bind(tag_origin)
        .execute(&mut **tx)
        .await
        .map_err(|e| format!("failed to delete origin tag: {e}"))?;
        report.tags_deleted += res.rows_affected();
    }

    Ok(report)
}

#[async_trait]
impl OriginStore for SqliteOriginStore {
    async fn tag_origin(&self, tag: OriginTag) -> Result<(), String> {
        let record_id = tag.record_id.trim();
        let origin = tag.origin.trim();
        if record_id.is_empty() {
            return Err("origin tag record_id must not be empty".to_string());
        }
        if origin.is_empty() {
            return Err("origin tag origin must not be empty".to_string());
        }
        sqlx::query(
            "INSERT INTO memory_origin_tags (record_kind, record_id, origin, created_at, expires_at)
             VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT(record_kind, record_id, origin) DO UPDATE SET
                 created_at = excluded.created_at,
                 expires_at = CASE
                     WHEN memory_origin_tags.expires_at IS NULL THEN excluded.expires_at
                     WHEN excluded.expires_at IS NULL THEN memory_origin_tags.expires_at
                     WHEN excluded.expires_at < memory_origin_tags.expires_at THEN excluded.expires_at
                     ELSE memory_origin_tags.expires_at
                 END",
        )
        .bind(tag.record_kind.as_str())
        .bind(record_id)
        .bind(origin)
        .bind(&tag.created_at)
        .bind(&tag.expires_at)
        .execute(&self.pool)
        .await
        .map_err(|e| format!("failed to tag memory origin: {e}"))?;
        Ok(())
    }

    async fn purge_origin(&self, origin: &str) -> Result<OriginPurgeReport, String> {
        let origin = origin.trim();
        if origin.is_empty() {
            return Err("origin must not be empty".to_string());
        }
        let prefix = format!("{origin}:");

        let mut tx = self
            .pool
            .begin_with("BEGIN IMMEDIATE")
            .await
            .map_err(|e| format!("failed to begin origin purge transaction: {e}"))?;

        let rows = sqlx::query(
            "SELECT record_kind, record_id, origin
             FROM memory_origin_tags
             WHERE origin = ?1 OR substr(origin, 1, length(?2)) = ?2",
        )
        .bind(origin)
        .bind(&prefix)
        .fetch_all(&mut *tx)
        .await
        .map_err(|e| format!("failed to select origin tags for purge: {e}"))?;

        let matched: Vec<(String, String, String)> = rows
            .into_iter()
            .map(|r| (r.get("record_kind"), r.get("record_id"), r.get("origin")))
            .collect();

        let report = purge_matched_tags(&mut tx, origin.to_string(), matched).await?;
        tx.commit()
            .await
            .map_err(|e| format!("failed to commit origin purge transaction: {e}"))?;
        Ok(report)
    }

    async fn sweep_expired_origins(&self, now_rfc3339: &str) -> Result<OriginPurgeReport, String> {
        let now_dt = DateTime::parse_from_rfc3339(now_rfc3339)
            .map_err(|e| format!("invalid RFC 3339 timestamp '{now_rfc3339}': {e}"))?
            .with_timezone(&Utc);
        // Generous UTC upper bound (+2 days exceeds maximum +/-14h timezone offset)
        // so the index on `expires_at` prunes far-future rows while Rust performs
        // exact instant comparisons across mixed `Z` / `+00:00` / offset formats.
        let index_upper_bound =
            (now_dt + Duration::days(2)).to_rfc3339_opts(SecondsFormat::Micros, true);

        let mut tx = self
            .pool
            .begin_with("BEGIN IMMEDIATE")
            .await
            .map_err(|e| format!("failed to begin expired-origin sweep transaction: {e}"))?;

        let rows = sqlx::query(
            "SELECT record_kind, record_id, origin, expires_at
             FROM memory_origin_tags
             WHERE expires_at IS NOT NULL AND expires_at <= ?1",
        )
        .bind(&index_upper_bound)
        .fetch_all(&mut *tx)
        .await
        .map_err(|e| format!("failed to select expired origin tags: {e}"))?;

        let matched: Vec<(String, String, String)> = rows
            .into_iter()
            .filter_map(|r| {
                let expires_at: String = r.get("expires_at");
                let expired = match DateTime::parse_from_rfc3339(&expires_at) {
                    Ok(exp) => exp.with_timezone(&Utc) <= now_dt,
                    Err(_) => expires_at.as_str() <= now_rfc3339,
                };
                if expired {
                    Some((r.get("record_kind"), r.get("record_id"), r.get("origin")))
                } else {
                    None
                }
            })
            .collect();

        let report = purge_matched_tags(&mut tx, "expired".to_string(), matched).await?;
        tx.commit()
            .await
            .map_err(|e| format!("failed to commit expired-origin sweep transaction: {e}"))?;
        Ok(report)
    }

    async fn list_origins(&self) -> Result<Vec<String>, String> {
        let origins: Vec<String> = sqlx::query_scalar(
            "SELECT DISTINCT origin FROM memory_origin_tags ORDER BY origin ASC",
        )
        .fetch_all(&self.pool)
        .await
        .map_err(|e| format!("failed to list origins: {e}"))?;
        Ok(origins)
    }
}

#[cfg(test)]
mod tests {
    use chrono::TimeZone;
    use sqlx::sqlite::SqlitePoolOptions;

    use super::*;
    use crate::origin::origin_tag_for_google_derived;
    use crate::{MemoryStore, NewEpisode, NewFact, SqliteMemoryStore, UpsertOutcome};

    async fn daemon_pool() -> SqlitePool {
        let pool = SqlitePoolOptions::new()
            .max_connections(1)
            .connect("sqlite::memory:")
            .await
            .unwrap();
        crate::sqlite::migrate(&pool).await.unwrap();
        pool
    }

    #[tokio::test]
    async fn sdk_store_purge_origin_isolates_accounts_and_sub_origins() {
        let store = SqliteMemoryStore::open_in_memory().await.unwrap();
        let origins = SqliteOriginStore::new(store.pool().clone());
        let now = Utc.with_ymd_and_hms(2026, 6, 1, 10, 0, 0).unwrap();

        let personal_fact_id = match store
            .upsert_fact(
                NewFact::new("telegram:synthetic-user-1", "work", "client", "Acme Corp"),
                None,
                now,
            )
            .await
            .unwrap()
        {
            UpsertOutcome::Inserted { id } => id,
            other => panic!("expected Inserted, got {other:?}"),
        };
        let work_fact_id = match store
            .upsert_fact(
                NewFact::new("telegram:synthetic-user-1", "work", "lead", "Jordan Lee"),
                None,
                now,
            )
            .await
            .unwrap()
        {
            UpsertOutcome::Inserted { id } => id,
            other => panic!("expected Inserted, got {other:?}"),
        };
        let local_fact_id = match store
            .upsert_fact(
                NewFact::new(
                    "telegram:synthetic-user-1",
                    "personal",
                    "partner",
                    "Alice Rivera",
                ),
                None,
                now,
            )
            .await
            .unwrap()
        {
            UpsertOutcome::Inserted { id } => id,
            other => panic!("expected Inserted, got {other:?}"),
        };

        let personal_ep = store
            .insert_episode(
                NewEpisode {
                    scope: "telegram:synthetic-user-1".into(),
                    session_id: "sess-1".into(),
                    summary: "Reviewed personal Gmail thread for Acme Corp".into(),
                    topics: vec!["email".into()],
                    importance: 0.6,
                },
                None,
                now,
            )
            .await
            .unwrap();
        let work_ep = store
            .insert_episode(
                NewEpisode {
                    scope: "telegram:synthetic-user-1".into(),
                    session_id: "sess-2".into(),
                    summary: "Planned roadmap with Jordan Lee".into(),
                    topics: vec!["roadmap".into()],
                    importance: 0.7,
                },
                None,
                now,
            )
            .await
            .unwrap();

        // Tag personal account both directly ("google:personal") and via nested
        // service sub-origin ("google:personal:gmail").
        origins
            .tag_origin(origin_tag_for_google_derived(
                OriginRecordKind::Fact,
                &personal_fact_id,
                "personal",
                now,
            ))
            .await
            .unwrap();
        origins
            .tag_origin(OriginTag::new(
                OriginRecordKind::Episode,
                &personal_ep.id,
                "google:personal:gmail",
                now.to_rfc3339(),
                Some((now + Duration::days(30)).to_rfc3339()),
            ))
            .await
            .unwrap();
        // Tag work account separately.
        origins
            .tag_origin(origin_tag_for_google_derived(
                OriginRecordKind::Fact,
                &work_fact_id,
                "work",
                now,
            ))
            .await
            .unwrap();
        origins
            .tag_origin(origin_tag_for_google_derived(
                OriginRecordKind::Episode,
                &work_ep.id,
                "work",
                now,
            ))
            .await
            .unwrap();

        assert_eq!(
            origins.list_origins().await.unwrap(),
            vec![
                "google:personal".to_string(),
                "google:personal:gmail".to_string(),
                "google:work".to_string(),
            ]
        );

        let report = origins.purge_origin("google:personal").await.unwrap();
        assert_eq!(report.origin, "google:personal");
        assert_eq!(report.facts_deleted, 1);
        assert_eq!(report.episodes_deleted, 1);
        assert_eq!(report.people_facts_deleted, 0);
        assert_eq!(report.tags_deleted, 2);

        // Work and untagged local rows remain intact; FTS also cleaned.
        let remaining_facts: Vec<String> = store
            .active_facts("telegram:synthetic-user-1")
            .await
            .unwrap()
            .into_iter()
            .map(|r| r.fact.id)
            .collect();
        assert!(!remaining_facts.contains(&personal_fact_id));
        assert!(remaining_facts.contains(&work_fact_id));
        assert!(remaining_facts.contains(&local_fact_id));

        let fts_ids = store
            .fts_fact_ids("telegram:synthetic-user-1")
            .await
            .unwrap();
        assert!(!fts_ids.contains(&personal_fact_id));
        assert!(fts_ids.contains(&work_fact_id));
        assert!(fts_ids.contains(&local_fact_id));

        let remaining_eps: Vec<String> = store
            .episodes("telegram:synthetic-user-1")
            .await
            .unwrap()
            .into_iter()
            .map(|e| e.episode.id)
            .collect();
        assert_eq!(remaining_eps, vec![work_ep.id]);
        assert_eq!(
            origins.list_origins().await.unwrap(),
            vec!["google:work".to_string()]
        );
    }

    #[tokio::test]
    async fn daemon_store_sweep_expired_enforces_30_day_ttl_across_tables() {
        let pool = daemon_pool().await;
        let origins = SqliteOriginStore::new(pool.clone());

        let old_ts = Utc.with_ymd_and_hms(2026, 4, 1, 9, 0, 0).unwrap();
        let fresh_ts = Utc.with_ymd_and_hms(2026, 4, 25, 9, 0, 0).unwrap();
        let sweep_at = Utc.with_ymd_and_hms(2026, 5, 2, 9, 0, 0).unwrap();

        // Seed daemon `facts` (1 expired google, 1 fresh google, 1 untagged local)
        let expired_fact_id: i64 = sqlx::query_scalar(
            "INSERT INTO facts (category, key, value, source, created_at, updated_at)
             VALUES ('work', 'acme_renewal', 'Q2', 'derived', ?, ?) RETURNING id",
        )
        .bind(old_ts.to_rfc3339())
        .bind(old_ts.to_rfc3339())
        .fetch_one(&pool)
        .await
        .unwrap();
        let fresh_fact_id: i64 = sqlx::query_scalar(
            "INSERT INTO facts (category, key, value, source, created_at, updated_at)
             VALUES ('work', 'acme_owner', 'Jordan Lee', 'derived', ?, ?) RETURNING id",
        )
        .bind(fresh_ts.to_rfc3339())
        .bind(fresh_ts.to_rfc3339())
        .fetch_one(&pool)
        .await
        .unwrap();
        let local_fact_id: i64 = sqlx::query_scalar(
            "INSERT INTO facts (category, key, value, source, created_at, updated_at)
             VALUES ('personal', 'partner', 'Alice Rivera', 'user_stated', ?, ?) RETURNING id",
        )
        .bind(old_ts.to_rfc3339())
        .bind(old_ts.to_rfc3339())
        .fetch_one(&pool)
        .await
        .unwrap();

        // Seed daemon `episodes`
        let expired_ep_id: i64 = sqlx::query_scalar(
            "INSERT INTO episodes (session_id, summary, start_time, end_time, created_at)
             VALUES ('sess-1', 'Old Gmail sync for Acme Corp', ?, ?, ?) RETURNING id",
        )
        .bind(old_ts.to_rfc3339())
        .bind(old_ts.to_rfc3339())
        .bind(old_ts.to_rfc3339())
        .fetch_one(&pool)
        .await
        .unwrap();
        let fresh_ep_id: i64 = sqlx::query_scalar(
            "INSERT INTO episodes (session_id, summary, start_time, end_time, created_at)
             VALUES ('sess-2', 'Recent calendar sync', ?, ?, ?) RETURNING id",
        )
        .bind(fresh_ts.to_rfc3339())
        .bind(fresh_ts.to_rfc3339())
        .bind(fresh_ts.to_rfc3339())
        .fetch_one(&pool)
        .await
        .unwrap();

        // Seed `people` + `person_facts`
        let person_id: i64 =
            sqlx::query_scalar("INSERT INTO people (name) VALUES ('Jordan Lee') RETURNING id")
                .fetch_one(&pool)
                .await
                .unwrap();
        let expired_pf_id: i64 = sqlx::query_scalar(
            "INSERT INTO person_facts (person_id, category, key, value, source)
             VALUES (?, 'work', 'team', 'Acme Corp', 'derived') RETURNING id",
        )
        .bind(person_id)
        .fetch_one(&pool)
        .await
        .unwrap();
        let non_expiring_pf_id: i64 = sqlx::query_scalar(
            "INSERT INTO person_facts (person_id, category, key, value, source)
             VALUES (?, 'personal', 'city', 'Lisbon', 'user_stated') RETURNING id",
        )
        .bind(person_id)
        .fetch_one(&pool)
        .await
        .unwrap();

        // Tag expired Google derived rows (old_ts + 30 days = 2026-05-01 <= 2026-05-02)
        origins
            .tag_origin(origin_tag_for_google_derived(
                OriginRecordKind::Fact,
                expired_fact_id.to_string(),
                "personal",
                old_ts,
            ))
            .await
            .unwrap();
        origins
            .tag_origin(origin_tag_for_google_derived(
                OriginRecordKind::Episode,
                expired_ep_id.to_string(),
                "personal",
                old_ts,
            ))
            .await
            .unwrap();
        origins
            .tag_origin(origin_tag_for_google_derived(
                OriginRecordKind::PeopleFact,
                expired_pf_id.to_string(),
                "personal",
                old_ts,
            ))
            .await
            .unwrap();

        // Tag fresh Google derived rows (fresh_ts + 30 days = 2026-05-25 > 2026-05-02)
        origins
            .tag_origin(origin_tag_for_google_derived(
                OriginRecordKind::Fact,
                fresh_fact_id.to_string(),
                "personal",
                fresh_ts,
            ))
            .await
            .unwrap();
        origins
            .tag_origin(origin_tag_for_google_derived(
                OriginRecordKind::Episode,
                fresh_ep_id.to_string(),
                "personal",
                fresh_ts,
            ))
            .await
            .unwrap();

        // Tag a non-Google row with no TTL (`expires_at = None`)
        origins
            .tag_origin(OriginTag::new(
                OriginRecordKind::PeopleFact,
                non_expiring_pf_id.to_string(),
                "local:manual",
                old_ts.to_rfc3339(),
                None,
            ))
            .await
            .unwrap();

        let report = origins
            .sweep_expired_origins(&sweep_at.to_rfc3339())
            .await
            .unwrap();
        assert_eq!(report.facts_deleted, 1);
        assert_eq!(report.episodes_deleted, 1);
        assert_eq!(report.people_facts_deleted, 1);
        assert_eq!(report.tags_deleted, 3);

        // Verify surviving rows
        let remaining_fact_ids: Vec<i64> = sqlx::query_scalar("SELECT id FROM facts ORDER BY id")
            .fetch_all(&pool)
            .await
            .unwrap();
        assert_eq!(remaining_fact_ids, vec![fresh_fact_id, local_fact_id]);

        let remaining_ep_ids: Vec<i64> = sqlx::query_scalar("SELECT id FROM episodes ORDER BY id")
            .fetch_all(&pool)
            .await
            .unwrap();
        assert_eq!(remaining_ep_ids, vec![fresh_ep_id]);

        let remaining_pf_ids: Vec<i64> =
            sqlx::query_scalar("SELECT id FROM person_facts ORDER BY id")
                .fetch_all(&pool)
                .await
                .unwrap();
        assert_eq!(remaining_pf_ids, vec![non_expiring_pf_id]);
    }

    #[tokio::test]
    async fn purge_origin_respects_colon_boundary_and_cleans_fk_dependents() {
        let pool = daemon_pool().await;
        sqlx::query("PRAGMA foreign_keys = ON")
            .execute(&pool)
            .await
            .unwrap();
        let origins = SqliteOriginStore::new(pool.clone());
        let now = Utc.with_ymd_and_hms(2026, 6, 1, 10, 0, 0).unwrap();

        let fact_personal: i64 = sqlx::query_scalar(
            "INSERT INTO facts (category, key, value, source, created_at, updated_at)
             VALUES ('work', 'project_a', 'Acme Corp', 'derived', ?, ?) RETURNING id",
        )
        .bind(now.to_rfc3339())
        .bind(now.to_rfc3339())
        .fetch_one(&pool)
        .await
        .unwrap();
        let fact_personal2: i64 = sqlx::query_scalar(
            "INSERT INTO facts (category, key, value, source, created_at, updated_at)
             VALUES ('work', 'project_b', 'Other Org', 'derived', ?, ?) RETURNING id",
        )
        .bind(now.to_rfc3339())
        .bind(now.to_rfc3339())
        .fetch_one(&pool)
        .await
        .unwrap();

        // Attach a foreign-key dependent row in `memory_entity_facts` referencing `facts(id)`.
        let entity_id: i64 = sqlx::query_scalar(
            "INSERT INTO memory_entities (entity_type, canonical_name, display_name)
             VALUES ('organization', 'acme corp', 'Acme Corp') RETURNING id",
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        sqlx::query(
            "INSERT INTO memory_entity_facts (
                subject_entity_id, predicate, value, normalized_value, source,
                source_fact_id, asserted_at, created_at, updated_at
             ) VALUES (?, 'status', 'active', 'active', 'derived', ?, ?, ?, ?)",
        )
        .bind(entity_id)
        .bind(fact_personal)
        .bind(now.to_rfc3339())
        .bind(now.to_rfc3339())
        .bind(now.to_rfc3339())
        .execute(&pool)
        .await
        .unwrap();

        origins
            .tag_origin(origin_tag_for_google_derived(
                OriginRecordKind::Fact,
                fact_personal.to_string(),
                "personal",
                now,
            ))
            .await
            .unwrap();
        origins
            .tag_origin(origin_tag_for_google_derived(
                OriginRecordKind::Fact,
                fact_personal2.to_string(),
                "personal_2",
                now,
            ))
            .await
            .unwrap();

        let report = origins.purge_origin("google:personal").await.unwrap();
        assert_eq!(report.facts_deleted, 1);
        assert_eq!(report.tags_deleted, 1);

        let remaining: Vec<i64> = sqlx::query_scalar("SELECT id FROM facts ORDER BY id")
            .fetch_all(&pool)
            .await
            .unwrap();
        assert_eq!(remaining, vec![fact_personal2]);
    }
}

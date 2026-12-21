//! Backend-neutral storage contract for derived memory embeddings.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use sha2::{Digest, Sha256};
use sqlx::{QueryBuilder, Row, Sqlite, SqlitePool};

use crate::embed::{decode_embedding_with_dim, encode_embedding};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct MemoryOwner {
    pub owner_type: String,
    pub owner_id: String,
}

impl MemoryOwner {
    pub fn new(owner_type: impl Into<String>, owner_id: impl ToString) -> Self {
        Self {
            owner_type: owner_type.into(),
            owner_id: owner_id.to_string(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct EmbeddingItem {
    pub owner: MemoryOwner,
    pub purpose: String,
    pub model: String,
    pub content_hash: String,
    pub embedding: Vec<f32>,
}

#[derive(Debug, Clone, Default)]
pub struct EmbeddingSearchFilter {
    pub owner_types: Vec<String>,
    pub purpose: Option<String>,
    pub model: Option<String>,
}

#[derive(Debug, Clone)]
pub struct EmbeddingHit {
    pub owner: MemoryOwner,
    pub score: f32,
}

#[async_trait]
pub trait EmbeddingIndex: Send + Sync {
    async fn upsert(&self, item: EmbeddingItem) -> anyhow::Result<()>;
    async fn search(
        &self,
        query: &[f32],
        filter: &EmbeddingSearchFilter,
        limit: usize,
    ) -> anyhow::Result<Vec<EmbeddingHit>>;
    async fn mark_stale(&self, owner: &MemoryOwner) -> anyhow::Result<()>;
    async fn purge_stale(&self) -> anyhow::Result<u64>;
}

/// The `memory_embeddings` table, searched exactly (every live vector is
/// scored).
///
/// Decoded vectors are kept in memory per filter. Triggers installed by
/// [`crate::sqlite::migrate`] log the id of every row inserted, updated or
/// deleted in `memory_embedding_changes`, whoever writes it (this index,
/// retention, a wipe, another process), and a search first applies the rows
/// logged since its vectors were read: a turn that learned one thing reads
/// one row, not the table. A cache further behind than the log reaches is
/// read again whole. Without the log (a database [`crate::sqlite::migrate`]
/// has not seen) every search reads the table.
///
/// Clones share the cache, so hold one index per database and clone it.
#[derive(Clone)]
pub struct SqliteEmbeddingIndex {
    pool: SqlitePool,
    cache: Arc<Mutex<HashMap<CacheKey, Arc<CacheSlot>>>>,
}

/// One filter's vectors and the last logged change they include, locked
/// while they are brought up to date, so searches that arrive together read
/// the table once between them.
type CacheSlot = tokio::sync::Mutex<Option<(i64, Arc<VectorSet>)>>;

/// One filter's worth of decoded vectors.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CacheKey {
    owner_types: Vec<String>,
    purpose: Option<String>,
    model: Option<String>,
}

/// Vectors of one dimension, stored contiguously with their norms so a
/// search is a dot product per row.
#[derive(Clone)]
struct VectorSet {
    dim: usize,
    /// `memory_embeddings.id` of each row.
    ids: Vec<i64>,
    owners: Vec<MemoryOwner>,
    norms: Vec<f32>,
    values: Vec<f32>,
}

impl VectorSet {
    fn new(dim: usize) -> Self {
        Self {
            dim,
            ids: Vec::new(),
            owners: Vec::new(),
            norms: Vec::new(),
            values: Vec::new(),
        }
    }

    fn len(&self) -> usize {
        self.owners.len()
    }

    fn push(&mut self, id: i64, owner: MemoryOwner, vector: &[f32]) {
        self.ids.push(id);
        self.owners.push(owner);
        self.norms
            .push(vector.iter().map(|x| x * x).sum::<f32>().sqrt());
        self.values.extend_from_slice(vector);
    }

    fn remove(&mut self, ids: &HashSet<i64>) {
        let mut index = 0;
        while index < self.len() {
            if !ids.contains(&self.ids[index]) {
                index += 1;
                continue;
            }
            let last = self.len() - 1;
            self.ids.swap_remove(index);
            self.owners.swap_remove(index);
            self.norms.swap_remove(index);
            self.values
                .copy_within(last * self.dim..(last + 1) * self.dim, index * self.dim);
            self.values.truncate(last * self.dim);
        }
    }
}

impl SqliteEmbeddingIndex {
    pub fn new(pool: SqlitePool) -> Self {
        Self {
            pool,
            cache: Arc::default(),
        }
    }

    /// The first and last change the log holds (0 when it is empty), or
    /// `None` when the database has no log.
    async fn logged_changes(&self) -> Option<(i64, i64)> {
        sqlx::query_as(
            "SELECT COALESCE(MIN(seq), 0), COALESCE(MAX(seq), 0) FROM memory_embedding_changes",
        )
        .fetch_one(&self.pool)
        .await
        .ok()
    }

    /// Append the live rows `filter` matches to `set`: all of them, or only
    /// those logged in `changed` (first exclusive, last inclusive).
    async fn read_into(
        &self,
        set: &mut VectorSet,
        filter: &EmbeddingSearchFilter,
        changed: Option<(i64, i64)>,
    ) -> anyhow::Result<()> {
        let mut builder = QueryBuilder::<Sqlite>::new(
            "SELECT id, owner_type, owner_id, embedding_dim, embedding
             FROM memory_embeddings WHERE stale_at IS NULL",
        );
        builder
            .push(" AND embedding_dim = ")
            .push_bind(set.dim as i64);
        if let Some((after, last)) = changed {
            builder
                .push(" AND id IN (SELECT embedding_id FROM memory_embedding_changes WHERE seq > ")
                .push_bind(after)
                .push(" AND seq <= ")
                .push_bind(last)
                .push(")");
        }
        if let Some(purpose) = &filter.purpose {
            builder.push(" AND embedding_purpose = ").push_bind(purpose);
        }
        if let Some(model) = &filter.model {
            builder.push(" AND embedding_model = ").push_bind(model);
        }
        if !filter.owner_types.is_empty() {
            builder.push(" AND owner_type IN (");
            let mut separated = builder.separated(", ");
            for owner_type in &filter.owner_types {
                separated.push_bind(owner_type);
            }
            separated.push_unseparated(")");
        }
        for row in builder.build().fetch_all(&self.pool).await? {
            let blob: Vec<u8> = row.get("embedding");
            let Ok(vector) = decode_embedding_with_dim(&blob, set.dim) else {
                continue;
            };
            if vector.len() != set.dim {
                continue;
            }
            set.push(
                row.get("id"),
                MemoryOwner {
                    owner_type: row.get("owner_type"),
                    owner_id: row.get("owner_id"),
                },
                &vector,
            );
        }
        Ok(())
    }

    /// `set` with the changes logged in `after..=last` (`after` itself
    /// exclusive) applied.
    async fn catch_up(
        &self,
        set: &Arc<VectorSet>,
        filter: &EmbeddingSearchFilter,
        after: i64,
        last: i64,
    ) -> anyhow::Result<Arc<VectorSet>> {
        let changed: Vec<i64> = sqlx::query_scalar(
            "SELECT DISTINCT embedding_id FROM memory_embedding_changes
             WHERE seq > ? AND seq <= ?",
        )
        .bind(after)
        .bind(last)
        .fetch_all(&self.pool)
        .await?;
        let mut fresh = VectorSet::new(set.dim);
        self.read_into(&mut fresh, filter, Some((after, last)))
            .await?;
        let changed: HashSet<i64> = changed.into_iter().collect();
        if fresh.len() == 0 && !set.ids.iter().any(|id| changed.contains(id)) {
            return Ok(set.clone());
        }
        let mut next = VectorSet::clone(set);
        next.remove(&changed);
        next.ids.append(&mut fresh.ids);
        next.owners.append(&mut fresh.owners);
        next.norms.append(&mut fresh.norms);
        next.values.append(&mut fresh.values);
        Ok(Arc::new(next))
    }

    async fn vectors(
        &self,
        filter: &EmbeddingSearchFilter,
        dim: usize,
    ) -> anyhow::Result<Arc<VectorSet>> {
        let mut owner_types = filter.owner_types.clone();
        owner_types.sort();
        owner_types.dedup();
        let key = CacheKey {
            owner_types,
            purpose: filter.purpose.clone(),
            model: filter.model.clone(),
        };
        let slot = self
            .cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(key)
            .or_default()
            .clone();
        let mut cached = slot.lock().await;
        // Read the log's end before the rows: a write that lands in between
        // is logged after it, so it is applied (again) next time rather
        // than missed.
        let Some((first, last)) = self.logged_changes().await else {
            let mut set = VectorSet::new(dim);
            self.read_into(&mut set, filter, None).await?;
            return Ok(Arc::new(set));
        };
        if let Some((seq, set)) = cached.as_ref().filter(|(_, set)| set.dim == dim) {
            if *seq == last {
                return Ok(set.clone());
            }
            // Every change since is still in the log.
            if *seq < last && first <= seq + 1 {
                let set = self.catch_up(set, filter, *seq, last).await?;
                *cached = Some((last, set.clone()));
                return Ok(set);
            }
        }
        let mut set = VectorSet::new(dim);
        self.read_into(&mut set, filter, None).await?;
        let set = Arc::new(set);
        *cached = Some((last, set.clone()));
        Ok(set)
    }
}

/// The `limit` best of `set` for `query`, best first; ties by owner id.
fn rank(set: &VectorSet, query: &[f32], limit: usize) -> Vec<EmbeddingHit> {
    let query_norm = query.iter().map(|x| x * x).sum::<f32>().sqrt();
    let mut scored: Vec<(f32, usize)> = (0..set.len())
        .map(|index| {
            let norm = set.norms[index];
            let score = if query_norm <= f32::EPSILON.sqrt() || norm <= f32::EPSILON.sqrt() {
                0.0
            } else {
                let row = &set.values[index * set.dim..(index + 1) * set.dim];
                let dot: f32 = row.iter().zip(query).map(|(a, b)| a * b).sum();
                dot / (query_norm * norm)
            };
            (score, index)
        })
        .collect();
    let order = |a: &(f32, usize), b: &(f32, usize)| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| set.owners[a.1].owner_id.cmp(&set.owners[b.1].owner_id))
    };
    if scored.len() > limit {
        scored.select_nth_unstable_by(limit, order);
        scored.truncate(limit);
    }
    scored.sort_by(order);
    scored
        .into_iter()
        .map(|(score, index)| EmbeddingHit {
            owner: set.owners[index].clone(),
            score,
        })
        .collect()
}

#[async_trait]
impl EmbeddingIndex for SqliteEmbeddingIndex {
    async fn upsert(&self, item: EmbeddingItem) -> anyhow::Result<()> {
        if item.embedding.is_empty() {
            anyhow::bail!("refusing to index an empty embedding");
        }

        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        sqlx::query(
            "UPDATE memory_embeddings
             SET stale_at = COALESCE(stale_at, datetime('now')), updated_at = datetime('now')
             WHERE owner_type = ? AND owner_id = ? AND embedding_purpose = ?
               AND embedding_model = ? AND content_hash != ? AND stale_at IS NULL",
        )
        .bind(&item.owner.owner_type)
        .bind(&item.owner.owner_id)
        .bind(&item.purpose)
        .bind(&item.model)
        .bind(&item.content_hash)
        .execute(&mut *tx)
        .await?;

        sqlx::query(
            "INSERT INTO memory_embeddings
                (owner_type, owner_id, embedding_purpose, embedding_model,
                 embedding_dim, content_hash, embedding, created_at, updated_at)
             VALUES (?, ?, ?, ?, ?, ?, ?, datetime('now'), datetime('now'))
             ON CONFLICT(owner_type, owner_id, embedding_purpose, embedding_model, content_hash)
             DO UPDATE SET embedding = excluded.embedding,
                           embedding_dim = excluded.embedding_dim,
                           stale_at = NULL,
                           updated_at = datetime('now')",
        )
        .bind(&item.owner.owner_type)
        .bind(&item.owner.owner_id)
        .bind(&item.purpose)
        .bind(&item.model)
        .bind(item.embedding.len() as i64)
        .bind(&item.content_hash)
        .bind(encode_embedding(&item.embedding))
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;
        Ok(())
    }

    async fn search(
        &self,
        query: &[f32],
        filter: &EmbeddingSearchFilter,
        limit: usize,
    ) -> anyhow::Result<Vec<EmbeddingHit>> {
        if query.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }

        let set = self.vectors(filter, query.len()).await?;
        Ok(rank(&set, query, limit))
    }

    async fn mark_stale(&self, owner: &MemoryOwner) -> anyhow::Result<()> {
        sqlx::query(
            "UPDATE memory_embeddings
             SET stale_at = COALESCE(stale_at, datetime('now')), updated_at = datetime('now')
             WHERE owner_type = ? AND owner_id = ? AND stale_at IS NULL",
        )
        .bind(&owner.owner_type)
        .bind(&owner.owner_id)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    async fn purge_stale(&self) -> anyhow::Result<u64> {
        Ok(
            sqlx::query("DELETE FROM memory_embeddings WHERE stale_at IS NOT NULL")
                .execute(&self.pool)
                .await?
                .rows_affected(),
        )
    }
}

pub fn content_hash(content: &str) -> String {
    hex::encode(Sha256::digest(content.as_bytes()))
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn index() -> (SqlitePool, SqliteEmbeddingIndex) {
        let pool = sqlx::sqlite::SqlitePoolOptions::new()
            .max_connections(1)
            .connect("sqlite::memory:")
            .await
            .unwrap();
        crate::sqlite::migrate(&pool).await.unwrap();
        (pool.clone(), SqliteEmbeddingIndex::new(pool))
    }

    fn item(owner_id: &str, vector: Vec<f32>) -> EmbeddingItem {
        EmbeddingItem {
            owner: MemoryOwner::new("claim", owner_id),
            purpose: "recall".to_string(),
            model: "synthetic-model".to_string(),
            content_hash: content_hash(&format!("{owner_id}{vector:?}")),
            embedding: vector,
        }
    }

    fn filter() -> EmbeddingSearchFilter {
        EmbeddingSearchFilter {
            owner_types: vec!["claim".to_string()],
            purpose: Some("recall".to_string()),
            model: Some("synthetic-model".to_string()),
        }
    }

    async fn top(index: &SqliteEmbeddingIndex, query: &[f32]) -> Vec<String> {
        index
            .search(query, &filter(), 10)
            .await
            .unwrap()
            .into_iter()
            .map(|hit| hit.owner.owner_id)
            .collect()
    }

    #[tokio::test]
    async fn cached_vectors_follow_every_kind_of_write() {
        let (pool, index) = index().await;
        index.upsert(item("1", vec![1.0, 0.0])).await.unwrap();
        assert_eq!(top(&index, &[1.0, 0.0]).await, ["1"]);

        // A row written behind the index's back (another module, another
        // process) is seen on the next search.
        sqlx::query(
            "INSERT INTO memory_embeddings
                (owner_type, owner_id, embedding_purpose, embedding_model,
                 embedding_dim, content_hash, embedding, created_at, updated_at)
             VALUES ('claim', '2', 'recall', 'synthetic-model', 2, 'raw', ?,
                     datetime('now'), datetime('now'))",
        )
        .bind(encode_embedding(&[0.9, 0.1]))
        .execute(&pool)
        .await
        .unwrap();
        assert_eq!(top(&index, &[1.0, 0.0]).await, ["1", "2"]);

        // Re-embedding replaces the old vector.
        index.upsert(item("1", vec![0.0, 1.0])).await.unwrap();
        assert_eq!(top(&index, &[1.0, 0.0]).await, ["2", "1"]);

        // Stale and deleted rows leave the results.
        index
            .mark_stale(&MemoryOwner::new("claim", "2"))
            .await
            .unwrap();
        assert_eq!(top(&index, &[1.0, 0.0]).await, ["1"]);
        sqlx::query("DELETE FROM memory_embeddings")
            .execute(&pool)
            .await
            .unwrap();
        assert!(top(&index, &[1.0, 0.0]).await.is_empty());
    }

    /// Make every stored vector unreadable without logging a change: a
    /// search that read the table would now find nothing.
    async fn hide_the_table(pool: &SqlitePool) {
        sqlx::query("DROP TRIGGER memory_embeddings_change_update")
            .execute(pool)
            .await
            .unwrap();
        sqlx::query("UPDATE memory_embeddings SET embedding = x'00'")
            .execute(pool)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn clones_share_one_cache_and_only_changed_rows_are_read_again() {
        let (pool, index) = index().await;
        index.upsert(item("1", vec![1.0, 0.0])).await.unwrap();
        index.upsert(item("2", vec![0.9, 0.1])).await.unwrap();
        let clone = index.clone();
        assert_eq!(top(&clone, &[1.0, 0.0]).await, ["1", "2"]);
        hide_the_table(&pool).await;
        assert_eq!(top(&index, &[1.0, 0.0]).await, ["1", "2"]);

        // A new row, and one of another kind, join the vectors held.
        index.upsert(item("3", vec![0.8, 0.2])).await.unwrap();
        let mut other = item("9", vec![1.0, 0.0]);
        other.owner.owner_type = "span".to_string();
        index.upsert(other).await.unwrap();
        assert_eq!(top(&index, &[1.0, 0.0]).await, ["1", "2", "3"]);
        // A deleted one leaves them.
        sqlx::query("DELETE FROM memory_embeddings WHERE owner_id = '1'")
            .execute(&pool)
            .await
            .unwrap();
        assert_eq!(top(&index, &[1.0, 0.0]).await, ["2", "3"]);
    }

    #[tokio::test]
    async fn vectors_older_than_the_log_are_read_whole() {
        let (pool, index) = index().await;
        index.upsert(item("1", vec![1.0, 0.0])).await.unwrap();
        assert_eq!(top(&index, &[1.0, 0.0]).await, ["1"]);
        index.upsert(item("2", vec![0.9, 0.1])).await.unwrap();
        index.upsert(item("3", vec![0.8, 0.2])).await.unwrap();
        // The log no longer holds the change that added "2".
        sqlx::query(
            "DELETE FROM memory_embedding_changes
             WHERE seq < (SELECT MAX(seq) FROM memory_embedding_changes)",
        )
        .execute(&pool)
        .await
        .unwrap();
        assert_eq!(top(&index, &[1.0, 0.0]).await, ["1", "2", "3"]);
        // Nor any at all, as after a wipe.
        sqlx::query("DELETE FROM memory_embeddings")
            .execute(&pool)
            .await
            .unwrap();
        sqlx::query("DELETE FROM memory_embedding_changes")
            .execute(&pool)
            .await
            .unwrap();
        assert!(top(&index, &[1.0, 0.0]).await.is_empty());
    }

    #[tokio::test]
    async fn the_change_log_stays_bounded() {
        let (pool, index) = index().await;
        index.upsert(item("1", vec![1.0, 0.0])).await.unwrap();
        sqlx::query(
            "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 5000)
             INSERT INTO memory_embeddings
                (owner_type, owner_id, embedding_purpose, embedding_model,
                 embedding_dim, content_hash, embedding, created_at, updated_at)
             SELECT 'span', i, 'recall', 'synthetic-model', 1, 'raw', x'00000000',
                    datetime('now'), datetime('now') FROM n",
        )
        .execute(&pool)
        .await
        .unwrap();
        let kept: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM memory_embedding_changes")
            .fetch_one(&pool)
            .await
            .unwrap();
        assert_eq!(kept, 4096);
        assert_eq!(top(&index, &[1.0, 0.0]).await, ["1"]);
    }

    #[tokio::test]
    async fn a_database_without_the_change_log_still_searches() {
        let (pool, index) = index().await;
        index.upsert(item("1", vec![1.0, 0.0])).await.unwrap();
        for change in ["insert", "update", "delete"] {
            sqlx::query(sqlx::AssertSqlSafe(format!(
                "DROP TRIGGER memory_embeddings_change_{change}"
            )))
            .execute(&pool)
            .await
            .unwrap();
        }
        sqlx::query("DROP TABLE memory_embedding_changes")
            .execute(&pool)
            .await
            .unwrap();
        assert_eq!(top(&index, &[1.0, 0.0]).await, ["1"]);
        index.upsert(item("2", vec![1.0, 0.1])).await.unwrap();
        assert_eq!(top(&index, &[1.0, 0.0]).await, ["1", "2"]);
    }

    #[test]
    fn ranking_matches_plain_cosine_and_breaks_ties_by_owner_id() {
        let vectors = [
            ("b", vec![1.0, 0.0, 0.0]),
            ("a", vec![1.0, 0.0, 0.0]),
            ("c", vec![0.2, 0.9, 0.1]),
            ("zero", vec![0.0, 0.0, 0.0]),
        ];
        let mut set = VectorSet::new(3);
        for (row, (id, vector)) in vectors.iter().enumerate() {
            set.push(row as i64, MemoryOwner::new("claim", *id), vector);
        }
        let query = [0.8, 0.3, 0.0];
        let hits = rank(&set, &query, 3);
        let ids: Vec<&str> = hits.iter().map(|h| h.owner.owner_id.as_str()).collect();
        assert_eq!(ids, ["a", "b", "c"]);
        for hit in &hits {
            let (_, vector) = vectors
                .iter()
                .find(|(id, _)| *id == hit.owner.owner_id)
                .unwrap();
            assert!((hit.score - crate::embed::cosine(&query, vector)).abs() < 1e-6);
        }
        assert_eq!(rank(&set, &query, 10).last().unwrap().score, 0.0);
    }
}

//! Connector-origin tagging and in-place redaction for conversation history.
//!
//! When a user disconnects an external connector (e.g., `"google:personal"`),
//! [`HistoryOriginStore::redact_history_for_origin`] replaces the content of
//! tagged history rows with [`REDACTED_HISTORY_CONTENT`] while preserving
//! conversation structure (row ids, turn ids, roles, timestamps) and removes
//! the matching `history_origin_tags` rows and FTS5 index entries.

use std::collections::HashSet;

use chrono::{SecondsFormat, Utc};
use sqlx::{Row, Sqlite, SqlitePool, Transaction};

/// Placeholder written into redacted conversation history rows when their
/// external connector is disconnected.
pub const REDACTED_HISTORY_CONTENT: &str = "[Redacted: external connector disconnected]";

/// Store helper for tagging conversation history messages with connector
/// origins and redacting them in place when a connector is disconnected.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct HistoryOriginStore {
    pool: SqlitePool,
}

impl HistoryOriginStore {
    /// Wrap an existing SQLite pool whose schema includes `history_origin_tags`.
    pub fn new(pool: SqlitePool) -> Self {
        Self { pool }
    }

    /// The underlying SQLite pool.
    pub fn pool(&self) -> &SqlitePool {
        &self.pool
    }

    /// Tag `message_id` as carrying data from `origin` (e.g., `"google:personal"`).
    pub async fn tag_history_message(
        pool: &SqlitePool,
        message_id: &str,
        origin: &str,
    ) -> anyhow::Result<()> {
        let message_id = message_id.trim();
        let origin = origin.trim();
        anyhow::ensure!(!message_id.is_empty(), "message_id must not be empty");
        anyhow::ensure!(!origin.is_empty(), "origin must not be empty");

        let now = Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true);
        sqlx::query(
            "INSERT INTO history_origin_tags (message_id, origin, created_at)
             VALUES (?1, ?2, ?3)
             ON CONFLICT(message_id, origin) DO UPDATE SET
                 created_at = excluded.created_at",
        )
        .bind(message_id)
        .bind(origin)
        .bind(&now)
        .execute(pool)
        .await?;
        Ok(())
    }

    /// Redact conversation history rows tagged with `origin` (or any nested
    /// `origin:*` sub-origin) in place, scrub matching FTS5 entries, and delete
    /// the matched `history_origin_tags` rows.
    ///
    /// Handles both legacy `messages` tables and canonical event-sourced
    /// `events` rows (`user_message`, `assistant_response`, `tool_result`).
    /// Returns the number of redacted history rows.
    pub async fn redact_history_for_origin(pool: &SqlitePool, origin: &str) -> anyhow::Result<u64> {
        let origin = origin.trim();
        anyhow::ensure!(!origin.is_empty(), "origin must not be empty");
        let prefix = format!("{origin}:");

        let mut tx = pool.begin_with("BEGIN IMMEDIATE").await?;

        let message_ids: Vec<String> = sqlx::query_scalar(
            "SELECT DISTINCT message_id
             FROM history_origin_tags
             WHERE origin = ?1 OR substr(origin, 1, length(?2)) = ?2",
        )
        .bind(origin)
        .bind(&prefix)
        .fetch_all(&mut *tx)
        .await?;

        if message_ids.is_empty() {
            tx.commit().await?;
            return Ok(0);
        }

        let has_messages = table_exists(&mut tx, "messages").await?;
        let has_events = table_exists(&mut tx, "events").await?;
        let has_history_fts = table_exists(&mut tx, "history_message_fts").await?;

        let mut redacted: u64 = 0;

        if has_messages {
            for message_id in &message_ids {
                let res = sqlx::query("UPDATE messages SET content = ?1 WHERE id = ?2")
                    .bind(REDACTED_HISTORY_CONTENT)
                    .bind(message_id)
                    .execute(&mut *tx)
                    .await?;
                redacted += res.rows_affected();
            }
        }

        if has_events {
            let mut updated_events: HashSet<i64> = HashSet::new();
            for message_id in &message_ids {
                let numeric_id = message_id.parse::<i64>().ok();
                let rows = sqlx::query(
                    "SELECT id, event_type, data
                     FROM events
                     WHERE event_type IN ('user_message', 'assistant_response', 'tool_result')
                       AND (
                           CAST(json_extract(data, '$.message_id') AS TEXT) = ?1
                           OR (?2 IS NOT NULL AND id = ?2)
                       )",
                )
                .bind(message_id)
                .bind(numeric_id)
                .fetch_all(&mut *tx)
                .await?;

                for row in rows {
                    let event_id: i64 = row.get("id");
                    if !updated_events.insert(event_id) {
                        continue;
                    }
                    let event_type: String = row.get("event_type");
                    let raw: String = row.get("data");
                    let mut data: serde_json::Value =
                        serde_json::from_str(&raw).unwrap_or_else(|_| serde_json::json!({}));

                    if let Some(obj) = data.as_object_mut() {
                        match event_type.as_str() {
                            "tool_result" => {
                                obj.insert(
                                    "result".to_string(),
                                    serde_json::Value::String(REDACTED_HISTORY_CONTENT.to_string()),
                                );
                                if obj.contains_key("content") {
                                    obj.insert(
                                        "content".to_string(),
                                        serde_json::Value::String(
                                            REDACTED_HISTORY_CONTENT.to_string(),
                                        ),
                                    );
                                }
                            }
                            _ => {
                                obj.insert(
                                    "content".to_string(),
                                    serde_json::Value::String(REDACTED_HISTORY_CONTENT.to_string()),
                                );
                            }
                        }
                    }

                    let serialized = serde_json::to_string(&data)?;
                    let res = sqlx::query("UPDATE events SET data = ?1 WHERE id = ?2")
                        .bind(serialized)
                        .bind(event_id)
                        .execute(&mut *tx)
                        .await?;
                    redacted += res.rows_affected();

                    if has_history_fts {
                        let _ = sqlx::query("DELETE FROM history_message_fts WHERE rowid = ?1")
                            .bind(event_id)
                            .execute(&mut *tx)
                            .await;
                    }
                }
            }
        }

        sqlx::query(
            "DELETE FROM history_origin_tags
             WHERE origin = ?1 OR substr(origin, 1, length(?2)) = ?2",
        )
        .bind(origin)
        .bind(&prefix)
        .execute(&mut *tx)
        .await?;

        tx.commit().await?;
        Ok(redacted)
    }

    /// List every distinct origin currently present in `history_origin_tags`.
    pub async fn list_origins(pool: &SqlitePool) -> anyhow::Result<Vec<String>> {
        let origins: Vec<String> =
            sqlx::query_scalar("SELECT DISTINCT origin FROM history_origin_tags ORDER BY origin")
                .fetch_all(pool)
                .await?;
        Ok(origins)
    }

    /// Instance wrapper for [`Self::tag_history_message`].
    pub async fn tag(&self, message_id: &str, origin: &str) -> anyhow::Result<()> {
        Self::tag_history_message(&self.pool, message_id, origin).await
    }

    /// Instance wrapper for [`Self::redact_history_for_origin`].
    pub async fn redact_for_origin(&self, origin: &str) -> anyhow::Result<u64> {
        Self::redact_history_for_origin(&self.pool, origin).await
    }
}

/// Tag `message_id` as carrying data from `origin`.
pub async fn tag_history_message(
    pool: &SqlitePool,
    message_id: &str,
    origin: &str,
) -> anyhow::Result<()> {
    HistoryOriginStore::tag_history_message(pool, message_id, origin).await
}

/// Redact conversation history rows tagged with `origin` (or `origin:*`) in place.
pub async fn redact_history_for_origin(pool: &SqlitePool, origin: &str) -> anyhow::Result<u64> {
    HistoryOriginStore::redact_history_for_origin(pool, origin).await
}

async fn table_exists(tx: &mut Transaction<'_, Sqlite>, name: &str) -> anyhow::Result<bool> {
    let count: i64 =
        sqlx::query_scalar("SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = ?1")
            .bind(name)
            .fetch_one(&mut **tx)
            .await?;
    Ok(count > 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sqlx::sqlite::{SqliteConnectOptions, SqlitePoolOptions};

    async fn migrated_pool() -> (tempfile::NamedTempFile, SqlitePool) {
        let db = tempfile::NamedTempFile::new().unwrap();
        let pool = SqlitePoolOptions::new()
            .max_connections(1)
            .connect_with(
                SqliteConnectOptions::new()
                    .filename(db.path())
                    .create_if_missing(true),
            )
            .await
            .unwrap();
        crate::state::migrations::migrate_state(&pool)
            .await
            .unwrap();
        (db, pool)
    }

    #[tokio::test]
    async fn redact_history_for_origin_redacts_only_tagged_messages_table_rows() {
        let pool = SqlitePoolOptions::new()
            .max_connections(1)
            .connect("sqlite::memory:")
            .await
            .unwrap();
        sqlx::query(
            "CREATE TABLE messages (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL
            )",
        )
        .execute(&pool)
        .await
        .unwrap();
        sqlx::query(
            "CREATE TABLE history_origin_tags (
                message_id TEXT NOT NULL,
                origin TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (message_id, origin)
            )",
        )
        .execute(&pool)
        .await
        .unwrap();

        for (id, role, content) in [
            (
                "msg-1",
                "assistant",
                "Email from Alice Rivera about Acme Corp",
            ),
            ("msg-2", "tool", "Gmail body for personal account"),
            ("msg-3", "assistant", "Work calendar invite with Jordan Lee"),
            ("msg-4", "user", "Unrelated local reminder"),
        ] {
            sqlx::query(
                "INSERT INTO messages (id, session_id, role, content)
                 VALUES (?1, 'telegram:synthetic-user-1', ?2, ?3)",
            )
            .bind(id)
            .bind(role)
            .bind(content)
            .execute(&pool)
            .await
            .unwrap();
        }

        HistoryOriginStore::tag_history_message(&pool, "msg-1", "google:personal")
            .await
            .unwrap();
        HistoryOriginStore::tag_history_message(&pool, "msg-2", "google:personal:gmail")
            .await
            .unwrap();
        HistoryOriginStore::tag_history_message(&pool, "msg-3", "google:work")
            .await
            .unwrap();

        let redacted = HistoryOriginStore::redact_history_for_origin(&pool, "google:personal")
            .await
            .unwrap();
        assert_eq!(redacted, 2);

        let rows: Vec<(String, String, String)> =
            sqlx::query_as("SELECT id, role, content FROM messages ORDER BY id")
                .fetch_all(&pool)
                .await
                .unwrap();
        assert_eq!(
            rows,
            vec![
                (
                    "msg-1".to_string(),
                    "assistant".to_string(),
                    REDACTED_HISTORY_CONTENT.to_string(),
                ),
                (
                    "msg-2".to_string(),
                    "tool".to_string(),
                    REDACTED_HISTORY_CONTENT.to_string(),
                ),
                (
                    "msg-3".to_string(),
                    "assistant".to_string(),
                    "Work calendar invite with Jordan Lee".to_string(),
                ),
                (
                    "msg-4".to_string(),
                    "user".to_string(),
                    "Unrelated local reminder".to_string(),
                ),
            ]
        );
        assert_eq!(
            HistoryOriginStore::list_origins(&pool).await.unwrap(),
            vec!["google:work".to_string()]
        );

        // Second call is idempotent.
        assert_eq!(
            HistoryOriginStore::redact_history_for_origin(&pool, "google:personal")
                .await
                .unwrap(),
            0
        );
    }

    #[tokio::test]
    async fn redact_history_for_origin_redacts_canonical_events_and_scrubs_fts() {
        let (_db, pool) = migrated_pool().await;

        let personal_assistant_event: i64 = sqlx::query_scalar(
            "INSERT INTO events (session_id, event_type, data, created_at, turn_id)
             VALUES ('telegram:synthetic-user-1', 'assistant_response', ?1,
                     '2026-06-01T10:00:00Z', 'turn-1')
             RETURNING id",
        )
        .bind(
            serde_json::json!({
                "message_id": "evt-personal-1",
                "content": "Summary of Alice Rivera email for Acme Corp",
                "turn_id": "turn-1",
                "model": "test"
            })
            .to_string(),
        )
        .fetch_one(&pool)
        .await
        .unwrap();

        let personal_tool_event: i64 = sqlx::query_scalar(
            "INSERT INTO events (session_id, event_type, data, created_at, turn_id, tool_name)
             VALUES ('telegram:synthetic-user-1', 'tool_result', ?1,
                     '2026-06-01T10:00:01Z', 'turn-1', 'gmail_read')
             RETURNING id",
        )
        .bind(
            serde_json::json!({
                "message_id": "evt-personal-tool",
                "tool_call_id": "call-1",
                "name": "gmail_read",
                "result": "Secret personal email payload",
                "success": true
            })
            .to_string(),
        )
        .fetch_one(&pool)
        .await
        .unwrap();

        let work_event: i64 = sqlx::query_scalar(
            "INSERT INTO events (session_id, event_type, data, created_at, turn_id)
             VALUES ('telegram:synthetic-user-1', 'assistant_response', ?1,
                     '2026-06-01T10:01:00Z', 'turn-2')
             RETURNING id",
        )
        .bind(
            serde_json::json!({
                "message_id": "evt-work-1",
                "content": "Jordan Lee work agenda",
                "turn_id": "turn-2",
                "model": "test"
            })
            .to_string(),
        )
        .fetch_one(&pool)
        .await
        .unwrap();

        // Populate FTS projection for the assistant events so we can assert scrubbing.
        let _ = crate::history::search::project_event(&pool, personal_assistant_event).await;
        let _ = crate::history::search::project_event(&pool, work_event).await;

        tag_history_message(&pool, "evt-personal-1", "google:personal")
            .await
            .unwrap();
        tag_history_message(&pool, "evt-personal-tool", "google:personal:gmail")
            .await
            .unwrap();
        tag_history_message(&pool, "evt-work-1", "google:work")
            .await
            .unwrap();

        let redacted = redact_history_for_origin(&pool, "google:personal")
            .await
            .unwrap();
        assert_eq!(redacted, 2);

        let personal_data_raw: String = sqlx::query_scalar("SELECT data FROM events WHERE id = ?1")
            .bind(personal_assistant_event)
            .fetch_one(&pool)
            .await
            .unwrap();
        let personal_data: serde_json::Value = serde_json::from_str(&personal_data_raw).unwrap();
        assert_eq!(
            personal_data["content"].as_str(),
            Some(REDACTED_HISTORY_CONTENT)
        );
        assert_eq!(personal_data["turn_id"].as_str(), Some("turn-1"));

        let tool_data_raw: String = sqlx::query_scalar("SELECT data FROM events WHERE id = ?1")
            .bind(personal_tool_event)
            .fetch_one(&pool)
            .await
            .unwrap();
        let tool_data: serde_json::Value = serde_json::from_str(&tool_data_raw).unwrap();
        assert_eq!(tool_data["result"].as_str(), Some(REDACTED_HISTORY_CONTENT));
        assert_eq!(tool_data["name"].as_str(), Some("gmail_read"));

        let work_data_raw: String = sqlx::query_scalar("SELECT data FROM events WHERE id = ?1")
            .bind(work_event)
            .fetch_one(&pool)
            .await
            .unwrap();
        let work_data: serde_json::Value = serde_json::from_str(&work_data_raw).unwrap();
        assert_eq!(
            work_data["content"].as_str(),
            Some("Jordan Lee work agenda")
        );

        // Verify FTS no longer matches redacted content, while work content remains searchable.
        let fts_personal_hits: i64 = sqlx::query_scalar(
            "SELECT COUNT(*) FROM history_message_fts WHERE history_message_fts MATCH 'Rivera'",
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        assert_eq!(fts_personal_hits, 0);

        let fts_work_hits: i64 = sqlx::query_scalar(
            "SELECT COUNT(*) FROM history_message_fts WHERE history_message_fts MATCH 'Jordan'",
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        assert_eq!(fts_work_hits, 1);
    }
}

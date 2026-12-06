//! [`DaemonMemoryWriter`]: post-turn memory and learning as a run-end hook,
//! the full memory system's writer with the daemon as its host.

use std::sync::{Arc, Mutex};

use super::memory::MemoryTurn;
use super::post_task::LearningContext;
use super::run_outcome::TurnVerdictReply as _;
use aidaemon_core as sdk;
use aidaemon_events::TaskStatus;

pub use crate::memory_port::{MemoryWrites, RunTaint};
/// Which writes a writer owns: the memory plugin owns fact extraction; the
/// turn owns summarization and learning.
pub use aidaemon_memory::full::writer::WriterSettings;

/// The full memory system's run-end writer
/// ([`FullWriter`](aidaemon_memory::full::writer::FullWriter)) on a daemon
/// turn: extraction and summarization only for a completed turn, learning for
/// every run. A turn opted out of learning is neither extracted nor learned
/// from; its summary leaves the turn out (the turn's events are marked
/// suppressed).
pub struct DaemonMemoryWriter;

impl DaemonMemoryWriter {
    #[allow(clippy::new_ret_no_self)]
    pub fn new(
        turn: MemoryTurn,
        settings: WriterSettings,
        writes: Arc<dyn MemoryWrites>,
    ) -> aidaemon_memory::full::writer::FullWriter {
        let writer_turn = aidaemon_memory::full::writer::WriterTurn {
            no_memory: turn.mandate,
            memory_isolated: turn.memory_isolated(),
            persistence_allowed: turn.memory_persistence_allowed,
            user_text: turn.user_text.clone(),
            consent: turn.learning_consent.clone(),
        };
        aidaemon_memory::full::writer::FullWriter::new(
            writer_turn,
            settings,
            Arc::new(DaemonRunEnd {
                turn,
                writes,
                ended: Mutex::new(None),
            }),
        )
    }
}

/// The daemon as the writer's host: the turn's verdict decides how the run
/// ended; the writes go to [`MemoryWrites`].
struct DaemonRunEnd {
    turn: MemoryTurn,
    writes: Arc<dyn MemoryWrites>,
    /// The learning context as the run ended, and the run's outcome.
    ended: Mutex<Option<(LearningContext, aidaemon_events::TaskOutcome)>>,
}

impl aidaemon_memory::full::writer::WriterHost for DaemonRunEnd {
    fn run_end(&self, outcome: &sdk::RunOutcome) -> aidaemon_memory::full::writer::RunEnd {
        let turn = &self.turn;
        let learning = turn
            .learning
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        let (reply, status, task_outcome) =
            turn.verdict
                .final_reply(outcome, &learning.tool_calls, turn.channel_ctx.visibility);
        *self
            .ended
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some((learning, task_outcome));
        aidaemon_memory::full::writer::RunEnd {
            reply: aidaemon_tools::sanitize::sanitize_user_facing_reply(&reply),
            completed: status == TaskStatus::Completed,
        }
    }

    fn extract_facts(&self, reply: &str, run_started_at: chrono::DateTime<chrono::Utc>) {
        self.writes.extract_facts(&self.turn, reply, run_started_at);
    }

    fn summarize(&self) {
        self.writes.summarize(&self.turn);
    }

    fn learn(&self, completed: bool) {
        let ended = self
            .ended
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        let Some((mut learning, task_outcome)) = ended else {
            return;
        };
        learning.completed_naturally = completed;
        learning.task_outcome = Some(task_outcome);
        self.writes.learn(learning);
    }
}

/// Build a 30-day TTL [`aidaemon_memory::origin::OriginTag`] for a record
/// derived from an external connector (using
/// [`aidaemon_memory::origin::origin_tag_for_google_derived`] for Google
/// origins, and the same 30-day retention cap for other connectors).
pub fn origin_tag_for_connector(
    kind: aidaemon_memory::origin::OriginRecordKind,
    record_id: impl Into<String>,
    origin: &str,
    now: chrono::DateTime<chrono::Utc>,
) -> aidaemon_memory::origin::OriginTag {
    let trimmed = origin.trim();
    if trimmed == "google" || trimmed.starts_with("google:") {
        return aidaemon_memory::origin::origin_tag_for_google_derived(
            kind, record_id, trimmed, now,
        );
    }
    let created_at = now.to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
    let expires_at = (now
        + chrono::Duration::days(aidaemon_memory::origin::GOOGLE_DERIVED_TTL_DAYS))
    .to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
    aidaemon_memory::origin::OriginTag::new(kind, record_id, trimmed, created_at, Some(expires_at))
}

async fn sqlite_table_exists(pool: &sqlx::SqlitePool, name: &str) -> bool {
    sqlx::query_scalar::<_, i64>(
        "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = ?1",
    )
    .bind(name)
    .fetch_one(pool)
    .await
    .unwrap_or(0)
        > 0
}

/// Tag conversation history messages and any derived memory records (facts,
/// episodes, people facts) created since `since` with every connector origin
/// touched during the turn so 30-day TTL sweeps and OAuth disconnect purges
/// cover them end-to-end.
pub async fn tag_turn_origin_records(
    pool: &sqlx::SqlitePool,
    origins: &[String],
    session_id: &str,
    since: chrono::DateTime<chrono::Utc>,
    history_message_ids: &[String],
) -> anyhow::Result<u64> {
    use aidaemon_memory::origin::{OriginRecordKind, OriginStore};

    if origins.is_empty() {
        return Ok(0);
    }
    let now = chrono::Utc::now();
    let since_rfc = since.to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
    let since_sqlite = since.format("%Y-%m-%d %H:%M:%S").to_string();
    let mut tagged: u64 = 0;

    let has_history_tags = sqlite_table_exists(pool, "history_origin_tags").await;
    if has_history_tags {
        for origin in origins {
            for message_id in history_message_ids {
                if !message_id.trim().is_empty() {
                    crate::state::origin::HistoryOriginStore::tag_history_message(
                        pool, message_id, origin,
                    )
                    .await?;
                    tagged += 1;
                }
            }
        }
    }

    if !sqlite_table_exists(pool, "memory_origin_tags").await {
        return Ok(tagged);
    }
    let origin_store = aidaemon_memory::SqliteOriginStore::new(pool.clone());

    let mut derived_records: Vec<(OriginRecordKind, String)> = Vec::new();

    if sqlite_table_exists(pool, "facts").await {
        let rows: Vec<i64> = sqlx::query_scalar(
            "SELECT id FROM facts WHERE created_at >= ?1 OR created_at >= ?2 OR updated_at >= ?1 OR updated_at >= ?2",
        )
        .bind(&since_rfc)
        .bind(&since_sqlite)
        .fetch_all(pool)
        .await
        .unwrap_or_default();
        for id in rows {
            derived_records.push((OriginRecordKind::Fact, id.to_string()));
        }
    }

    if sqlite_table_exists(pool, "episodes").await {
        let rows: Vec<i64> = sqlx::query_scalar(
            "SELECT id FROM episodes WHERE session_id = ?1 AND (created_at >= ?2 OR created_at >= ?3)",
        )
        .bind(session_id)
        .bind(&since_rfc)
        .bind(&since_sqlite)
        .fetch_all(pool)
        .await
        .unwrap_or_default();
        for id in rows {
            derived_records.push((OriginRecordKind::Episode, id.to_string()));
        }
    }

    if sqlite_table_exists(pool, "person_facts").await {
        let rows: Vec<i64> = sqlx::query_scalar(
            "SELECT id FROM person_facts WHERE created_at >= ?1 OR created_at >= ?2 OR updated_at >= ?1 OR updated_at >= ?2",
        )
        .bind(&since_rfc)
        .bind(&since_sqlite)
        .fetch_all(pool)
        .await
        .unwrap_or_default();
        for id in rows {
            derived_records.push((OriginRecordKind::PeopleFact, id.to_string()));
        }
    }

    if sqlite_table_exists(pool, "memory_facts").await {
        let rows: Vec<String> = sqlx::query_scalar(
            "SELECT id FROM memory_facts WHERE created_at >= ?1 OR updated_at >= ?1",
        )
        .bind(&since_rfc)
        .fetch_all(pool)
        .await
        .unwrap_or_default();
        for id in rows {
            derived_records.push((OriginRecordKind::Fact, id));
        }
    }

    if sqlite_table_exists(pool, "memory_episodes").await {
        let rows: Vec<String> = sqlx::query_scalar(
            "SELECT id FROM memory_episodes WHERE session_id = ?1 AND created_at >= ?2",
        )
        .bind(session_id)
        .bind(&since_rfc)
        .fetch_all(pool)
        .await
        .unwrap_or_default();
        for id in rows {
            derived_records.push((OriginRecordKind::Episode, id));
        }
    }

    for origin in origins {
        for (kind, record_id) in &derived_records {
            let tag = origin_tag_for_connector(*kind, record_id.clone(), origin, now);
            origin_store
                .tag_origin(tag)
                .await
                .map_err(|err| anyhow::anyhow!("failed to tag derived memory origin: {err}"))?;
            tagged += 1;
        }
    }

    Ok(tagged)
}

#[cfg(test)]
mod origin_tagging_tests {
    use super::*;
    use aidaemon_memory::origin::OriginStore;
    use sqlx::sqlite::SqlitePoolOptions;

    #[tokio::test]
    async fn tag_turn_origin_records_tags_facts_episodes_and_history_for_disconnect_purge() {
        let pool = SqlitePoolOptions::new()
            .max_connections(1)
            .connect("sqlite::memory:")
            .await
            .unwrap();
        for ddl in [
            "CREATE TABLE facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                category TEXT NOT NULL,
                key TEXT NOT NULL,
                value TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )",
            "CREATE TABLE episodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                summary TEXT NOT NULL,
                start_time TEXT NOT NULL,
                end_time TEXT NOT NULL,
                created_at TEXT NOT NULL
            )",
            "CREATE TABLE events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                data TEXT NOT NULL,
                created_at TEXT NOT NULL,
                turn_id TEXT
            )",
            "CREATE TABLE memory_origin_tags (
                record_kind TEXT NOT NULL,
                record_id TEXT NOT NULL,
                origin TEXT NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT,
                PRIMARY KEY (record_kind, record_id, origin)
            )",
            "CREATE TABLE history_origin_tags (
                message_id TEXT NOT NULL,
                origin TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (message_id, origin)
            )",
        ] {
            sqlx::query(ddl).execute(&pool).await.unwrap();
        }

        let before_turn = chrono::Utc::now() - chrono::Duration::seconds(5);
        let now_str = chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
        let session = "telegram:synthetic-user-1";

        let fact_id: i64 = sqlx::query_scalar(
            "INSERT INTO facts (category, key, value, source, created_at, updated_at)
             VALUES ('work', 'acme_thread', 'Alice Rivera sent Q4 summary', 'agent', ?1, ?1)
             RETURNING id",
        )
        .bind(&now_str)
        .fetch_one(&pool)
        .await
        .unwrap();

        let ep_id: i64 = sqlx::query_scalar(
            "INSERT INTO episodes (session_id, summary, start_time, end_time, created_at)
             VALUES (?1, 'Reviewed Alice Rivera email', ?2, ?2, ?2)
             RETURNING id",
        )
        .bind(session)
        .bind(&now_str)
        .fetch_one(&pool)
        .await
        .unwrap();

        sqlx::query(
            "INSERT INTO events (session_id, event_type, data, created_at, turn_id)
             VALUES (?1, 'assistant_response', ?2, ?3, 'turn-1')",
        )
        .bind(session)
        .bind(
            serde_json::json!({
                "message_id": "assistant-msg-1",
                "content": "Here is Alice Rivera's Q4 summary",
                "turn_id": "turn-1",
                "model": "test"
            })
            .to_string(),
        )
        .bind(&now_str)
        .execute(&pool)
        .await
        .unwrap();

        let count = tag_turn_origin_records(
            &pool,
            &["google:personal".to_string()],
            session,
            before_turn,
            &["assistant-msg-1".to_string()],
        )
        .await
        .unwrap();
        assert_eq!(count, 3); // 1 history message + 1 fact + 1 episode

        let origin_store = aidaemon_memory::SqliteOriginStore::new(pool.clone());
        let report = origin_store.purge_origin("google:personal").await.unwrap();
        assert_eq!(report.facts_deleted, 1);
        assert_eq!(report.episodes_deleted, 1);

        let redacted = crate::state::origin::HistoryOriginStore::redact_history_for_origin(
            &pool,
            "google:personal",
        )
        .await
        .unwrap();
        assert_eq!(redacted, 1);

        let facts_left: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM facts WHERE id = ?1")
            .bind(fact_id)
            .fetch_one(&pool)
            .await
            .unwrap();
        let eps_left: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM episodes WHERE id = ?1")
            .bind(ep_id)
            .fetch_one(&pool)
            .await
            .unwrap();
        assert_eq!(facts_left, 0);
        assert_eq!(eps_left, 0);
    }
}

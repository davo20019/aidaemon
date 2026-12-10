//! # aidaemon-store-sqlite
//!
//! A SQLite implementation of [`aidaemon_core::RunStore`]: an append-only
//! event journal (`run_events`) plus the latest [`RunState`] snapshot per run
//! (`run_states`), with versioned migrations.
//!
//! Beyond the trait, [`SqliteStore`] offers query helpers an application
//! needs after a restart: [`SqliteStore::interrupted_runs`] (waiting on a
//! human decision, settle with `Agent::resume`) and
//! [`SqliteStore::in_flight_runs`] (stopped mid tool batch, continue with
//! `Agent::run_from`).
//!
//! With the `channels` feature, [`SqliteApprovalStore`] keeps a
//! `ChannelRunner`'s open approvals in the same database, so they survive a
//! restart (it is the crate that depends on `aidaemon-channels`, not the
//! other way round, so channels stay free of SQL).
//!
//! With the `client-events` feature, [`SqliteClientEventLog`] is the Client
//! Gateway's durable event log (resume by `seq`) and its remembered command
//! replies, in the same database.
//!
//! [`maintenance`] keeps a long-lived database healthy: planner statistics
//! ([`maintenance::optimize`]) and consistent live copies
//! ([`maintenance::snapshot`]). Write transactions on a shared database
//! should begin with `BEGIN IMMEDIATE` (`pool.begin_with("BEGIN IMMEDIATE")`):
//! under WAL a deferred one that reads first fails when another connection
//! commits before it writes.
//!
//! ```no_run
//! # async fn demo() -> Result<(), aidaemon_store_sqlite::Error> {
//! use std::sync::Arc;
//! use aidaemon_store_sqlite::SqliteStore;
//!
//! let store = Arc::new(SqliteStore::open("runs.db").await?);
//! for state in store.in_flight_runs().await? {
//!     // agent.run_from(state, CancellationToken::new()).await
//!     # let _ = state;
//! }
//! # Ok(()) }
//! ```

// Feature unification only (cargo-hakari); keeps the unused-dependency lint quiet.
use workspace_hack as _;

#[cfg(feature = "channels")]
mod approvals;
#[cfg(feature = "client-events")]
mod client_events;
pub mod maintenance;
mod migrations;

#[cfg(feature = "channels")]
pub use approvals::SqliteApprovalStore;
#[cfg(feature = "client-events")]
pub use client_events::{ClientEventRow, DeviceRow, PairingRow, SqliteClientEventLog};

use std::path::Path;
use std::str::FromStr;
use std::time::Duration;

use aidaemon_core::{Event, RunId, RunState, RunStatus, RunStore, StoreError};
use async_trait::async_trait;
use serde_json::Value;
use sqlx::Row;
use sqlx::sqlite::{
    SqliteConnectOptions, SqliteJournalMode, SqlitePool, SqlitePoolOptions, SqliteSynchronous,
};

pub use migrations::{
    MIGRATIONS, MigrateError, Migration, apply as apply_migrations, latest_version,
    recorded_version,
};

const NOW: &str = "strftime('%Y-%m-%dT%H:%M:%fZ', 'now')";

/// The guard that keeps `run_events` append-only. Its body must match
/// migration 1; [`erase_session_in_tx`] and [`prune_ended_runs`] drop it and
/// put it back inside one transaction.
const RUN_EVENTS_NO_DELETE: &str = "CREATE TRIGGER run_events_no_delete BEFORE DELETE ON run_events
         BEGIN SELECT RAISE(ABORT, 'run_events is append-only'); END";

/// [`SqliteStore::run_ended`] on a pool and a stored run id: the one
/// definition of an ended run, which pruning shares.
async fn run_ended_on(pool: &SqlitePool, run_id: &str) -> Result<bool, Error> {
    let last: Option<(String, String)> = sqlx::query_as(
        "SELECT event_type, payload FROM run_events WHERE run_id = ? \
         ORDER BY seq DESC LIMIT 1",
    )
    .bind(run_id)
    .fetch_optional(pool)
    .await?;
    let Some((event_type, payload)) = last else {
        return Ok(false);
    };
    if event_type != "finished" {
        return Ok(false);
    }
    let paused = serde_json::from_str::<Event>(&payload).is_ok_and(|event| {
        matches!(
            event,
            Event::Finished {
                status: RunStatus::Interrupted { .. },
                ..
            }
        )
    });
    Ok(!paused)
}

/// Errors from this crate. Converted to [`StoreError`] at the trait boundary.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("sqlite: {0}")]
    Sqlx(#[from] sqlx::Error),
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
    #[error(
        "database schema version {found} is newer than this build supports ({supported}); \
         upgrade aidaemon-store-sqlite or use a different database file"
    )]
    SchemaTooNew { found: i64, supported: i64 },
    /// A checkpoint names more transcript rows than the store holds.
    #[error("run {run_id}: checkpoint names {expected} messages, {found} stored")]
    MissingMessages {
        run_id: String,
        expected: i64,
        found: usize,
    },
    #[error("migration {version} ({name}) failed: {source}")]
    Migration {
        version: i64,
        name: &'static str,
        source: sqlx::Error,
    },
}

impl From<Error> for StoreError {
    fn from(err: Error) -> Self {
        StoreError(err.to_string())
    }
}

/// One journal row as stored.
#[derive(Debug, Clone, PartialEq)]
pub struct StoredEvent {
    pub run_id: String,
    /// 1-based, gap-free, assigned atomically per run.
    pub seq: i64,
    /// The event's serde tag, e.g. `"tool_finished"`.
    pub event_type: String,
    pub payload: Value,
    /// RFC 3339 UTC timestamp with milliseconds.
    pub created_at: String,
}

impl StoredEvent {
    /// Decode the payload. Fails for event types this build does not know.
    pub fn event(&self) -> Result<Event, serde_json::Error> {
        serde_json::from_value(self.payload.clone())
    }
}

/// SQLite-backed [`RunStore`]. Cheap to clone (wraps a pool).
#[derive(Debug, Clone)]
pub struct SqliteStore {
    pool: SqlitePool,
}

impl SqliteStore {
    /// Open (creating if needed) a database file. Uses WAL,
    /// `synchronous=NORMAL`, foreign keys and a busy timeout, then migrates
    /// and refreshes planner statistics ([`maintenance::optimize`]).
    pub async fn open(path: impl AsRef<Path>) -> Result<Self, Error> {
        let options = SqliteConnectOptions::new()
            .filename(path)
            .create_if_missing(true)
            .journal_mode(SqliteJournalMode::Wal)
            .synchronous(SqliteSynchronous::Normal)
            .foreign_keys(true)
            .busy_timeout(Duration::from_secs(10))
            // A 64 MiB page cache, memory-mapped reads and in-memory temp
            // B-trees: the settings the aidaemon daemon runs with.
            .pragma("cache_size", "-65536")
            .pragma("mmap_size", "268435456")
            .pragma("temp_store", "MEMORY");
        let pool = SqlitePoolOptions::new()
            .max_connections(8)
            .connect_with(options)
            .await?;
        let store = Self::from_pool(pool).await?;
        maintenance::optimize(&store.pool, maintenance::Optimize::AtOpen).await?;
        Ok(store)
    }

    /// A private in-memory database (one connection, lives as long as the
    /// store). Handy for tests.
    pub async fn open_in_memory() -> Result<Self, Error> {
        let options = SqliteConnectOptions::from_str("sqlite::memory:")?.foreign_keys(true);
        let pool = SqlitePoolOptions::new()
            .max_connections(1)
            .min_connections(1)
            .idle_timeout(None)
            .max_lifetime(None)
            .connect_with(options)
            .await?;
        Self::from_pool(pool).await
    }

    /// Use an existing pool (its connection options are kept as given) and
    /// apply migrations.
    pub async fn from_pool(pool: SqlitePool) -> Result<Self, Error> {
        migrations::run(&pool).await?;
        Ok(Self { pool })
    }

    pub fn pool(&self) -> &SqlitePool {
        &self.pool
    }

    /// The schema version recorded in the database.
    pub async fn schema_version(&self) -> Result<i64, Error> {
        migrations::current_version(&self.pool).await
    }

    /// Append one event and return its sequence number. The number is
    /// computed inside the insert statement, which SQLite runs under the
    /// write lock, so concurrent appends to one run never collide or skip.
    pub async fn append(&self, run_id: RunId, event: &Event) -> Result<i64, Error> {
        let payload = serde_json::to_value(event)?;
        let event_type = payload
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string();
        let run_id = run_id.to_string();
        let seq: i64 = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "INSERT INTO run_events (run_id, seq, event_type, payload, created_at)
             SELECT ?1, COALESCE(MAX(seq), 0) + 1, ?2, ?3, {NOW}
             FROM run_events WHERE run_id = ?1
             RETURNING seq"
        )))
        .bind(&run_id)
        .bind(event_type)
        .bind(payload.to_string())
        .fetch_one(&self.pool)
        .await?;
        Ok(seq)
    }

    /// Whether the last thing the run journaled was its end. A run that was
    /// resumed and then cut short journals something after its pause. A run
    /// paused for an answer journals `finished` with an `Interrupted` status:
    /// that is a pause, not an end, so it is still waiting.
    pub async fn run_ended(&self, run_id: RunId) -> Result<bool, Error> {
        run_ended_on(&self.pool, &run_id.to_string()).await
    }

    /// The run's journal in order, decoded.
    pub async fn events(&self, run_id: RunId) -> Result<Vec<Event>, Error> {
        self.raw_events(run_id)
            .await?
            .iter()
            .map(|e| e.event().map_err(Error::from))
            .collect()
    }

    /// The run's journal in order, as stored.
    pub async fn raw_events(&self, run_id: RunId) -> Result<Vec<StoredEvent>, Error> {
        let rows = sqlx::query(
            "SELECT run_id, seq, event_type, payload, created_at
             FROM run_events WHERE run_id = ? ORDER BY seq",
        )
        .bind(run_id.to_string())
        .fetch_all(&self.pool)
        .await?;
        rows.into_iter()
            .map(|row| {
                let payload: String = row.try_get("payload")?;
                Ok(StoredEvent {
                    run_id: row.try_get("run_id")?,
                    seq: row.try_get("seq")?,
                    event_type: row.try_get("event_type")?,
                    payload: serde_json::from_str(&payload)?,
                    created_at: row.try_get("created_at")?,
                })
            })
            .collect()
    }

    /// Insert or replace the snapshot for `state.run_id`.
    pub async fn upsert_state(&self, state: &RunState) -> Result<(), Error> {
        let mut header = state.clone();
        let messages = std::mem::take(&mut header.messages);
        self.save_parts(&header, &messages, 0).await
    }

    /// [`RunStore::save_checkpoint`]: the header (`state`, its transcript
    /// empty) and the messages after the first `unchanged`, in one
    /// transaction, so a crash leaves the previous checkpoint whole.
    pub async fn save_parts(
        &self,
        state: &RunState,
        messages: &[aidaemon_core::Message],
        unchanged: usize,
    ) -> Result<(), Error> {
        debug_assert!(state.messages.is_empty(), "the transcript comes apart");
        let unchanged = unchanged.min(messages.len());
        let header = serde_json::to_string(state)?;
        let rows = messages[unchanged..]
            .iter()
            .map(serde_json::to_string)
            .collect::<Result<Vec<_>, _>>()?;
        let run_id = state.run_id.to_string();
        let count = i64::try_from(messages.len()).unwrap_or(i64::MAX);
        let first = i64::try_from(unchanged).unwrap_or(i64::MAX);
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "INSERT INTO run_states (run_id, agent_id, session_id, state, updated_at, message_count)
             VALUES (?, ?, ?, ?, {NOW}, ?)
             ON CONFLICT (run_id) DO UPDATE SET
                agent_id = excluded.agent_id,
                session_id = excluded.session_id,
                state = excluded.state,
                updated_at = excluded.updated_at,
                message_count = excluded.message_count"
        )))
        .bind(&run_id)
        .bind(&state.agent_id)
        .bind(&state.session_id)
        .bind(header)
        .bind(count)
        .execute(&mut *tx)
        .await?;
        // Rows from `unchanged` on are replaced: none, unless the transcript
        // was edited or this is the segment's first save.
        sqlx::query("DELETE FROM run_messages WHERE run_id = ? AND idx >= ?")
            .bind(&run_id)
            .bind(first)
            .execute(&mut *tx)
            .await?;
        for (offset, row) in rows.into_iter().enumerate() {
            sqlx::query("INSERT INTO run_messages (run_id, idx, message) VALUES (?, ?, ?)")
                .bind(&run_id)
                .bind(first + offset as i64)
                .bind(row)
                .execute(&mut *tx)
                .await?;
        }
        tx.commit().await?;
        Ok(())
    }

    /// A stored checkpoint with its transcript put back. `message_count`
    /// NULL: a checkpoint from before the transcript was kept apart.
    async fn hydrate(&self, state: &str, message_count: Option<i64>) -> Result<RunState, Error> {
        let mut state: RunState = serde_json::from_str(state)?;
        let Some(expected) = message_count else {
            return Ok(state);
        };
        let run_id = state.run_id.to_string();
        let rows: Vec<String> = sqlx::query_scalar(
            "SELECT message FROM run_messages WHERE run_id = ? AND idx < ? ORDER BY idx",
        )
        .bind(&run_id)
        .bind(expected)
        .fetch_all(&self.pool)
        .await?;
        if rows.len() as i64 != expected {
            return Err(Error::MissingMessages {
                run_id,
                expected,
                found: rows.len(),
            });
        }
        state.messages = rows
            .iter()
            .map(|row| serde_json::from_str(row))
            .collect::<Result<_, _>>()?;
        Ok(state)
    }

    async fn hydrate_all(&self, rows: Vec<(String, Option<i64>)>) -> Result<Vec<RunState>, Error> {
        let mut states = Vec::with_capacity(rows.len());
        for (state, count) in rows {
            states.push(self.hydrate(&state, count).await?);
        }
        Ok(states)
    }

    /// The latest snapshot of one run.
    pub async fn state(&self, run_id: RunId) -> Result<Option<RunState>, Error> {
        let row: Option<(String, Option<i64>)> =
            sqlx::query_as("SELECT state, message_count FROM run_states WHERE run_id = ?")
                .bind(run_id.to_string())
                .fetch_optional(&self.pool)
                .await?;
        match row {
            Some((state, count)) => Ok(Some(self.hydrate(&state, count).await?)),
            None => Ok(None),
        }
    }

    /// Every run of a session, least recently updated first.
    pub async fn runs_for_session(&self, session_id: &str) -> Result<Vec<RunState>, Error> {
        self.states_where("session_id = ?", Some(session_id), false, None)
            .await
    }

    /// The most recently updated run of a session.
    pub async fn latest_state_for_session(
        &self,
        session_id: &str,
    ) -> Result<Option<RunState>, Error> {
        let mut states = self
            .states_where("session_id = ?", Some(session_id), true, Some(1))
            .await?;
        Ok(states.pop())
    }

    /// Runs paused on an interruption (`pending` set). Settle each with
    /// `Agent::resume`. A child run is not listed: it was started by its
    /// parent's tool call, and an answer reaches it through the parent, whose
    /// state holds it. Resuming its own row would run it behind the parent's
    /// back and again when the parent resumes.
    pub async fn interrupted_runs(&self) -> Result<Vec<RunState>, Error> {
        self.states_where(
            "json_extract(state, '$.pending') IS NOT NULL \
             AND json_extract(state, '$.parent_run') IS NULL",
            None,
            false,
            None,
        )
        .await
    }

    /// Runs whose last checkpoint was taken mid tool batch (`in_flight`
    /// set): the process stopped while tools ran. Continue each with
    /// `Agent::run_from`, which re-runs idempotent calls and marks the rest
    /// indeterminate.
    pub async fn in_flight_runs(&self) -> Result<Vec<RunState>, Error> {
        self.states_where(
            "json_extract(state, '$.in_flight') IS NOT NULL",
            None,
            false,
            None,
        )
        .await
    }

    /// The store's clock, in the format its checkpoints are stamped with:
    /// a mark to compare later checkpoints against
    /// ([`SqliteStore::unfinished_runs_since`]).
    pub async fn clock(&self) -> Result<String, Error> {
        let now: String = sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT {NOW}")))
            .fetch_one(&self.pool)
            .await?;
        Ok(now)
    }

    /// Top-level runs that never ended and were last checkpointed at or
    /// after `since` (a [`SqliteStore::clock`] mark), each still the latest
    /// run of its session: the turns a process stop cut off. A run paused
    /// for an answer is listed too; a child run is not (its parent holds it).
    pub async fn unfinished_runs_since(&self, since: &str) -> Result<Vec<RunState>, Error> {
        let candidates = self
            .states_where_since(
                "json_extract(state, '$.parent_run') IS NULL AND updated_at >= ?",
                since,
            )
            .await?;
        let mut unfinished = Vec::new();
        for state in candidates {
            if self.run_ended(state.run_id).await? {
                continue;
            }
            let latest = self.latest_state_for_session(&state.session_id).await?;
            if latest.is_some_and(|latest| latest.run_id == state.run_id) {
                unfinished.push(state);
            }
        }
        Ok(unfinished)
    }

    /// Sub-agent runs that never ended, were last checkpointed at or after
    /// `since` and whose parent run has ended: background sub-agents a
    /// process stop cut off (a child of a cut-off turn is held by that
    /// turn's run, which has not ended). Oldest checkpoint first.
    pub async fn unfinished_background_runs_since(
        &self,
        since: &str,
    ) -> Result<Vec<RunState>, Error> {
        let candidates = self
            .states_where_since(
                "json_extract(state, '$.parent_run') IS NOT NULL AND updated_at >= ?",
                since,
            )
            .await?;
        let mut unfinished = Vec::new();
        for state in candidates {
            let Some(parent) = state.parent_run else {
                continue;
            };
            if self.run_ended(state.run_id).await? || !self.run_ended(parent).await? {
                continue;
            }
            unfinished.push(state);
        }
        Ok(unfinished)
    }

    /// Child runs (sub-agents) that updated since `since` and have not
    /// ended, whether or not the run that started them ended: each one a
    /// process stop cut off. A caller pairs them with their jobs by the
    /// typed link it keeps (the child's session), never by order.
    pub async fn cut_off_child_runs_since(&self, since: &str) -> Result<Vec<RunState>, Error> {
        let candidates = self
            .states_where_since(
                "json_extract(state, '$.parent_run') IS NOT NULL AND updated_at >= ?",
                since,
            )
            .await?;
        let mut unfinished = Vec::new();
        for state in candidates {
            if !self.run_ended(state.run_id).await? {
                unfinished.push(state);
            }
        }
        Ok(unfinished)
    }

    async fn states_where_since(
        &self,
        predicate: &str,
        since: &str,
    ) -> Result<Vec<RunState>, Error> {
        // `predicate` is a crate-internal constant, never caller input.
        let sql = format!(
            "SELECT state, message_count FROM run_states WHERE {predicate} \
             ORDER BY updated_at, rowid"
        );
        let rows = sqlx::query_as::<_, (String, Option<i64>)>(sqlx::AssertSqlSafe(&*sql))
            .bind(since)
            .fetch_all(&self.pool)
            .await?;
        self.hydrate_all(rows).await
    }

    async fn states_where(
        &self,
        predicate: &str,
        bind: Option<&str>,
        newest_first: bool,
        limit: Option<u32>,
    ) -> Result<Vec<RunState>, Error> {
        // `predicate` is a crate-internal constant, never caller input.
        let dir = if newest_first { "DESC" } else { "ASC" };
        let limit = limit.map(|n| format!(" LIMIT {n}")).unwrap_or_default();
        let sql = format!(
            "SELECT state, message_count FROM run_states WHERE {predicate}
             ORDER BY updated_at {dir}, rowid {dir}{limit}"
        );
        let mut query = sqlx::query_as::<_, (String, Option<i64>)>(sqlx::AssertSqlSafe(&*sql));
        if let Some(value) = bind {
            query = query.bind(value);
        }
        let rows = query.fetch_all(&self.pool).await?;
        self.hydrate_all(rows).await
    }

    /// Close the pool, checkpointing the WAL.
    pub async fn close(&self) {
        self.pool.close().await;
    }
}

#[async_trait]
impl RunStore for SqliteStore {
    async fn append_event(&self, run_id: RunId, event: &Event) -> Result<(), StoreError> {
        self.append(run_id, event).await?;
        Ok(())
    }

    async fn save_state(&self, state: &RunState) -> Result<(), StoreError> {
        Ok(self.upsert_state(state).await?)
    }

    async fn load_state(&self, run_id: RunId) -> Result<Option<RunState>, StoreError> {
        Ok(self.state(run_id).await?)
    }

    async fn save_checkpoint(
        &self,
        state: &RunState,
        messages: &[aidaemon_core::Message],
        unchanged: usize,
    ) -> Result<(), StoreError> {
        Ok(self.save_parts(state, messages, unchanged).await?)
    }
}

/// Erase every run of one session from the journal and the checkpoints, and
/// what the Client Gateway logged of it, in the caller's transaction (a
/// `/wipe` deletes conversation text atomically).
///
/// `run_events` is append-only: a trigger aborts every `DELETE`. This is the
/// one sanctioned exception. It drops the guard, deletes the session's rows
/// and restores the guard inside the same transaction, so no other delete can
/// slip through. The trigger body must match migration 1.
pub async fn erase_session_in_tx(
    tx: &mut sqlx::Transaction<'_, sqlx::Sqlite>,
    session_id: &str,
) -> Result<(), Error> {
    // A pool the run store was never opened on has no journal to erase, and
    // `/wipe` must still succeed there.
    // What the Client Gateway sent clients of it, when it ever ran on
    // this database: all but each owner's newest event, which keeps the
    // numbering (the gateway's own erase removes that one after logging
    // the erase itself).
    let client_log: Option<String> = sqlx::query_scalar(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'client_events'",
    )
    .fetch_optional(&mut **tx)
    .await?;
    if client_log.is_some() {
        sqlx::query(
            "DELETE FROM client_events
             WHERE session_id = ?1
               AND seq < (SELECT MAX(n.seq) FROM client_events n
                          WHERE n.owner = client_events.owner)",
        )
        .bind(session_id)
        .execute(&mut **tx)
        .await?;
    }
    let journaled: Option<String> = sqlx::query_scalar(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'run_states'",
    )
    .fetch_optional(&mut **tx)
    .await?;
    if journaled.is_none() {
        return Ok(());
    }
    sqlx::query("DROP TRIGGER IF EXISTS run_events_no_delete")
        .execute(&mut **tx)
        .await?;
    sqlx::query(
        "DELETE FROM run_events
         WHERE run_id IN (SELECT run_id FROM run_states WHERE session_id = ?)",
    )
    .bind(session_id)
    .execute(&mut **tx)
    .await?;
    sqlx::query(RUN_EVENTS_NO_DELETE).execute(&mut **tx).await?;
    // Absent only where this build's run store never opened the database.
    let split: Option<String> = sqlx::query_scalar(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'run_messages'",
    )
    .fetch_optional(&mut **tx)
    .await?;
    if split.is_some() {
        sqlx::query(
            "DELETE FROM run_messages
             WHERE run_id IN (SELECT run_id FROM run_states WHERE session_id = ?)",
        )
        .bind(session_id)
        .execute(&mut **tx)
        .await?;
    }
    sqlx::query("DELETE FROM run_states WHERE session_id = ?")
        .bind(session_id)
        .execute(&mut **tx)
        .await?;
    Ok(())
}

/// Runs deleted per transaction by [`prune_ended_runs`]: short write locks on
/// a database other writers share.
const PRUNE_BATCH: usize = 200;

/// Delete the journal and checkpoint of runs last checkpointed more than
/// `older_than_days` days ago that have ended ([`SqliteStore::run_ended`]).
/// Whatever their age, these are kept: a run that has not ended (paused for
/// an answer, or cut off mid tool batch), the latest run of each session
/// (recovery and resume read it), and the parent of a child run that has
/// not ended (resuming a background child checks its parent ended).
/// `older_than_days = 0` keeps every run. Returns how many runs went.
///
/// The space is reused by later writes; the file does not shrink.
pub async fn prune_ended_runs(pool: &SqlitePool, older_than_days: u32) -> Result<u64, Error> {
    if older_than_days == 0 {
        return Ok(0);
    }
    // A pool the run store was never opened on has no journal.
    let journaled: Option<String> = sqlx::query_scalar(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'run_states'",
    )
    .fetch_optional(pool)
    .await?;
    if journaled.is_none() {
        return Ok(0);
    }
    // Same order as `latest_state_for_session`: newest `updated_at`, then
    // rowid.
    let candidates: Vec<String> = sqlx::query_scalar(
        "SELECT r.run_id FROM run_states r
         WHERE r.updated_at < strftime('%Y-%m-%dT%H:%M:%fZ', 'now', ?1)
           AND r.rowid <> (SELECT s.rowid FROM run_states s
                           WHERE s.session_id = r.session_id
                           ORDER BY s.updated_at DESC, s.rowid DESC LIMIT 1)
         ORDER BY r.updated_at, r.rowid",
    )
    .bind(format!("-{older_than_days} days"))
    .fetch_all(pool)
    .await?;
    if candidates.is_empty() {
        return Ok(0);
    }
    let candidate_set: std::collections::HashSet<&str> =
        candidates.iter().map(String::as_str).collect();
    let children: Vec<(String, String)> = sqlx::query_as(
        "SELECT run_id, json_extract(state, '$.parent_run') FROM run_states
         WHERE json_extract(state, '$.parent_run') IS NOT NULL",
    )
    .fetch_all(pool)
    .await?;
    let mut held_parents = std::collections::HashSet::new();
    for (child, parent) in &children {
        if candidate_set.contains(parent.as_str()) && !run_ended_on(pool, child).await? {
            held_parents.insert(parent.clone());
        }
    }
    let mut doomed = Vec::new();
    for run_id in candidates {
        if !held_parents.contains(&run_id) && run_ended_on(pool, &run_id).await? {
            doomed.push(run_id);
        }
    }
    let mut deleted = 0;
    for batch in doomed.chunks(PRUNE_BATCH) {
        let placeholders = vec!["?"; batch.len()].join(", ");
        let mut tx = pool.begin_with("BEGIN IMMEDIATE").await?;
        sqlx::query("DROP TRIGGER IF EXISTS run_events_no_delete")
            .execute(&mut *tx)
            .await?;
        // `placeholders` is only `?`s; the ids are bound.
        let sql = format!("DELETE FROM run_events WHERE run_id IN ({placeholders})");
        let mut events = sqlx::query(sqlx::AssertSqlSafe(&*sql));
        for run_id in batch {
            events = events.bind(run_id);
        }
        events.execute(&mut *tx).await?;
        sqlx::query(RUN_EVENTS_NO_DELETE).execute(&mut *tx).await?;
        let sql = format!("DELETE FROM run_messages WHERE run_id IN ({placeholders})");
        let mut messages = sqlx::query(sqlx::AssertSqlSafe(&*sql));
        for run_id in batch {
            messages = messages.bind(run_id);
        }
        messages.execute(&mut *tx).await?;
        let sql = format!("DELETE FROM run_states WHERE run_id IN ({placeholders})");
        let mut states = sqlx::query(sqlx::AssertSqlSafe(&*sql));
        for run_id in batch {
            states = states.bind(run_id);
        }
        deleted += states.execute(&mut *tx).await?.rows_affected();
        tx.commit().await?;
    }
    Ok(deleted)
}

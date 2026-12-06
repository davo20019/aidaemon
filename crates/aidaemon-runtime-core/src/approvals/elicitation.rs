//! Durable 7-day pending elicitations, delivery coordination, and
//! `#avoid-duplicate-prompts` pre-call approval delegation policy.
//!
//! When an upstream MCP server (or another external tool host) issues an
//! interactive multi-choice confirmation challenge with server-defined choices
//! (for example `ALLOW_ONCE`, `DENY_ONCE`, `ALLOW_TOOL_ALWAYS`,
//! `ALLOW_RESOURCE_ALWAYS`, `ALLOW_AUDIENCE_ALWAYS`, `ALLOW_OWNER_ALWAYS`)
//! and an opaque continuation token (`request_state`), this module:
//!
//! - Persists the pending elicitation in SQLite (`pending_elicitations`) with a
//!   7-day default TTL so it survives daemon restarts.
//! - Routes the dynamic prompt through [`ChannelHub`], [`ApprovalBroker`], or a
//!   registered [`ElicitationDispatcher`] callback to the owning chat channel.
//! - Marks the durable record resolved, cancelled, or expired once settled.
//! - Exposes [`should_skip_generic_precall_approval`] to avoid duplicate
//!   pre-call prompts ONLY when the tool delegates HITL elicitation, the turn
//!   is NOT tainted, and the caller is owner-authorized.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use chrono::{DateTime, SecondsFormat, Utc};
use serde::{Deserialize, Serialize};
use sqlx::{Row, SqlitePool};
use tokio::sync::OnceCell;
use tracing::warn;

use aidaemon_channels::hub::{ChannelHub, ElicitationChoiceItem, ElicitationRequest};

use super::ApprovalBroker;

/// Default time-to-live in days for durable pending elicitations (matching the
/// 7-day headless `requestState` TTL).
pub const DEFAULT_ELICITATION_TTL_DAYS: i64 = 7;

/// Default time-to-live for durable pending elicitations as a [`Duration`].
pub const DEFAULT_ELICITATION_TTL: Duration = Duration::from_secs(7 * 24 * 60 * 60);

const CREATE_PENDING_ELICITATIONS_TABLE_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS pending_elicitations (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    server_name TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    exact_arguments_json TEXT NOT NULL,
    request_state TEXT NOT NULL,
    message_markdown TEXT NOT NULL,
    question_title TEXT NOT NULL,
    choices_json TEXT NOT NULL,
    status TEXT NOT NULL,
    selected_choice TEXT,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
)
"#;

const CREATE_PENDING_ELICITATIONS_INDEX_SQL: &str = r#"
CREATE INDEX IF NOT EXISTS idx_pending_elicitations_session_status
    ON pending_elicitations(session_id, status)
"#;

/// Lifecycle state of a persisted pending elicitation.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ElicitationStatus {
    Pending,
    Resolved,
    Cancelled,
    Expired,
}

impl ElicitationStatus {
    /// Stable wire/database representation.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Resolved => "resolved",
            Self::Cancelled => "cancelled",
            Self::Expired => "expired",
        }
    }

    fn parse_db(raw: &str) -> anyhow::Result<Self> {
        match raw {
            "pending" => Ok(Self::Pending),
            "resolved" => Ok(Self::Resolved),
            "cancelled" => Ok(Self::Cancelled),
            "expired" => Ok(Self::Expired),
            other => anyhow::bail!("unknown pending_elicitations status: {other}"),
        }
    }
}

/// One persisted pending elicitation record.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingElicitation {
    pub id: String,
    pub session_id: String,
    pub server_name: String,
    pub tool_name: String,
    pub exact_arguments_json: String,
    pub request_state: String,
    pub message_markdown: String,
    pub question_title: String,
    pub choices: Vec<ElicitationChoiceItem>,
    pub status: ElicitationStatus,
    pub selected_choice: Option<String>,
    pub created_at: String,
    pub expires_at: String,
}

impl PendingElicitation {
    /// Expiry timestamp in milliseconds since Unix epoch, if parseable.
    pub fn expires_at_ms(&self) -> Option<u64> {
        let dt = DateTime::parse_from_rfc3339(&self.expires_at).ok()?;
        u64::try_from(dt.timestamp_millis()).ok()
    }
}

/// Input payload for creating a new durable pending elicitation.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NewPendingElicitation {
    pub id: String,
    pub session_id: String,
    pub server_name: String,
    pub tool_name: String,
    pub exact_arguments_json: String,
    pub request_state: String,
    pub message_markdown: String,
    pub question_title: String,
    pub choices: Vec<ElicitationChoiceItem>,
    /// Optional explicit RFC3339 creation timestamp (defaults to `Utc::now()`).
    pub created_at: Option<String>,
    /// Optional explicit RFC3339 expiry timestamp (defaults to `created_at + 7 days`).
    pub expires_at: Option<String>,
}

impl NewPendingElicitation {
    /// Build a new pending elicitation with default creation time and 7-day TTL.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: impl Into<String>,
        session_id: impl Into<String>,
        server_name: impl Into<String>,
        tool_name: impl Into<String>,
        exact_arguments_json: impl Into<String>,
        request_state: impl Into<String>,
        question_title: impl Into<String>,
        message_markdown: impl Into<String>,
        choices: Vec<ElicitationChoiceItem>,
    ) -> Self {
        Self {
            id: id.into(),
            session_id: session_id.into(),
            server_name: server_name.into(),
            tool_name: tool_name.into(),
            exact_arguments_json: exact_arguments_json.into(),
            request_state: request_state.into(),
            message_markdown: message_markdown.into(),
            question_title: question_title.into(),
            choices,
            created_at: None,
            expires_at: None,
        }
    }

    /// Override the creation timestamp (RFC3339).
    pub fn with_created_at(mut self, created_at: impl Into<String>) -> Self {
        self.created_at = Some(created_at.into());
        self
    }

    /// Override the expiry timestamp (RFC3339).
    pub fn with_expires_at(mut self, expires_at: impl Into<String>) -> Self {
        self.expires_at = Some(expires_at.into());
        self
    }
}

fn format_utc_rfc3339(dt: DateTime<Utc>) -> String {
    dt.to_rfc3339_opts(SecondsFormat::Millis, true)
}

fn parse_and_normalize_utc(rfc3339: &str) -> anyhow::Result<(DateTime<Utc>, String)> {
    let dt = DateTime::parse_from_rfc3339(rfc3339)
        .map_err(|err| anyhow::anyhow!("invalid RFC3339 timestamp '{rfc3339}': {err}"))?
        .with_timezone(&Utc);
    Ok((dt, format_utc_rfc3339(dt)))
}

/// SQLite-backed durable store for 7-day pending elicitations.
///
/// Lazily ensures its table (`CREATE TABLE IF NOT EXISTS pending_elicitations`)
/// on first use or explicit [`Self::ensure_schema`], keeping schema evolution
/// isolated from central migration scripts.
#[derive(Clone)]
pub struct PendingElicitationStore {
    pool: SqlitePool,
    schema_ready: Arc<OnceCell<()>>,
}

impl PendingElicitationStore {
    /// Construct a store over `pool`. The table is created lazily on first
    /// operation or via [`Self::ensure_schema`].
    pub fn new(pool: SqlitePool) -> Self {
        Self {
            pool,
            schema_ready: Arc::new(OnceCell::new()),
        }
    }

    /// Underlying SQLite pool.
    pub fn pool(&self) -> &SqlitePool {
        &self.pool
    }

    /// Ensure the `pending_elicitations` table and session/status index exist.
    pub async fn ensure_schema(&self) -> anyhow::Result<()> {
        self.schema_ready
            .get_or_try_init(|| async {
                sqlx::query(CREATE_PENDING_ELICITATIONS_TABLE_SQL)
                    .execute(&self.pool)
                    .await?;
                sqlx::query(CREATE_PENDING_ELICITATIONS_INDEX_SQL)
                    .execute(&self.pool)
                    .await?;
                Ok::<(), anyhow::Error>(())
            })
            .await?;
        Ok(())
    }

    /// Persist a new pending elicitation. Defaults to `Utc::now()` and a 7-day
    /// TTL when `created_at` / `expires_at` are omitted.
    pub async fn insert_pending(
        &self,
        req: NewPendingElicitation,
    ) -> anyhow::Result<PendingElicitation> {
        self.ensure_schema().await?;
        let (created_dt, created_at) = match req.created_at.as_deref() {
            Some(raw) => parse_and_normalize_utc(raw)?,
            None => {
                let now = Utc::now();
                (now, format_utc_rfc3339(now))
            }
        };
        let expires_at = match req.expires_at.as_deref() {
            Some(raw) => parse_and_normalize_utc(raw)?.1,
            None => format_utc_rfc3339(
                created_dt + chrono::Duration::days(DEFAULT_ELICITATION_TTL_DAYS),
            ),
        };
        let choices_json = serde_json::to_string(&req.choices)?;
        let status = ElicitationStatus::Pending;

        sqlx::query(
            r#"
            INSERT INTO pending_elicitations (
                id,
                session_id,
                server_name,
                tool_name,
                exact_arguments_json,
                request_state,
                message_markdown,
                question_title,
                choices_json,
                status,
                selected_choice,
                created_at,
                expires_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, NULL, ?11, ?12)
            "#,
        )
        .bind(&req.id)
        .bind(&req.session_id)
        .bind(&req.server_name)
        .bind(&req.tool_name)
        .bind(&req.exact_arguments_json)
        .bind(&req.request_state)
        .bind(&req.message_markdown)
        .bind(&req.question_title)
        .bind(&choices_json)
        .bind(status.as_str())
        .bind(&created_at)
        .bind(&expires_at)
        .execute(&self.pool)
        .await?;

        Ok(PendingElicitation {
            id: req.id,
            session_id: req.session_id,
            server_name: req.server_name,
            tool_name: req.tool_name,
            exact_arguments_json: req.exact_arguments_json,
            request_state: req.request_state,
            message_markdown: req.message_markdown,
            question_title: req.question_title,
            choices: req.choices,
            status,
            selected_choice: None,
            created_at,
            expires_at,
        })
    }

    /// Mark a pending elicitation resolved with `selected_choice`.
    /// Returns `Ok(true)` if a pending row was updated, `Ok(false)` if the row
    /// does not exist or was already settled.
    pub async fn resolve(&self, id: &str, selected_choice: &str) -> anyhow::Result<bool> {
        self.ensure_schema().await?;
        let res = sqlx::query(
            r#"
            UPDATE pending_elicitations
               SET status = ?1,
                   selected_choice = ?2
             WHERE id = ?3
               AND status = ?4
            "#,
        )
        .bind(ElicitationStatus::Resolved.as_str())
        .bind(selected_choice)
        .bind(id)
        .bind(ElicitationStatus::Pending.as_str())
        .execute(&self.pool)
        .await?;
        Ok(res.rows_affected() > 0)
    }

    /// Mark a pending elicitation cancelled.
    /// Returns `Ok(true)` if a pending row was updated, `Ok(false)` otherwise.
    pub async fn cancel(&self, id: &str) -> anyhow::Result<bool> {
        self.ensure_schema().await?;
        let res = sqlx::query(
            r#"
            UPDATE pending_elicitations
               SET status = ?1
             WHERE id = ?2
               AND status = ?3
            "#,
        )
        .bind(ElicitationStatus::Cancelled.as_str())
        .bind(id)
        .bind(ElicitationStatus::Pending.as_str())
        .execute(&self.pool)
        .await?;
        Ok(res.rows_affected() > 0)
    }

    /// Fetch an elicitation record by id (regardless of status).
    pub async fn get(&self, id: &str) -> anyhow::Result<Option<PendingElicitation>> {
        self.ensure_schema().await?;
        let row = sqlx::query(
            r#"
            SELECT id,
                   session_id,
                   server_name,
                   tool_name,
                   exact_arguments_json,
                   request_state,
                   message_markdown,
                   question_title,
                   choices_json,
                   status,
                   selected_choice,
                   created_at,
                   expires_at
              FROM pending_elicitations
             WHERE id = ?1
            "#,
        )
        .bind(id)
        .fetch_optional(&self.pool)
        .await?;
        row.map(row_to_pending_elicitation).transpose()
    }

    /// List all still-pending elicitations for `session_id`, oldest first.
    pub async fn list_pending_for_session(
        &self,
        session_id: &str,
    ) -> anyhow::Result<Vec<PendingElicitation>> {
        self.ensure_schema().await?;
        let rows = sqlx::query(
            r#"
            SELECT id,
                   session_id,
                   server_name,
                   tool_name,
                   exact_arguments_json,
                   request_state,
                   message_markdown,
                   question_title,
                   choices_json,
                   status,
                   selected_choice,
                   created_at,
                   expires_at
              FROM pending_elicitations
             WHERE session_id = ?1
               AND status = ?2
             ORDER BY created_at ASC, id ASC
            "#,
        )
        .bind(session_id)
        .bind(ElicitationStatus::Pending.as_str())
        .fetch_all(&self.pool)
        .await?;
        rows.into_iter().map(row_to_pending_elicitation).collect()
    }

    /// Mark all pending elicitations whose `expires_at <= now_rfc3339` as
    /// expired. Returns the number of rows transitioned to `expired`.
    pub async fn expire_stale(&self, now_rfc3339: &str) -> anyhow::Result<u64> {
        self.ensure_schema().await?;
        let (_, normalized_now) = parse_and_normalize_utc(now_rfc3339)?;
        let res = sqlx::query(
            r#"
            UPDATE pending_elicitations
               SET status = ?1
             WHERE status = ?2
               AND expires_at <= ?3
            "#,
        )
        .bind(ElicitationStatus::Expired.as_str())
        .bind(ElicitationStatus::Pending.as_str())
        .bind(&normalized_now)
        .execute(&self.pool)
        .await?;
        Ok(res.rows_affected())
    }
}

fn row_to_pending_elicitation(row: sqlx::sqlite::SqliteRow) -> anyhow::Result<PendingElicitation> {
    let choices_json: String = row.try_get("choices_json")?;
    let choices: Vec<ElicitationChoiceItem> = serde_json::from_str(&choices_json)?;
    let status_raw: String = row.try_get("status")?;
    let status = ElicitationStatus::parse_db(&status_raw)?;
    Ok(PendingElicitation {
        id: row.try_get("id")?,
        session_id: row.try_get("session_id")?,
        server_name: row.try_get("server_name")?,
        tool_name: row.try_get("tool_name")?,
        exact_arguments_json: row.try_get("exact_arguments_json")?,
        request_state: row.try_get("request_state")?,
        message_markdown: row.try_get("message_markdown")?,
        question_title: row.try_get("question_title")?,
        choices,
        status,
        selected_choice: row.try_get("selected_choice")?,
        created_at: row.try_get("created_at")?,
        expires_at: row.try_get("expires_at")?,
    })
}

/// Outbound delivery surface for dynamic multi-choice elicitations.
///
/// Implemented for [`ChannelHub`], [`ApprovalBroker`], and async callbacks via
/// [`ElicitationCoordinator::with_callback`].
#[async_trait]
pub trait ElicitationDispatcher: Send + Sync {
    /// Deliver `request` to the user's chat channel or UI surface.
    async fn dispatch(&self, request: ElicitationRequest) -> anyhow::Result<()>;
}

#[async_trait]
impl ElicitationDispatcher for ChannelHub {
    async fn dispatch(&self, request: ElicitationRequest) -> anyhow::Result<()> {
        self.request_elicitation(request).await
    }
}

#[async_trait]
impl ElicitationDispatcher for ApprovalBroker {
    async fn dispatch(&self, request: ElicitationRequest) -> anyhow::Result<()> {
        self.send_elicitation(request).await
    }
}

type BoxDispatchFuture = Pin<Box<dyn Future<Output = anyhow::Result<()>> + Send>>;

struct CallbackDispatcher<F> {
    callback: F,
}

#[async_trait]
impl<F> ElicitationDispatcher for CallbackDispatcher<F>
where
    F: Fn(ElicitationRequest) -> BoxDispatchFuture + Send + Sync + 'static,
{
    async fn dispatch(&self, request: ElicitationRequest) -> anyhow::Result<()> {
        (self.callback)(request).await
    }
}

/// Persists incoming elicitations in [`PendingElicitationStore`] (7-day TTL),
/// dispatches them through [`ChannelHub`] / [`ApprovalBroker`] / a callback,
/// and marks the durable record resolved once an answer arrives.
#[derive(Clone)]
pub struct ElicitationCoordinator {
    store: PendingElicitationStore,
    dispatcher: Arc<dyn ElicitationDispatcher>,
}

impl ElicitationCoordinator {
    /// Build a coordinator with a custom [`ElicitationDispatcher`].
    pub fn new(store: PendingElicitationStore, dispatcher: Arc<dyn ElicitationDispatcher>) -> Self {
        Self { store, dispatcher }
    }

    /// Build a coordinator dispatching directly through [`ChannelHub`].
    pub fn with_hub(store: PendingElicitationStore, hub: Arc<ChannelHub>) -> Self {
        Self::new(store, hub)
    }

    /// Build a coordinator dispatching through [`ApprovalBroker`].
    pub fn with_broker(store: PendingElicitationStore, broker: ApprovalBroker) -> Self {
        Self::new(store, Arc::new(broker))
    }

    /// Build a coordinator dispatching through an async callback.
    pub fn with_callback<F, Fut>(store: PendingElicitationStore, callback: F) -> Self
    where
        F: Fn(ElicitationRequest) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = anyhow::Result<()>> + Send + 'static,
    {
        let wrapped =
            move |req: ElicitationRequest| -> BoxDispatchFuture { Box::pin(callback(req)) };
        Self::new(store, Arc::new(CallbackDispatcher { callback: wrapped }))
    }

    /// Durable store backing this coordinator.
    pub fn store(&self) -> &PendingElicitationStore {
        &self.store
    }

    /// Persist `input` (default 7-day TTL), dispatch it to the owning channel,
    /// wait for the user's choice, and update the durable record.
    ///
    /// Returns `Ok(Some(choice_id))` with the exact server choice id selected
    /// by the user, or `Ok(None)` when cancelled, timed out, or unanswered.
    /// Returns `Err` if persisting or dispatching fails (fail-closed: a
    /// non-durable elicitation is never dispatched).
    pub async fn ask(&self, input: NewPendingElicitation) -> anyhow::Result<Option<String>> {
        self.ask_inner(input, None).await
    }

    /// Like [`Self::ask`], bounded by an additional caller wait `timeout`.
    pub async fn ask_with_timeout(
        &self,
        input: NewPendingElicitation,
        timeout: Duration,
    ) -> anyhow::Result<Option<String>> {
        self.ask_inner(input, Some(timeout)).await
    }

    async fn ask_inner(
        &self,
        input: NewPendingElicitation,
        wait_timeout: Option<Duration>,
    ) -> anyhow::Result<Option<String>> {
        if input.choices.is_empty() {
            anyhow::bail!("elicitation '{}' has no choices", input.id);
        }
        let record = self.store.insert_pending(input).await?;
        let expires_at_ms = record.expires_at_ms();
        let (response_tx, response_rx) = tokio::sync::oneshot::channel();
        let req = ElicitationRequest::new(
            record.id.clone(),
            record.session_id.clone(),
            record.server_name.clone(),
            record.tool_name.clone(),
            record.question_title.clone(),
            record.message_markdown.clone(),
            record.choices.clone(),
            expires_at_ms,
            response_tx,
        );

        let _waiting = aidaemon_channels::owner_wait::OwnerWaitClock::begin_waiting();
        if let Err(err) = self.dispatcher.dispatch(req).await {
            if let Err(cancel_err) = self.store.cancel(&record.id).await {
                warn!(
                    elicitation_id = %record.id,
                    error = %cancel_err,
                    "Failed to cancel elicitation after dispatch failure"
                );
            }
            return Err(err);
        }

        let answer = match wait_timeout {
            Some(limit) => match tokio::time::timeout(limit, response_rx).await {
                Ok(received) => received.ok().flatten(),
                Err(_) => None,
            },
            None => response_rx.await.ok().flatten(),
        };

        match answer {
            Some(choice_id) => {
                // Only accept choice ids that were actually offered for this
                // elicitation (defense in depth against forged callbacks).
                let is_valid = record.choices.iter().any(|c| c.id == choice_id);
                if !is_valid {
                    warn!(
                        elicitation_id = %record.id,
                        choice_id = %choice_id,
                        "Rejecting unknown elicitation choice id"
                    );
                    let _ = self.store.cancel(&record.id).await;
                    return Ok(None);
                }
                self.store.resolve(&record.id, &choice_id).await?;
                Ok(Some(choice_id))
            }
            None => {
                // If the record's deadline has already elapsed, sweep it to
                // `expired`; otherwise mark it `cancelled`.
                let now_str = format_utc_rfc3339(Utc::now());
                let _ = self.store.expire_stale(&now_str).await;
                let _ = self.store.cancel(&record.id).await;
                Ok(None)
            }
        }
    }
}

/// Whether the runtime's generic pre-call owner-approval card may be skipped
/// because the tool/server itself enforces interactive HITL elicitation
/// (`#avoid-duplicate-prompts`).
///
/// Returns `true` ONLY when ALL three conditions hold:
/// - `delegates_hitl_elicitation`: the server/tool explicitly delegates HITL
///   confirmation to its own elicitation challenge,
/// - `!turn_is_tainted`: the turn is NOT tainted by untrusted content (so
///   `UntrustedHook` and taint blocks are NEVER weakened),
/// - `owner_authorized`: the caller is authorized as the owner (so guest,
///   `DeviceCap`, and mandate boundaries are NEVER bypassed).
#[inline]
pub const fn should_skip_generic_precall_approval(
    delegates_hitl_elicitation: bool,
    turn_is_tainted: bool,
    owner_authorized: bool,
) -> bool {
    delegates_hitl_elicitation && !turn_is_tainted && owner_authorized
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use tokio::sync::{RwLock, mpsc};

    use aidaemon_channels::hub::{ChannelCapabilities, HubChannel, MediaMessage};
    use aidaemon_tools::command_risk::{PermissionMode, RiskLevel};
    use aidaemon_tools::semantics::ApprovalResponse;

    async fn temp_pool() -> (tempfile::NamedTempFile, SqlitePool) {
        let db = tempfile::NamedTempFile::new().unwrap();
        let url = format!("sqlite:{}?mode=rwc", db.path().display());
        let pool = SqlitePool::connect(&url).await.unwrap();
        (db, pool)
    }

    fn sample_choices() -> Vec<ElicitationChoiceItem> {
        vec![
            ElicitationChoiceItem::new("ALLOW_ONCE", "Allow once"),
            ElicitationChoiceItem::new("ALLOW_TOOL_ALWAYS", "Always allow tool"),
            ElicitationChoiceItem::new("ALLOW_RESOURCE_ALWAYS", "Always allow resource"),
            ElicitationChoiceItem::new("DENY_ONCE", "Deny once"),
        ]
    }

    fn sample_input(id: &str, session_id: &str) -> NewPendingElicitation {
        NewPendingElicitation::new(
            id,
            session_id,
            "acme-workspace-mcp",
            "send_email",
            r#"{"to":"alice.rivera@acme.test","subject":"Q4 forecast"}"#,
            "opaque-request-state-token-v1",
            "Confirm external email",
            "Send Q4 forecast from Acme Corp to Alice Rivera?",
            sample_choices(),
        )
    }

    #[tokio::test]
    async fn pending_elicitation_store_crud_and_7_day_default_ttl() {
        let (_db, pool) = temp_pool().await;
        let store = PendingElicitationStore::new(pool);

        let inserted = store
            .insert_pending(sample_input("elic-1", "telegram:synthetic-user-1"))
            .await
            .unwrap();
        assert_eq!(inserted.status, ElicitationStatus::Pending);
        assert_eq!(inserted.selected_choice, None);
        assert_eq!(inserted.choices.len(), 4);

        // Verify exact 7-day default TTL.
        let created = DateTime::parse_from_rfc3339(&inserted.created_at).unwrap();
        let expires = DateTime::parse_from_rfc3339(&inserted.expires_at).unwrap();
        assert_eq!(
            expires.signed_duration_since(created),
            chrono::Duration::days(DEFAULT_ELICITATION_TTL_DAYS)
        );

        // Fetch by id & list pending for session.
        let fetched = store.get("elic-1").await.unwrap().expect("row exists");
        assert_eq!(fetched, inserted);
        let pending = store
            .list_pending_for_session("telegram:synthetic-user-1")
            .await
            .unwrap();
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].id, "elic-1");
        assert!(
            store
                .list_pending_for_session("telegram:other-user")
                .await
                .unwrap()
                .is_empty()
        );

        // Resolve transitions pending -> resolved and records selected_choice.
        assert!(
            store
                .resolve("elic-1", "ALLOW_RESOURCE_ALWAYS")
                .await
                .unwrap()
        );
        // Second resolve or cancel on a terminal row is a no-op.
        assert!(!store.resolve("elic-1", "DENY_ONCE").await.unwrap());
        assert!(!store.cancel("elic-1").await.unwrap());

        let resolved = store.get("elic-1").await.unwrap().unwrap();
        assert_eq!(resolved.status, ElicitationStatus::Resolved);
        assert_eq!(
            resolved.selected_choice.as_deref(),
            Some("ALLOW_RESOURCE_ALWAYS")
        );
        assert!(
            store
                .list_pending_for_session("telegram:synthetic-user-1")
                .await
                .unwrap()
                .is_empty()
        );

        // Insert another and cancel it.
        store
            .insert_pending(sample_input("elic-2", "telegram:synthetic-user-1"))
            .await
            .unwrap();
        assert!(store.cancel("elic-2").await.unwrap());
        assert!(!store.cancel("elic-2").await.unwrap());
        let cancelled = store.get("elic-2").await.unwrap().unwrap();
        assert_eq!(cancelled.status, ElicitationStatus::Cancelled);
        assert_eq!(cancelled.selected_choice, None);
    }

    #[tokio::test]
    async fn pending_elicitation_store_7_day_expiry_sweep() {
        let (_db, pool) = temp_pool().await;
        let store = PendingElicitationStore::new(pool);

        // Created on 2026-01-01T00:00:00Z -> expires 2026-01-08T00:00:00.000Z.
        store
            .insert_pending(
                sample_input("elic-stale", "telegram:synthetic-user-1")
                    .with_created_at("2026-01-01T00:00:00Z"),
            )
            .await
            .unwrap();
        // Created on 2026-01-05T12:00:00Z -> expires 2026-01-12T12:00:00.000Z.
        store
            .insert_pending(
                sample_input("elic-fresh", "telegram:synthetic-user-1")
                    .with_created_at("2026-01-05T12:00:00Z"),
            )
            .await
            .unwrap();
        // Already resolved row whose expires_at is in the past must stay resolved.
        store
            .insert_pending(
                sample_input("elic-done", "telegram:synthetic-user-1")
                    .with_created_at("2026-01-01T00:00:00Z"),
            )
            .await
            .unwrap();
        assert!(store.resolve("elic-done", "ALLOW_ONCE").await.unwrap());

        // 6 days 23 hours later: nothing expires yet.
        assert_eq!(store.expire_stale("2026-01-07T23:59:59Z").await.unwrap(), 0);

        // At 7 days + 1 second (even using a non-UTC offset): only elic-stale expires.
        assert_eq!(
            store
                .expire_stale("2026-01-08T02:00:01+02:00")
                .await
                .unwrap(),
            1
        );
        assert_eq!(
            store.get("elic-stale").await.unwrap().unwrap().status,
            ElicitationStatus::Expired
        );
        assert_eq!(
            store.get("elic-fresh").await.unwrap().unwrap().status,
            ElicitationStatus::Pending
        );
        assert_eq!(
            store.get("elic-done").await.unwrap().unwrap().status,
            ElicitationStatus::Resolved
        );
    }

    #[tokio::test]
    async fn pending_elicitation_survives_restart_with_fresh_pool_and_store() {
        let db = tempfile::NamedTempFile::new().unwrap();
        let url = format!("sqlite:{}?mode=rwc", db.path().display());

        {
            let pool1 = SqlitePool::connect(&url).await.unwrap();
            let store1 = PendingElicitationStore::new(pool1.clone());
            store1
                .insert_pending(sample_input("elic-restart-1", "telegram:synthetic-user-1"))
                .await
                .unwrap();
            pool1.close().await;
        }

        // Simulate daemon restart: brand-new SqlitePool & PendingElicitationStore.
        let pool2 = SqlitePool::connect(&url).await.unwrap();
        let store2 = PendingElicitationStore::new(pool2);
        let pending = store2
            .list_pending_for_session("telegram:synthetic-user-1")
            .await
            .unwrap();
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].id, "elic-restart-1");
        assert_eq!(pending[0].request_state, "opaque-request-state-token-v1");
        assert_eq!(
            pending[0].exact_arguments_json,
            r#"{"to":"alice.rivera@acme.test","subject":"Q4 forecast"}"#
        );

        assert!(
            store2
                .resolve("elic-restart-1", "ALLOW_TOOL_ALWAYS")
                .await
                .unwrap()
        );
        let settled = store2.get("elic-restart-1").await.unwrap().unwrap();
        assert_eq!(settled.status, ElicitationStatus::Resolved);
        assert_eq!(
            settled.selected_choice.as_deref(),
            Some("ALLOW_TOOL_ALWAYS")
        );
    }

    struct AnsweringHubChannel {
        name: String,
        answer: Option<String>,
    }

    #[async_trait]
    impl HubChannel for AnsweringHubChannel {
        fn name(&self) -> String {
            self.name.clone()
        }

        fn capabilities(&self) -> ChannelCapabilities {
            ChannelCapabilities {
                markdown: true,
                inline_buttons: true,
                media: false,
                max_message_len: 4096,
            }
        }

        async fn send_text(&self, _session_id: &str, _text: &str) -> anyhow::Result<()> {
            Ok(())
        }

        async fn send_media(&self, _session_id: &str, _media: &MediaMessage) -> anyhow::Result<()> {
            Ok(())
        }

        async fn request_approval(
            &self,
            _session_id: &str,
            _command: &str,
            _risk_level: RiskLevel,
            _warnings: &[String],
            _permission_mode: PermissionMode,
            _one_time_only: bool,
        ) -> anyhow::Result<ApprovalResponse> {
            Ok(ApprovalResponse::AllowOnce)
        }

        async fn request_elicitation(&self, req: ElicitationRequest) -> anyhow::Result<()> {
            let _ = req.response_tx.send(self.answer.clone());
            Ok(())
        }
    }

    #[tokio::test]
    async fn coordinator_persists_dispatches_via_hub_and_resolves() {
        let (_db, pool) = temp_pool().await;
        let store = PendingElicitationStore::new(pool);

        let channel: Arc<dyn HubChannel> = Arc::new(AnsweringHubChannel {
            name: "telegram".to_string(),
            answer: Some("ALLOW_RESOURCE_ALWAYS".to_string()),
        });
        let mut sessions = HashMap::new();
        sessions.insert(
            "telegram:synthetic-user-1".to_string(),
            "telegram".to_string(),
        );
        let hub = Arc::new(ChannelHub::new(
            vec![channel],
            Arc::new(RwLock::new(sessions)),
        ));

        let coordinator = ElicitationCoordinator::with_hub(store.clone(), hub);
        let choice = coordinator
            .ask(sample_input("elic-hub-1", "telegram:synthetic-user-1"))
            .await
            .unwrap();
        assert_eq!(choice.as_deref(), Some("ALLOW_RESOURCE_ALWAYS"));

        let stored = store.get("elic-hub-1").await.unwrap().unwrap();
        assert_eq!(stored.status, ElicitationStatus::Resolved);
        assert_eq!(
            stored.selected_choice.as_deref(),
            Some("ALLOW_RESOURCE_ALWAYS")
        );
    }

    #[tokio::test]
    async fn coordinator_dispatches_via_approval_broker_to_hub_listener() {
        let (_db, pool) = temp_pool().await;
        let store = PendingElicitationStore::new(pool);

        let channel: Arc<dyn HubChannel> = Arc::new(AnsweringHubChannel {
            name: "slack".to_string(),
            answer: Some("DENY_ONCE".to_string()),
        });
        let mut sessions = HashMap::new();
        sessions.insert("slack:jordan-lee".to_string(), "slack".to_string());
        let hub = Arc::new(ChannelHub::new(
            vec![channel],
            Arc::new(RwLock::new(sessions)),
        ));
        let (approval_tx, _approval_rx) = mpsc::channel(1);
        let (elic_tx, elic_rx) = mpsc::channel(2);
        let listener = tokio::spawn(hub.clone().elicitation_listener(elic_rx));
        let broker = ApprovalBroker::new(approval_tx).with_elicitation_tx(elic_tx);
        assert!(broker.has_elicitation_channel());

        let coordinator = ElicitationCoordinator::with_broker(store.clone(), broker);
        let choice = coordinator
            .ask(sample_input("elic-broker-1", "slack:jordan-lee"))
            .await
            .unwrap();
        assert_eq!(choice.as_deref(), Some("DENY_ONCE"));

        let stored = store.get("elic-broker-1").await.unwrap().unwrap();
        assert_eq!(stored.status, ElicitationStatus::Resolved);
        assert_eq!(stored.selected_choice.as_deref(), Some("DENY_ONCE"));

        drop(coordinator);
        listener.await.unwrap();
    }

    #[tokio::test]
    async fn coordinator_rejects_forged_choice_and_marks_cancelled_on_none_or_timeout() {
        let (_db, pool) = temp_pool().await;
        let store = PendingElicitationStore::new(pool);

        // 1. Forged choice id not present in offered choices is rejected.
        let forged_coord = ElicitationCoordinator::with_callback(store.clone(), |req| async move {
            let _ = req.response_tx.send(Some("FORGED_ALLOW_ALL".to_string()));
            Ok(())
        });
        let res = forged_coord
            .ask(sample_input("elic-forged", "telegram:synthetic-user-1"))
            .await
            .unwrap();
        assert_eq!(res, None);
        assert_eq!(
            store.get("elic-forged").await.unwrap().unwrap().status,
            ElicitationStatus::Cancelled
        );

        // 2. Timeout cancels and returns None.
        let slow_coord = ElicitationCoordinator::with_callback(store.clone(), |req| async move {
            tokio::spawn(async move {
                tokio::time::sleep(Duration::from_secs(30)).await;
                let _ = req.response_tx.send(Some("ALLOW_ONCE".to_string()));
            });
            Ok(())
        });
        let res = slow_coord
            .ask_with_timeout(
                sample_input("elic-timeout", "telegram:synthetic-user-1"),
                Duration::from_millis(30),
            )
            .await
            .unwrap();
        assert_eq!(res, None);
        assert_eq!(
            store.get("elic-timeout").await.unwrap().unwrap().status,
            ElicitationStatus::Cancelled
        );

        // 3. Dispatch failure cancels row and returns Err.
        let fail_coord = ElicitationCoordinator::with_callback(store.clone(), |_req| async move {
            anyhow::bail!("synthetic transport unavailable")
        });
        assert!(
            fail_coord
                .ask(sample_input("elic-fail", "telegram:synthetic-user-1"))
                .await
                .is_err()
        );
        assert_eq!(
            store.get("elic-fail").await.unwrap().unwrap().status,
            ElicitationStatus::Cancelled
        );
    }

    #[test]
    fn should_skip_generic_precall_approval_truth_table() {
        // Exhaustive 8-case truth table: ONLY (true, false, true) skips generic pre-call approval.
        let cases = [
            (false, false, false, false),
            (false, false, true, false),
            (false, true, false, false),
            (false, true, true, false),
            (true, false, false, false),
            (true, false, true, true),
            (true, true, false, false),
            (true, true, true, false), // tainted turn MUST NEVER skip approval!
        ];
        for (delegates, tainted, owner_auth, expected) in cases {
            assert_eq!(
                should_skip_generic_precall_approval(delegates, tainted, owner_auth),
                expected,
                "delegates={delegates}, tainted={tainted}, owner_auth={owner_auth}"
            );
        }
    }
}

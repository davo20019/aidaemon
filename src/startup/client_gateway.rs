//! The Client Gateway (`/client/v1`) on the daemon: its host (sessions,
//! transcripts and slash commands from the daemon's stores) and its start.
//! Off unless `[client_gateway] enabled = true`.

use std::sync::Arc;

use aidaemon_client_gateway::{ClientGateway, ClientGatewayConfig, ClientHost, GatewayDeps};
use aidaemon_client_protocol::{
    HistoryMessage, MemoryItem, SearchHit, SessionSummary, SlashCommand,
};
use async_trait::async_trait;

use crate::channels::{ChannelHub, ChannelRuntimeDeps};
use crate::config::AppConfig;
use crate::traits::StateStore;
use crate::types::UserRole;

/// The `[client_gateway]` table of the config file, read without resolving
/// the rest (which would touch the keychain). Missing or invalid: defaults.
pub(crate) fn settings_from_file(config_path: &std::path::Path) -> ClientGatewayConfig {
    with_installed_app(
        std::fs::read_to_string(config_path)
            .ok()
            .and_then(|text| text.parse::<toml::Table>().ok())
            .and_then(|table| table.get("client_gateway").cloned())
            .and_then(|value| value.try_into().ok())
            .unwrap_or_default(),
    )
}

/// Where `install.sh` puts the app's web build.
pub(crate) fn installed_app_dir() -> Option<std::path::PathBuf> {
    dirs::home_dir().map(|home| home.join(".aidaemon").join("app-web"))
}

/// `config` serving the installed web build when it names none and one is
/// installed: an install needs no `app_dir` line.
pub(crate) fn with_installed_app(mut config: ClientGatewayConfig) -> ClientGatewayConfig {
    let unset = config
        .app_dir
        .as_deref()
        .is_none_or(|d| d.trim().is_empty());
    if unset
        && let Some(dir) = installed_app_dir()
        && dir.join("index.html").is_file()
    {
        config.app_dir = Some(dir.to_string_lossy().into_owned());
    }
    config
}

/// Whether the configured web app has an entry page for browser setup.
fn browser_setup_available(config: &ClientGatewayConfig) -> bool {
    config
        .app_dir
        .as_deref()
        .map(str::trim)
        .filter(|dir| !dir.is_empty())
        .is_some_and(|dir| std::path::Path::new(dir).join("index.html").is_file())
}

/// The local token, minting one when there is none that still works.
pub(crate) fn local_token_or_mint(config: &ClientGatewayConfig) -> anyhow::Result<String> {
    if let Some(token) = aidaemon_client_gateway::token::local_token(config) {
        return Ok(token);
    }
    let path = aidaemon_client_gateway::token::mint_local_token(config)?;
    eprintln!(
        "Minted a local Client Gateway token (saved to {}).",
        path.display()
    );
    aidaemon_client_gateway::token::local_token(config)
        .ok_or_else(|| anyhow::anyhow!("the token just minted does not verify"))
}

/// The configured `public_url`, as the origins served while no tunnel
/// publishes a live one.
pub(crate) fn static_origins(config: &ClientGatewayConfig) -> Vec<String> {
    config
        .public_url
        .iter()
        .map(|url| url.trim().trim_end_matches('/').to_string())
        .filter(|url| !url.is_empty())
        .collect()
}

/// The daemon as the gateway's host.
pub(crate) struct DaemonClientHost {
    pub state: Arc<dyn StateStore>,
    pub commands: crate::channels::commands::CommandContext,
    pub system: SystemSources,
    pub settings: crate::startup::client_settings::SettingsHost,
    /// First-run setup's chat step and greeting.
    pub setup: crate::setup::channel::ChannelSetup,
    /// Where the files of messages are shown from.
    pub files: Option<Arc<aidaemon_client_gateway::files::FileStore>>,
    /// The live providers and models, for a conversation's model picker.
    pub llm: aidaemon_runtime::llm::SharedLlmRuntime,
    /// The agent, for what kind of work each stored tool call was.
    pub agent: Arc<dyn crate::runtime_ports::DaemonAgentRuntime>,
    /// Connecting a model on this running daemon.
    pub model_setup: Arc<crate::setup::model::LiveModelSetup>,
    /// Keeps each run's record, one write after another.
    pub run_keeper: super::client_runs::RunKeeper,
    /// The voice model the VR room talks with (`[voice]`), when set up.
    pub voice: Option<aidaemon_client_gateway::voice::VoiceConfig>,
}

impl DaemonClientHost {
    /// config.toml as it is now, for names the owner sees (as Settings shows them).
    fn config_table(&self) -> Option<toml::Table> {
        std::fs::read_to_string(&self.commands.config_path)
            .ok()?
            .parse()
            .ok()
    }

    /// The owner's automations as the agent's own tool sees and changes
    /// them, so the app and a chat apply the same rules.
    fn automation_tool(&self) -> crate::tools::ManageAutomationsTool {
        crate::tools::ManageAutomationsTool::new(self.state.clone())
            .with_health_probes(self.system.health.clone())
    }

    /// The channels of every session, for the chat step's "connected".
    async fn session_channels(&self) -> Vec<String> {
        self.sessions()
            .await
            .unwrap_or_default()
            .into_iter()
            .map(|s| s.channel)
            .collect()
    }
}

/// What the app's System area reads: the daemon's models, token use, model
/// call timings, schedules, background jobs, queues and health checks.
pub(crate) struct SystemSources {
    /// The live providers and models.
    pub llm: aidaemon_runtime::llm::SharedLlmRuntime,
    pub started_at: std::time::Instant,
    pub pool: sqlx::SqlitePool,
    pub events: Arc<crate::events::EventStore>,
    pub health: Option<Arc<crate::health::HealthProbeStore>>,
    pub jobs: Option<Arc<crate::heartbeat::HeartbeatTelemetry>>,
    pub queues: Arc<crate::queue_telemetry::QueueTelemetry>,
    /// What the daemon remembers, for the app's Memory page.
    pub memory: Arc<dyn aidaemon_memory::stores::MemoryStores>,
    /// The MCP servers, for the app's Settings page (taken by it).
    pub mcp: Option<crate::mcp::McpRegistry>,
    /// The OAuth gateway, for in-app connector sign-in on the Settings page (taken by it).
    pub oauth: Option<crate::oauth::OAuthGateway>,
}

/// A stored time (RFC 3339 or SQLite's `YYYY-MM-DD HH:MM:SS`, UTC) in ms.
pub(crate) fn stored_ms(text: &str) -> Option<u64> {
    let at = aidaemon_work::scheduler::parse_datetime_flexible(text)?;
    u64::try_from(at.timestamp_millis()).ok()
}

impl SystemSources {
    async fn status(&self) -> aidaemon_client_protocol::SystemStatus {
        use aidaemon_client_protocol::*;
        let usage = sqlx::query_as::<_, (Option<String>, String, i64, i64, i64)>(
            "SELECT date(created_at) AS day, model, SUM(input_tokens), SUM(output_tokens), \
             COUNT(*) FROM token_usage WHERE created_at >= datetime('now', '-7 days') \
             GROUP BY day, model ORDER BY day DESC, model",
        )
        .fetch_all(&self.pool)
        .await
        .unwrap_or_default()
        .into_iter()
        .map(|(day, model, input, output, requests)| UsageDay {
            day: day.unwrap_or_default(),
            model,
            input_tokens: input.max(0) as u64,
            output_tokens: output.max(0) as u64,
            requests: requests.max(0) as u64,
        })
        .collect();
        let since = chrono::Utc::now() - chrono::Duration::hours(24);
        // The timings come from the latest 2000 calls; the count is all of them.
        let calls_in_window: Option<i64> = sqlx::query_scalar(
            "SELECT COUNT(*) FROM events WHERE event_type = 'llm_call' AND created_at >= ?",
        )
        .bind(since.to_rfc3339())
        .fetch_one(&self.pool)
        .await
        .ok();
        let model_calls = self
            .events
            .get_llm_stats(since)
            .await
            .ok()
            .filter(|stats| stats.total_calls > 0)
            .map(|stats| ModelCalls {
                total: calls_in_window
                    .and_then(|n| u64::try_from(n).ok())
                    .unwrap_or(stats.total_calls)
                    .max(stats.total_calls),
                failed: stats.failed_calls,
                fell_back: stats.fell_back_count,
                p50_ms: stats.p50_latency_ms,
                p95_ms: stats.p95_latency_ms,
                max_ms: stats.max_latency_ms,
            });
        type ScheduleRow = (
            String,
            String,
            String,
            String,
            i64,
            i64,
            Option<String>,
            String,
        );
        let schedules = sqlx::query_as::<_, ScheduleRow>(
            "SELECT s.goal_id, g.description, g.status, s.original_schedule, s.is_paused, \
             s.is_one_shot, s.last_run_at, s.next_run_at FROM goal_schedules s \
             JOIN goals g ON g.id = s.goal_id ORDER BY s.next_run_at ASC LIMIT 100",
        )
        .fetch_all(&self.pool)
        .await
        .unwrap_or_default()
        .into_iter()
        .map(
            |(goal_id, description, status, schedule, paused, one_shot, last, next)| ScheduleInfo {
                goal_id,
                description,
                status,
                schedule,
                paused: paused != 0,
                one_shot: one_shot != 0,
                next_run_ms: stored_ms(&next),
                last_run_ms: last.as_deref().and_then(stored_ms),
            },
        )
        .collect();
        let jobs = self
            .jobs
            .as_ref()
            .map(|jobs| jobs.snapshots())
            .unwrap_or_default()
            .into_iter()
            .map(|job| JobInfo {
                name: job.name,
                every_secs: job.interval_secs,
                running: job.is_running,
                consecutive_failures: job.consecutive_failures,
                last_success_ms: job.last_success_at.as_deref().and_then(stored_ms),
                last_error: job.last_error.filter(|_| job.consecutive_failures > 0),
            })
            .collect();
        let queues = self
            .queues
            .snapshots()
            .into_iter()
            .map(|queue| QueueInfo {
                name: queue.name,
                depth: queue.current_depth as u64,
                capacity: queue.capacity as u64,
                dropped: queue.dropped_total,
                failed: queue.failed_total,
                overloaded: queue.overload_active,
            })
            .collect();
        let mut checks = Vec::new();
        if let Some(store) = &self.health {
            for probe in store.list_probes().await.unwrap_or_default() {
                let latest = store.get_latest_result(&probe.id).await.ok().flatten();
                let failures = store
                    .count_consecutive_failures(&probe.id)
                    .await
                    .unwrap_or(0);
                let status = match latest.as_ref().map(|r| &r.status) {
                    None => CheckStatus::Unknown,
                    Some(crate::health::probes::ProbeStatus::Healthy) => {
                        let slow = probe
                            .latency_threshold_ms
                            .zip(latest.as_ref().and_then(|r| r.latency_ms))
                            .is_some_and(|(limit, took)| took > limit);
                        if slow {
                            CheckStatus::Degraded
                        } else {
                            CheckStatus::Healthy
                        }
                    }
                    Some(_) => CheckStatus::Unhealthy,
                };
                checks.push(HealthCheckInfo {
                    name: probe.name,
                    target: probe.target,
                    status,
                    paused: probe.is_paused,
                    consecutive_failures: failures,
                    latency_ms: latest.as_ref().and_then(|r| r.latency_ms),
                    checked_ms: latest
                        .as_ref()
                        .and_then(|r| u64::try_from(r.checked_at.timestamp_millis()).ok()),
                    error: latest.and_then(|r| r.error_message),
                });
            }
        }
        type RunRow = (
            String,
            String,
            String,
            Option<String>,
            String,
            Option<String>,
            String,
        );
        let runs = sqlx::query_as::<_, RunRow>(
            "SELECT r.goal_id, g.description, r.status, r.outcome_summary, r.started_at, \
             r.completed_at, g.session_id FROM goal_runs r JOIN goals g ON g.id = r.goal_id \
             WHERE r.started_at >= datetime('now', '-1 day') \
             ORDER BY r.started_at DESC LIMIT 50",
        )
        .fetch_all(&self.pool)
        .await
        .unwrap_or_default()
        .into_iter()
        .map(
            |(goal_id, description, status, outcome, started, finished, session_id)| GoalRunInfo {
                goal_id,
                description,
                status,
                outcome: outcome.as_deref().and_then(outcome_words),
                started_ms: stored_ms(&started).unwrap_or(0),
                finished_ms: finished.as_deref().and_then(stored_ms),
                session_id: Some(session_id).filter(|s| !s.is_empty()),
            },
        )
        .collect();
        // The models as they are now: a model connected or removed since
        // the daemon started shows.
        let snapshot = self.llm.snapshot();
        let model =
            Some(snapshot.primary_model()).filter(|m| self.llm.has_model() && !m.is_empty());
        let fallback_models = snapshot
            .router()
            .map(|router| router.fallback_models().to_vec())
            .unwrap_or_default();
        SystemStatus {
            version: env!("CARGO_PKG_VERSION").to_string(),
            newer_version: crate::updater::newer_version(),
            uptime_secs: self.started_at.elapsed().as_secs(),
            model,
            fallback_models,
            usage,
            model_calls,
            schedules,
            jobs,
            queues,
            checks,
            runs,
            nodes: crate::startup::nodes::infos(&self.pool).await,
        }
    }
}

/// How a stored run ended, as a client reads it. A missed run (the daemon
/// was off when it was due) is its own outcome, never `Failed`.
fn run_outcome(status: &str) -> aidaemon_client_protocol::RunOutcome {
    use aidaemon_client_protocol::RunOutcome;
    match status {
        "pending" | "running" => RunOutcome::Running,
        "completed" => RunOutcome::Done,
        "failed" => RunOutcome::Failed,
        "blocked" => RunOutcome::Blocked,
        "cancelled" => RunOutcome::Cancelled,
        aidaemon_work::goals::GOAL_RUN_MISSED => RunOutcome::Missed,
        aidaemon_work::goals::GOAL_RUN_INTERRUPTED => RunOutcome::Interrupted,
        _ => RunOutcome::Unknown,
    }
}

/// A run's report as the owner reads it: a bare status code
/// (`mandate_act_satisfied`) becomes words ("Mandate act satisfied").
fn outcome_words(outcome: &str) -> Option<String> {
    let outcome = outcome.trim();
    if outcome.is_empty() {
        return None;
    }
    if outcome.contains(char::is_whitespace) || !outcome.contains('_') {
        return Some(outcome.to_owned());
    }
    let words = outcome.replace('_', " ");
    let mut chars = words.chars();
    chars
        .next()
        .map(|first| first.to_uppercase().chain(chars).collect())
}

/// A call of a reply's turn, still waiting for its result.
struct PendingCall {
    id: String,
    info: aidaemon_client_protocol::ToolCallInfo,
}

/// The calls a stored assistant message made, in order, each with its
/// arguments as the owner sees them.
fn tool_calls(
    json: &str,
    kind_of: impl Fn(&str, &str) -> Option<aidaemon_client_protocol::ToolKind>,
) -> Vec<PendingCall> {
    let Ok(serde_json::Value::Array(calls)) = serde_json::from_str::<serde_json::Value>(json)
    else {
        return Vec::new();
    };
    calls
        .iter()
        .filter_map(|call| {
            let function = call.get("function");
            let name = call
                .get("name")
                .or_else(|| function.and_then(|f| f.get("name")))
                .and_then(|n| n.as_str())?;
            let arguments = call
                .get("arguments")
                .or_else(|| function.and_then(|f| f.get("arguments")));
            Some(PendingCall {
                id: call
                    .get("id")
                    .and_then(|v| v.as_str())
                    .unwrap_or_default()
                    .to_owned(),
                info: aidaemon_client_protocol::ToolCallInfo {
                    name: name.to_owned(),
                    input: arguments.map(shown_input).unwrap_or_default(),
                    output: String::new(),
                    kind: kind_of(name, &arguments.map(raw_arguments).unwrap_or_default()),
                },
            })
        })
        .collect()
}

/// A call's arguments as the tool itself reads them: a JSON string as is,
/// any other value as its JSON.
fn raw_arguments(arguments: &serde_json::Value) -> String {
    match arguments {
        serde_json::Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

/// A call's arguments as the owner's app shows them: one JSON object,
/// secrets redacted, trimmed. A string holding JSON (the nested shape)
/// reads as that JSON; `{}` reads as nothing.
fn shown_input(arguments: &serde_json::Value) -> String {
    aidaemon_tools::shown::call_input(arguments)
}

/// A stored tool result as the owner's app shows it: its own content, as
/// the live row showed it, never the daemon's frame, the notices it appends
/// or the model's instructions for checking on a background run.
fn shown_result(m: &crate::traits::Message) -> String {
    shown_output(&aidaemon_runtime::background_run::owner_call_result(
        m.content.as_deref().unwrap_or_default(),
        // As stored; none stored: read from the result once its receipt
        // line is off.
        &m.annotations,
    ))
}

/// A call's result as the owner's app shows it (`aidaemon_tools::shown`).
fn shown_output(content: &str) -> String {
    aidaemon_tools::shown::call_output(content)
}

/// Markdown as the words a reader sees: links keep their text, emphasis
/// and code marks go.
fn plain(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '*' | '`' => {}
            // `[text](url)`: keep the text, drop the url.
            ']' if chars.peek() == Some(&'(') => {
                for c in chars.by_ref() {
                    if c == ')' {
                        break;
                    }
                }
            }
            '[' => {}
            c => out.push(c),
        }
    }
    out
}

/// The text around the first of `words` in `text`, on one line.
fn snippet(text: &str, words: &[String]) -> String {
    const SPAN: usize = 140;
    let flat: String = plain(text).split_whitespace().collect::<Vec<_>>().join(" ");
    let lower = flat.to_lowercase();
    let at = words
        .iter()
        .filter_map(|w| lower.find(w.as_str()))
        .min()
        .unwrap_or(0);
    // Back up to a char boundary about a third of the span before the match.
    let start = flat.floor_char_boundary(at.saturating_sub(SPAN / 3));
    let body: String = flat[start..].chars().take(SPAN).collect();
    let mut out = String::new();
    if start > 0 {
        out.push('…');
    }
    out.push_str(&body);
    if flat[start..].chars().count() > SPAN {
        out.push('…');
    }
    out
}

/// Per conversation: when it last had a message (`last`), and what the
/// owner said first and latest, the conversation list's names.
struct SessionEnds {
    last: std::collections::HashMap<String, String>,
    first: std::collections::HashMap<String, String>,
    latest: std::collections::HashMap<String, String>,
}

/// Model and task result for each assistant reply. The task id comes from
/// its `assistant_response` event; a reply with none is left out.
async fn reply_metadata(
    pool: &sqlx::SqlitePool,
    session_id: &str,
    ids: &[&str],
) -> std::collections::HashMap<
    String,
    (
        Option<String>,
        Option<aidaemon_client_protocol::WorkOutcome>,
    ),
> {
    let mut out = std::collections::HashMap::new();
    for chunk in ids.chunks(200) {
        let marks = vec!["?"; chunk.len()].join(",");
        // Only fixed text and `?` placeholders are joined; every id is bound.
        let sql = format!(
            "SELECT json_extract(data, '$.message_id'), json_extract(data, '$.model'), \
             (SELECT json_extract(t.data, '$.outcome') FROM events t \
              WHERE t.session_id = e.session_id AND t.task_id = e.task_id \
              AND t.event_type = 'task_end' ORDER BY t.id DESC LIMIT 1) \
             FROM events e WHERE session_id = ? AND event_type = 'assistant_response' \
             AND json_extract(data, '$.message_id') IN ({marks})"
        );
        let mut query = sqlx::query_as::<_, (Option<String>, Option<String>, Option<String>)>(
            sqlx::AssertSqlSafe(sql),
        )
        .bind(session_id);
        for id in chunk {
            query = query.bind(*id);
        }
        match query.fetch_all(pool).await {
            Ok(rows) => out.extend(rows.into_iter().filter_map(|(id, model, outcome)| {
                Some((
                    id?,
                    (
                        model,
                        outcome.and_then(|v| serde_json::from_value(v.into()).ok()),
                    ),
                ))
            })),
            Err(error) => tracing::warn!(%error, "Could not read the models of replies"),
        }
    }
    out
}

async fn session_ends(pool: &sqlx::SqlitePool) -> SessionEnds {
    // Each reads one row per session: the per-session ends come from
    // `idx_events_type_session`, then only those rows are opened. The three
    // run at once: each scans the index, and on a loaded machine one took
    // 20 s, so in turn they held a client's first view a minute.
    let last = async {
        sqlx::query_as::<_, (String, String)>(
            "SELECT e.session_id, e.created_at FROM events e JOIN \
                 (SELECT MAX(id) AS id FROM events \
                  WHERE event_type IN ('user_message', 'assistant_response') \
                  GROUP BY session_id) m ON e.id = m.id",
        )
        .fetch_all(pool)
        .await
        .unwrap_or_default()
        .into_iter()
        .collect::<std::collections::HashMap<String, String>>()
    };
    // A name from what the owner said: an app conversation is about its
    // first message; a chat (Telegram, Slack...) runs for months, so it
    // goes by its latest one.
    let said = |pick: &'static str| {
        let pool = pool.clone();
        async move {
            sqlx::query_as::<_, (String, Option<String>)>(sqlx::AssertSqlSafe(format!(
                "SELECT e.session_id, json_extract(e.data, '$.content') FROM events e JOIN \
                 (SELECT {pick}(id) AS id FROM events WHERE event_type = 'user_message' \
                  GROUP BY session_id) m ON e.id = m.id"
            )))
            .fetch_all(&pool)
            .await
            .unwrap_or_default()
            .into_iter()
            .filter_map(|(id, text)| Some((id, text?)))
            .collect::<std::collections::HashMap<String, String>>()
        }
    };
    let (last, first, latest) = tokio::join!(last, said("MIN"), said("MAX"));
    SessionEnds {
        last,
        first,
        latest,
    }
}

/// Whether a stored conversation message is internal bookkeeping for the model
/// rather than an owner-facing transcript row.
fn is_hidden_history_message(m: &crate::traits::Message) -> bool {
    if m.annotations.iter().any(|a| {
        matches!(
            a,
            crate::traits::MessageAnnotation::InternalContinuation
                | crate::traits::MessageAnnotation::EntireSystemNotice
                // A run's result: its row and thread show it.
                | crate::traits::MessageAnnotation::AgentRunResult { .. }
        )
    }) {
        return true;
    }
    // Legacy background CLI continuity messages were persisted as unannotated
    // `assistant` rows wrapped wholly in the daemon's untrusted-data envelope
    // (`aidaemon_policies::UNTRUSTED_PREFIX`..`UNTRUSTED_SUFFIX`).
    m.role == "assistant"
        && m.content.as_deref().is_some_and(|c| {
            let trimmed = c.trim();
            trimmed.starts_with(aidaemon_policies::UNTRUSTED_PREFIX)
                && trimmed.ends_with(aidaemon_policies::UNTRUSTED_SUFFIX)
        })
}

#[async_trait]
impl ClientHost for DaemonClientHost {
    fn voice(&self) -> Option<aidaemon_client_gateway::voice::VoiceConfig> {
        self.voice.clone()
    }

    fn model_connected(&self) -> bool {
        self.llm.has_model()
    }

    async fn model_setup_step(
        &self,
        action: aidaemon_client_protocol::SetupAction,
    ) -> Result<aidaemon_client_protocol::SetupState, String> {
        self.model_setup.step(action).await
    }

    async fn sessions(&self) -> anyhow::Result<Vec<SessionSummary>> {
        let pool = &self.system.pool;
        // A chat is direct only when its messages said so; one not heard
        // from since this was recorded counts as shared.
        let shared = async {
            sqlx::query_scalar::<_, String>(
                "SELECT session_id FROM session_channels \
                 WHERE shared IS NOT 0 AND channel_name != 'app'",
            )
            .fetch_all(pool)
            .await
            .unwrap_or_default()
            .into_iter()
            .collect::<std::collections::HashSet<String>>()
        };
        let projects = async {
            self.state
                .session_work_projects()
                .await
                .unwrap_or_default()
                .into_iter()
                .collect::<std::collections::HashMap<String, String>>()
        };
        // Every read at once: a client's first view (the app's list, the
        // headset's rooms) waits for the slowest, not for their sum.
        let (ends, shared, marks, agents, run_agents, projects, channels) = tokio::join!(
            session_ends(pool),
            shared,
            super::client_sessions::marks(pool),
            super::client_sessions::agents(pool),
            super::client_sessions::run_agents(pool),
            projects,
            self.state.load_session_channels(),
        );
        let SessionEnds {
            last,
            first,
            latest,
        } = ends;
        let mut run_agents = run_agents;
        Ok(channels?
            .into_iter()
            .map(|(id, channel)| {
                let words = if id.starts_with(aidaemon_client_gateway::APP_SESSION_PREFIX) {
                    first.get(&id)
                } else {
                    latest.get(&id)
                };
                let (named, archived) = marks.get(&id).cloned().unwrap_or_default();
                // The owner's own name wins over one taken from what was said.
                let title = named.or_else(|| {
                    words
                        // The words typed, not the note about a file sent
                        // with them.
                        .map(|text| aidaemon_channels::attachments::title_words(text))
                        .map(|text| aidaemon_channels::presentation::word_preview(text.trim(), 60))
                        .filter(|t| !t.is_empty())
                });
                SessionSummary {
                    // The app replies into chat conversations too (routed to
                    // their chat by the gateway).
                    writable: true,
                    last_activity_ms: last.get(&id).and_then(|at| stored_ms(at)),
                    project_id: projects.get(&id).cloned(),
                    group: shared.contains(&id),
                    archived,
                    agent: agents.get(&id).cloned(),
                    run_agents: run_agents.remove(&id).unwrap_or_default(),
                    id,
                    channel,
                    title,
                }
            })
            .collect())
    }

    async fn projects(&self) -> anyhow::Result<Vec<aidaemon_client_protocol::ProjectSummary>> {
        super::client_projects::projects(self.state.as_ref()).await
    }

    async fn create_project(
        &self,
        name: &str,
        path: Option<&str>,
        create_folder: bool,
    ) -> Result<aidaemon_client_protocol::ProjectSummary, aidaemon_client_protocol::ProtocolError>
    {
        super::client_projects::create(self.state.as_ref(), name, path, create_folder).await
    }

    async fn update_project(
        &self,
        id: &str,
        name: Option<&str>,
        path: Option<&str>,
        create_folder: bool,
    ) -> Result<aidaemon_client_protocol::ProjectSummary, aidaemon_client_protocol::ProtocolError>
    {
        super::client_projects::update(self.state.as_ref(), id, name, path, create_folder).await
    }

    async fn delete_project(
        &self,
        id: &str,
    ) -> Result<(), aidaemon_client_protocol::ProtocolError> {
        super::client_projects::delete(self.state.as_ref(), id).await
    }

    async fn model_options(&self) -> anyhow::Result<aidaemon_client_protocol::ModelOptions> {
        let mut options = super::client_models::named(
            super::client_models::options(&self.llm).await,
            self.config_table().as_ref(),
        );
        options.agents = super::client_settings::direct_agents(&self.settings.permissions).await;
        Ok(options)
    }

    async fn session_model(
        &self,
        session_id: &str,
    ) -> anyhow::Result<aidaemon_client_protocol::SessionModel> {
        Ok(super::client_models::current(self.state.as_ref(), &self.llm, session_id).await)
    }

    async fn set_session_model(
        &self,
        session_id: &str,
        model: Option<aidaemon_client_protocol::ModelChoice>,
        effort: Option<aidaemon_client_protocol::Effort>,
    ) -> Result<aidaemon_client_protocol::SessionModel, String> {
        // Who led before, by name, when the owner makes another agent lead.
        let mut lead_change: Option<(String, String)> = None;
        if let Some(aidaemon_client_protocol::ModelChoice::Agent { agent }) = &model {
            let agents = super::client_settings::direct_agents(&self.settings.permissions).await;
            let Some(option) = agents.iter().find(|option| option.id == *agent) else {
                return Err(format!(
                    "{agent} is not a coding agent ready on this computer; check Settings, Coding agents"
                ));
            };
            // A conversation is not handed to an agent that cannot take it
            // now. One already set to it stays as it is: its sends say so
            // themselves.
            let current = aidaemon_runtime::session_model::get(self.state.as_ref(), session_id)
                .await
                .agent;
            if let Some(refusal) =
                super::client_settings::switch_refusal(option, current.as_deref())
            {
                return Err(refusal);
            }
            if let Some(before) = current.as_deref().filter(|before| *before != agent) {
                let name = |id: &str| {
                    agents
                        .iter()
                        .find(|option| option.id == id)
                        .map(|option| option.name.clone())
                        .unwrap_or_else(|| id.to_string())
                };
                lead_change = Some((name(before), option.name.clone()));
            }
            let project =
                super::client_projects::session_folder(self.state.as_ref(), session_id).await;
            if project.is_none() {
                return Err(
                    "A coding agent works in a project's folder: start this conversation in Code"
                        .to_string(),
                );
            }
        }
        let set =
            super::client_models::set(self.state.as_ref(), &self.llm, session_id, model, effort)
                .await?;
        if let Some((from, to)) = lead_change
            && let Err(error) = self.agent.record_lead_change(session_id, &from, &to).await
        {
            tracing::warn!(%session_id, %error, "Could not note a conversation's new lead in its history");
        }
        Ok(set)
    }

    async fn set_session_project(
        &self,
        session_id: &str,
        project_id: Option<&str>,
    ) -> Result<(), String> {
        super::client_projects::place(self.state.as_ref(), session_id, project_id).await
    }

    async fn set_channel_project(
        &self,
        channel: &str,
        project_id: Option<&str>,
    ) -> Result<(), String> {
        super::client_projects::send_bot(self.state.as_ref(), channel, project_id).await
    }

    async fn run_detail(
        &self,
        run_id: &str,
    ) -> anyhow::Result<aidaemon_client_protocol::RunDetail> {
        super::client_runs::run_detail(self.state.as_ref(), run_id).await
    }

    fn keep_run(&self, run: &aidaemon_client_protocol::RunSummary) {
        self.run_keeper.keep(&self.system.pool, run.clone());
    }

    async fn board(&self, session_id: &str) -> anyhow::Result<aidaemon_client_gateway::Board> {
        super::client_teams::board(&self.system.pool, session_id).await
    }

    async fn past_runs(
        &self,
        session_id: &str,
    ) -> anyhow::Result<Vec<aidaemon_client_protocol::RunSummary>> {
        super::client_runs::past(&self.system.pool, session_id).await
    }

    async fn rename_agent(
        &self,
        session_id: &str,
        thread: &str,
        name: Option<&str>,
    ) -> Result<(), String> {
        if !super::client_runs::is_agent_of(self.state.as_ref(), session_id, thread).await? {
            return Err("This conversation has no such agent".to_string());
        }
        super::client_runs::rename_agent(&self.system.pool, session_id, thread, name).await
    }

    async fn agent_names(
        &self,
        session_id: &str,
    ) -> anyhow::Result<std::collections::BTreeMap<String, String>> {
        super::client_runs::agent_names(&self.system.pool, session_id).await
    }

    async fn automations(
        &self,
    ) -> anyhow::Result<Vec<aidaemon_client_protocol::AutomationSummary>> {
        use aidaemon_client_protocol::{AutomationKind as Kind, AutomationRun, AutomationSummary};
        use aidaemon_work::automations::AutomationKind;
        let ms = |at: chrono::DateTime<chrono::Utc>| u64::try_from(at.timestamp_millis()).ok();
        Ok(self
            .automation_tool()
            .entries()
            .await?
            .into_iter()
            .map(|entry| AutomationSummary {
                kind: match entry.kind {
                    AutomationKind::Scheduled => Kind::Scheduled,
                    AutomationKind::Watching => Kind::Watching,
                    AutomationKind::Probe => Kind::Probe,
                },
                id: entry.id,
                name: entry.name,
                what: entry.what,
                how_often: entry.how_often,
                status: entry.status,
                next_run_ms: entry.next.and_then(ms),
                recent_runs: entry
                    .runs
                    .into_iter()
                    .filter_map(|run| {
                        Some(AutomationRun {
                            started_ms: ms(run.started)?,
                            finished_ms: run.finished.and_then(ms),
                            outcome: run_outcome(&run.status),
                            summary: run.summary,
                        })
                    })
                    .collect(),
                details: entry.details,
                session_id: entry.session_id,
                edit: entry
                    .edit
                    .map(|edit| aidaemon_client_protocol::AutomationEdit {
                        when: edit.when,
                        instructions: edit.instructions,
                        notify: edit.notify.map(|mode| match mode {
                            aidaemon_work::automations::NotifyMode::EveryRun => {
                                aidaemon_client_protocol::AutomationNotify::EveryRun
                            }
                            aidaemon_work::automations::NotifyMode::Changes => {
                                aidaemon_client_protocol::AutomationNotify::Changes
                            }
                            aidaemon_work::automations::NotifyMode::Problems => {
                                aidaemon_client_protocol::AutomationNotify::Problems
                            }
                        }),
                    }),
            })
            .collect())
    }

    async fn change_automation(
        &self,
        id: &str,
        change: aidaemon_client_protocol::AutomationChange,
    ) -> Result<(bool, String), String> {
        use aidaemon_client_protocol::AutomationChange;
        let action = match change {
            AutomationChange::Pause => "pause",
            AutomationChange::Resume => "resume",
            AutomationChange::Cancel => "cancel",
            AutomationChange::RunNow => "run_now",
            AutomationChange::Unknown => return Err("This app asked for an unknown change".into()),
        };
        self.automation_tool()
            .owner_change(id, action)
            .await
            .map_err(|e| e.to_string())
    }

    async fn edit_automation(
        &self,
        id: &str,
        name: Option<&str>,
        when: Option<&str>,
        instructions: Option<&str>,
        notify: Option<aidaemon_client_protocol::AutomationNotify>,
    ) -> Result<(bool, String), String> {
        use aidaemon_client_protocol::AutomationNotify as Notify;
        use aidaemon_work::automations::NotifyMode;
        let notify = match notify {
            None => None,
            Some(Notify::EveryRun) => Some(NotifyMode::EveryRun),
            Some(Notify::Changes) => Some(NotifyMode::Changes),
            Some(Notify::Problems) => Some(NotifyMode::Problems),
            Some(Notify::Unknown) => return Err("This app asked for an unknown setting".into()),
        };
        self.automation_tool()
            .owner_edit(id, name, when, instructions, notify)
            .await
            .map_err(|e| e.to_string())
    }

    async fn rename_session(&self, session_id: &str, title: Option<&str>) -> Result<(), String> {
        super::client_sessions::rename(&self.system.pool, session_id, title).await
    }

    async fn conversation_worktree(
        &self,
        session_id: &str,
    ) -> Option<(std::path::PathBuf, std::path::PathBuf)> {
        super::client_changes::conversation_worktree_of(&self.system.pool, session_id).await
    }

    async fn archive_session(&self, session_id: &str, archived: bool) -> Result<(), String> {
        super::client_sessions::archive(&self.system.pool, session_id, archived).await?;
        // Archived and not working: its own worktree goes (its work kept on
        // its branch; reopening it checks the branch out again).
        let pool = &self.system.pool;
        if archived
            && !super::client_changes::has_unfinished_agent_run(pool, session_id).await
            && let Some((worktree, checkout)) =
                super::client_changes::conversation_worktree_of(pool, session_id).await
        {
            super::client_changes::release_worktree(&worktree, &checkout, "archived").await;
        }
        Ok(())
    }

    async fn delete_session(&self, session_id: &str) -> Result<(), String> {
        // Found while its project is still known; released once the erase
        // has stopped its running work, its unmerged work kept on its branch.
        let worktree =
            super::client_changes::conversation_worktree_of(&self.system.pool, session_id).await;
        // The same erase a confirmed `/wipe` makes; the app asked first.
        self.commands
            .erase_session(session_id)
            .await
            .map(|_| ())
            .map_err(|error| format!("Could not delete the conversation: {error}"))?;
        if let Some((worktree, checkout)) = worktree {
            super::client_changes::release_worktree(&worktree, &checkout, "deleted").await;
        }
        Ok(())
    }

    async fn revert_file(
        &self,
        session_id: &str,
        root: &str,
        path: &str,
    ) -> Result<aidaemon_client_protocol::SessionChanges, String> {
        super::client_changes::revert_file(&self.system.pool, session_id, root, path).await
    }

    async fn merge_worktree(
        &self,
        session_id: &str,
        root: &str,
    ) -> Result<aidaemon_client_protocol::SessionChanges, String> {
        super::client_changes::merge_worktree(&self.system.pool, session_id, root).await
    }

    async fn check_out_worktree(
        &self,
        session_id: &str,
        root: &str,
    ) -> Result<aidaemon_client_protocol::SessionChanges, String> {
        super::client_changes::check_out_worktree(&self.system.pool, session_id, root).await
    }

    async fn branches(
        &self,
        project_id: &str,
    ) -> Result<Vec<aidaemon_client_protocol::BranchInfo>, String> {
        super::client_changes::branches(&self.system.pool, project_id).await
    }

    async fn set_session_workspace(
        &self,
        session_id: &str,
        worktree: Option<bool>,
        start_from: Option<&str>,
    ) -> Result<(), String> {
        let mut setting =
            aidaemon_runtime::session_model::get(self.state.as_ref(), session_id).await;
        setting.worktree = worktree;
        setting.start_from = start_from.map(str::to_string);
        aidaemon_runtime::session_model::set(self.state.as_ref(), session_id, &setting)
            .await
            .map_err(|error| format!("Could not save where the conversation works: {error}"))
    }

    fn is_secret_path(&self, path: &std::path::Path) -> bool {
        // The daemon's own config and env files too, as the file tools
        // judge them.
        let dir = crate::runtime_working_dir();
        let env_file = crate::resolve_runtime_env_file_path(&dir);
        crate::tools::DaemonPaths::new(vec![dir.join("config.toml"), env_file, dir.join(".env")])
            .is_secret(path)
    }

    async fn system(&self) -> Option<aidaemon_client_protocol::SystemStatus> {
        Some(self.system.status().await)
    }

    async fn changes(
        &self,
        session_id: &str,
    ) -> anyhow::Result<aidaemon_client_protocol::SessionChanges> {
        super::client_changes::session_changes(&self.system.pool, session_id).await
    }

    async fn shell_folder(&self, session_id: &str) -> anyhow::Result<Option<std::path::PathBuf>> {
        super::shells::session_folder(self.state.as_ref(), session_id).await
    }

    async fn terminal_programs(&self) -> Vec<aidaemon_client_gateway::TerminalProgram> {
        super::shells::terminal_programs().await
    }

    async fn terminal_folders(&self) -> Vec<std::path::PathBuf> {
        super::shells::terminal_folders(self.state.as_ref()).await
    }

    async fn settings(&self) -> anyhow::Result<Option<aidaemon_client_protocol::Settings>> {
        self.settings.settings().await.map(Some)
    }

    async fn settings_gate(
        &self,
        change: &aidaemon_client_protocol::SettingsChange,
    ) -> Result<aidaemon_client_gateway::SettingsGate, String> {
        self.settings.gate(change).await
    }

    async fn change_settings(
        &self,
        change: aidaemon_client_protocol::SettingsChange,
        approved: bool,
    ) -> Result<aidaemon_client_gateway::SettingsDone, String> {
        self.settings.change(change, approved).await
    }

    fn client_seen(&self) {
        self.settings.client_seen();
    }

    async fn setup(&self) -> Option<aidaemon_client_protocol::SetupState> {
        let channels = self.session_channels().await;
        self.setup.state(&channels).await
    }

    async fn setup_step(
        &self,
        action: aidaemon_client_protocol::SetupAction,
    ) -> Result<aidaemon_client_protocol::SetupState, String> {
        let channels = self.session_channels().await;
        self.setup.step(action, &channels).await
    }

    fn served_by(&self, model: &str) -> Option<aidaemon_client_protocol::ServedBy> {
        super::client_models::served_by(&self.llm, self.config_table().as_ref(), model)
    }

    async fn history(&self, session_id: &str, limit: usize) -> anyhow::Result<Vec<HistoryMessage>> {
        // The stored conversation, not the model's hot window: that holds
        // only its newest few dozen messages, so paging back past them
        // found nothing.
        let messages = self.state.get_stored_history(session_id, limit).await?;
        let reply_ids: Vec<&str> = messages
            .iter()
            .filter(|m| m.role == "assistant")
            .map(|m| m.id.as_str())
            .collect();
        let metadata = reply_metadata(&self.system.pool, session_id, &reply_ids).await;
        let config = self.config_table();
        // Runtime continuations, system notices, and internal untrusted-tool
        // continuity records live in history for the model; they are not
        // owner-facing transcript rows. A reply carries the tools its turn
        // used before it.
        let messages = messages.into_iter().filter(|m| {
            matches!(m.role.as_str(), "user" | "assistant" | "tool")
                && !is_hidden_history_message(m)
        });
        let mut pending: Vec<PendingCall> = Vec::new();
        let mut out = Vec::new();
        for m in messages {
            if m.role == "user" {
                pending.clear();
            }
            if let Some(json) = &m.tool_calls_json {
                pending.extend(tool_calls(json, |name, arguments| {
                    self.agent
                        .tool_activity(name, arguments)
                        .map(aidaemon_client_gateway::tool_kind)
                }));
                continue;
            }
            // A tool's result goes to the call it answers.
            if m.role == "tool" {
                if let Some(call) = m
                    .tool_call_id
                    .as_deref()
                    .and_then(|id| pending.iter_mut().rev().find(|c| c.id == id))
                {
                    call.info.output = shown_result(&m);
                }
                continue;
            }
            // A message's files come as themselves, not as the notes the
            // agent read about them.
            let attachments = match &self.files {
                Some(files) if !m.attachments.is_empty() => files.show(&m.attachments),
                _ => Vec::new(),
            };
            // Files the agent sent: shown with the caption the owner saw;
            // the note's text is for the model.
            let delivered = m.annotations.iter().find_map(|a| match a {
                crate::traits::MessageAnnotation::DeliveredFiles { caption } => {
                    Some(caption.clone())
                }
                _ => None,
            });
            // Another conversation's message: its words alone, with who
            // sent it; the header around them is for the model.
            let from_conversation = m.annotations.iter().find_map(|a| match a {
                crate::traits::MessageAnnotation::ConversationMessage {
                    id,
                    from,
                    from_label,
                    in_reply_to,
                    body,
                } => Some((
                    aidaemon_client_protocol::ConversationFrom {
                        conversation: from.clone(),
                        label: from_label.clone(),
                        message: id.clone(),
                        in_reply_to: in_reply_to.clone(),
                    },
                    body.clone(),
                )),
                _ => None,
            });
            let to_conversation = m.annotations.iter().find_map(|a| match a {
                crate::traits::MessageAnnotation::ConversationMessageSent {
                    id,
                    to,
                    to_label,
                    in_reply_to,
                    body,
                } => Some((
                    aidaemon_client_protocol::ConversationFrom {
                        conversation: to.clone(),
                        label: to_label.clone(),
                        message: id.clone(),
                        in_reply_to: in_reply_to.clone(),
                    },
                    body.clone(),
                )),
                _ => None,
            });
            let lead_change = m.annotations.iter().find_map(|a| match a {
                crate::traits::MessageAnnotation::LeadChange { from, to } => {
                    Some(aidaemon_client_protocol::LeadChange {
                        from: from.clone(),
                        to: to.clone(),
                    })
                }
                _ => None,
            });
            // The thread the owner sent it to (typed: the annotation its
            // turn stored).
            let in_run = (m.role == "user")
                .then(|| aidaemon_events::conversation::sent_to_thread(&m.annotations))
                .flatten()
                .map(str::to_owned);
            let marked =
                from_conversation.is_some() || to_conversation.is_some() || lead_change.is_some();
            let text = match (
                &delivered,
                from_conversation.as_ref().or(to_conversation.as_ref()),
            ) {
                (Some(caption), _) => caption.clone(),
                (None, Some((_, body))) => body.clone(),
                (None, None) => m.content.unwrap_or_default(),
            };
            let from_conversation = from_conversation.map(|(from, _)| from);
            let to_conversation = to_conversation.map(|(to, _)| to);
            // A helper's result as the owner was shown it, without the
            // label that tells the model where it came from.
            let text = match aidaemon_runtime::turn::notes::parent_note_shown_text(&text) {
                Some(shown) if m.role == "assistant" => shown.to_string(),
                _ => text,
            };
            // A reply reads as it was shown when it arrived.
            let text = if delivered.is_some() {
                text
            } else if m.role == "assistant" {
                aidaemon_channels::presentation::prepare_chat_message(&text)
            } else {
                text
            };
            let text = if m.attachments.is_empty() || delivered.is_some() {
                text
            } else {
                aidaemon_channels::attachments::user_authored_text(&text)
            };
            // The receipt for the owner's message sent straight to an agent
            // is for the model: the owner saw no reply, only its turn's
            // tools (the run's row and thread show the rest), so it carries
            // those with no text, as the live turn showed them.
            let receipt = m.role == "assistant"
                && m.annotations.iter().any(|annotation| {
                    matches!(
                        annotation,
                        crate::traits::MessageAnnotation::AgentReceipt { note: false, .. }
                    )
                });
            let text = if receipt { String::new() } else { text };
            if text.trim().is_empty() && attachments.is_empty() && !(receipt && !pending.is_empty())
            {
                continue;
            }
            // A delivery lands mid-turn: the turn's tools stay for its reply.
            let calls: Vec<aidaemon_client_protocol::ToolCallInfo> =
                if m.role == "assistant" && delivered.is_none() && !marked {
                    std::mem::take(&mut pending)
                        .into_iter()
                        .map(|c| c.info)
                        .collect()
                } else {
                    Vec::new()
                };
            let tools = calls.iter().map(|c| c.name.clone()).collect();
            let handed_off = m.role == "assistant"
                && delivered.is_none()
                && !marked
                && aidaemon_runtime::background_run::is_launch_line(&text);
            let served_by = (m.role == "assistant")
                .then(|| metadata.get(&m.id))
                .flatten()
                .and_then(|(model, _)| model.as_ref())
                .and_then(|model| {
                    super::client_models::served_by(&self.llm, config.as_ref(), model)
                });
            out.push(HistoryMessage {
                in_run,
                outcome: metadata
                    .get(&m.id)
                    .and_then(|(_, o)| *o)
                    .filter(|_| !handed_off),
                served_by,
                handed_off,
                from_conversation,
                to_conversation,
                lead_change,
                attachments,
                id: m.id,
                role: m.role,
                text,
                at_ms: u64::try_from(m.created_at.timestamp_millis()).unwrap_or(0),
                tools,
                calls,
            });
        }
        Ok(out)
    }

    async fn search(&self, query: &str, limit: usize) -> anyhow::Result<Vec<SearchHit>> {
        let words: Vec<String> = query
            .to_lowercase()
            .split_whitespace()
            .take(8)
            .map(str::to_owned)
            .collect();
        if words.is_empty() {
            return Ok(Vec::new());
        }
        let mut sql = String::from(
            "SELECT id, session_id, event_type, json_extract(data, '$.content'), created_at \
             FROM events WHERE event_type IN ('user_message', 'assistant_response') \
             AND json_extract(data, '$.content') IS NOT NULL",
        );
        for _ in &words {
            sql.push_str(" AND lower(json_extract(data, '$.content')) LIKE ? ESCAPE '\\'");
        }
        sql.push_str(" ORDER BY id DESC LIMIT ?");
        // Only fixed text and `?` placeholders are joined; every word is bound.
        let mut q =
            sqlx::query_as::<_, (i64, String, String, String, String)>(sqlx::AssertSqlSafe(sql));
        for word in &words {
            let escaped = word
                .replace('\\', "\\\\")
                .replace('%', "\\%")
                .replace('_', "\\_");
            q = q.bind(format!("%{escaped}%"));
        }
        q = q.bind(i64::try_from(limit).unwrap_or(50));
        Ok(q.fetch_all(&self.system.pool)
            .await?
            .into_iter()
            .map(|(id, session_id, kind, content, at)| SearchHit {
                session_id,
                message_id: id.to_string(),
                role: if kind == "user_message" {
                    "user"
                } else {
                    "assistant"
                }
                .into(),
                snippet: snippet(&content, &words),
                at_ms: stored_ms(&at).unwrap_or(0),
            })
            .collect())
    }

    fn commands(&self) -> Vec<SlashCommand> {
        let mut defs = aidaemon_channels::slash::shared_commands();
        defs.extend(self.commands.extension_commands());
        let mut seen = std::collections::HashSet::new();
        defs.into_iter()
            .filter(|d| seen.insert(d.name))
            .map(|d| SlashCommand {
                name: d.name.to_string(),
                description: d.description.to_string(),
            })
            .collect()
    }

    async fn memories(&self) -> anyhow::Result<Vec<MemoryItem>> {
        let (items, _, _) = self.memories_snapshot().await?;
        Ok(items)
    }

    async fn memories_snapshot(
        &self,
    ) -> anyhow::Result<(Vec<MemoryItem>, Option<u64>, Vec<MemoryItem>)> {
        let memory = &self.system.memory;
        let canonical = memory
            .get_canonical_memory_facts()
            .await
            .unwrap_or_default();
        let canonical_owner_keys: std::collections::HashSet<String> = canonical
            .iter()
            .filter(|f| f.category == "user")
            .map(|f| aidaemon_memory::text::owner_projection_family(&f.key))
            .collect();
        let mut facts = canonical;
        for f in memory.get_facts(None).await? {
            if f.superseded_at.is_some() {
                continue;
            }
            let cat_lower = f.category.trim().to_ascii_lowercase();
            let shadowed_owner = (matches!(cat_lower.as_str(), "user" | "personal" | "profile")
                || (cat_lower == "preference"
                    && aidaemon_memory::text::is_owner_profile_key(&f.key)))
                && canonical_owner_keys
                    .contains(&aidaemon_memory::text::owner_projection_family(&f.key));
            if !shadowed_owner {
                facts.push(f);
            }
        }
        facts.sort_by_key(|f| std::cmp::Reverse(f.updated_at));
        let total = Some(facts.len() as u64);
        let overlaps = memory.detect_fact_overlaps().await.unwrap_or_default();
        facts.truncate(2000);
        let active_ids: std::collections::HashSet<i64> = facts.iter().map(|f| f.id).collect();
        let active_items: Vec<MemoryItem> = facts
            .into_iter()
            .map(|f| {
                let overlap = overlaps
                    .get(&f.id)
                    .copied()
                    .filter(|other| active_ids.contains(other))
                    .map(|other| other.to_string());
                fact_to_memory_item(f, false, overlap)
            })
            .collect();
        let archived_items: Vec<MemoryItem> = memory
            .get_archived_facts(200)
            .await
            .unwrap_or_default()
            .into_iter()
            .map(|f| fact_to_memory_item(f, true, None))
            .collect();
        Ok((active_items, total, archived_items))
    }

    async fn forget(&self, id: &str) -> anyhow::Result<bool> {
        let Ok(id) = id.parse::<i64>() else {
            return Ok(false);
        };
        let memory = &self.system.memory;
        if !memory.fact_exists(id).await? {
            return Ok(false);
        }
        memory.delete_fact(id).await?;
        Ok(true)
    }

    async fn edit_memory(&self, id: &str, value: &str) -> anyhow::Result<Option<MemoryItem>> {
        let Ok(id) = id.parse::<i64>() else {
            return Ok(None);
        };
        let Some(updated) = self.system.memory.update_fact_value(id, value).await? else {
            return Ok(None);
        };
        Ok(Some(fact_to_memory_item(updated, false, None)))
    }

    async fn archive_memory(&self, id: &str) -> anyhow::Result<bool> {
        let Ok(id) = id.parse::<i64>() else {
            return Ok(false);
        };
        self.system.memory.archive_fact(id).await
    }

    async fn restore_memory(&self, id: &str) -> anyhow::Result<Option<MemoryItem>> {
        let Ok(id) = id.parse::<i64>() else {
            return Ok(None);
        };
        let Some(restored) = self.system.memory.restore_fact(id).await? else {
            return Ok(None);
        };
        Ok(Some(fact_to_memory_item(restored, false, None)))
    }

    async fn merge_memory(&self, fold_id: &str, keep_id: &str) -> anyhow::Result<bool> {
        let (Ok(fold_id), Ok(keep_id)) = (fold_id.parse::<i64>(), keep_id.parse::<i64>()) else {
            return Ok(false);
        };
        self.system
            .memory
            .owner_fold_fact_into(fold_id, keep_id)
            .await
    }

    async fn dismiss_memory_overlap(
        &self,
        memory_id: &str,
        other_id: &str,
    ) -> anyhow::Result<bool> {
        let (Ok(a), Ok(b)) = (memory_id.parse::<i64>(), other_id.parse::<i64>()) else {
            return Ok(false);
        };
        if a == b {
            return Ok(false);
        }
        let memory = &self.system.memory;
        if !memory.fact_exists(a).await? || !memory.fact_exists(b).await? {
            return Ok(false);
        }
        memory
            .record_overlap_review(
                a,
                b,
                aidaemon_memory::OverlapReviewVerdict::Distinct,
                "owner",
            )
            .await?;
        Ok(true)
    }

    async fn confirm_memory(&self, id: &str) -> anyhow::Result<Option<MemoryItem>> {
        let Ok(id) = id.parse::<i64>() else {
            return Ok(None);
        };
        let Some(confirmed) = self.system.memory.confirm_fact(id).await? else {
            return Ok(None);
        };
        Ok(Some(fact_to_memory_item(confirmed, false, None)))
    }

    fn owner_only_command(&self, command: &str) -> bool {
        DeviceCommands::changes_devices(&format!("/{command}"))
    }

    async fn slash(&self, session_id: &str, command: &str, args: &str) -> Option<String> {
        if let Some(reply) = super::client_models::slash(
            self.state.as_ref(),
            &self.llm,
            self.config_table().as_ref(),
            session_id,
            command,
            args,
        )
        .await
        {
            return Some(reply);
        }
        self.commands
            .dispatch(
                &format!("/{command}"),
                args,
                session_id,
                None,
                UserRole::Owner,
            )
            .await
    }
}

/// The agent-driven view on the running gateway: `client_view` moves the
/// app connection that sent the turn's message, and only that one.
pub(crate) struct GatewayViews;

fn fact_to_memory_item(
    f: aidaemon_memory::records::Fact,
    archived: bool,
    overlaps_with: Option<String>,
) -> MemoryItem {
    let is_canonical = f.id < 0;
    let editable = !archived && (f.id > 0 || (f.id <= -1_000_000_000 && f.id > -3_000_000_000));
    let excerpt = f
        .source_excerpt
        .map(|s| s.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|s| !s.is_empty())
        .map(|s| {
            if s.chars().count() <= 160 {
                s
            } else {
                let cut: String = s.chars().take(159).collect();
                format!("{}…", cut.trim_end())
            }
        });
    MemoryItem {
        id: f.id.to_string(),
        category: f.category,
        key: f.key,
        value: f.value,
        source: f.source,
        updated_ms: u64::try_from(f.updated_at.timestamp_millis()).unwrap_or(0),
        excerpt,
        archived,
        editable,
        kind: is_canonical.then(|| "canonical".to_string()),
        overlaps_with,
    }
}

impl aidaemon_client_gateway::client_view::ClientViews for GatewayViews {
    fn can_show(&self, session_id: &str) -> bool {
        running().is_some_and(|gateway| gateway.views().can_show(session_id))
    }

    fn show(
        &self,
        session_id: &str,
        action: aidaemon_client_protocol::ViewAction,
        reason: &str,
    ) -> Result<(), String> {
        let gateway = running().ok_or_else(|| "the Client Gateway is off".to_string())?;
        gateway
            .views()
            .show(session_id, action, reason)
            .map_err(|error| error.to_string())
    }
}

/// Features the agent may ask the owner to turn on: those off in the
/// config the daemon started with (each takes effect at a restart), shown
/// on the running gateway's apps.
pub(crate) struct GatewayFeatures {
    off: Vec<aidaemon_client_protocol::Feature>,
}

impl GatewayFeatures {
    pub(crate) fn of(config: &AppConfig) -> Self {
        use aidaemon_client_protocol::Feature;
        let mut off = Vec::new();
        if cfg!(feature = "browser") && !config.browser.enabled {
            off.push(Feature::Browser);
        }
        if !config.files.stt.enabled {
            off.push(Feature::Voice);
        }
        if cfg!(feature = "computer_use") && !config.computer_use.enabled {
            off.push(Feature::ComputerUse);
        }
        Self { off }
    }
}

impl aidaemon_client_gateway::client_feature::FeatureRequests for GatewayFeatures {
    fn off(&self) -> Vec<aidaemon_client_protocol::Feature> {
        if running().is_none() {
            return Vec::new();
        }
        self.off.clone()
    }

    fn request(
        &self,
        session_id: &str,
        feature: aidaemon_client_protocol::Feature,
        reason: &str,
    ) -> Result<(), String> {
        let gateway = running().ok_or_else(|| "the Client Gateway is off".to_string())?;
        gateway.feature_requested(session_id, feature, reason);
        Ok(())
    }
}

/// The running gateway, for the chat's device commands; unset while it is
/// off.
static GATEWAY: std::sync::OnceLock<Arc<ClientGateway>> = std::sync::OnceLock::new();

pub(crate) fn running() -> Option<Arc<ClientGateway>> {
    GATEWAY.get().cloned()
}

/// Start the gateway when it is enabled: it sees every chat's turns and
/// approval cards from now on, and serves on its loopback port. Pairing
/// confirmations go out on `approvals`, as the agent's cards do.
pub async fn start(
    config: &AppConfig,
    pool: sqlx::SqlitePool,
    deps: &ChannelRuntimeDeps,
    hub: Arc<ChannelHub>,
    approvals: crate::tools::ApprovalBroker,
    endpoints: aidaemon_core::EndpointSource,
    mut system: SystemSources,
) -> anyhow::Result<()> {
    let commands = deps.command_context();
    if !config.client_gateway.enabled {
        // An address change that turned the gateway off still rolls back
        // when no app can reach it.
        let _ = crate::startup::settings_upkeep::arm_trial(&commands.config_path);
        return Ok(());
    }
    // The gateway is the daemon itself: a site on its port is never a
    // run's own work, whatever output printed it.
    aidaemon_tools::local_sites::note_daemon_ports(&[config.client_gateway.port]);
    let (confirm_tx, mut confirm_rx) = tokio::sync::mpsc::channel(16);
    tokio::spawn(async move {
        while let Some(request) = confirm_rx.recv().await {
            let _ = approvals.send(request).await;
        }
    });
    let log = aidaemon_store_sqlite::SqliteClientEventLog::open(pool)
        .await
        .map_err(|error| anyhow::anyhow!("client event log: {error}"))?;
    // Files of messages: kept beside the gateway's token; uploads go to the
    // inbox, where the agent reads any file a chat sent.
    let files = aidaemon_client_gateway::token::token_file(&config.client_gateway)
        .parent()
        .map(|dir| dir.join("client-files"))
        .and_then(|dir| {
            aidaemon_client_gateway::files::FileStore::open(
                dir,
                shellexpand::tilde(&config.files.inbox_dir).to_string(),
            )
            .map_err(|e| tracing::warn!(error = %e, "Client files are off: their folder failed"))
            .ok()
        })
        .map(Arc::new);
    let mut model_connected = system.llm.watch_model_connected();
    let channel_setup = crate::setup::channel::ChannelSetup {
        config_path: commands.config_path.clone(),
        state: deps.state.clone(),
        events: system.events.clone(),
        model: system.llm.watch_model_connected(),
    };
    let setup_progress = crate::setup::progress::load(&commands.config_path);
    let first_run = setup_progress.is_some();
    let setup_pending = setup_progress.is_some_and(|progress| !progress.channel_done);
    let commands_config_path = commands.config_path.clone();
    let model_setup = {
        let reload = deps.command_context();
        crate::setup::model::LiveModelSetup::new(
            commands.config_path.clone(),
            system.llm.watch_model_connected(),
            Arc::new(move || {
                let reload = reload.clone();
                Box::pin(async move { reload.reload_config().await })
            }),
            Arc::new(|setup| {
                if let Some(gateway) = running() {
                    gateway.model_setup_updated(setup);
                }
            }),
        )
    };
    let gateway_config = with_installed_app(config.client_gateway.clone());
    let browser_setup = setup_pending && browser_setup_available(&gateway_config);
    let gateway = ClientGateway::start(GatewayDeps {
        files: files.clone(),
        turns: aidaemon_channels::turns::TurnDeps {
            agent: deps.agent.clone(),
            session_map: deps.session_map.clone(),
            sessions: deps.state.clone(),
            task_registry: deps.task_registry.clone(),
            watchdog_stale_threshold_secs: deps.watchdog_stale_threshold_secs,
            watch: deps.watch.clone(),
        },
        hub,
        host: Arc::new(DaemonClientHost {
            run_keeper: Default::default(),
            voice: config.voice_setup(),
            model_setup,
            agent: deps.agent.clone(),
            llm: system.llm.clone(),
            state: deps.state.clone(),
            settings: crate::startup::client_settings::SettingsHost::new(
                commands.config_path.clone(),
                deps.state.clone(),
                system.mcp.take(),
                Some(deps.command_context()),
            )
            .with_oauth(system.oauth.take()),
            files,
            setup: channel_setup.clone(),
            commands,
            system,
        }),
        log,
        config: gateway_config,
        endpoints,
        token_file: aidaemon_client_gateway::token::token_file(&config.client_gateway),
        approvals: Some(confirm_tx),
    })
    .await?;
    if config.surfaces.enabled {
        gateway.attach_surfaces(crate::startup::surfaces::registry(config));
    }
    if config.shells.enabled {
        gateway.attach_shells(crate::startup::shells::registry(config));
    }
    #[cfg(all(target_os = "macos", feature = "computer_use-macos"))]
    gateway.attach_unlock_guard(Arc::new(
        aidaemon_client_gateway::unlock::SocketGuard::installed(),
    ));
    let _ = GATEWAY.set(gateway.clone());
    {
        // Every client hears when a model is connected or the last one
        // removed, however it happened (an app, a chat, a reload).
        // A greeting the chat step left waiting for a model is posted
        // with the first one.
        let gateway = gateway.clone();
        tokio::spawn(async move {
            while model_connected.changed().await.is_ok() {
                let connected = *model_connected.borrow_and_update();
                gateway.model_connection_changed(connected);
                if connected {
                    channel_setup.model_connected().await;
                }
            }
        });
    }
    if first_run {
        // The app on this computer signs in with the local token.
        let _ = local_token_or_mint(&config.client_gateway);
    }
    if setup_pending {
        eprintln!();
        #[cfg(windows)]
        eprintln!("  AIDaemon is running. On this computer: open aidaemon-app.exe.");
        #[cfg(not(windows))]
        eprintln!("  AIDaemon is running. On this computer: open the AIDaemon app.");
        if !browser_setup {
            #[cfg(windows)]
            eprintln!("  For terminal setup, run `.\\aidaemon.exe setup` from the app folder.");
            #[cfg(not(windows))]
            eprintln!("  For terminal setup, run `aidaemon setup`.");
        }
    }
    if browser_setup {
        let config_path = commands_config_path.clone();
        let codes = aidaemon_client_gateway::first_run::FirstRunCodes::daemon(
            // Done once the chat step is finished or skipped (or the note
            // of it is gone).
            Arc::new(move || {
                crate::setup::progress::load(&config_path).is_none_or(|p| p.channel_done)
            }),
            Arc::new(|offer, link| {
                eprintln!();
                eprintln!("  From another device: open {link}");
                eprintln!("  Code: {}  (valid 10 minutes, one device)", offer.code);
                eprintln!();
            }),
        );
        tokio::spawn(gateway.clone().first_run_codes(codes));
    }
    if config.exposure.client_gateway.is_some() {
        start_exposed(gateway.clone()).await;
    }
    #[cfg(feature = "remote")]
    if config.client_gateway.remote.enabled {
        start_remote(&config.client_gateway, gateway.clone()).await;
    }
    crate::startup::eink::start(&config.client_gateway, gateway.clone());
    #[cfg(not(feature = "remote"))]
    if config.client_gateway.remote.enabled {
        tracing::info!(
            "Remote access over iroh is not in this build (feature `remote`); \
             the gateway is reached on loopback and through tunnels"
        );
    }
    tokio::spawn(async move {
        if let Err(error) = aidaemon_client_gateway::serve(gateway).await {
            tracing::error!(%error, "Client Gateway stopped");
        }
    });
    Ok(())
}

/// The loopback listener tunnels publish: the gateway as it is served off
/// this computer ([`aidaemon_client_gateway::exposed_router`]).
static EXPOSED: std::sync::OnceLock<std::net::SocketAddr> = std::sync::OnceLock::new();

/// Where a tunnel adapter should forward the Client Gateway to, once the
/// gateway is up. Never the loopback listener, where the local token works.
pub(crate) fn exposed_addr() -> Option<std::net::SocketAddr> {
    EXPOSED.get().copied()
}

/// Serve the gateway for tunnels on a loopback port of its own. A failure
/// leaves nothing to expose: tunnels stay down rather than publish the
/// listener the local token works on.
async fn start_exposed(gateway: Arc<ClientGateway>) {
    let listener = match tokio::net::TcpListener::bind(("127.0.0.1", 0)).await {
        Ok(listener) => listener,
        Err(error) => {
            tracing::warn!(%error, "Client Gateway not exposable: no tunnel listener");
            return;
        }
    };
    let Ok(addr) = listener.local_addr() else {
        return;
    };
    let _ = EXPOSED.set(addr);
    aidaemon_tools::local_sites::note_daemon_ports(&[addr.port()]);
    tracing::info!(%addr, "Client Gateway tunnel listener");
    tokio::spawn(async move {
        let app = aidaemon_client_gateway::exposed_router(gateway);
        if let Err(error) = axum::serve(listener, app).await {
            tracing::error!(%error, "Client Gateway tunnel listener stopped");
        }
    });
}

/// The daemon's iroh endpoint, while remote access is on.
#[cfg(feature = "remote")]
static REMOTE: std::sync::OnceLock<Arc<aidaemon_remote::RemoteListener>> =
    std::sync::OnceLock::new();

/// The relays `[client_gateway.remote] relays` names; none: the aidaemon
/// project's relays.
#[cfg(feature = "remote")]
fn remote_relays(config: &ClientGatewayConfig) -> anyhow::Result<aidaemon_remote::Relays> {
    if config.remote.relays.is_empty() {
        return Ok(aidaemon_remote::Relays::Aidaemon);
    }
    let urls = config
        .remote
        .relays
        .iter()
        .map(|url| {
            url.trim()
                .parse::<aidaemon_remote::RelayUrl>()
                .map_err(|e| anyhow::anyhow!("client_gateway.remote.relays: {url}: {e}"))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    Ok(aidaemon_remote::Relays::Custom(urls))
}

/// `[client_gateway.remote]`: the gateway over iroh, for the owner's apps
/// anywhere. The handshake admits only the endpoint keys of paired devices
/// (any key while a pairing is open: [`aidaemon_client_gateway::Pairing::admits`]);
/// behind it the peer guard opens pairing and sign-in to an admitted key
/// and the rest only with a token issued to that key. Pairing links carry
/// its address once it is online. A failure leaves the loopback gateway
/// serving.
#[cfg(feature = "remote")]
async fn start_remote(config: &ClientGatewayConfig, gateway: Arc<ClientGateway>) {
    let key_path = aidaemon_client_gateway::token::token_file(config).with_file_name("remote-key");
    let router =
        aidaemon_client_gateway::remote_router::<aidaemon_remote::RemotePeer>(gateway.clone());
    let started = async {
        // Unread, nobody but an open pairing would be admitted: stay off
        // rather than admit every key.
        gateway
            .pairing()
            .load_admission()
            .await
            .map_err(|error| anyhow::anyhow!("remote admission: {}", error.message))?;
        let key = aidaemon_remote::load_or_create_key(&key_path)?;
        let relays = remote_relays(config)?;
        gateway
            .pairing()
            .set_web_app(Some(config.remote.web_app.clone()));
        gateway
            .pairing()
            .set_vr_app(Some(config.remote.vr_app.clone()));
        let pairing = gateway.pairing().clone();
        let access = aidaemon_remote::Access::Only(Arc::new(move |peer| {
            pairing.admits(&aidaemon_remote::endpoint_hex(peer))
        }));
        let services = ssh_services(config, &gateway, &key_path)?;
        aidaemon_remote::RemoteListener::bind_with(key, &relays, access, router, services).await
    };
    let listener = match started.await {
        Ok(listener) => Arc::new(listener),
        Err(error) => {
            tracing::warn!(error = %format!("{error:#}"), "Remote access is off");
            return;
        }
    };
    tracing::info!(endpoint = %listener.id(), "Remote access listening (iroh)");
    let _ = REMOTE.set(listener.clone());
    // The address names the home relay, known once connected; follow it
    // when the endpoint moves to another.
    tokio::spawn(async move {
        listener.online().await;
        let mut shown: Option<String> = None;
        loop {
            let url = listener.url().to_string();
            if shown.as_deref() != Some(url.as_str()) {
                tracing::info!(%url, "Remote access address");
                gateway.pairing().set_remote_url(Some(url.clone()));
                shown = Some(url);
            }
            tokio::time::sleep(std::time::Duration::from_secs(60)).await;
        }
    });
}

/// `[client_gateway.remote.ssh]` as it is now: the services read it on
/// each new connection, and a session ends when its half is turned off.
/// The app's Settings change it at once ([`apply_ssh`]).
#[cfg(feature = "remote")]
static SSH: std::sync::LazyLock<
    tokio::sync::watch::Sender<aidaemon_client_gateway::SshAccessConfig>,
> = std::sync::LazyLock::new(|| tokio::sync::watch::channel(Default::default()).0);

/// The daemon's own SSH server, made (with its host key) the first time
/// the terminals are on.
#[cfg(feature = "remote")]
static SSH_SERVER: std::sync::Mutex<Option<Arc<aidaemon_client_gateway::ssh::SshServer>>> =
    std::sync::Mutex::new(None);

/// Where the terminals' host key is kept, once remote access started.
#[cfg(feature = "remote")]
static SSH_HOST_KEY: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();

#[cfg(feature = "remote")]
fn ssh_server() -> Result<Arc<aidaemon_client_gateway::ssh::SshServer>, String> {
    let mut slot = SSH_SERVER.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(server) = slot.as_ref() {
        return Ok(server.clone());
    }
    let path = SSH_HOST_KEY.get().ok_or("Remote access is not running")?;
    let server = Arc::new(
        aidaemon_client_gateway::ssh::SshServer::load_or_create(path)
            .map_err(|e| format!("{e:#}"))?,
    );
    tracing::info!(host_key = %server.host_key(), "SSH to the terminals: host key");
    *slot = Some(server.clone());
    Ok(server)
}

/// Take `ssh` as the SSH settings from now on: new connections follow it
/// and sessions on a half turned off end. An `sshd` that is not a loopback
/// address is refused and nothing changes.
#[cfg(feature = "remote")]
pub(crate) fn apply_ssh(ssh: aidaemon_client_gateway::SshAccessConfig) -> Result<(), String> {
    if ssh.system {
        ssh.sshd_addr().map_err(|e| e.to_string())?;
    }
    if ssh.terminals && SSH_HOST_KEY.get().is_some() {
        ssh_server()?;
    }
    let before = SSH.send_replace(ssh.clone());
    if (before.system, before.terminals) != (ssh.system, ssh.terminals) {
        tracing::info!(
            system = ssh.system,
            terminals = ssh.terminals,
            "SSH over remote access"
        );
    }
    Ok(())
}

/// Completes once `on` (a half of the SSH settings) reads off.
#[cfg(feature = "remote")]
async fn ssh_turned_off(on: fn(&aidaemon_client_gateway::SshAccessConfig) -> bool) {
    let mut settings = SSH.subscribe();
    let _ = settings.wait_for(|ssh| !on(ssh)).await;
}

/// SSH over remote access, each on its own protocol beside the gateway's.
/// Both are served always and follow [`SSH`] (off unless turned on), so
/// the app turns them on and off without a restart. Each lets in only a
/// paired device that may use a shell ([`aidaemon_client_gateway::ssh`]).
#[cfg(feature = "remote")]
fn ssh_services(
    config: &ClientGatewayConfig,
    gateway: &Arc<ClientGateway>,
    key_path: &std::path::Path,
) -> anyhow::Result<Vec<aidaemon_remote::StreamService>> {
    use aidaemon_client_gateway::ssh::tunnel;
    use aidaemon_remote::{SSH_ALPN, SSH_TERMINALS_ALPN, StreamService, endpoint_hex};
    let _ = SSH_HOST_KEY.set(key_path.with_file_name("ssh-host-key"));
    if let Err(why) = apply_ssh(config.remote.ssh.clone()) {
        tracing::warn!(%why, "SSH over remote access is off");
    }
    let tunnel_gateway = gateway.clone();
    let system = StreamService::new(SSH_ALPN, move |peer, stream| {
        let gateway = tunnel_gateway.clone();
        let now = SSH.borrow().clone();
        async move {
            let Some(sshd) = now.system.then(|| now.sshd_addr().ok()).flatten() else {
                tracing::debug!("SSH to sshd refused: it is off");
                return;
            };
            let off = ssh_turned_off(|ssh| ssh.system);
            tunnel(gateway, endpoint_hex(&peer), stream, sshd, off).await;
        }
    });
    let terminals_gateway = gateway.clone();
    let terminals = StreamService::new(SSH_TERMINALS_ALPN, move |peer, stream| {
        let gateway = terminals_gateway.clone();
        let on = SSH.borrow().terminals;
        async move {
            if !on {
                tracing::debug!("SSH to the terminals refused: it is off");
                return;
            }
            let server = match ssh_server() {
                Ok(server) => server,
                Err(why) => {
                    tracing::warn!(%why, "SSH to the terminals unavailable");
                    return;
                }
            };
            let off = ssh_turned_off(|ssh| ssh.terminals);
            server
                .serve(gateway, endpoint_hex(&peer), stream, off)
                .await;
        }
    });
    Ok(vec![system, terminals])
}

/// `/pair_device`, `/devices` and `/revoke_device <id>`: the owner's devices
/// for the Client Gateway, from any chat.
pub(crate) struct DeviceCommands;

impl DeviceCommands {
    /// The commands that change which devices may use the daemon (exact
    /// command words): a paired device may not run them through the
    /// gateway.
    pub(crate) fn changes_devices(cmd: &str) -> bool {
        matches!(cmd, "/pair_device" | "/revoke_device")
    }
}

const GATEWAY_OFF: &str = "The Client Gateway is off. Set `[client_gateway] enabled = true` in \
config.toml and restart to pair apps.";

#[async_trait]
impl aidaemon_channels::slash::SlashCommand for DeviceCommands {
    fn handles(&self, cmd: &str) -> bool {
        matches!(cmd, "/pair_device" | "/devices" | "/revoke_device")
    }

    fn commands(&self) -> Vec<aidaemon_channels::slash::CommandDef> {
        use aidaemon_channels::slash::{CommandCategory, CommandDef};
        vec![
            CommandDef {
                name: "pair_device",
                description: "Pair a phone or browser with the app",
                usage: None,
                category: CommandCategory::Core,
            },
            CommandDef {
                name: "devices",
                description: "List paired devices",
                usage: None,
                category: CommandCategory::Core,
            },
            CommandDef {
                name: "revoke_device",
                description: "Unpair a device",
                usage: Some("/revoke_device <id>"),
                category: CommandCategory::Core,
            },
        ]
    }

    async fn run(
        &self,
        cmd: &str,
        args: &str,
        call: &aidaemon_channels::slash::SlashCall<'_>,
    ) -> String {
        if call.user_role != UserRole::Owner {
            return "Only the owner can manage paired devices.".to_string();
        }
        let Some(gateway) = running() else {
            return GATEWAY_OFF.to_string();
        };
        let pairing = gateway.pairing();
        match cmd {
            "/pair_device" => match pairing.offer(Some(call.session_id.to_string())).await {
                Ok(offer) => {
                    // The web app's link pairs any browser already; the
                    // gateway's own page is offered only where another
                    // device can open it (not on loopback).
                    let browser = if offer.phone_link() == offer.page_link()
                        && !aidaemon_client_protocol::is_loopback_url(&gateway.public_url())
                    {
                        format!(
                            "To pair a browser instead, open {} in it.\n\n",
                            web_link(&gateway, &offer)
                        )
                    } else {
                        String::new()
                    };
                    format!(
                        "To pair your phone, open this link on it (it opens the AIDaemon \
                         app, or AIDaemon in the browser when the app is not installed): \
                         {}\n\n{browser}\
                         The code is **{}**, valid 10 minutes. I'll ask you here before the \
                         device can do anything.\n\n\
                         Daemon fingerprint: `{}`",
                        offer.phone_link(),
                        offer.code,
                        offer.fingerprint
                    )
                }
                Err(error) => format!("Could not start pairing: {}", error.message),
            },
            "/devices" => match pairing.devices().await {
                Ok(devices) if devices.iter().all(|d| d.revoked) => {
                    "No paired devices. Send /pair_device to pair one.".to_string()
                }
                Ok(devices) => devices_text(&devices),
                Err(error) => format!("Could not list devices: {}", error.message),
            },
            _ => {
                let id = args.trim();
                if id.is_empty() {
                    return "Usage: /revoke_device <device id> (see /devices)".to_string();
                }
                match pairing.revoke(id).await {
                    Ok(true) => format!("Revoked `{id}`: its sessions are closed."),
                    Ok(false) => format!("No active device `{id}`."),
                    Err(error) => format!("Could not revoke: {}", error.message),
                }
            }
        }
    }
}

/// The web client's address with the offer filled in.
pub(crate) fn web_link(
    gateway: &ClientGateway,
    offer: &aidaemon_client_protocol::PairingOffer,
) -> String {
    offer.web_link(&gateway.public_url(), gateway.web_app_path())
}

fn devices_text(devices: &[aidaemon_client_protocol::DeviceInfo]) -> String {
    let mut text = "Paired devices:".to_string();
    for device in devices.iter().filter(|d| !d.revoked) {
        let scopes: Vec<String> = device
            .scopes
            .iter()
            .map(|s| format!("{s:?}").to_lowercase())
            .collect();
        text.push_str(&format!(
            "\n• {} ({:?}) `{}`: {}",
            device.name,
            device.kind,
            device.device_id,
            scopes.join(", ")
        ));
        if let Some(ceiling) = device.risk_ceiling {
            text.push_str(&format!(", approves up to {ceiling:?} risk"));
        }
    }
    text.push_str("\n\nRevoke one with /revoke_device <id>.");
    text
}

#[cfg(test)]
mod tests {
    use super::{
        ClientGatewayConfig, browser_setup_available, is_hidden_history_message, outcome_words,
        run_outcome, session_ends, shown_output, shown_result, snippet, tool_calls,
    };
    use aidaemon_tools::shown::CALL_OUTPUT_CHARS;

    #[tokio::test]
    async fn reply_metadata_uses_the_same_session_and_task_even_without_a_model() {
        let pool = sqlx::SqlitePool::connect("sqlite::memory:").await.unwrap();
        sqlx::query("CREATE TABLE events (id INTEGER PRIMARY KEY, session_id TEXT, task_id TEXT, event_type TEXT, data TEXT)").execute(&pool).await.unwrap();
        sqlx::query(
            r#"INSERT INTO events VALUES
            (1, 's', 'a', 'assistant_response', '{"message_id":"m"}'),
            (2, 's', 'a', 'task_end', '{"outcome":"partial"}'),
            (3, 'other', 'a', 'task_end', '{"outcome":"succeeded"}'),
            (4, 's', 'b', 'task_end', '{"outcome":"failed"}')"#,
        )
        .execute(&pool)
        .await
        .unwrap();
        let replies = super::reply_metadata(&pool, "s", &["m"]).await;
        assert_eq!(
            replies["m"],
            (None, Some(aidaemon_client_protocol::WorkOutcome::Partial))
        );
    }

    #[test]
    fn browser_setup_requires_an_installed_web_app() {
        assert!(!browser_setup_available(&ClientGatewayConfig::default()));

        let dir = tempfile::tempdir().unwrap();
        let config = ClientGatewayConfig {
            app_dir: Some(dir.path().to_str().unwrap().to_owned()),
            ..Default::default()
        };
        assert!(!browser_setup_available(&config));

        std::fs::write(dir.path().join("index.html"), "<!doctype html>").unwrap();
        assert!(browser_setup_available(&config));
    }
    /// A run the scheduler skipped reaches the app as `missed`, never as
    /// `failed`; a status this build does not know stays `unknown`.
    #[test]
    fn a_missed_run_reaches_the_app_as_missed_not_failed() {
        use aidaemon_client_protocol::RunOutcome;
        assert_eq!(
            run_outcome(aidaemon_work::goals::GOAL_RUN_MISSED),
            RunOutcome::Missed
        );
        assert_eq!(
            run_outcome(aidaemon_work::goals::GOAL_RUN_INTERRUPTED),
            RunOutcome::Interrupted
        );
        assert_eq!(run_outcome("failed"), RunOutcome::Failed);
        assert_eq!(run_outcome("completed"), RunOutcome::Done);
        assert_eq!(run_outcome("pending"), RunOutcome::Running);
        assert_eq!(run_outcome("something_new"), RunOutcome::Unknown);
    }

    #[tokio::test]
    async fn the_conversation_list_reads_each_session_s_first_and_latest_message() {
        let pool = sqlx::SqlitePool::connect("sqlite::memory:").await.unwrap();
        aidaemon_events::schema::migrate_events(&pool)
            .await
            .unwrap();
        for (session, kind, text, at) in [
            (
                "app:1",
                "user_message",
                "Plan the trip",
                "2026-01-01 10:00:00",
            ),
            (
                "app:1",
                "assistant_response",
                "Here is a plan",
                "2026-01-01 10:01:00",
            ),
            ("app:1", "user_message", "Add a day", "2026-01-01 10:02:00"),
            (
                "telegram:2",
                "user_message",
                "Fix the footer",
                "2026-01-02 09:00:00",
            ),
        ] {
            sqlx::query(
                "INSERT INTO events (session_id, event_type, data, created_at) VALUES (?, ?, ?, ?)",
            )
            .bind(session)
            .bind(kind)
            .bind(serde_json::json!({ "content": text }).to_string())
            .bind(at)
            .execute(&pool)
            .await
            .unwrap();
        }
        let ends = session_ends(&pool).await;
        assert_eq!(ends.first["app:1"], "Plan the trip");
        assert_eq!(ends.latest["app:1"], "Add a day");
        assert_eq!(ends.last["app:1"], "2026-01-01 10:02:00");
        assert_eq!(ends.first["telegram:2"], "Fix the footer");
    }

    #[test]
    fn a_status_code_outcome_reads_as_words() {
        assert_eq!(
            outcome_words("mandate_act_satisfied").as_deref(),
            Some("Mandate act satisfied")
        );
        assert_eq!(
            outcome_words("Sent the digest.").as_deref(),
            Some("Sent the digest.")
        );
        assert_eq!(outcome_words("  "), None);
    }

    #[test]
    fn tool_calls_read_both_stored_shapes() {
        let names = |json: &str| -> Vec<String> {
            tool_calls(json, |_, _| None)
                .into_iter()
                .map(|c| c.info.name)
                .collect()
        };
        let flat =
            r#"[{"id":"1","name":"read_file","arguments":{}},{"id":"2","name":"web_search"}]"#;
        assert_eq!(names(flat), ["read_file", "web_search"]);
        let nested =
            r#"[{"id":"1","function":{"name":"terminal","arguments":"{\"command\":\"ls\"}"}}]"#;
        let calls = tool_calls(nested, |_, _| None);
        assert_eq!(calls[0].info.name, "terminal");
        assert_eq!(calls[0].id, "1");
        assert!(
            calls[0].info.input.contains("\"command\": \"ls\""),
            "{}",
            calls[0].info.input
        );
        assert!(tool_calls(flat, |_, _| None)[0].info.input.is_empty());
        assert!(tool_calls("not json", |_, _| None).is_empty());
        // The kind comes from the tool, given the arguments it reads.
        let kinds = tool_calls(nested, |name, arguments| {
            (name == "terminal" && arguments == r#"{"command":"ls"}"#)
                .then_some(aidaemon_client_protocol::ToolKind::Run)
        });
        assert_eq!(
            kinds[0].info.kind,
            Some(aidaemon_client_protocol::ToolKind::Run)
        );
    }

    #[test]
    fn a_call_shows_its_data_without_the_frame_and_trimmed() {
        let framed = aidaemon_policies::wrap_untrusted("web_fetch", "Synthetic page body");
        assert_eq!(shown_output(&framed), "Synthetic page body");
        let long = "x".repeat(CALL_OUTPUT_CHARS * 2);
        let shown = shown_output(&long);
        assert!(
            shown.chars().count() < CALL_OUTPUT_CHARS + 40,
            "{}",
            shown.len()
        );
        assert!(shown.ends_with("(truncated)"));
    }

    /// A background launch's stored result, read back from history, shows
    /// its launch line: the frame, the appended system notice and the
    /// model's instruction to check on the run stay out.
    #[test]
    fn a_background_launch_shows_its_launch_line_from_history() {
        let launch =
            aidaemon_runtime::background_run::started_in_background("synthetic coding agent");
        let mut stored = crate::traits::Message::new_runtime("m1", "app:s1", "tool");
        // As history rebuilds it: the receipt line for the model comes first.
        stored.content = Some(format!(
            "[Tool receipt v7: stage=Dispatched; outcome=backgrounded; dispatched=true; \
             background_started=true; detached=false; exit_code=none; bytes_returned=228; \
             denial=none; result_id=sha256:synthetic; source=tool_output; model_view=complete; \
             durable_view=complete; requested_range=not_applicable; \
             returned_range=not_applicable]\n\
             {}\n\n[SYSTEM] A background task is now running. Do NOT call additional tools.",
            aidaemon_policies::wrap_untrusted(
                "cli_agent",
                &format!(
                    "{launch}\nCLI agent 'synthetic' started in background (task_id=abc1). \
                     Use action=\"check\" with task_id=\"abc1\" to see output when done."
                ),
            )
        ));
        assert_eq!(shown_result(&stored), launch);
    }

    #[test]
    fn snippet_centres_on_the_first_match_and_marks_cuts() {
        let text = format!(
            "{} the synthetic weekly summary {}",
            "lead ".repeat(40),
            "tail ".repeat(40)
        );
        let words = vec!["weekly".to_string()];
        let s = snippet(&text, &words);
        assert!(s.starts_with('…') && s.ends_with('…'), "{s}");
        assert!(s.contains("synthetic weekly summary"), "{s}");
        assert_eq!(snippet("Short ünïcode note", &words), "Short ünïcode note");
        assert_eq!(
            snippet(
                "Quito is **17.8°C** now. [Source: Open-Meteo](https://h.example.invalid/x?a=1)",
                &["quito".into()]
            ),
            "Quito is 17.8°C now. Source: Open-Meteo"
        );
    }

    #[test]
    fn internal_and_legacy_wrapped_cli_continuity_messages_stay_out_of_history() {
        let mut annotated = crate::traits::Message::new_runtime("m1", "app:s1", "assistant");
        annotated.content = Some("Internal note".to_string());
        annotated.annotations = vec![crate::traits::MessageAnnotation::InternalContinuation];
        assert!(is_hidden_history_message(&annotated));

        let mut legacy_cli = crate::traits::Message::new_runtime("m2", "app:s1", "assistant");
        legacy_cli.content = Some(aidaemon_policies::wrap_untrusted(
            "cli_agent",
            "Background CLI task completed.\nResult:\n```rust\nconst X: usize = 1;\n```\nAfter code.",
        ));
        assert!(is_hidden_history_message(&legacy_cli));

        let mut visible = crate::traits::Message::new_runtime("m3", "app:s1", "assistant");
        visible.content = Some("Finished reviewing the synthetic module.".to_string());
        assert!(!is_hidden_history_message(&visible));
        // A run's result: its row and thread show it, not the chat.
        let mut run_result = crate::traits::Message::new_runtime("m4", "app:s1", "assistant");
        run_result.content = Some("Synthetic Coder's result (run cli-agent-1, completed):".into());
        run_result.annotations = vec![crate::traits::MessageAnnotation::AgentRunResult {
            run: "cli-agent-1".into(),
            agent: Some("Synthetic Coder".into()),
            outcome: aidaemon_events::conversation::AgentRunOutcome::Succeeded,
        }];
        assert!(is_hidden_history_message(&run_result));
    }
}

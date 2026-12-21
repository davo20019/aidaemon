//! A real Client Gateway on a scripted agent, for trying the web client and
//! the TUI by hand or from a browser test, with synthetic data only.
//!
//! `cargo run -p aidaemon-client-gateway --example demo_gateway [-- PORT]`
//!
//! It prints a pairing link (approved by itself) and a local token file for
//! the TUI. The agent answers "Done: ..." and streams a status first; a
//! message with "approve" asks for an approval and waits; "what's waiting"
//! moves the sender's view to the oldest waiting approval; "open the plan"
//! opens the synthetic plan session (both through the agent-driven view);
//! "markdown" answers with a longer formatted reply.

use std::sync::{Arc, OnceLock};
use std::time::Duration;

use aidaemon_channels::hub::{ApprovalRequest, ChannelHub, SessionChannelStore};
use aidaemon_channels::ports::{
    AgentIngress, AgentResponseEnvelope, ChannelAgentRuntime, InboundMessageRequest,
};
use aidaemon_channels::turns::{TurnDeps, TurnWatch};
use aidaemon_client_gateway::{ClientGateway, ClientGatewayConfig, ClientHost, GatewayDeps};
use aidaemon_client_protocol::{
    AgentEffortOption, AgentMode, AgentModelOption, AgentReadiness, AgentSignIn, Billing,
    CheckedKey, CodingAgent, ConnectedProvider, CredentialState, FileChange, FileStatus,
    HistoryMessage, MemoryItem, ProjectSummary, ProviderChoice, ProviderOption, ProviderUsage,
    RepoChanges, SearchHit, SessionChanges, SessionSummary, Settings, SettingsChange, SignIn,
    SlashCommand, UsageWindow, ViewAction,
};
use aidaemon_store_sqlite::SqliteClientEventLog;
use aidaemon_tools::command_risk::{PermissionMode, RiskLevel};
use aidaemon_tools::semantics::{ApprovalKind, ApprovalResponse};
use aidaemon_tools::status::StatusUpdate;
use async_trait::async_trait;
use tokio::sync::{mpsc, oneshot};

/// The newer version the demo daemon says is out.
const DEMO_NEWER_VERSION: &str = "99.0.0";

static GATEWAY: OnceLock<Arc<ClientGateway>> = OnceLock::new();

struct Agent {
    approvals: mpsc::Sender<ApprovalRequest>,
}

#[async_trait]
impl AgentIngress for Agent {
    async fn handle_inbound_message(
        &self,
        request: InboundMessageRequest,
    ) -> anyhow::Result<AgentResponseEnvelope> {
        let text = request.user_text.to_lowercase();
        if let Some(status) = request.status_tx.as_ref() {
            let _ = status
                .send(StatusUpdate::tool_start(
                    "terminal",
                    "reading the synthetic notes",
                    aidaemon_core::card::ActivityKind::Read,
                ))
                .await;
            // "slow" keeps it working a while, to watch a working row.
            let pause = if text.contains("slow") { 30_000 } else { 600 };
            tokio::time::sleep(Duration::from_millis(pause)).await;
        }
        let gateway = GATEWAY.get().cloned();
        let reply = if text.contains("approve") {
            let (response_tx, response_rx) = oneshot::channel();
            self.approvals
                .send(ApprovalRequest {
                    command: "report --publish --to h.example.invalid".into(),
                    session_id: request.session_id.clone(),
                    risk_level: RiskLevel::High,
                    warnings: vec!["Sends the synthetic report outside this computer.".into()],
                    permission_mode: PermissionMode::Default,
                    response_tx,
                    kind: ApprovalKind::Command,
                    card: None,
                    expires_at_ms: None,
                })
                .await?;
            match response_rx.await {
                Ok(ApprovalResponse::Deny) => "Not published.".to_string(),
                Ok(ApprovalResponse::AllowOnce) => "Published the synthetic report.".to_string(),
                Ok(_) => {
                    "Published the synthetic report. Publishing reports is allowed from now on."
                        .to_string()
                }
                Err(_) => "No answer.".to_string(),
            }
        } else if text.contains("waiting") {
            let gateway = gateway.expect("started");
            let (_, snapshot) = gateway.snapshot().await;
            match snapshot.pending_approvals.first() {
                Some(approval) => {
                    let moved = gateway.views().show(
                        &request.session_id,
                        ViewAction::ShowApproval {
                            approval_id: approval.id.clone(),
                        },
                        "You asked what is waiting",
                    );
                    format!("One approval is waiting: {} ({moved:?})", approval.summary)
                }
                None => "Nothing is waiting.".to_string(),
            }
        } else if text.contains("open the plan") {
            let moved = GATEWAY.get().expect("started").views().show(
                &request.session_id,
                ViewAction::OpenSession {
                    session_id: "app:plan".into(),
                },
                "You asked for the plan",
            );
            format!("Opened the plan ({moved:?}).")
        } else if text.contains("markdown") {
            "## Plan for Acme Corp\n\nBuilt `intervals` in `~/projects/acme-eval/cache-test` with `merge_overlapping` and a `pytest-asyncio` check. Three things this week:\n\n1. **Review** the synthetic report with Jordan Lee.\n2. Ship the demo build to `staging`.\n3. Draft the follow-up for Alice Rivera.\n\nThe build command:\n\n```sh\ncargo build --release --features browser\n```\n\n> The demo needs the staging key; it is not in the repo.\n\nDone by **Friday**, if the report lands on Tuesday.".to_string()
        } else {
            format!("Done: {}", request.user_text)
        };
        Ok(AgentResponseEnvelope {
            response_id: "r".into(),
            task_id: "t".into(),
            turn_id: None,
            text: reply,
            referenced_receipts: Vec::new(),
            disposition: Default::default(),
            model: None,
        })
    }
}

#[async_trait]
impl ChannelAgentRuntime for Agent {
    async fn terminalize_supervised_task(
        &self,
        _: &str,
        _: aidaemon_events::TaskStatus,
        _: String,
    ) -> anyhow::Result<Option<String>> {
        Ok(None)
    }
    async fn cancel_active_finite_work_for_session(&self, _: &str) -> Vec<String> {
        Vec::new()
    }
    async fn current_model(&self) -> String {
        "scripted".into()
    }
    async fn context_debug_settings(
        &self,
        _: &str,
        _: &str,
    ) -> (bool, usize, usize, usize, Option<i64>) {
        (false, 0, 0, 0, None)
    }
    async fn set_model(&self, _: String) {}
    async fn list_models(&self) -> anyhow::Result<Vec<String>> {
        Ok(Vec::new())
    }
    async fn clear_model_override(&self) {}
    async fn clear_session_context(&self, _: &str) -> anyhow::Result<()> {
        Ok(())
    }
    async fn clear_session(&self, _: &str) -> anyhow::Result<()> {
        Ok(())
    }
}

struct NoSessions;
impl SessionChannelStore for NoSessions {}

struct Host;

/// Names and archive flags the owner set, by session id.
type Marks = std::sync::Mutex<std::collections::HashMap<String, (Option<String>, bool)>>;

fn marks() -> &'static Marks {
    static MARKS: OnceLock<Marks> = OnceLock::new();
    MARKS.get_or_init(Default::default)
}

/// First-run setup, tried with `AIDAEMON_DEMO_SETUP=1` (a model is found
/// here) or `=none` (none is): `None` once it is done.
fn demo_setup() -> &'static std::sync::Mutex<Option<aidaemon_client_protocol::SetupState>> {
    use aidaemon_client_protocol::SetupState;
    static SETUP: OnceLock<std::sync::Mutex<Option<SetupState>>> = OnceLock::new();
    SETUP.get_or_init(|| {
        let mode = std::env::var("AIDAEMON_DEMO_SETUP").unwrap_or_default();
        std::sync::Mutex::new((!mode.is_empty()).then(|| demo_model_step(mode != "none")))
    })
}

/// No model connected, tried with `AIDAEMON_DEMO_NO_MODEL=1` (protocol
/// 1.68): the daemon starts with none, a send that needs one is refused,
/// coding agents still answer, and the connect panel's steps connect one.
fn no_model_mode() -> bool {
    std::env::var("AIDAEMON_DEMO_NO_MODEL").is_ok_and(|v| !v.is_empty() && v != "0")
}

/// `AIDAEMON_DEMO_NO_MODEL=empty`: no model, and no conversations or
/// projects yet, so the first screen's three choices show.
fn empty_mode() -> bool {
    std::env::var("AIDAEMON_DEMO_NO_MODEL").is_ok_and(|v| v == "empty")
}

/// Whether the demo has a model now.
fn model_connected() -> &'static std::sync::atomic::AtomicBool {
    static CONNECTED: OnceLock<std::sync::atomic::AtomicBool> = OnceLock::new();
    CONNECTED.get_or_init(|| std::sync::atomic::AtomicBool::new(!no_model_mode()))
}

/// The connect panel's model step (no-model mode).
fn demo_model_setup() -> &'static std::sync::Mutex<aidaemon_client_protocol::SetupState> {
    static STEP: OnceLock<std::sync::Mutex<aidaemon_client_protocol::SetupState>> = OnceLock::new();
    STEP.get_or_init(|| std::sync::Mutex::new(demo_model_step(true)))
}

/// Each conversation's model setting, as the daemon keeps it.
fn demo_session_models() -> &'static std::sync::Mutex<
    std::collections::HashMap<String, aidaemon_client_protocol::SessionModel>,
> {
    static MODELS: OnceLock<
        std::sync::Mutex<std::collections::HashMap<String, aidaemon_client_protocol::SessionModel>>,
    > = OnceLock::new();
    MODELS.get_or_init(Default::default)
}

/// The model step: every provider and, with `found`, a model found here.
fn demo_model_step(found: bool) -> aidaemon_client_protocol::SetupState {
    use aidaemon_client_protocol::{Billing, FoundModel, ProviderOption, SetupState, SetupStep};
    {
        let provider = |preset: &str, name: &str, billing, needs_key| ProviderOption {
            preset: preset.into(),
            name: name.into(),
            billing,
            needs_key,
            key_url: String::new(),
            needs_base_url: false,
            model: String::new(),
        };
        SetupState {
            step: SetupStep::Model,
            found: if !found {
                Vec::new()
            } else {
                vec![FoundModel {
                    preset: "openai_chatgpt".into(),
                    name: "OpenAI (ChatGPT subscription) · gpt-synthetic".into(),
                    source: "ChatGPT sign-in on this computer".into(),
                    billing: Billing::Plan,
                    works: true,
                    detail: String::new(),
                }]
            },
            providers: vec![
                provider(
                    "openai_chatgpt",
                    "OpenAI (ChatGPT subscription)",
                    Billing::Plan,
                    false,
                ),
                provider("anthropic_native", "Anthropic", Billing::PerToken, true),
                provider("openai", "OpenAI", Billing::PerToken, true),
                provider("google_ai_studio", "Google Gemini", Billing::PerToken, true),
                provider("openrouter", "OpenRouter", Billing::PerToken, true),
                provider("xai", "xAI (Grok)", Billing::PerToken, true),
                provider("deepseek", "DeepSeek", Billing::PerToken, true),
                provider("moonshot", "Moonshot AI (Kimi)", Billing::PerToken, true),
                provider("minimax", "MiniMax", Billing::PerToken, true),
                provider(
                    "cloudflare_gateway",
                    "Cloudflare AI Gateway",
                    Billing::PerToken,
                    true,
                ),
                provider("ollama", "Ollama (local)", Billing::Local, false),
                provider("llamacpp", "llama.cpp (local)", Billing::Local, false),
            ],
            ..SetupState::default()
        }
    }
}

fn demo_channel_step() -> aidaemon_client_protocol::SetupState {
    use aidaemon_client_protocol::{ChannelOption, SetupState, SetupStep};
    let chat = |platform: &str, name: &str, needs_app_token| ChannelOption {
        platform: platform.into(),
        name: name.into(),
        help_url: "https://example.invalid/make-a-bot".into(),
        needs_app_token,
    };
    SetupState {
        step: SetupStep::Channel,
        model: Some("OpenAI (ChatGPT subscription) · gpt-synthetic".into()),
        channels: vec![
            chat("telegram", "Telegram", false),
            chat("slack", "Slack", true),
            chat("discord", "Discord", false),
        ],
        ..SetupState::default()
    }
}

#[async_trait]
impl ClientHost for Host {
    /// A voice model at `AIDAEMON_DEMO_VOICE_ENDPOINT` (a stand-in for
    /// Gemini's API, as the VR room's tests run one), with a synthetic key.
    fn voice(&self) -> Option<aidaemon_client_gateway::voice::VoiceConfig> {
        let endpoint = std::env::var("AIDAEMON_DEMO_VOICE_ENDPOINT").ok()?;
        Some(aidaemon_client_gateway::voice::VoiceConfig {
            api_key: "synthetic-demo-key".into(),
            model: "synthetic-live".into(),
            voice: None,
            endpoint,
        })
    }

    fn model_connected(&self) -> bool {
        model_connected().load(std::sync::atomic::Ordering::SeqCst)
    }

    async fn model_setup_step(
        &self,
        action: aidaemon_client_protocol::SetupAction,
    ) -> Result<aidaemon_client_protocol::SetupState, String> {
        use aidaemon_client_protocol::{SetupAction, SetupState, SetupStep};
        let model = "OpenAI (ChatGPT subscription) · gpt-synthetic";
        match action {
            SetupAction::Detect => Ok(demo_model_setup().lock().unwrap().clone()),
            // A key or a local server "checks out": its models to pick from.
            SetupAction::CheckKey { provider, .. } => {
                let mut state = demo_model_setup().lock().unwrap();
                state.checked = Some(aidaemon_client_protocol::CheckedKey {
                    preset: provider.preset,
                    models: vec!["synthetic-small:4b".into(), "synthetic-large:70b".into()],
                    suggested: Some("synthetic-large:70b".into()),
                });
                Ok(state.clone())
            }
            // It passes its test and applies at once, as the daemon's does.
            SetupAction::UseFound { .. } | SetupAction::ConnectModel { .. } => {
                model_connected().store(true, std::sync::atomic::Ordering::SeqCst);
                if let Some(gateway) = GATEWAY.get() {
                    gateway.model_connection_changed(true);
                }
                *demo_model_setup().lock().unwrap() = demo_model_step(true);
                Ok(SetupState {
                    step: SetupStep::Done,
                    model: Some(model.into()),
                    ..SetupState::default()
                })
            }
            SetupAction::ConnectChannel { .. } | SetupAction::SkipChannel | SetupAction::Finish => {
                Err("Connecting a chat is part of setup, not of connecting a model".into())
            }
            _ => Err("The demo signs in nowhere: use the model found, or a key".into()),
        }
    }

    async fn model_options(&self) -> anyhow::Result<aidaemon_client_protocol::ModelOptions> {
        use aidaemon_client_protocol::{AgentOption, Billing, ModelOption, ModelProvider};
        if !no_model_mode() {
            return Ok(Default::default());
        }
        let agent = |id: &str, name: &str, mark: &str| AgentOption {
            id: id.into(),
            name: name.into(),
            mark: Some(mark.into()),
            out_of_usage: None,
        };
        let providers = if self.model_connected() {
            vec![ModelProvider {
                id: "main".into(),
                name: "ChatGPT".into(),
                billing: Billing::Plan,
                models: vec![ModelOption {
                    id: "gpt-synthetic".into(),
                    efforts: Vec::new(),
                }],
            }]
        } else {
            Vec::new()
        };
        Ok(aidaemon_client_protocol::ModelOptions {
            providers,
            agents: vec![
                agent("claude", "Claude Code", "anthropic"),
                agent("codex", "Codex", "openai"),
            ],
        })
    }

    async fn session_model(
        &self,
        session_id: &str,
    ) -> anyhow::Result<aidaemon_client_protocol::SessionModel> {
        Ok(demo_session_models()
            .lock()
            .unwrap()
            .get(session_id)
            .cloned()
            .unwrap_or_else(|| aidaemon_client_protocol::SessionModel {
                session_id: session_id.into(),
                // The team demo talks to its coding agent directly.
                model: if session_id == "app:team" {
                    aidaemon_client_protocol::ModelChoice::Agent {
                        agent: "claude".into(),
                    }
                } else {
                    Default::default()
                },
                ..Default::default()
            }))
    }

    async fn past_runs(
        &self,
        session_id: &str,
    ) -> anyhow::Result<Vec<aidaemon_client_protocol::RunSummary>> {
        Ok(if session_id == "app:team" {
            team_demo::runs()
        } else {
            Vec::new()
        })
    }

    async fn board(&self, session_id: &str) -> anyhow::Result<aidaemon_client_gateway::Board> {
        Ok(if session_id == "app:team" {
            team_demo::board()
        } else {
            Default::default()
        })
    }

    async fn set_session_model(
        &self,
        session_id: &str,
        model: Option<aidaemon_client_protocol::ModelChoice>,
        effort: Option<aidaemon_client_protocol::Effort>,
    ) -> Result<aidaemon_client_protocol::SessionModel, String> {
        let mut models = demo_session_models().lock().unwrap();
        let entry = models.entry(session_id.to_string()).or_insert_with(|| {
            aidaemon_client_protocol::SessionModel {
                session_id: session_id.into(),
                ..Default::default()
            }
        });
        if let Some(model) = model {
            entry.model = model;
        }
        if let Some(effort) = effort {
            entry.effort = effort;
        }
        Ok(entry.clone())
    }

    async fn set_session_project(&self, _: &str, _: Option<&str>) -> Result<(), String> {
        Ok(())
    }

    async fn setup(&self) -> Option<aidaemon_client_protocol::SetupState> {
        demo_setup().lock().unwrap().clone()
    }
    async fn setup_step(
        &self,
        action: aidaemon_client_protocol::SetupAction,
    ) -> Result<aidaemon_client_protocol::SetupState, String> {
        use aidaemon_client_protocol::{SetupAction, SetupState, SetupStep};
        let next = match action {
            SetupAction::UseFound { .. } | SetupAction::ConnectModel { .. } => {
                // The daemon would restart with the model; then the chat step.
                tokio::spawn(async {
                    tokio::time::sleep(Duration::from_millis(1500)).await;
                    *demo_setup().lock().unwrap() = Some(demo_channel_step());
                    if let Some(gateway) = GATEWAY.get() {
                        gateway.setup_updated(demo_channel_step());
                    }
                });
                SetupState {
                    step: SetupStep::Starting,
                    model: Some("OpenAI (ChatGPT subscription) · gpt-synthetic".into()),
                    ..SetupState::default()
                }
            }
            // A key or a local server "checks out": its models to pick from.
            SetupAction::CheckKey { provider, .. } => {
                let mut state = demo_setup()
                    .lock()
                    .unwrap()
                    .clone()
                    .ok_or("The demo is already set up")?;
                state.checked = Some(aidaemon_client_protocol::CheckedKey {
                    preset: provider.preset,
                    models: vec!["synthetic-small:4b".into(), "synthetic-large:70b".into()],
                    suggested: Some("synthetic-large:70b".into()),
                });
                state
            }
            SetupAction::Detect => demo_channel_step(),
            SetupAction::SkipChannel | SetupAction::Finish => {
                static GREETED: std::sync::atomic::AtomicBool =
                    std::sync::atomic::AtomicBool::new(false);
                demo_setup().lock().unwrap().take();
                if !GREETED.swap(true, std::sync::atomic::Ordering::Relaxed)
                    && let Some(gateway) = GATEWAY.get()
                {
                    gateway
                        .post_greeting(
                            &aidaemon_client_gateway::new_app_session_id(),
                            "Welcome",
                            "Hi, I'm AIDaemon. I research, write, organize files, run commands \
                             and keep an eye on things for you on a schedule. I run on this \
                             computer. While it sleeps, I'm offline.\n\nI read and look things \
                             up on my own. Before anything that sends, posts, deletes or spends, \
                             I ask you first.\n\nTry one of these, or ask for anything.",
                            vec![
                                "Look through my Downloads folder and suggest what to clean up"
                                    .into(),
                                "Find today's three biggest tech stories and summarize each in \
                                 two lines"
                                    .into(),
                                "Every weekday at 8, send me a short summary of news on a topic \
                                 I pick"
                                    .into(),
                            ],
                        )
                        .await;
                }
                return Ok(SetupState {
                    step: SetupStep::Done,
                    ..SetupState::default()
                });
            }
            _ => return Err("The demo connects no chat bots".into()),
        };
        Ok(next)
    }
    async fn rename_session(&self, id: &str, title: Option<&str>) -> Result<(), String> {
        marks().lock().unwrap().entry(id.into()).or_default().0 = title.map(str::to_owned);
        Ok(())
    }
    async fn archive_session(&self, id: &str, archived: bool) -> Result<(), String> {
        marks().lock().unwrap().entry(id.into()).or_default().1 = archived;
        Ok(())
    }
    async fn sessions(&self) -> anyhow::Result<Vec<SessionSummary>> {
        if empty_mode() {
            return Ok(Vec::new());
        }
        let marks = marks().lock().unwrap().clone();
        let marked = move |mut s: SessionSummary| {
            if let Some((title, archived)) = marks.get(&s.id) {
                if title.is_some() {
                    s.title = title.clone();
                }
                s.archived = *archived;
            }
            s
        };
        Ok([
            SessionSummary {
                archived: false,
                agent: None,
                // Three agents worked in the team conversation.
                run_agents: [
                    ("Claude Code", "anthropic"),
                    ("Codex", "openai_chatgpt"),
                    ("Antigravity CLI", "gemini"),
                ]
                .into_iter()
                .map(|(name, mark)| aidaemon_client_protocol::RunAgent {
                    name: name.into(),
                    mark: Some(mark.into()),
                })
                .collect(),
                id: "app:team".into(),
                channel: "app".into(),
                title: Some("Review the synthetic memory backend".into()),
                last_activity_ms: Some(now_ms() - 60_000),
                writable: true,
                project_id: Some("project-acme".into()),
                group: false,
            },
            SessionSummary {
                archived: false,
                agent: None,
                run_agents: Vec::new(),
                id: "app:plan".into(),
                channel: "app".into(),
                title: Some("Plan for Acme Corp".into()),
                last_activity_ms: Some(now_ms() - 3_600_000),
                writable: true,
                project_id: None,
                group: false,
            },
            SessionSummary {
                archived: false,
                agent: None,
                run_agents: Vec::new(),
                id: "telegram:synthetic-user-1".into(),
                channel: "telegram:synthetic_coding_bot".into(),
                title: Some("Fix the contact form".into()),
                last_activity_ms: Some(now_ms() - 26 * 3_600_000),
                writable: true,
                project_id: Some("project-acme".into()),
                group: false,
            },
            SessionSummary {
                archived: false,
                agent: None,
                run_agents: Vec::new(),
                id: "telegram:synthetic-group-1".into(),
                channel: "telegram:synthetic_coding_bot".into(),
                title: Some("Release notes for the team".into()),
                last_activity_ms: Some(now_ms() - 30 * 3_600_000),
                writable: true,
                project_id: None,
                group: true,
            },
        ]
        .into_iter()
        // A busy day and older days, so the sidebar's long lists show.
        .chain((1..=12).map(|n| SessionSummary {
            archived: false,
            agent: None,
            run_agents: Vec::new(),
            id: format!("app:busy-{n}"),
            channel: "app".into(),
            title: Some(format!("Synthetic task {n} for Acme Corp")),
            last_activity_ms: Some(now_ms() - n * 240_000),
            writable: true,
            project_id: None,
            group: false,
        }))
        .chain((3..=8).map(|days| SessionSummary {
            archived: false,
            agent: None,
            run_agents: Vec::new(),
            id: format!("app:older-{days}"),
            channel: "app".into(),
            title: Some(format!("Notes from {days} days ago")),
            last_activity_ms: Some(now_ms() - days * 86_400_000),
            writable: true,
            project_id: None,
            group: false,
        }))
        .map(marked)
        .collect())
    }
    async fn automations(
        &self,
    ) -> anyhow::Result<Vec<aidaemon_client_protocol::AutomationSummary>> {
        use aidaemon_client_protocol::{AutomationKind, AutomationSummary};
        Ok(vec![
            AutomationSummary {
                session_id: None,
                id: "goal-digest".into(),
                kind: AutomationKind::Scheduled,
                name: Some("Inbox digest".into()),
                what: "Summarize the synthetic inbox and send the highlights".into(),
                how_often: "Every weekday at 9:00 AM ET".into(),
                status: "active".into(),
                next_run_ms: Some(now_ms() + 5 * 3_600_000),
                recent_runs: Vec::new(),
                details: vec!["Can do: Read only – makes no changes".into()],
                edit: Some(aidaemon_client_protocol::AutomationEdit {
                    when: "every weekday at 9am".into(),
                    instructions: Some(
                        "Summarize the synthetic inbox and send the highlights".into(),
                    ),
                    notify: Some(aidaemon_client_protocol::AutomationNotify::EveryRun),
                }),
            },
            AutomationSummary {
                session_id: None,
                id: "mandate-status".into(),
                kind: AutomationKind::Watching,
                name: Some("Status watch".into()),
                what: "Watch the synthetic status page and tell me when it changes".into(),
                how_often: "Every hour".into(),
                status: "paused".into(),
                next_run_ms: None,
                recent_runs: Vec::new(),
                details: Vec::new(),
                edit: None,
            },
            AutomationSummary {
                session_id: None,
                id: "probe-site".into(),
                kind: AutomationKind::Probe,
                name: Some("Acme site up".into()),
                what: "Check https://acme.example.invalid answers".into(),
                how_often: "Every 5 minutes".into(),
                status: "failed".into(),
                next_run_ms: Some(now_ms() + 300_000),
                recent_runs: Vec::new(),
                details: Vec::new(),
                edit: None,
            },
        ])
    }
    async fn change_automation(
        &self,
        id: &str,
        change: aidaemon_client_protocol::AutomationChange,
    ) -> Result<(bool, String), String> {
        Ok((true, format!("{change:?} {id}: done (demo).")))
    }
    async fn shell_folder(&self, _session_id: &str) -> anyhow::Result<Option<std::path::PathBuf>> {
        Ok(std::env::var("AIDAEMON_DEMO_PROJECT_DIR")
            .ok()
            .map(std::path::PathBuf::from))
    }
    /// A full-screen program stands in for a coding agent's own.
    async fn terminal_programs(&self) -> Vec<aidaemon_client_gateway::TerminalProgram> {
        vec![aidaemon_client_gateway::TerminalProgram {
            option: aidaemon_client_protocol::AgentOption {
                id: "top".into(),
                name: "top (demo)".into(),
                mark: None,
                out_of_usage: None,
            },
            line: "top".into(),
            env: Vec::new(),
        }]
    }
    async fn terminal_folders(&self) -> Vec<std::path::PathBuf> {
        std::env::var("AIDAEMON_DEMO_PROJECT_DIR")
            .ok()
            .map(std::path::PathBuf::from)
            .into_iter()
            .collect()
    }
    async fn projects(&self) -> anyhow::Result<Vec<ProjectSummary>> {
        if empty_mode() {
            return Ok(Vec::new());
        }
        Ok(vec![ProjectSummary {
            id: "project-acme".into(),
            name: "Acme site".into(),
            // A real folder for the Files view: `AIDAEMON_DEMO_PROJECT_DIR`.
            path: Some(
                std::env::var("AIDAEMON_DEMO_PROJECT_DIR")
                    .unwrap_or_else(|_| "/home/synthetic/acme-site".into()),
            ),
            channels: vec!["telegram:synthetic_coding_bot".into()],
        }]
        .into_iter()
        // More than one, to reorder by dragging.
        .chain(
            ["Zoe's blog", "Mia's notes"]
                .iter()
                .enumerate()
                .map(|(n, name)| ProjectSummary {
                    id: format!("project-demo-{n}"),
                    name: (*name).into(),
                    path: None,
                    channels: Vec::new(),
                }),
        )
        .collect())
    }
    async fn history(&self, session_id: &str, _: usize) -> anyhow::Result<Vec<HistoryMessage>> {
        if session_id == "app:team" {
            return Ok(team_demo::history());
        }
        let lines: &[(&str, &str)] = match session_id {
            "app:plan" => &[
                ("user", "Draft next week's plan for Acme Corp"),
                (
                    "assistant",
                    "Monday: review the synthetic report. Tuesday: the demo.",
                ),
            ],
            _ => &[
                ("user", "What's on today?"),
                ("assistant", "Two meetings."),
                ("user", "Run the synthetic test suite"),
                (
                    "assistant",
                    "Started in the background: run the synthetic tests. Its result will \
                     come to this chat when it finishes.",
                ),
                (
                    "assistant",
                    "The synthetic tests passed: 42 of 42, in `crates/demo`.",
                ),
            ],
        };
        let count = lines.len() as u64;
        Ok(lines
            .iter()
            .enumerate()
            .map(|(n, (role, text))| HistoryMessage {
                from_conversation: None,
                in_run: None,
                to_conversation: None,
                lead_change: None,
                attachments: Vec::new(),
                id: format!("{session_id}-m{n}"),
                role: role.to_string(),
                text: text.to_string(),
                // A minute apart, ending an hour ago.
                at_ms: now_ms() - 3_600_000 - (count - n as u64) * 60_000,
                // The plan's reply used many tools, to try a long list; a
                // launch line used none and is marked handed off.
                tools: demo_tools(session_id, role, text)
                    .iter()
                    .map(|c| c.name.clone())
                    .collect(),
                calls: demo_tools(session_id, role, text),
                handed_off: text.starts_with("Started in the background"),
                outcome: None,
                served_by: None,
            })
            .collect())
    }
    async fn changes(&self, session_id: &str) -> anyhow::Result<SessionChanges> {
        if session_id != "app:plan" && session_id != "telegram:synthetic-user-1" {
            return Ok(SessionChanges::default());
        }
        let file = |path: &str, status, added, removed, by_session| FileChange {
            path: path.into(),
            status,
            added,
            removed,
            by_session,
        };
        Ok(SessionChanges {
            last_check: Some(aidaemon_client_protocol::CheckRun {
                command: "cargo test -q contact".into(),
                passed: true,
                exit_code: None,
                at_ms: now_ms() - 60_000,
            }),
            repos: vec![RepoChanges {
                root: "/home/synthetic/acme-site".into(),
                branch: Some("feature/contact-form".into()),
                files: vec![
                    file("src/contact.rs", FileStatus::Modified, 4, 1, true),
                    file("templates/contact.html", FileStatus::Untracked, 3, 0, true),
                    file("README.md", FileStatus::Modified, 1, 1, false),
                ],
                patch: "diff --git a/src/contact.rs b/src/contact.rs\n\
                        --- a/src/contact.rs\n+++ b/src/contact.rs\n\
                        @@ -1,3 +1,6 @@\n-fn send() {}\n+fn send(form: &Form) -> Result<()> {\n\
                        +    form.validate()?;\n+    mailer::deliver(form)\n+}\n\
                         \n fn main() {}\n\
                        diff --git a/templates/contact.html b/templates/contact.html\n\
                        new file\n--- /dev/null\n+++ b/templates/contact.html\n\
                        @@ -0,0 +1,3 @@\n+<form method=\"post\">\n+  <input name=\"email\">\n+</form>\n\
                        diff --git a/README.md b/README.md\n--- a/README.md\n+++ b/README.md\n\
                        @@ -1 +1 @@\n-# Acme site\n+# Acme Corp site\n"
                    .into(),
                truncated: false,
                commits: Vec::new(),
                worktree: None,
            }],
        })
    }
    async fn slash(&self, _: &str, command: &str, _: &str) -> Option<String> {
        match command {
            "devices" => Some("Paired devices:\n• Synthetic Phone (Web)".into()),
            "clear" => Some("Context cleared.".into()),
            _ => None,
        }
    }
    async fn system(&self) -> Option<aidaemon_client_protocol::SystemStatus> {
        use aidaemon_client_protocol::*;
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or_default();
        Some(SystemStatus {
            version: env!("CARGO_PKG_VERSION").into(),
            newer_version: Some(DEMO_NEWER_VERSION.into()),
            uptime_secs: 5_400,
            model: Some("model-a".into()),
            fallback_models: vec!["model-b".into()],
            usage: (0..7)
                .map(|d| UsageDay {
                    day: format!("2026-01-{:02}", 7 - d),
                    model: "model-a".into(),
                    input_tokens: 40_000 + d * 9_000,
                    output_tokens: 3_000 + d * 400,
                    requests: 20 + d,
                })
                .collect(),
            model_calls: Some(ModelCalls {
                total: 182,
                failed: 3,
                fell_back: 1,
                p50_ms: 1_400,
                p95_ms: 5_200,
                max_ms: 9_800,
            }),
            schedules: vec![ScheduleInfo {
                goal_id: "g-1".into(),
                description: "Send the weekly summary for Acme Corp".into(),
                status: "active".into(),
                schedule: "every monday at 9".into(),
                paused: false,
                one_shot: false,
                next_run_ms: Some(now + 3 * 3_600_000),
                last_run_ms: Some(now - 4 * 86_400_000),
            }],
            jobs: vec![
                JobInfo {
                    name: "consolidation".into(),
                    every_secs: 3_600,
                    running: false,
                    consecutive_failures: 0,
                    last_success_ms: Some(now - 600_000),
                    last_error: None,
                },
                JobInfo {
                    name: "embeddings".into(),
                    every_secs: 300,
                    running: false,
                    consecutive_failures: 2,
                    last_success_ms: Some(now - 1_800_000),
                    last_error: Some("The embedding model is still downloading".into()),
                },
            ],
            queues: vec![QueueInfo {
                name: "triggers".into(),
                depth: 0,
                capacity: 64,
                dropped: 0,
                failed: 0,
                overloaded: false,
            }],
            checks: vec![HealthCheckInfo {
                name: "Acme site".into(),
                target: "https://h.example.invalid".into(),
                status: CheckStatus::Healthy,
                paused: false,
                consecutive_failures: 0,
                latency_ms: Some(140),
                checked_ms: Some(now - 120_000),
                error: None,
            }],
            runs: vec![
                GoalRunInfo {
                    goal_id: "g-digest".into(),
                    description: "Morning digest for Acme Corp".into(),
                    status: "completed".into(),
                    outcome: Some("Sent the digest: 3 new issues, 1 release".into()),
                    started_ms: now - 5 * 3_600_000,
                    finished_ms: Some(now - 5 * 3_600_000 + 90_000),
                    session_id: Some("app:plan".into()),
                },
                GoalRunInfo {
                    goal_id: "g-watch".into(),
                    description: "Watch the synthetic report folder".into(),
                    status: "completed".into(),
                    outcome: None,
                    started_ms: now - 9 * 3_600_000,
                    finished_ms: Some(now - 9 * 3_600_000 + 20_000),
                    session_id: None,
                },
            ],
            nodes: vec![
                aidaemon_client_protocol::NodeInfo {
                    node_id: "node_demo_1".into(),
                    name: "Kitchen companion".into(),
                    kind: "k10".into(),
                    online: true,
                    last_seen_ms: Some(now - 20_000),
                    firmware_version: Some("0.8.12".into()),
                    connection: Some(aidaemon_client_protocol::NodeConnection::LocalNetwork),
                },
                aidaemon_client_protocol::NodeInfo {
                    node_id: "node_demo_2".into(),
                    name: "Garage sensor".into(),
                    kind: "sensor".into(),
                    online: false,
                    last_seen_ms: Some(now - 3 * 3_600_000),
                    firmware_version: None,
                    connection: Some(aidaemon_client_protocol::NodeConnection::Tunnel),
                },
            ],
        })
    }
    async fn search(&self, query: &str, limit: usize) -> anyhow::Result<Vec<SearchHit>> {
        let words: Vec<String> = query
            .to_lowercase()
            .split_whitespace()
            .map(String::from)
            .collect();
        let mut hits = Vec::new();
        for session in ["app:plan", "telegram:synthetic-user-1"] {
            for message in self.history(session, 50).await? {
                let lower = message.text.to_lowercase();
                if words.iter().all(|w| lower.contains(w.as_str())) {
                    hits.push(SearchHit {
                        session_id: session.into(),
                        message_id: message.id,
                        role: message.role,
                        snippet: message.text,
                        at_ms: message.at_ms,
                    });
                }
            }
        }
        hits.truncate(limit);
        Ok(hits)
    }
    fn commands(&self) -> Vec<SlashCommand> {
        [
            ("tasks", "What is running now"),
            ("cancel", "Stop running work"),
            ("clear", "Start this conversation afresh"),
            ("goals", "Your scheduled goals"),
        ]
        .into_iter()
        .map(|(name, description)| SlashCommand {
            name: name.into(),
            description: description.into(),
        })
        .collect()
    }
    async fn memories(&self) -> anyhow::Result<Vec<MemoryItem>> {
        let forgotten = FORGOTTEN.lock().unwrap().clone();
        Ok([
            (
                "1",
                "preference",
                "coffee",
                "Alice Rivera takes her coffee black",
            ),
            ("2", "work", "employer", "Works at Acme Corp"),
            ("3", "family", "daughters", "Daughters Mia and Zoe"),
        ]
        .into_iter()
        .filter(|(id, ..)| !forgotten.contains(&id.to_string()))
        .map(|(id, category, key, value)| MemoryItem {
            id: id.into(),
            category: category.into(),
            key: key.into(),
            value: value.into(),
            source: "user_stated".into(),
            updated_ms: now_ms() - 86_400_000,
            excerpt: None,
            archived: false,
            editable: true,
            kind: None,
            overlaps_with: None,
        })
        .collect())
    }
    async fn forget(&self, id: &str) -> anyhow::Result<bool> {
        let mut forgotten = FORGOTTEN.lock().unwrap();
        if forgotten.iter().any(|f| f == id) || !["1", "2", "3"].contains(&id) {
            return Ok(false);
        }
        forgotten.push(id.to_string());
        Ok(true)
    }
    async fn settings(&self) -> anyhow::Result<Option<Settings>> {
        Ok(Some(demo_settings().lock().unwrap().clone()))
    }
    async fn settings_gate(
        &self,
        _: &SettingsChange,
    ) -> Result<aidaemon_client_gateway::SettingsGate, String> {
        Ok(aidaemon_client_gateway::SettingsGate::Free)
    }
    async fn change_settings(
        &self,
        change: SettingsChange,
        _: bool,
    ) -> Result<aidaemon_client_gateway::SettingsDone, String> {
        let mut settings = demo_settings().lock().unwrap();
        let entry = |preset: &str, settings: &Settings| {
            settings
                .providers
                .iter()
                .find(|p| p.preset == preset)
                .cloned()
                .ok_or("Unknown provider".to_string())
        };
        let made = |option: &ProviderOption, choice: &ProviderChoice, failover: Option<u32>| {
            ConnectedProvider {
                failover,
                preset: option.preset.clone(),
                name: option.name.clone(),
                base_url: choice.base_url.clone(),
                models: vec![if choice.primary_model.is_empty() {
                    option.model.clone()
                } else {
                    choice.primary_model.clone()
                }],
                hard_model: String::new(),
                quick_model: String::new(),
                offered_models: Vec::new(),
                credential: if option.needs_key {
                    CredentialState::KeyStored
                } else {
                    CredentialState::SignedIn
                },
                key_setting: if !option.needs_key {
                    String::new()
                } else if let Some(i) = failover {
                    format!("provider.fallbacks[{i}].api_key")
                } else {
                    "provider.api_key".into()
                },
                usage: (!option.needs_key).then(|| ProviderUsage {
                    plan: "plus".into(),
                    windows: vec![
                        UsageWindow {
                            minutes: 300,
                            used_percent: 42,
                            resets_at_ms: Some(now_ms() + 95 * 60_000),
                        },
                        UsageWindow {
                            minutes: 10_080,
                            used_percent: 18,
                            resets_at_ms: Some(now_ms() + 4 * 86_400_000),
                        },
                    ],
                    balance: None,
                    read_at_ms: now_ms(),
                }),
                off: false,
            }
        };
        let message = match change {
            SettingsChange::SwitchProvider { provider, .. } => {
                let option = entry(&provider.preset, &settings)?;
                settings.connected[0] = made(&option, &provider, None);
                settings.reload_pending = true;
                format!("Switched the main provider to {}.", option.name)
            }
            SettingsChange::AddFailover { provider, .. } => {
                let option = entry(&provider.preset, &settings)?;
                let index = settings.connected.len() as u32 - 1;
                settings
                    .connected
                    .push(made(&option, &provider, Some(index)));
                settings.reload_pending = true;
                format!("Added {} as failover {}.", option.name, index + 1)
            }
            SettingsChange::RemoveFailover { index, .. } => {
                let removed = settings.connected.remove(index as usize + 1);
                for (at, p) in settings.connected.iter_mut().enumerate().skip(1) {
                    p.failover = Some(at as u32 - 1);
                }
                settings.reload_pending = true;
                format!(
                    "Removed {}; it stops being tried after a reload.",
                    removed.name
                )
            }
            SettingsChange::MoveFailover { index, to, .. } => {
                let count = settings.connected.len() - 1;
                if index as usize >= count || to as usize >= count {
                    return Err("No such failover".into());
                }
                let moved = settings.connected.remove(index as usize + 1);
                let name = moved.name.clone();
                settings.connected.insert(to as usize + 1, moved);
                for (at, p) in settings.connected.iter_mut().enumerate().skip(1) {
                    p.failover = Some(at as u32 - 1);
                    if !p.key_setting.is_empty() {
                        p.key_setting = format!("provider.fallbacks[{}].api_key", at - 1);
                    }
                }
                settings.reload_pending = true;
                format!("{name} is now Failover {} after a reload.", to + 1)
            }
            SettingsChange::TurnFailover { index, on, .. } => {
                let provider = settings
                    .connected
                    .get_mut(index as usize + 1)
                    .ok_or("No such failover")?;
                provider.off = !on;
                let name = provider.name.clone();
                settings.reload_pending = true;
                if on {
                    format!("{name} is tried again after a reload.")
                } else {
                    format!("{name} is off; it stops being tried after a reload.")
                }
            }
            SettingsChange::CheckKey { provider, key } => {
                if key.0.contains("bad") {
                    return Err("The provider did not accept that key (HTTP 401)".into());
                }
                let option = entry(&provider.preset, &settings)?;
                settings.checked = Some(CheckedKey {
                    preset: option.preset.clone(),
                    models: vec![option.model.clone(), "synthetic-model-2".into()],
                    suggested: Some(option.model.clone()),
                });
                "The key works.".into()
            }
            SettingsChange::SignIn { paste } => {
                settings.sign_in = Some(SignIn {
                    url: "https://auth.example.com/oauth/authorize?client=synthetic".into(),
                    paste,
                });
                "Open the sign-in page.".into()
            }
            SettingsChange::FinishSignIn { .. } => {
                settings.sign_in = None;
                settings.chatgpt_signed_in = true;
                "Signed in.".into()
            }
            SettingsChange::CancelSignIn => {
                settings.sign_in = None;
                "Stopped the sign-in.".into()
            }
            SettingsChange::Secret { key, .. } => {
                for p in settings
                    .connected
                    .iter_mut()
                    .filter(|p| p.key_setting == key)
                {
                    p.credential = CredentialState::KeyStored;
                }
                format!("Stored the secret for `{key}`.")
            }
            SettingsChange::Set { key, value } => {
                let setting = settings
                    .groups
                    .iter_mut()
                    .flat_map(|g| g.settings.iter_mut())
                    .find(|s| s.key == key)
                    .ok_or("No such setting")?;
                setting.value = value;
                let applies = setting.applies;
                match applies {
                    aidaemon_client_protocol::Applies::Reload => settings.reload_pending = true,
                    aidaemon_client_protocol::Applies::Restart => settings.restart_pending = true,
                    _ => {}
                }
                format!("Saved `{key}`.")
            }
            SettingsChange::Apply { .. } => {
                settings.reload_pending = false;
                "Reloaded.".into()
            }
            SettingsChange::SetAgentModel { agent, model } => {
                let agent = settings
                    .coding_agents
                    .iter_mut()
                    .find(|a| a.name == agent)
                    .ok_or("Unknown coding agent")?;
                agent.model = model;
                // A saved level the new model doesn't list is dropped.
                let runs = agent.model.as_ref().or(agent.default_model.as_ref());
                let listed = agent
                    .models
                    .iter()
                    .find(|m| Some(&m.id) == runs)
                    .is_some_and(|m| {
                        m.efforts
                            .iter()
                            .any(|e| Some(&e.id) == agent.effort.as_ref())
                    });
                if !listed {
                    agent.effort = None;
                }
                format!(
                    "{} now works with {}.",
                    agent.program,
                    agent.model.as_deref().unwrap_or("its default model")
                )
            }
            SettingsChange::SetAgentEffort { agent, effort } => {
                let agent = settings
                    .coding_agents
                    .iter_mut()
                    .find(|a| a.name == agent)
                    .ok_or("Unknown coding agent")?;
                let runs = agent.model.as_ref().or(agent.default_model.as_ref());
                let levels = agent
                    .models
                    .iter()
                    .find(|m| Some(&m.id) == runs)
                    .map(|m| m.efforts.clone())
                    .unwrap_or_default();
                if let Some(level) = &effort
                    && !levels.iter().any(|e| &e.id == level)
                {
                    return Err(format!("Its model doesn't take the level {level}."));
                }
                agent.effort = effort;
                format!(
                    "{} now thinks at {}.",
                    agent.program,
                    agent.effort.as_deref().unwrap_or("its model's default")
                )
            }
            _ => "Done.".into(),
        };
        Ok(aidaemon_client_gateway::SettingsDone {
            message,
            applies: None,
        })
    }
}

/// Synthetic settings: a ChatGPT main provider and two failovers.
fn demo_settings() -> &'static std::sync::Mutex<Settings> {
    static SETTINGS: OnceLock<std::sync::Mutex<Settings>> = OnceLock::new();
    SETTINGS.get_or_init(|| {
        let option = |preset: &str, name: &str, billing, needs_key, model: &str| ProviderOption {
            preset: preset.into(),
            name: name.into(),
            billing,
            needs_key,
            key_url: if needs_key {
                "https://example.com/keys".into()
            } else {
                String::new()
            },
            needs_base_url: preset == "custom_openai_compatible",
            model: model.into(),
        };
        let connected =
            |failover, preset: &str, name: &str, models: &[&str], credential, key: &str| {
                ConnectedProvider {
                    failover,
                    preset: preset.into(),
                    name: name.into(),
                    base_url: String::new(),
                    models: models.iter().map(|m| m.to_string()).collect(),
                    hard_model: models.first().map(|m| m.to_string()).unwrap_or_default(),
                    quick_model: models.last().map(|m| m.to_string()).unwrap_or_default(),
                    offered_models: models.iter().map(|m| m.to_string()).collect(),
                    credential,
                    key_setting: key.into(),
                    usage: None,
                    off: false,
                }
            };
        std::sync::Mutex::new(Settings {
            config_path: "/home/synthetic/.aidaemon/config.toml".into(),
            updates: Some(aidaemon_client_protocol::UpdateStatus {
                current: env!("CARGO_PKG_VERSION").into(),
                latest: Some(DEMO_NEWER_VERSION.into()),
                available: true,
                checked_at_ms: Some(1_700_000_000_000),
                error: None,
                release_url: Some(format!(
                    "https://github.com/davo20019/aidaemon/releases/tag/v{DEMO_NEWER_VERSION}"
                )),
                how: aidaemon_client_protocol::UpdateHow::Itself,
                busy: false,
            }),
            providers: vec![
                option(
                    "openai_chatgpt",
                    "OpenAI (ChatGPT subscription)",
                    Billing::Plan,
                    false,
                    "gpt-synthetic-1",
                ),
                option(
                    "anthropic_native",
                    "Anthropic",
                    Billing::PerToken,
                    true,
                    "claude-synthetic",
                ),
                option(
                    "openai",
                    "OpenAI",
                    Billing::PerToken,
                    true,
                    "gpt-synthetic-2",
                ),
                option(
                    "openrouter",
                    "OpenRouter",
                    Billing::PerToken,
                    true,
                    "synthetic/model-1",
                ),
                option(
                    "custom_openai_compatible",
                    "Custom (OpenAI-compatible)",
                    Billing::PerToken,
                    true,
                    "",
                ),
            ],
            connected: vec![
                connected(
                    None,
                    "openai_chatgpt",
                    "OpenAI (ChatGPT subscription)",
                    &["gpt-synthetic-1", "gpt-synthetic-mini", "gpt-synthetic-0"],
                    CredentialState::SignedIn,
                    "",
                ),
                connected(
                    Some(0),
                    "anthropic_native",
                    "Anthropic",
                    &["claude-synthetic-fast", "claude-synthetic"],
                    CredentialState::KeyStored,
                    "provider.fallbacks[0].api_key",
                ),
                connected(
                    Some(1),
                    "openrouter",
                    "OpenRouter",
                    &["synthetic/model-1"],
                    CredentialState::KeyInFile,
                    "provider.fallbacks[1].api_key",
                ),
                connected(
                    Some(2),
                    "google_ai_studio",
                    "Google Gemini",
                    &["gemini-synthetic"],
                    CredentialState::KeyMissing,
                    "provider.fallbacks[2].api_key",
                ),
            ],
            chatgpt_signed_in: true,
            coding_agents: demo_coding_agents(),
            groups: demo_setting_groups(),
            ..Settings::default()
        })
    })
}

/// A few synthetic settings of each kind, so a client's settings list (the
/// VR control panel's switches among them) has something to show.
fn demo_setting_groups() -> Vec<aidaemon_client_protocol::SettingGroup> {
    use aidaemon_client_protocol::{Applies, Setting, SettingGroup, SettingKind};
    let setting =
        |key: &str, value: Option<&str>, kind, description: &str, applies, guarded| Setting {
            key: key.into(),
            value: value.map(Into::into),
            kind,
            secret_set: false,
            description: description.into(),
            example: None,
            applies,
            guarded,
        };
    vec![
        SettingGroup {
            name: "memory".into(),
            settings: vec![
                setting(
                    "memory.consolidation",
                    Some("true"),
                    SettingKind::Bool,
                    "Fold related memories together overnight.",
                    Applies::Now,
                    false,
                ),
                setting(
                    "memory.people",
                    Some("false"),
                    SettingKind::Bool,
                    "Remember the people you mention.",
                    Applies::Reload,
                    false,
                ),
            ],
        },
        SettingGroup {
            name: "terminal".into(),
            settings: vec![
                setting(
                    "terminal.allow_network",
                    Some("false"),
                    SettingKind::Bool,
                    "Let commands reach the network without asking.",
                    Applies::Reload,
                    true,
                ),
                setting(
                    "terminal.shell",
                    None,
                    SettingKind::Text,
                    "The shell commands run in.",
                    Applies::Restart,
                    false,
                ),
            ],
        },
        SettingGroup {
            name: "provider".into(),
            settings: vec![Setting {
                secret_set: true,
                ..setting(
                    "provider.api_key",
                    None,
                    SettingKind::Secret,
                    "The main provider's key.",
                    Applies::Reload,
                    true,
                )
            }],
        },
    ]
}

/// Two synthetic coding agents whose models list thinking levels, so the
/// Models tab's Model and Thinking pickers can be tried.
fn demo_coding_agents() -> Vec<CodingAgent> {
    let levels = |ids: &[(&str, &str)]| {
        ids.iter()
            .map(|(id, name)| AgentEffortOption {
                id: (*id).into(),
                name: (*name).into(),
            })
            .collect::<Vec<_>>()
    };
    let model = |id: &str, name: &str, efforts: Vec<AgentEffortOption>, default: Option<&str>| {
        AgentModelOption {
            id: id.into(),
            name: name.into(),
            efforts,
            default_effort: default.map(Into::into),
        }
    };
    let all = levels(&[
        ("low", "Low"),
        ("medium", "Medium"),
        ("high", "High"),
        ("xhigh", "Extra high"),
        ("max", "Max"),
    ]);
    let agent =
        |name: &str, program: &str, default: &str, models: Vec<AgentModelOption>| CodingAgent {
            name: name.into(),
            program: program.into(),
            mode: Some(AgentMode::Checked),
            modes: vec![
                AgentMode::Checked,
                AgentMode::EveryCommand,
                AgentMode::FullAccess,
            ],
            note: String::new(),
            readiness: AgentReadiness::Ready,
            readiness_reason: String::new(),
            readiness_fix: String::new(),
            same_as_aidaemon: false,
            within_level: Vec::new(),
            capped: false,
            account: "Its own sign-in (synthetic@example.com)".into(),
            takes_model: true,
            model: None,
            default_model: Some(default.into()),
            models,
            effort: None,
            sign_ins: Vec::new(),
            sign_in: AgentSignIn::Own,
            sign_in_key_saved: false,
            sign_in_note: None,
            usage: Vec::new(),
        };
    vec![
        agent(
            "claude",
            "Claude Code",
            "synthetic-large",
            vec![
                model(
                    "synthetic-large",
                    "Synthetic Large",
                    all.clone(),
                    Some("high"),
                ),
                model("synthetic-medium", "Synthetic Medium", all, None),
                model("synthetic-small", "Synthetic Small", Vec::new(), None),
            ],
        ),
        agent(
            "codex",
            "Codex",
            "synthetic-coder",
            vec![
                model(
                    "synthetic-coder",
                    "Synthetic Coder",
                    levels(&[("low", "Low"), ("medium", "Medium"), ("high", "High")]),
                    Some("medium"),
                ),
                model(
                    "synthetic-coder-mini",
                    "Synthetic Coder Mini",
                    levels(&[("low", "Low"), ("medium", "Medium")]),
                    Some("low"),
                ),
            ],
        ),
    ]
}

static FORGOTTEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let port: u16 = std::env::args()
        .nth(1)
        .and_then(|p| p.parse().ok())
        .unwrap_or(8799);
    let pool = sqlx::sqlite::SqlitePoolOptions::new()
        .max_connections(1)
        .min_connections(1)
        .idle_timeout(None)
        .max_lifetime(None)
        .connect("sqlite::memory:")
        .await?;
    let log = SqliteClientEventLog::open(pool).await?;
    let (approvals_tx, approvals_rx) = mpsc::channel(16);
    let agent = Arc::new(Agent {
        approvals: approvals_tx.clone(),
    });
    let session_map = aidaemon_channels::hub::SessionMap::default();
    let hub = Arc::new(ChannelHub::new(Vec::new(), session_map.clone()));
    tokio::spawn(hub.clone().approval_listener(approvals_rx));
    let dir = tempfile::tempdir()?;
    let token_file = dir.path().join("client-token.sha256");
    let token = aidaemon_client_gateway::token::mint(&token_file)?;
    let token_copy = dir.path().join("client-token");
    std::fs::write(&token_copy, &token)?;
    // Uploads work, so pictures and their viewer can be tried.
    let files = aidaemon_client_gateway::files::FileStore::open(
        dir.path().join("files"),
        dir.path().join("uploads"),
    )?;
    let gateway = ClientGateway::start(GatewayDeps {
        files: Some(Arc::new(files)),
        turns: TurnDeps {
            agent,
            session_map,
            sessions: Arc::new(NoSessions),
            task_registry: Arc::new(aidaemon_channels::tasks::TaskRegistry::new(50)),
            watchdog_stale_threshold_secs: 0,
            watch: TurnWatch::default(),
        },
        hub,
        host: Arc::new(Host),
        log,
        config: ClientGatewayConfig {
            enabled: true,
            // The nsh app's web build (`nsh package --target web` in
            // clients/app), served at /client/v1/next/.
            app_dir: std::env::var("AIDAEMON_APP_DIR").ok(),
            ..ClientGatewayConfig::default()
        },
        token_file,
        approvals: Some(approvals_tx),
        endpoints: aidaemon_core::EndpointSource::fixed(Vec::new()),
    })
    .await?;
    // Conversation shells, started in the demo project's folder.
    gateway.attach_shells(aidaemon_shells::ShellRegistry::new(
        aidaemon_shells::ShellsConfig::default(),
    ));
    let _ = GATEWAY.set(gateway.clone());
    let offer = gateway
        .pairing()
        .offer(None)
        .await
        .map_err(|e| anyhow::anyhow!(e.message))?;
    {
        let gateway = gateway.clone();
        let offer_id = offer.offer_id.clone();
        tokio::spawn(async move {
            // The owner's confirmation, given as soon as a device redeems.
            loop {
                if gateway.pairing().decide(&offer_id, true).await.is_ok() {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(200)).await;
            }
        });
    }
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port)).await?;
    println!(
        "pair: http://127.0.0.1:{port}/client/v1/app#offer={}&code={}&fp={}",
        offer.offer_id, offer.code, offer.fingerprint
    );
    // The VR room's build (clients/vr) served as the app: a headset pairs
    // from this link, same origin.
    println!(
        "next: http://127.0.0.1:{port}/client/v1/next/#offer={}&code={}&fp={}",
        offer.offer_id, offer.code, offer.fingerprint
    );
    println!(
        "tui:  aidaemon-tui --url ws://127.0.0.1:{port}/client/v1/ws --token-file {}",
        token_copy.display()
    );
    // With AIDAEMON_DEMO_REMOTE=1 the demo is also reachable by key over
    // iroh through the project's relays, as a daemon with remote access is:
    // the web app on a site of its own pairs with it from the printed link
    // (put the site's address before the `#`, or set AIDAEMON_DEMO_WEB_APP).
    let _remote = match std::env::var_os("AIDAEMON_DEMO_REMOTE") {
        Some(_) => Some(serve_remote(gateway.clone(), &offer).await?),
        None => None,
    };
    axum::serve(listener, aidaemon_client_gateway::router(gateway)).await?;
    Ok(())
}

async fn serve_remote(
    gateway: Arc<ClientGateway>,
    offer: &aidaemon_client_protocol::PairingOffer,
) -> anyhow::Result<aidaemon_remote::RemoteListener> {
    gateway
        .pairing()
        .load_admission()
        .await
        .map_err(|e| anyhow::anyhow!(e.message))?;
    // Offers name the web app at AIDAEMON_DEMO_WEB_APP (a local copy of the
    // web build), so the desktop app's QR code opens it.
    gateway
        .pairing()
        .set_web_app(std::env::var("AIDAEMON_DEMO_WEB_APP").ok());
    gateway
        .pairing()
        .set_vr_app(std::env::var("AIDAEMON_DEMO_VR_APP").ok());
    let pairing = gateway.pairing().clone();
    let access = aidaemon_remote::Access::Only(Arc::new(move |peer| {
        pairing.admits(&aidaemon_remote::endpoint_hex(peer))
    }));
    let router =
        aidaemon_client_gateway::remote_router::<aidaemon_remote::RemotePeer>(gateway.clone());
    let listener = aidaemon_remote::RemoteListener::bind(
        aidaemon_remote::SecretKey::generate(),
        &aidaemon_remote::Relays::Aidaemon,
        access,
        router,
    )
    .await?;
    listener.online().await;
    let url = listener.url().to_string();
    // New offers carry it, as the daemon's do once it is online.
    gateway.pairing().set_remote_url(Some(url.clone()));
    println!(
        "web app over iroh: <site>/#offer={}&code={}&fp={}&remote={}",
        offer.offer_id,
        offer.code,
        offer.fingerprint,
        url.replace(':', "%3A")
            .replace('/', "%2F")
            .replace('@', "%40")
    );
    Ok(listener)
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or_default()
}

/// What a demo reply's tools were given and gave back: none for a
/// launch line or the owner's message, many for the plan.
fn demo_tools(
    session_id: &str,
    role: &str,
    text: &str,
) -> Vec<aidaemon_client_protocol::ToolCallInfo> {
    if role != "assistant" || text.starts_with("Started in the background") {
        return Vec::new();
    }
    let n = if session_id == "app:plan" { 18 } else { 6 };
    demo_calls().into_iter().cycle().take(n).collect()
}

/// What a demo reply's tools were given and gave back.
fn demo_calls() -> Vec<aidaemon_client_protocol::ToolCallInfo> {
    use aidaemon_client_protocol::ToolKind;
    let call =
        |name: &str, kind, input: &str, output: &str| aidaemon_client_protocol::ToolCallInfo {
            name: name.into(),
            input: input.into(),
            output: output.into(),
            kind: Some(kind),
        };
    vec![
        call(
            "read_file",
            ToolKind::Read,
            "{\n  \"path\": \"notes/synthetic-week.md\"\n}",
            "# Week\n- Monday: review the synthetic report\n- Tuesday: the demo",
        ),
        call(
            "web_search",
            ToolKind::Web,
            "{\n  \"query\": \"Acme Corp demo agenda\"\n}",
            "1. Acme Corp — Demo day agenda (example.invalid)",
        ),
        call(
            "terminal",
            ToolKind::Run,
            "{\n  \"action\": \"run\",\n  \"command\": \"cargo test -q -p demo\"\n}",
            "running 42 tests\n..........................................\ntest result: ok. 42 passed; 0 failed",
        ),
        call(
            "edit_file",
            ToolKind::Write,
            "{\n  \"path\": \"crates/demo/src/lib.rs\",\n  \"old_text\": \"fn a()\",\n  \"new_text\": \"fn b()\"\n}",
            "Edited crates/demo/src/lib.rs (1 replacement)",
        ),
        call(
            "track_requirements",
            ToolKind::Check,
            "{\n  \"action\": \"list\"\n}",
            "2 of 3 done",
        ),
        call(
            "read_file",
            ToolKind::Read,
            "{\n  \"path\": \"notes/agenda.md\"\n}",
            "",
        ),
    ]
}

/// A conversation with a coding agent that led a team twice: an exchange
/// that ended an hour ago (two reviewers, a board of findings and fixes)
/// and one still going (one agent working, one finished, one waiting to
/// start). Synthetic throughout.
mod team_demo {
    use super::now_ms;
    use aidaemon_client_protocol::{
        BoardPost, HistoryMessage, RunPhase, RunResult, RunSummary, RunTeam, TEAM_LEAD, TeamMember,
        TeamMemberState, TeamSummary, TeamWorkspace,
    };

    const SESSION: &str = "app:team";
    const TREE: &str = "tree-demo";
    const MIN: u64 = 60_000;

    fn first() -> u64 {
        now_ms() - 70 * MIN
    }

    fn second() -> u64 {
        now_ms() - 4 * MIN
    }

    pub fn history() -> Vec<HistoryMessage> {
        [
            (
                "Have two reviewers check the synthetic memory backend, then fix what they find.",
                first(),
            ),
            (
                "Now harden the synthetic parser and draft its docs.",
                second(),
            ),
        ]
        .into_iter()
        .enumerate()
        .map(|(n, (text, at_ms))| HistoryMessage {
            from_conversation: None,
            in_run: None,
            to_conversation: None,
            lead_change: None,
            attachments: Vec::new(),
            id: format!("{SESSION}-m{n}"),
            role: "user".into(),
            text: text.into(),
            at_ms,
            tools: Vec::new(),
            calls: Vec::new(),
            handed_off: false,
            outcome: None,
            served_by: None,
        })
        .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        id: &str,
        peer: &str,
        lead_run: &str,
        agent: &str,
        label: &str,
        phase: RunPhase,
        step: &str,
        started_at_ms: u64,
        ended_at_ms: Option<u64>,
        edited: &[&str],
    ) -> RunSummary {
        let mut run: RunSummary = serde_json::from_value(serde_json::json!({
            "id": id, "session_id": SESSION, "label": label, "agent": agent,
            "phase": phase, "background": true, "step": step,
            "started_at_ms": started_at_ms, "ended_at_ms": ended_at_ms,
        }))
        .expect("a demo run");
        run.edited = edited
            .iter()
            .map(|f| format!("/home/synthetic/acme/{f}"))
            .collect();
        run.team = Some(RunTeam {
            tree: TREE.into(),
            peer: peer.into(),
            lead_run: Some(lead_run.into()),
        });
        run
    }

    fn runs_plain() -> Vec<RunSummary> {
        let (a, b) = (first(), second());
        let mut lead1 = run(
            "demo-lead-1",
            TEAM_LEAD,
            "demo-lead-1",
            "Claude Code",
            "Review and fix the memory backend",
            RunPhase::Succeeded,
            "",
            a + 20_000,
            Some(a + 7 * MIN),
            &[
                "src/memory/facts.rs",
                "src/memory/structured.rs",
                "src/memory/schema.rs",
            ],
        );
        lead1.result = Some(RunResult {
            text: "Both reviews are in and every finding is fixed:\n\n\
                   - **Archived facts** no longer resurface in recall (`facts.rs`).\n\
                   - **Tombstone lookup** now uses `normalized_value` (`structured.rs`).\n\
                   - **Schema** gained the missing index.\n\n\
                   Codex re-checked the fixes and signed off."
                .into(),
            report: None,
            mismatches: Vec::new(),
        });
        let mut lead2 = run(
            "demo-lead-2",
            TEAM_LEAD,
            "demo-lead-2",
            "Claude Code",
            "Harden the parser and draft its docs",
            RunPhase::Running,
            "Waiting on its agents",
            b + 15_000,
            None,
            &[],
        );
        lead2.thread = Some("demo-lead-1".into());
        lead2.continues = Some("demo-lead-1".into());
        vec![
            lead1,
            run(
                "demo-p1",
                "peer-1",
                "demo-lead-1",
                "Codex",
                "Review fact lifecycle and retention",
                RunPhase::Succeeded,
                "",
                a + MIN,
                Some(a + 6 * MIN),
                &[],
            ),
            run(
                "demo-p2",
                "peer-2",
                "demo-lead-1",
                "Gemini",
                "Review dedup and folding",
                RunPhase::Succeeded,
                "",
                a + MIN,
                Some(a + 4 * MIN),
                &[],
            ),
            lead2,
            run(
                "demo-p3",
                "peer-3",
                "demo-lead-2",
                "Codex",
                "Review the parser's edge cases",
                RunPhase::Running,
                "Reading src/parser/tokens.rs",
                b + 40_000,
                None,
                &[],
            ),
            run(
                "demo-p4",
                "peer-4",
                "demo-lead-2",
                "Gemini",
                "Draft the parser docs",
                RunPhase::Succeeded,
                "",
                b + 40_000,
                Some(b + 3 * MIN),
                &["docs/parser.md"],
            ),
        ]
    }

    fn member(
        peer: &str,
        parent: Option<&str>,
        agent: &str,
        title: &str,
        state: TeamMemberState,
        run: &str,
        workspace: TeamWorkspace,
    ) -> TeamMember {
        TeamMember {
            peer: peer.into(),
            parent: parent.map(str::to_string),
            agent: agent.into(),
            title: title.into(),
            state,
            run: Some(run.into()),
            workspace,
            branch: None,
            started_at_ms: None,
            ended_at_ms: None,
            waiting_on: None,
        }
    }

    fn post(
        seq: u64,
        from: &str,
        to: Option<&str>,
        topic: &str,
        body: &str,
        at: u64,
        lead: &str,
    ) -> BoardPost {
        BoardPost {
            tree: TREE.into(),
            session_id: SESSION.into(),
            seq,
            from: from.into(),
            to: to.map(str::to_string),
            topic: topic.into(),
            body: body.into(),
            untrusted: from != TEAM_LEAD,
            at_ms: Some(at),
            lead_run: Some(lead.into()),
        }
    }

    fn board_plain() -> aidaemon_client_gateway::Board {
        use TeamMemberState::*;
        let (a, b) = (first(), second());
        let lead = Some(TEAM_LEAD);
        aidaemon_client_gateway::Board {
            teams: vec![TeamSummary {
                tree: TREE.into(),
                session_id: SESSION.into(),
                lead_agent: "claude".into(),
                posts: 7,
                overlaps: Vec::new(),
                questions: Vec::new(),
                members: vec![
                    member(
                        TEAM_LEAD,
                        None,
                        "claude",
                        "claude coding agent",
                        Running,
                        "demo-lead-2",
                        TeamWorkspace::Scoped,
                    ),
                    member(
                        "peer-1",
                        lead,
                        "codex",
                        "Review fact lifecycle and retention",
                        Completed,
                        "demo-p1",
                        TeamWorkspace::ReadOnly,
                    ),
                    member(
                        "peer-2",
                        lead,
                        "gemini",
                        "Review dedup and folding",
                        Completed,
                        "demo-p2",
                        TeamWorkspace::ReadOnly,
                    ),
                    member(
                        "peer-3",
                        lead,
                        "codex",
                        "Review the parser's edge cases",
                        Running,
                        "demo-p3",
                        TeamWorkspace::ReadOnly,
                    ),
                    member(
                        "peer-4",
                        lead,
                        "gemini",
                        "Draft the parser docs",
                        Completed,
                        "demo-p4",
                        TeamWorkspace::Isolated,
                    ),
                    member(
                        "peer-5",
                        lead,
                        "claude",
                        "Add tests for the new edge cases",
                        Queued,
                        "demo-p5",
                        TeamWorkspace::Scoped,
                    ),
                ],
            }],
            posts: vec![
                post(
                    1,
                    "peer-1",
                    None,
                    "lifecycle-review",
                    "Archived facts still come back in recall: `facts.rs` filters on `status` only in one of two paths.",
                    a + 3 * MIN,
                    "demo-lead-1",
                ),
                post(
                    2,
                    "peer-2",
                    None,
                    "dedup-review",
                    "Folding is sound. One gap: the tombstone lookup reads `value_norm`, which the schema calls `normalized_value`.",
                    a + 4 * MIN,
                    "demo-lead-1",
                ),
                post(
                    3,
                    TEAM_LEAD,
                    Some("peer-1"),
                    "Fixes ready",
                    "Fixed both findings. Please re-check `facts.rs` and `structured.rs`.",
                    a + 5 * MIN,
                    "demo-lead-1",
                ),
                post(
                    4,
                    "peer-1",
                    lead,
                    "Re-check: signed off",
                    "Both fixes verified in source. No remaining issues.",
                    a + 6 * MIN,
                    "demo-lead-1",
                ),
                post(
                    5,
                    TEAM_LEAD,
                    None,
                    "Plan",
                    "Codex reviews edge cases, Gemini drafts docs; tests follow once the review lands.",
                    b + 30_000,
                    "demo-lead-2",
                ),
                post(
                    6,
                    "peer-4",
                    lead,
                    "Docs drafted",
                    "`docs/parser.md` covers tokens, errors and recovery. Ready for a read.",
                    b + 3 * MIN,
                    "demo-lead-2",
                ),
                post(
                    7,
                    "peer-3",
                    lead,
                    "Two edge cases found",
                    "Unterminated strings and a trailing escape both panic in `tokens.rs`. Details follow.",
                    b + 3 * MIN + 30_000,
                    "demo-lead-2",
                ),
            ],
            more: false,
        }
    }

    /// The runs with what the daemon saw of them: builds and tests, tokens.
    pub fn runs() -> Vec<RunSummary> {
        use aidaemon_client_protocol::SeenCheck;
        let check = |passed: bool, failures: u32| SeenCheck {
            program: "cargo".into(),
            subcommand: Some("test".into()),
            passed: Some(passed),
            failures,
        };
        let mut runs = runs_plain();
        for run in &mut runs {
            match run.id.as_str() {
                "demo-lead-1" => {
                    run.tokens = Some(84_300);
                    run.seen_checks = vec![check(true, 1)];
                }
                "demo-lead-2" => run.tokens = Some(21_900),
                "demo-p1" => run.tokens = Some(31_200),
                "demo-p2" => run.tokens = Some(18_700),
                "demo-p3" => {
                    run.tokens = Some(12_400);
                    run.step = "Running cargo test".into();
                    run.seen_checks = vec![check(false, 3)];
                }
                "demo-p4" => run.tokens = Some(9_800),
                _ => {}
            }
        }
        runs
    }

    /// The board, its lead waiting on the reviewer and the daemon's word on
    /// two members writing the same file.
    pub fn board() -> aidaemon_client_gateway::Board {
        let mut board = board_plain();
        if let Some(team) = board.teams.first_mut() {
            team.members[0].waiting_on = Some(aidaemon_client_protocol::TeamWait::Member {
                peer: "peer-3".into(),
            });
            team.overlaps = vec![aidaemon_client_protocol::TeamOverlap {
                files: vec!["docs/parser.md".into()],
                peers: vec![aidaemon_client_protocol::TEAM_LEAD.into(), "peer-4".into()],
                lead_run: Some("demo-lead-2".into()),
            }];
            team.questions = vec![aidaemon_client_protocol::TeamQuestion {
                seq: 9,
                from: "peer-3".into(),
                question: "Should parse('') return [] or raise?".into(),
                options: vec!["Return []".into(), "Raise".into()],
                lead_run: Some("demo-lead-2".into()),
                answered: false,
            }];
            team.posts += 1;
        }
        let b = second();
        board.posts.push(post(
            8,
            aidaemon_client_protocol::TEAM_DAEMON,
            None,
            "same file",
            "docs/parser.md written by both gemini (peer-4) and claude (lead). Before building \
             on it, each should read the other's change.",
            b + 3 * MIN + 40_000,
            "demo-lead-2",
        ));
        board
    }
}

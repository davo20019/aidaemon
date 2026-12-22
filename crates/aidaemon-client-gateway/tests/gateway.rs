//! The gateway over real sockets, on a scripted agent: the HTTP mode, the
//! compact capability and a watch's risk ceiling, idempotent commands,
//! approvals settled by whoever answers first, auth and version checks, and
//! resuming or starting from a snapshot.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use aidaemon_channels::hub::{
    ApprovalRequest, ChannelCapabilities, ChannelHub, HubChannel, MediaMessage, SessionChannelStore,
};
use aidaemon_channels::ports::{
    AgentIngress, AgentResponseEnvelope, ChannelAgentRuntime, InboundMessageRequest,
};
use aidaemon_channels::turns::{TurnDeps, TurnWatch};
use aidaemon_client_gateway::{
    ClientGateway, ClientGatewayConfig, ClientHost, GatewayDeps, SettingsDone, SettingsGate,
};
use aidaemon_client_protocol::*;
use aidaemon_store_sqlite::SqliteClientEventLog;
use aidaemon_tools::command_risk::{PermissionMode, RiskLevel};
use aidaemon_tools::semantics::{ApprovalKind as CardKind, ApprovalResponse};
use aidaemon_tools::status::StatusUpdate;
use async_trait::async_trait;
use futures::{SinkExt, StreamExt};
use tokio::sync::{Mutex, mpsc, oneshot};
use tokio_tungstenite::tungstenite::Message;

/// Replies "Done." — or, for a message that says "approve", asks the owner
/// first (at `risk`) and says what the answer was.
struct ScriptedAgent {
    approvals: mpsc::Sender<ApprovalRequest>,
    risk: RiskLevel,
    turns: AtomicUsize,
    /// The files the last message came with.
    files: std::sync::Mutex<Vec<aidaemon_tools::semantics::MessageAttachment>>,
    /// A background job running for every chat, when set.
    background: std::sync::Mutex<Option<String>>,
}

#[async_trait]
impl AgentIngress for ScriptedAgent {
    async fn record_delivery_with_outcome(
        &self,
        _: &str,
        _: aidaemon_events::ResponseDeliveryData,
    ) -> anyhow::Result<Option<aidaemon_events::TaskOutcome>> {
        Ok(Some(aidaemon_events::TaskOutcome::Partial))
    }

    async fn handle_inbound_message(
        &self,
        request: InboundMessageRequest,
    ) -> anyhow::Result<AgentResponseEnvelope> {
        self.turns.fetch_add(1, Ordering::SeqCst);
        *self.files.lock().unwrap() = request.attachments.clone();
        if let Some(status) = request.status_tx.as_ref() {
            let _ = status
                .send(StatusUpdate::tool_start(
                    "terminal",
                    "building the synthetic report",
                    aidaemon_core::card::ActivityKind::Run,
                ))
                .await;
            for chunk in ["Do", "ne."] {
                let _ = status.send(StatusUpdate::ReplyText(chunk.into())).await;
            }
            // The turn takes in a message the owner sent while it ran.
            if request.user_text.contains("mid-run") {
                let _ = status
                    .send(StatusUpdate::MessageTaken {
                        text: "Make it rounder too".into(),
                        origin: "app".into(),
                    })
                    .await;
            }
        }
        let text = if request.user_text.contains("approve") {
            let (response_tx, response_rx) = oneshot::channel();
            self.approvals
                .send(ApprovalRequest {
                    command: "report --publish".into(),
                    session_id: request.session_id.clone(),
                    risk_level: self.risk,
                    warnings: Vec::new(),
                    permission_mode: PermissionMode::Default,
                    response_tx,
                    kind: CardKind::Command,
                    card: None,
                    expires_at_ms: None,
                })
                .await
                .unwrap();
            match response_rx.await {
                Ok(ApprovalResponse::Deny) => "Not published.".to_string(),
                Ok(response) => format!("Published ({response:?})."),
                Err(_) => "No answer.".to_string(),
            }
        } else {
            "Done.".to_string()
        };
        Ok(AgentResponseEnvelope {
            response_id: "r".into(),
            task_id: "t".into(),
            turn_id: None,
            text,
            referenced_receipts: Vec::new(),
            disposition: Default::default(),
            model: None,
        })
    }
}

/// A session whose messages take a while to reach its turns (the check
/// before a message is placed): a reply that went out before the message was
/// placed is caught.
const SLOW_TO_PLACE: &str = "app:synthetic-slow-to-place";

#[async_trait]
impl ChannelAgentRuntime for ScriptedAgent {
    async fn needs_missing_model(&self, session_id: &str) -> bool {
        if session_id == SLOW_TO_PLACE {
            tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        }
        false
    }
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
    async fn chat_work(&self, _: &str) -> aidaemon_channels::ports::ChatWorkView {
        let items = self
            .background
            .lock()
            .unwrap()
            .clone()
            .map(|title| aidaemon_channels::ports::ChatWork {
                key: "job-1".into(),
                kind: aidaemon_channels::ports::ChatWorkKind::BackgroundJob,
                title,
                started_at: chrono::Utc::now(),
                request: None,
                step: None,
                run: Some("cli-agent-synthetic".into()),
            })
            .into_iter()
            .collect();
        aidaemon_channels::ports::ChatWorkView {
            current_request: None,
            items,
        }
    }
}

struct NoSessions;
impl SessionChannelStore for NoSessions {}

struct Host;

#[async_trait]
impl ClientHost for Host {
    async fn sessions(&self) -> anyhow::Result<Vec<SessionSummary>> {
        Ok(vec![SessionSummary {
            archived: false,
            agent: None,
            run_agents: Vec::new(),
            id: "telegram:synthetic-user-1".into(),
            channel: "telegram".into(),
            title: None,
            last_activity_ms: Some(5),
            writable: false,
            project_id: None,
            group: false,
        }])
    }
    async fn history(&self, _: &str, _: usize) -> anyhow::Result<Vec<HistoryMessage>> {
        Ok((1..=5)
            .map(|n| HistoryMessage {
                from_conversation: None,
                in_run: None,
                to_conversation: None,
                lead_change: None,
                attachments: Vec::new(),
                id: format!("m{n}"),
                role: "user".into(),
                text: format!("message {n}"),
                at_ms: n,
                tools: Vec::new(),
                calls: Vec::new(),
                handed_off: false,
                outcome: None,
                served_by: None,
            })
            .collect())
    }
    async fn slash(&self, _: &str, command: &str, _: &str) -> Option<String> {
        match command {
            "clear" => Some("Context cleared.".to_string()),
            "pair_device" => Some("Pairing code 000000".to_string()),
            _ => None,
        }
    }
    fn owner_only_command(&self, command: &str) -> bool {
        command == "pair_device"
    }
    /// Raising the permission level asks, as the daemon's Settings does.
    async fn settings_gate(&self, change: &SettingsChange) -> Result<SettingsGate, String> {
        match change {
            SettingsChange::SetPermissionLevel { .. } => Ok(SettingsGate::Ask {
                summary: "Give AIDaemon full access".into(),
                warnings: Vec::new(),
                risk: Risk::High,
                other_device: true,
            }),
            _ => Err("Not in this test".into()),
        }
    }
    async fn change_settings(&self, _: SettingsChange, _: bool) -> Result<SettingsDone, String> {
        Ok(SettingsDone {
            message: "AIDaemon's permission level is now Full access.".into(),
            applies: Some(Applies::Now),
        })
    }
    async fn create_project(
        &self,
        name: &str,
        path: Option<&str>,
        create_folder: bool,
    ) -> Result<ProjectSummary, ProtocolError> {
        if name.trim().is_empty() {
            return Err(ProtocolError::new(
                ErrorCode::Invalid,
                "A project needs a name",
            ));
        }
        if path == Some("/home/synthetic/new-site") && !create_folder {
            return Err(ProtocolError::new(
                ErrorCode::FolderMissing,
                "There is no folder at /home/synthetic/new-site on this computer",
            ));
        }
        Ok(ProjectSummary {
            id: "project-acme".into(),
            name: name.into(),
            path: path.map(str::to_string),
            channels: Vec::new(),
        })
    }
    async fn changes(&self, session_id: &str) -> anyhow::Result<SessionChanges> {
        Ok(SessionChanges {
            last_check: None,
            repos: vec![RepoChanges {
                root: format!("/home/synthetic/{session_id}"),
                branch: Some("main".into()),
                files: Vec::new(),
                patch: String::new(),
                truncated: false,
                commits: Vec::new(),
                worktree: None,
            }],
        })
    }
}

/// A chat that shows cards and answers them when told to.
struct Chat {
    answer: Mutex<Option<oneshot::Receiver<ApprovalResponse>>>,
    asked: AtomicUsize,
}

#[async_trait]
impl HubChannel for Chat {
    fn name(&self) -> String {
        "telegram".into()
    }
    fn capabilities(&self) -> ChannelCapabilities {
        ChannelCapabilities {
            markdown: true,
            inline_buttons: true,
            media: true,
            max_message_len: 4096,
        }
    }
    async fn send_text(&self, _: &str, _: &str) -> anyhow::Result<()> {
        Ok(())
    }
    async fn send_media(&self, _: &str, _: &MediaMessage) -> anyhow::Result<()> {
        Ok(())
    }
    async fn request_approval(
        &self,
        _: &str,
        _: &str,
        _: RiskLevel,
        _: &[String],
        _: PermissionMode,
        _: bool,
    ) -> anyhow::Result<ApprovalResponse> {
        self.asked.fetch_add(1, Ordering::SeqCst);
        let answer = self.answer.lock().await.take();
        match answer {
            Some(answer) => Ok(answer.await?),
            None => std::future::pending().await,
        }
    }
}

struct Fixture {
    gateway: Arc<ClientGateway>,
    agent: Arc<ScriptedAgent>,
    url: String,
    token: String,
    hub: Arc<ChannelHub>,
    deps: TurnDeps,
    _dir: tempfile::TempDir,
}

async fn fixture(risk: RiskLevel) -> Fixture {
    fixture_after(risk, &[]).await
}

/// The fixture over a log that a previous process left `earlier` events in.
async fn fixture_after(risk: RiskLevel, earlier: &[(&str, Event)]) -> Fixture {
    fixture_on(risk, earlier, Arc::new(Host)).await
}

/// The fixture over `host`.
async fn fixture_on(
    risk: RiskLevel,
    earlier: &[(&str, Event)],
    host: Arc<dyn ClientHost>,
) -> Fixture {
    fixture_with(risk, earlier, host, None).await
}

/// The fixture over `host`, its hub showing waiting cards in the owner's
/// chats after `reach`.
async fn fixture_with(
    risk: RiskLevel,
    earlier: &[(&str, Event)],
    host: Arc<dyn ClientHost>,
    reach: Option<Duration>,
) -> Fixture {
    let pool = sqlx::sqlite::SqlitePoolOptions::new()
        .max_connections(1)
        .min_connections(1)
        .idle_timeout(None)
        .max_lifetime(None)
        .connect("sqlite::memory:")
        .await
        .unwrap();
    let log = SqliteClientEventLog::open(pool).await.unwrap();
    for (at, (session, event)) in earlier.iter().enumerate() {
        let turn_id = match event {
            Event::TurnStarted { turn_id, .. } | Event::TurnCompleted { turn_id, .. } => {
                Some(turn_id.as_str())
            }
            Event::TaskUpdated { task } => Some(task.id.as_str()),
            _ => None,
        };
        log.append(
            "owner",
            at as u64 + 1,
            Some(session),
            event.kind(),
            turn_id,
            &serde_json::to_string(event).unwrap(),
        )
        .await
        .unwrap();
    }
    let (approvals_tx, approvals_rx) = mpsc::channel(16);
    let approvals_for_pairing = approvals_tx.clone();
    let agent = Arc::new(ScriptedAgent {
        approvals: approvals_tx,
        risk,
        turns: AtomicUsize::new(0),
        files: std::sync::Mutex::default(),
        background: std::sync::Mutex::default(),
    });
    let session_map = aidaemon_channels::hub::SessionMap::default();
    let hub = ChannelHub::new(Vec::new(), session_map.clone());
    let hub = Arc::new(match reach {
        Some(after) => hub.with_owner_reach(after),
        None => hub,
    });
    tokio::spawn(hub.clone().approval_listener(approvals_rx));
    let deps = TurnDeps {
        agent: agent.clone(),
        session_map,
        sessions: Arc::new(NoSessions),
        task_registry: Arc::new(aidaemon_channels::tasks::TaskRegistry::new(50)),
        watchdog_stale_threshold_secs: 0,
        watch: TurnWatch::default(),
    };
    let dir = tempfile::tempdir().unwrap();
    let token_file = dir.path().join("client-token.sha256");
    let token = aidaemon_client_gateway::token::mint(&token_file).unwrap();
    let files = Arc::new(
        aidaemon_client_gateway::files::FileStore::open(
            dir.path().join("client-files"),
            dir.path().join("inbox"),
        )
        .unwrap(),
    );
    let gateway = ClientGateway::start(GatewayDeps {
        files: Some(files),
        turns: deps.clone(),
        hub: hub.clone(),
        host,
        log,
        config: ClientGatewayConfig {
            enabled: true,
            ..ClientGatewayConfig::default()
        },
        endpoints: aidaemon_core::EndpointSource::fixed(Vec::new()),
        token_file,
        approvals: Some(approvals_for_pairing),
    })
    .await
    .unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("127.0.0.1:{}", listener.local_addr().unwrap().port());
    let app = aidaemon_client_gateway::local_router(gateway.clone());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    Fixture {
        gateway,
        agent,
        url,
        token,
        hub,
        deps,
        _dir: dir,
    }
}

impl Fixture {
    async fn post(&self, headers: &[(&str, &str)], frame: &ClientFrame) -> ServerFrame {
        let client = reqwest::Client::new();
        let mut request = client
            .post(format!("http://{}/client/v1/commands", self.url))
            .bearer_auth(&self.token)
            .json(frame);
        for (name, value) in headers {
            request = request.header(*name, *value);
        }
        request.send().await.unwrap().json().await.unwrap()
    }

    async fn events(&self, headers: &[(&str, &str)], since: Option<u64>) -> EventsPage {
        let client = reqwest::Client::new();
        let mut url = format!("http://{}/client/v1/events?wait=2", self.url);
        if let Some(since) = since {
            url.push_str(&format!("&since={since}"));
        }
        let mut request = client.get(url).bearer_auth(&self.token);
        for (name, value) in headers {
            request = request.header(*name, *value);
        }
        request.send().await.unwrap().json().await.unwrap()
    }

    /// Long-poll until an event matching `want` arrives; every event seen.
    async fn poll_until(
        &self,
        headers: &[(&str, &str)],
        since: &mut u64,
        want: impl Fn(&Event) -> bool,
    ) -> Vec<Event> {
        let mut seen = Vec::new();
        for _ in 0..20 {
            let page = self.events(headers, Some(*since)).await;
            *since = page.next_since;
            for frame in page.frames {
                if let ServerFrame::Event { event, .. } = frame {
                    let done = want(&event);
                    seen.push(event);
                    if done {
                        return seen;
                    }
                }
            }
        }
        panic!("event never came; saw {seen:?}");
    }
}

fn command(request_id: &str, command: Command) -> ClientFrame {
    ClientFrame::Command {
        request_id: request_id.into(),
        command,
    }
}

fn send(text: &str) -> Command {
    Command::SendMessage {
        session_id: None,
        text: text.into(),
        attachments: Vec::new(),
        mid_run: None,
        project_id: None,
        model: None,
        effort: None,
        in_run: None,
        fresh_agent_session: false,
        start_from: None,
        worktree: None,
    }
}

/// A message the app placed mid-run is waiting in the queue by the time it
/// is acknowledged: the waiting list the app reads on the ack shows it, and
/// a daemon stopping right after the ack cannot drop a message the app was
/// told it took (live 2026-12-07: a follow-up acked as the daemon restarted
/// was never seen again).
#[tokio::test]
async fn a_message_placed_mid_run_is_queued_before_its_ack() {
    let f = fixture(RiskLevel::Medium).await;
    let session = SLOW_TO_PLACE;
    let registry = f.deps.task_registry.clone();
    let (task, _cancel) = registry.register(session, "a running turn").await;
    for (request, text, placement) in [
        ("r-steer", "Also check the archive", MidRun::Steer),
        ("r-after", "Then tidy the labels", MidRun::Queue),
    ] {
        let mut placed = send(text);
        if let Command::SendMessage {
            session_id,
            mid_run,
            ..
        } = &mut placed
        {
            *session_id = Some(session.into());
            *mid_run = Some(placement);
        }
        let ack = f.post(&[], &command(request, placed)).await;
        assert!(
            matches!(
                ack,
                ServerFrame::Ack {
                    result: CommandResult::MessageAccepted { .. },
                    ..
                }
            ),
            "{ack:?}"
        );
    }
    let waiting: Vec<(String, bool)> = registry
        .queued_messages(session)
        .await
        .into_iter()
        .map(|(_, text, _, after)| (text, after))
        .collect();
    assert_eq!(
        waiting,
        [
            ("Also check the archive".to_owned(), false),
            ("Then tidy the labels".to_owned(), true),
        ]
    );
    registry.complete(task).await;
}

/// A message the running turn took in reaches clients as what the owner
/// said, before the turn's end: the waiting list drops it once the turn
/// takes it, and nothing else showed it (live 2026-11-17).
#[tokio::test]
async fn a_message_taken_into_a_running_turn_is_shown_as_the_owners() {
    let f = fixture(RiskLevel::Medium).await;
    f.post(&[], &command("r-mid", send("Draw a mascot (mid-run)")))
        .await;
    let mut since = 0;
    let events = f
        .poll_until(
            &[],
            &mut since,
            |e| matches!(e, Event::UserMessage { text, .. } if text == "Make it rounder too"),
        )
        .await;
    let said: Vec<&str> = events
        .iter()
        .filter_map(|e| match e {
            Event::UserMessage { text, origin, .. } => {
                assert_eq!(origin, "app");
                Some(text.as_str())
            }
            _ => None,
        })
        .collect();
    assert_eq!(said, ["Draw a mascot (mid-run)", "Make it rounder too"]);
}

/// A turn the previous process left running is ended at start, so a
/// client resuming from the log stops showing it as working.
#[tokio::test]
async fn a_restart_ends_the_turns_the_previous_process_left_running() {
    let started = |turn: &str| Event::TurnStarted {
        turn_id: turn.into(),
        session_id: "app:synthetic-1".into(),
        origin: "app".into(),
    };
    let f = fixture_after(
        RiskLevel::Medium,
        &[
            ("app:synthetic-1", started("t-done")),
            (
                "app:synthetic-1",
                Event::TurnCompleted {
                    turn_id: "t-done".into(),
                    text: "Done".into(),
                    attachments: Vec::new(),
                    state: TurnState::Completed,
                    error: None,
                    outcome: None,
                    served_by: None,
                },
            ),
            ("app:synthetic-1", started("t-cut")),
        ],
    )
    .await;
    let mut since = 3;
    let seen = f
        .poll_until(
            &[],
            &mut since,
            |event| matches!(event, Event::TurnCompleted { turn_id, .. } if turn_id == "t-cut"),
        )
        .await;
    let Some(Event::TurnCompleted { state, error, .. }) = seen.last() else {
        unreachable!()
    };
    assert_eq!(*state, TurnState::Cancelled);
    assert!(error.is_some());
    assert!(!seen.iter().any(
        |event| matches!(event, Event::TurnCompleted { turn_id, .. } if turn_id == "t-done" )
    ));
}

/// A task the previous process left running (a background build it
/// started) is ended at start too: a client counts any running task as
/// work, so it would keep offering Stop for nothing.
#[tokio::test]
async fn a_restart_ends_the_tasks_the_previous_process_left_running() {
    let task = |id: &str, state: TaskState| Event::TaskUpdated {
        task: TaskSummary {
            id: id.into(),
            session_id: "app:synthetic-1".into(),
            number: 1,
            description: "synthetic build".into(),
            state,
            started_at_ms: 1,
            finished_at_ms: None,
            error: None,
        },
    };
    let f = fixture_after(
        RiskLevel::Medium,
        &[
            ("app:synthetic-1", task("k-done", TaskState::Running)),
            ("app:synthetic-1", task("k-done", TaskState::Completed)),
            ("app:synthetic-1", task("k-cut", TaskState::Running)),
        ],
    )
    .await;
    let mut since = 3;
    let seen = f
        .poll_until(
            &[],
            &mut since,
            |event| matches!(event, Event::TaskUpdated { task } if task.id == "k-cut"),
        )
        .await;
    let Some(Event::TaskUpdated { task }) = seen.last() else {
        unreachable!()
    };
    assert_eq!(task.state, TaskState::Cancelled);
    assert!(task.error.is_some());
    assert!(
        !seen
            .iter()
            .any(|event| matches!(event, Event::TaskUpdated { task } if task.id == "k-done"))
    );
}

#[tokio::test]
async fn http_mode_runs_a_turn_and_long_polls_its_events() {
    let f = fixture(RiskLevel::Medium).await;
    let ack = f
        .post(&[], &command("r-1", send("Build the synthetic report")))
        .await;
    let ServerFrame::Ack {
        result:
            CommandResult::MessageAccepted {
                session_id,
                new_session: true,
            },
        ..
    } = ack.clone()
    else {
        panic!("{ack:?}");
    };
    assert!(session_id.starts_with("app:"));

    let mut since = 0;
    let events = f
        .poll_until(&[], &mut since, |e| {
            matches!(e, Event::TurnCompleted { .. })
        })
        .await;
    let kinds: Vec<&str> = events.iter().map(Event::kind).collect();
    assert_eq!(
        kinds,
        [
            "session_created",
            "user_message",
            "turn_started",
            "task_updated",
            "turn_completed"
        ],
        "HTTP mode carries durable events only"
    );
    let Event::TurnCompleted {
        text,
        state,
        outcome,
        ..
    } = events.last().unwrap()
    else {
        unreachable!()
    };
    assert_eq!((text.as_str(), *state), ("Done.", TurnState::Completed));
    assert_eq!(
        *outcome,
        Some(aidaemon_client_protocol::WorkOutcome::Partial)
    );

    // The same request again: the first answer, and no second turn.
    let again = f
        .post(&[], &command("r-1", send("Build the synthetic report")))
        .await;
    assert_eq!(again, ack);
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(f.agent.turns.load(Ordering::SeqCst), 1);

    // Paging from the start replays the same events in order.
    let page = f.events(&[], Some(0)).await;
    let seqs: Vec<u64> = page
        .frames
        .iter()
        .filter_map(|frame| match frame {
            ServerFrame::Event { seq, .. } => *seq,
            _ => None,
        })
        .collect();
    assert_eq!(seqs, (1..=seqs.len() as u64).collect::<Vec<_>>());

    // Without a usable `since`, a snapshot comes first.
    let page = f.events(&[], None).await;
    assert!(matches!(page.frames[0], ServerFrame::Snapshot { .. }));
    let page = f.events(&[], Some(10_000)).await;
    assert!(matches!(page.frames[0], ServerFrame::Snapshot { .. }));

    // Commands that read: glance, sessions, history, slash commands.
    let glance = f.post(&[], &command("r-2", Command::GetGlance)).await;
    let ServerFrame::Ack {
        result: CommandResult::Glance { glance },
        ..
    } = glance
    else {
        panic!("{glance:?}");
    };
    assert_eq!(glance.last_reply.unwrap().text, "Done.");
    let history = f
        .post(
            &[],
            &command(
                "r-3",
                Command::GetHistory {
                    session_id: session_id.clone(),
                    before: Some("m4".into()),
                    limit: 2,
                },
            ),
        )
        .await;
    let ServerFrame::Ack {
        result: CommandResult::History { messages, more, .. },
        ..
    } = history
    else {
        panic!("{history:?}");
    };
    let ids: Vec<&str> = messages.iter().map(|m| m.id.as_str()).collect();
    assert_eq!((ids, more), (vec!["m2", "m3"], true));
    let changes = f
        .post(
            &[],
            &command(
                "r-3b",
                Command::GetChanges {
                    session_id: "acme".into(),
                },
            ),
        )
        .await;
    let ServerFrame::Ack {
        result: CommandResult::Changes { changes },
        ..
    } = changes
    else {
        panic!("{changes:?}");
    };
    assert_eq!(changes.repos[0].root, "/home/synthetic/acme");
    // A host without automations lists none and refuses a change.
    let automations = f
        .post(&[], &command("r-auto-1", Command::ListAutomations))
        .await;
    assert!(
        matches!(
            &automations,
            ServerFrame::Ack {
                result: CommandResult::Automations { automations, changed: false, .. },
                ..
            } if automations.is_empty()
        ),
        "{automations:?}"
    );
    let refused = f
        .post(
            &[],
            &command(
                "r-auto-2",
                Command::ChangeAutomation {
                    automation_id: "goal-1".into(),
                    change: aidaemon_client_protocol::AutomationChange::Pause,
                },
            ),
        )
        .await;
    assert!(matches!(refused, ServerFrame::Error { .. }), "{refused:?}");
    let created = f
        .post(
            &[],
            &command(
                "r-3c",
                Command::CreateProject {
                    name: "Acme site".into(),
                    path: Some("/home/synthetic/acme-site".into()),
                    create_folder: false,
                },
            ),
        )
        .await;
    let ServerFrame::Ack {
        result: CommandResult::Project { project },
        ..
    } = created
    else {
        panic!("{created:?}");
    };
    assert_eq!(project.path.as_deref(), Some("/home/synthetic/acme-site"));
    let refused = f
        .post(
            &[],
            &command(
                "r-3d",
                Command::CreateProject {
                    name: " ".into(),
                    path: None,
                    create_folder: false,
                },
            ),
        )
        .await;
    assert!(
        matches!(&refused, ServerFrame::Error { error, .. } if error.message == "A project needs a name"),
        "{refused:?}"
    );
    // A missing folder is a typed refusal; the same command with
    // `create_folder` goes through.
    let missing = f
        .post(
            &[],
            &command(
                "r-3e",
                Command::CreateProject {
                    name: "New site".into(),
                    path: Some("/home/synthetic/new-site".into()),
                    create_folder: false,
                },
            ),
        )
        .await;
    assert!(
        matches!(&missing, ServerFrame::Error { error, .. } if error.code == ErrorCode::FolderMissing),
        "{missing:?}"
    );
    let made = f
        .post(
            &[],
            &command(
                "r-3f",
                Command::CreateProject {
                    name: "New site".into(),
                    path: Some("/home/synthetic/new-site".into()),
                    create_folder: true,
                },
            ),
        )
        .await;
    assert!(matches!(made, ServerFrame::Ack { .. }), "{made:?}");
    let cleared = f
        .post(
            &[],
            &command(
                "r-4",
                Command::ClearSession {
                    session_id: session_id.clone(),
                },
            ),
        )
        .await;
    assert!(matches!(
        cleared,
        ServerFrame::Ack {
            result: CommandResult::Reply { .. },
            ..
        }
    ));
    // A reply into another chat's conversation needs that chat connected:
    // this one is not, so it is refused, not lost.
    let refused = f
        .post(
            &[],
            &command(
                "r-5",
                Command::SendMessage {
                    session_id: Some("telegram:synthetic-user-1".into()),
                    text: "hi".into(),
                    attachments: Vec::new(),
                    mid_run: None,
                    project_id: None,
                    model: None,
                    effort: None,
                    in_run: None,
                    fresh_agent_session: false,
                    start_from: None,
                    worktree: None,
                },
            ),
        )
        .await;
    assert!(
        matches!(&refused, ServerFrame::Error { error, .. } if error.code == ErrorCode::NotFound),
        "{refused:?}"
    );
}

/// A snapshot lists only the chat turns `task_updated` reports and ends: a
/// background job running for the conversation is not a task there (its
/// end comes as its run's update), or a client reset from it would show the
/// conversation working, with Stop, after the job ended (live 2026-12-05).
/// The glance, a one-off read, still counts it.
#[tokio::test]
async fn a_snapshot_lists_no_task_for_a_background_job() {
    let f = fixture(RiskLevel::Medium).await;
    f.post(&[], &command("b-1", send("Start the synthetic job")))
        .await;
    let mut since = 0;
    f.poll_until(&[], &mut since, |e| {
        matches!(e, Event::TurnCompleted { .. })
    })
    .await;
    *f.agent.background.lock().unwrap() = Some("synthetic agent run".into());
    let snapshot = f.post(&[], &command("b-2", Command::GetSnapshot)).await;
    let ServerFrame::Ack {
        result: CommandResult::Snapshot { state, .. },
        ..
    } = snapshot
    else {
        panic!("{snapshot:?}");
    };
    assert!(state.running_tasks.is_empty(), "{:?}", state.running_tasks);
    let glance = f.post(&[], &command("b-3", Command::GetGlance)).await;
    let ServerFrame::Ack {
        result: CommandResult::Glance { glance },
        ..
    } = glance
    else {
        panic!("{glance:?}");
    };
    assert_eq!(glance.running_tasks.len(), 1);
}

#[tokio::test]
async fn http_mode_refuses_a_missing_or_wrong_token() {
    let f = fixture(RiskLevel::Medium).await;
    let client = reqwest::Client::new();
    let response = client
        .post(format!("http://{}/client/v1/commands", f.url))
        .json(&command("r-1", Command::GetGlance))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 401);
    let response = client
        .get(format!("http://{}/client/v1/events?since=0", f.url))
        .bearer_auth("acg_not-the-token")
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 401);
}

/// Sign-in's HTTP over one iroh connection, as a phone far from home makes
/// it.
struct IrohHttp(aidaemon_remote::RemoteConnection);

impl IrohHttp {
    async fn call(
        &self,
        request: http::Request<http_body_util::Full<bytes::Bytes>>,
    ) -> Result<aidaemon_client_core::signin::HttpReply, aidaemon_client_core::signin::SignInError>
    {
        let response =
            self.0.send(request).await.map_err(|e| {
                aidaemon_client_core::signin::SignInError::Unreachable(e.to_string())
            })?;
        Ok(aidaemon_client_core::signin::HttpReply {
            status: response.status().as_u16(),
            body: String::from_utf8_lossy(response.body()).into_owned(),
        })
    }
}

fn path_of(url: &str) -> &str {
    &url[url.find("/client/").unwrap()..]
}

impl aidaemon_client_core::signin::Http for IrohHttp {
    async fn post_json(
        &self,
        url: &str,
        body: String,
    ) -> Result<aidaemon_client_core::signin::HttpReply, aidaemon_client_core::signin::SignInError>
    {
        self.call(
            http::Request::post(path_of(url))
                .header("content-type", "application/json")
                .body(http_body_util::Full::new(bytes::Bytes::from(body)))
                .unwrap(),
        )
        .await
    }

    async fn get(
        &self,
        url: &str,
    ) -> Result<aidaemon_client_core::signin::HttpReply, aidaemon_client_core::signin::SignInError>
    {
        self.call(
            http::Request::get(path_of(url))
                .body(http_body_util::Full::default())
                .unwrap(),
        )
        .await
    }

    async fn sleep(&self, duration: Duration) {
        tokio::time::sleep(duration).await;
    }
}

fn glance_request(token: &str) -> http::Request<http_body_util::Full<bytes::Bytes>> {
    http::Request::post("/client/v1/commands")
        .header("content-type", "application/json")
        .header("authorization", format!("Bearer {token}"))
        .body(http_body_util::Full::new(bytes::Bytes::from(
            serde_json::to_vec(&command("r-iroh", Command::GetGlance)).unwrap(),
        )))
        .unwrap()
}

/// Over iroh a phone pairs and signs in with its key, and its session
/// works only from the endpoint that signed in for it: the same token from
/// another endpoint is refused, and so is the owner's local token.
#[tokio::test]
async fn over_iroh_a_device_pairs_signs_in_and_keeps_its_session_to_itself() {
    use aidaemon_remote::{Access, Relays, RemoteClient, RemoteListener, RemotePeer, SecretKey};
    let f = fixture(RiskLevel::Medium).await;
    let listener = RemoteListener::bind(
        SecretKey::generate(),
        &Relays::Disabled,
        Access::Any,
        aidaemon_client_gateway::remote_router::<RemotePeer>(f.gateway.clone()),
    )
    .await
    .unwrap();
    let daemon = listener.url().to_string();
    f.gateway.pairing().set_remote_url(Some(daemon.clone()));

    let phone = RemoteClient::bind(SecretKey::generate(), &Relays::Disabled)
        .await
        .unwrap();
    let conn = phone.connect(listener.addr()).await.unwrap();

    // The owner's local token is for the daemon's own machine.
    let refused = conn.send(glance_request(&f.token)).await.unwrap();
    assert_eq!(refused.status(), 401);

    // Pair over iroh from the offer's link, which names the daemon's
    // address; the owner approves.
    let offer = f.gateway.pairing().offer(None).await.unwrap();
    let link = aidaemon_client_core::signin::PairingLink::parse(&offer.link).unwrap();
    assert_eq!(link.remote.as_deref(), Some(daemon.as_str()));
    let request = aidaemon_client_core::signin::PairRequest {
        gateway: daemon.clone(),
        offer_id: link.offer_id.clone(),
        code: link.code.clone(),
        device_name: "Synthetic Phone".into(),
        device_kind: ClientKind::Mobile,
        fingerprint: link.fingerprint.clone(),
    };
    let http = IrohHttp(conn.clone());
    let pairing = tokio::spawn(async move {
        aidaemon_client_core::signin::pair_with(&http, &request, Duration::from_millis(20)).await
    });
    let mut approved = false;
    for _ in 0..100 {
        if f.gateway
            .pairing()
            .decide(&offer.offer_id, true)
            .await
            .is_ok()
        {
            approved = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(approved, "the redeem never reached the owner");
    let device = pairing.await.unwrap().unwrap();
    assert_eq!(device.gateway, daemon);

    // Sign in with the device key; the session works from this endpoint.
    let grant = aidaemon_client_core::signin::sign_in_with(&IrohHttp(conn.clone()), &device)
        .await
        .unwrap();
    let response = conn
        .send(glance_request(&grant.access_token))
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let frame: ServerFrame = serde_json::from_slice(response.body()).unwrap();
    assert!(
        matches!(
            frame,
            ServerFrame::Ack {
                result: CommandResult::Glance { .. },
                ..
            }
        ),
        "{frame:?}"
    );
    let mut auth = http::HeaderMap::new();
    auth.insert(
        "authorization",
        format!("Bearer {}", grant.access_token).parse().unwrap(),
    );
    assert!(conn.websocket("/client/v1/ws", &auth).await.is_ok());
    // A socket that would give its token in `hello` is not taken.
    assert!(
        conn.websocket("/client/v1/ws", &http::HeaderMap::new())
            .await
            .is_err()
    );

    // The same token from another endpoint is refused.
    let thief = RemoteClient::bind(SecretKey::generate(), &Relays::Disabled)
        .await
        .unwrap();
    let stolen = thief.connect(listener.addr()).await.unwrap();
    let response = stolen
        .send(glance_request(&grant.access_token))
        .await
        .unwrap();
    assert_eq!(response.status(), 401);

    phone.close().await;
    thief.close().await;
    listener.close().await;
}

/// Pair a device over iroh (no relay) and return what it keeps.
async fn pair_over_iroh(
    f: &Fixture,
    listener: &aidaemon_remote::RemoteListener,
) -> aidaemon_client_core::StoredDevice {
    use aidaemon_remote::{Relays, RemoteClient, SecretKey};
    let phone = RemoteClient::bind(SecretKey::generate(), &Relays::Disabled)
        .await
        .unwrap();
    let conn = phone.connect(listener.addr()).await.unwrap();
    let offer = f.gateway.pairing().offer(None).await.unwrap();
    let request = aidaemon_client_core::signin::PairRequest {
        gateway: listener.url().to_string(),
        offer_id: offer.offer_id.clone(),
        code: offer.code.clone(),
        device_name: "Synthetic Phone".into(),
        device_kind: ClientKind::Mobile,
        fingerprint: None,
    };
    let http = IrohHttp(conn);
    let pairing = tokio::spawn(async move {
        aidaemon_client_core::signin::pair_with(&http, &request, Duration::from_millis(20)).await
    });
    for _ in 0..100 {
        if f.gateway
            .pairing()
            .decide(&offer.offer_id, true)
            .await
            .is_ok()
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    pairing.await.unwrap().unwrap()
}

/// What the app loads by URL goes through the core's local bridge: a
/// command with the device's token, a signed file link (no token: the
/// signed-in endpoint is enough) and the client socket's upgrade, while a
/// device that never signed in, or a path without the bridge's secret, gets
/// nothing.
#[tokio::test]
async fn the_local_bridge_carries_requests_files_and_sockets_over_iroh() {
    use aidaemon_client_core::bridge;
    use aidaemon_client_core::remote::{self, Dialer, RemoteHttp};
    use aidaemon_remote::{Access, Relays, RemoteListener, RemotePeer, SecretKey};
    let f = fixture(RiskLevel::Medium).await;
    let listener = RemoteListener::bind(
        SecretKey::generate(),
        &Relays::Disabled,
        Access::Any,
        aidaemon_client_gateway::remote_router::<RemotePeer>(f.gateway.clone()),
    )
    .await
    .unwrap();
    // As the daemon does once remote access is up: it knows its own key.
    f.gateway
        .pairing()
        .set_remote_url(Some(listener.url().to_string()));
    remote::learn(listener.addr());
    let device = pair_over_iroh(&f, &listener).await;
    let dialer = Dialer::for_device(&device).unwrap();
    let grant = aidaemon_client_core::signin::sign_in_with(
        &RemoteHttp::new(&device.gateway, dialer.clone()).unwrap(),
        &device,
    )
    .await
    .unwrap();
    let base = bridge::base(&device.gateway, &dialer).await.unwrap();
    assert!(base.starts_with("http://127.0.0.1:"), "{base}");
    assert_eq!(bridge::base(&device.gateway, &dialer).await.unwrap(), base);
    let http = reqwest::Client::new();

    let frame: ServerFrame = http
        .post(format!("{base}/client/v1/commands"))
        .bearer_auth(&grant.access_token)
        .json(&command("b-1", Command::GetGlance))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(matches!(frame, ServerFrame::Ack { .. }), "{frame:?}");

    // A file link with a wrong signature reaches the gateway (its own 404),
    // past the guard.
    let file = http
        .get(format!("{base}/client/v1/files/f-1/not-signed/a.png"))
        .send()
        .await
        .unwrap();
    assert_eq!(file.status(), 404);
    assert_eq!(file.text().await.unwrap(), "");
    // Without the secret, the bridge itself refuses.
    let port = base
        .trim_start_matches("http://")
        .split('/')
        .next()
        .unwrap();
    let guessed = http
        .get(format!(
            "http://{port}/client/v1/files/f-1/not-signed/a.png"
        ))
        .send()
        .await
        .unwrap();
    assert_eq!(guessed.status(), 404);
    assert_eq!(guessed.text().await.unwrap(), "not found");

    // The client socket through the bridge: hello, then the gateway talks.
    let mut request =
        tokio_tungstenite::tungstenite::client::IntoClientRequest::into_client_request(format!(
            "{}/client/v1/ws",
            base.replacen("http://", "ws://", 1)
        ))
        .unwrap();
    request.headers_mut().insert(
        "authorization",
        format!("Bearer {}", grant.access_token).parse().unwrap(),
    );
    let (mut socket, _) = tokio_tungstenite::connect_async(request).await.unwrap();
    let mut machine = aidaemon_client_core::machine::LinkMachine::new(
        aidaemon_client_core::machine::ClientIdentity {
            kind: ClientKind::Mobile,
            name: "test".into(),
            version: None,
        },
        None,
        Vec::new(),
    );
    for frame in machine.opened(0) {
        socket
            .send(Message::text(serde_json::to_string(&frame).unwrap()))
            .await
            .unwrap();
    }
    let reply = tokio::time::timeout(Duration::from_secs(5), socket.next())
        .await
        .expect("the gateway answered hello")
        .unwrap()
        .unwrap();
    assert!(reply.is_text(), "{reply:?}");

    // A device that never signed in gets no file through its own bridge.
    let stranger = Dialer::Device(Box::new(SecretKey::generate()));
    let other = bridge::base(&device.gateway, &stranger).await.unwrap();
    assert_ne!(other, base);
    let refused = http
        .get(format!("{other}/client/v1/files/f-1/not-signed/a.png"))
        .send()
        .await
        .unwrap();
    assert_eq!(refused.status(), 401);
}

/// Live, through the project's relay: the app's own pairing and link
/// (sign-in, the socket, hello and resume) against a daemon known only by
/// its `iroh://` address. Needs the internet:
/// `cargo test -p aidaemon-client-gateway --test gateway the_app_link -- --ignored`.
#[tokio::test]
#[ignore = "needs the internet and the project's relay"]
async fn the_app_link_runs_over_iroh_through_a_relay() {
    use aidaemon_client_core::KeyStore as _;
    use aidaemon_client_core::link::{self, Auth, LinkConfig};
    use aidaemon_client_core::machine::{ClientIdentity, Update};
    use aidaemon_client_core::remote::{Dialer, RemoteHttp};
    use aidaemon_remote::{Access, Relays, RemoteListener, RemotePeer, SecretKey};
    let f = fixture(RiskLevel::Medium).await;
    // Admitted as the daemon admits: the key that redeemed the offer, then
    // the device's recorded keys.
    let pairing_gate = f.gateway.pairing().clone();
    let listener = RemoteListener::bind(
        SecretKey::generate(),
        &Relays::Aidaemon,
        Access::Only(std::sync::Arc::new(move |peer| {
            pairing_gate.admits(&aidaemon_remote::endpoint_hex(peer))
        })),
        aidaemon_client_gateway::remote_router::<RemotePeer>(f.gateway.clone()),
    )
    .await
    .unwrap();
    listener.online().await;
    let daemon = listener.url().to_string();
    assert!(daemon.contains("@relay.aidaemon.ai"), "{daemon}");
    println!("daemon at {daemon}");
    f.gateway.pairing().set_remote_url(Some(daemon.clone()));

    let offer = f.gateway.pairing().offer(None).await.unwrap();
    let link = aidaemon_client_core::signin::PairingLink::parse(&offer.link).unwrap();
    let request = aidaemon_client_core::signin::PairRequest {
        gateway: link.remote.clone().unwrap(),
        offer_id: link.offer_id.clone(),
        code: link.code.clone(),
        device_name: "Synthetic Phone".into(),
        device_kind: ClientKind::Mobile,
        fingerprint: link.fingerprint.clone(),
    };
    // As the app pairs: from the endpoint key it signs in from later.
    let pairing = tokio::spawn(async move {
        let key = aidaemon_client_core::signin::DeviceKey::generate();
        let http = RemoteHttp::new(&request.gateway, Dialer::for_key(&key).unwrap()).unwrap();
        aidaemon_client_core::signin::pair_with_key(
            &http,
            &request,
            key,
            Duration::from_millis(200),
        )
        .await
    });
    let mut approved = false;
    for _ in 0..150 {
        if f.gateway
            .pairing()
            .decide(&offer.offer_id, true)
            .await
            .is_ok()
        {
            approved = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    assert!(approved, "the redeem never reached the owner");
    let device = pairing.await.unwrap().unwrap();

    let dir = tempfile::tempdir().unwrap();
    let store = std::sync::Arc::new(aidaemon_client_core::FileKeyStore::new(
        dir.path().join("device.json"),
    ));
    store.save(&device).unwrap();
    let (updates_tx, mut updates) = tokio::sync::mpsc::unbounded_channel();
    let _commands = link::spawn(
        LinkConfig {
            url: aidaemon_client_core::machine::socket_url(&device.gateway),
            auth: Auth::Device(store),
            client: ClientIdentity {
                kind: ClientKind::Mobile,
                name: "test".into(),
                version: None,
            },
            device: None,
            capabilities: Vec::new(),
        },
        updates_tx,
    );
    let mut connected = false;
    let mut framed = false;
    while let Ok(Some(update)) = tokio::time::timeout(Duration::from_secs(30), updates.recv()).await
    {
        match update {
            Update::Connected => connected = true,
            Update::Frame(_) if connected => {
                framed = true;
                break;
            }
            Update::Disconnected(why) => panic!("{why:?}"),
            _ => {}
        }
    }
    assert!(
        connected && framed,
        "connected {connected}, framed {framed}"
    );

    // What the app loads by URL, through the local bridge over the relay.
    let base = aidaemon_client_core::local::reachable_base(
        &device.gateway,
        &Auth::Device(std::sync::Arc::new(
            aidaemon_client_core::FileKeyStore::new(dir.path().join("device.json")),
        )),
    )
    .await
    .unwrap();
    let file = reqwest::Client::new()
        .get(format!("{base}/client/v1/files/f-1/not-signed/a.png"))
        .send()
        .await
        .unwrap();
    assert_eq!(
        file.status(),
        404,
        "the gateway's own answer, past the guard"
    );
    listener.close().await;
}

/// A watch gets compact frames and may only deny above its risk ceiling;
/// the first answer wins and a later one gets `conflict`.
#[tokio::test]
async fn a_compact_watch_denies_above_its_ceiling_and_the_first_answer_wins() {
    let f = fixture(RiskLevel::High).await;
    let watch = [
        ("x-aidaemon-client", "watch"),
        ("x-aidaemon-device", "Synthetic Watch"),
    ];
    f.post(&watch, &command("w-1", send("Please approve the report")))
        .await;
    let mut since = 0;
    let events = f
        .poll_until(&watch, &mut since, |e| {
            matches!(e, Event::ApprovalRequested { .. })
        })
        .await;
    let Event::ApprovalRequested { approval } = events.last().unwrap() else {
        unreachable!()
    };
    assert_eq!(approval.risk, Risk::High);
    assert_eq!(approval.detail, None, "compact frames leave out the detail");
    assert_eq!(
        approval.options,
        [
            ApprovalDecision::ApproveOnce,
            ApprovalDecision::ApproveAlways,
            ApprovalDecision::Deny
        ]
    );

    // The glance a watch reads is compact too.
    let glance = f.post(&watch, &command("w-g", Command::GetGlance)).await;
    let ServerFrame::Ack {
        result: CommandResult::Glance { glance },
        ..
    } = glance
    else {
        panic!("{glance:?}");
    };
    assert_eq!(glance.pending_approvals.len(), 1);
    assert_eq!(glance.running_tasks.len(), 1);

    let resolve = |id: &str, decision| {
        command(
            id,
            Command::ResolveApproval {
                approval_id: approval.id.clone(),
                decision,
            },
        )
    };
    let refused = f
        .post(&watch, &resolve("w-2", ApprovalDecision::ApproveOnce))
        .await;
    assert!(
        matches!(&refused, ServerFrame::Error { error, .. } if error.code == ErrorCode::Forbidden),
        "{refused:?}"
    );
    let denied = f
        .post(&watch, &resolve("w-3", ApprovalDecision::Deny))
        .await;
    assert!(
        matches!(
            denied,
            ServerFrame::Ack {
                result: CommandResult::ApprovalResolved {
                    outcome: ApprovalOutcome::Denied,
                    ..
                },
                ..
            }
        ),
        "{denied:?}"
    );
    // A phone answering afterwards is told who won.
    let late = f
        .post(&[], &resolve("p-1", ApprovalDecision::ApproveOnce))
        .await;
    let ServerFrame::Error { error, .. } = &late else {
        panic!("{late:?}");
    };
    assert_eq!(error.code, ErrorCode::Conflict);
    assert!(error.message.contains("denied"), "{}", error.message);

    let events = f
        .poll_until(&watch, &mut since, |e| {
            matches!(e, Event::TurnCompleted { .. })
        })
        .await;
    assert!(events.iter().any(|e| matches!(
        e,
        Event::ApprovalResolved {
            outcome: ApprovalOutcome::Denied,
            resolved_by: Some(ResolvedBy { channel, device: Some(device) }),
            ..
        } if channel == "app" && device == "Synthetic Watch"
    )));
    let Event::TurnCompleted { text, .. } = events.last().unwrap() else {
        unreachable!()
    };
    assert_eq!(text, "Not published.");
}

/// Over a socket, a compact client gets no turn streaming; a full one does.
#[tokio::test]
async fn compact_sockets_get_no_turn_streaming() {
    let f = fixture(RiskLevel::Medium).await;
    async fn open(f: &Fixture, compact: bool) -> Socket {
        let (mut socket, _) =
            tokio_tungstenite::connect_async(format!("ws://{}/client/v1/ws", f.url))
                .await
                .unwrap();
        let hello = ClientFrame::Hello {
            version: ProtocolVersion::CURRENT,
            client: ClientInfo {
                kind: ClientKind::Tui,
                name: "test".into(),
                version: None,
                device: None,
            },
            capabilities: if compact {
                vec![Capability::Compact]
            } else {
                Vec::new()
            },
            resume_from: Some(0),
            token: Some(f.token.clone()),
        };
        socket
            .send(Message::text(serde_json::to_string(&hello).unwrap()))
            .await
            .unwrap();
        socket
    }
    let mut compact = open(&f, true).await;
    let mut full = open(&f, false).await;
    assert!(matches!(
        next(&mut compact).await,
        ServerFrame::Welcome { .. }
    ));
    assert!(matches!(next(&mut full).await, ServerFrame::Welcome { .. }));
    f.post(&[], &command("c-1", send("Build it"))).await;
    let saw_status = |frames: &[ServerFrame]| {
        frames.iter().any(|frame| {
            matches!(
                frame,
                ServerFrame::Event {
                    event: Event::TurnStatus { .. },
                    ..
                }
            )
        })
    };
    let compact_frames = until_completed(&mut compact).await;
    let full_frames = until_completed(&mut full).await;
    assert!(!saw_status(&compact_frames), "{compact_frames:?}");
    assert!(saw_status(&full_frames), "{full_frames:?}");
    // The reply streams as it is written: a full client gets it as
    // `turn_delta` chunks, a compact one gets none.
    let streamed = |frames: &[ServerFrame]| {
        frames
            .iter()
            .filter_map(|frame| match frame {
                ServerFrame::Event {
                    event: Event::TurnDelta { text, .. },
                    ..
                } => Some(text.as_str()),
                _ => None,
            })
            .collect::<String>()
    };
    assert_eq!(streamed(&full_frames), "Done.", "{full_frames:?}");
    assert_eq!(streamed(&compact_frames), "", "{compact_frames:?}");
}

type Socket =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

async fn next(socket: &mut Socket) -> ServerFrame {
    loop {
        let message = tokio::time::timeout(Duration::from_secs(10), socket.next())
            .await
            .expect("a frame in time")
            .expect("socket open")
            .unwrap();
        if let Message::Text(text) = message {
            return serde_json::from_str(&text).unwrap();
        }
    }
}

async fn until_completed(socket: &mut Socket) -> Vec<ServerFrame> {
    let mut frames = Vec::new();
    loop {
        let frame = next(socket).await;
        let done = matches!(
            frame,
            ServerFrame::Event {
                event: Event::TurnCompleted { .. },
                ..
            }
        );
        frames.push(frame);
        if done {
            // Status updates travel on their own task and may trail the
            // reply by a moment.
            while let Ok(Some(Ok(Message::Text(text)))) =
                tokio::time::timeout(Duration::from_millis(300), socket.next()).await
            {
                frames.push(serde_json::from_str(&text).unwrap());
            }
            return frames;
        }
    }
}

#[tokio::test]
async fn a_socket_with_a_bad_token_or_major_is_refused() {
    let f = fixture(RiskLevel::Medium).await;
    for (token, version, code) in [
        (
            "acg_wrong",
            ProtocolVersion::CURRENT,
            ErrorCode::Unauthorized,
        ),
        (
            f.token.as_str(),
            ProtocolVersion { major: 2, minor: 0 },
            ErrorCode::VersionUnsupported,
        ),
    ] {
        let (mut socket, _) =
            tokio_tungstenite::connect_async(format!("ws://{}/client/v1/ws", f.url))
                .await
                .unwrap();
        let hello = ClientFrame::Hello {
            version,
            client: ClientInfo {
                kind: ClientKind::Script,
                name: "test".into(),
                version: None,
                device: None,
            },
            capabilities: Vec::new(),
            resume_from: None,
            token: Some(token.to_string()),
        };
        socket
            .send(Message::text(serde_json::to_string(&hello).unwrap()))
            .await
            .unwrap();
        let frame = next(&mut socket).await;
        assert!(
            matches!(&frame, ServerFrame::Error { error, .. } if error.code == code),
            "{frame:?}"
        );
    }
}

/// A card on another chat: whoever answers first settles it, and the
/// other side is told.
#[tokio::test]
async fn an_answer_from_the_chat_settles_the_card_for_clients() {
    let f = fixture(RiskLevel::Medium).await;
    let (answer_tx, answer_rx) = oneshot::channel();
    let chat = Arc::new(Chat {
        answer: Mutex::new(Some(answer_rx)),
        asked: AtomicUsize::new(0),
    });
    f.hub.register_channel(chat.clone()).await;
    let session = "telegram:synthetic-user-1";
    let runner = aidaemon_channels::turns::TurnRunner::new(f.deps.clone());
    runner.register_session(session, "telegram").await;
    runner
        .submit(
            Arc::new(Quiet),
            aidaemon_channels::turns::Turn {
                session_id: session.into(),
                text: "approve the report".into(),
                attachments: Vec::new(),
                user_role: aidaemon_tools::semantics::UserRole::Owner,
                channel_ctx: aidaemon_channels::context::ChannelContext::private("telegram"),
                dedup_key: Some("m1".into()),
                ingress_timing: None,
            },
        )
        .await;
    let mut since = 0;
    let events = f
        .poll_until(&[], &mut since, |e| {
            matches!(e, Event::ApprovalRequested { .. })
        })
        .await;
    assert!(
        events
            .iter()
            .any(|e| matches!(e, Event::TurnStarted { origin, .. } if origin == "test"))
    );
    let Event::ApprovalRequested { approval } = events.last().unwrap() else {
        unreachable!()
    };
    assert_eq!(approval.channel.as_deref(), Some("telegram"));
    answer_tx.send(ApprovalResponse::AllowOnce).unwrap();
    let events = f
        .poll_until(&[], &mut since, |e| {
            matches!(e, Event::TurnCompleted { .. })
        })
        .await;
    assert!(events.iter().any(|e| matches!(
        e,
        Event::ApprovalResolved {
            outcome: ApprovalOutcome::ApprovedOnce,
            resolved_by: Some(ResolvedBy { channel, .. }),
            ..
        } if channel == "telegram"
    )));
    let late = f
        .post(
            &[],
            &command(
                "late",
                Command::ResolveApproval {
                    approval_id: approval.id.clone(),
                    decision: ApprovalDecision::Deny,
                },
            ),
        )
        .await;
    assert!(
        matches!(&late, ServerFrame::Error { error, .. } if error.code == ErrorCode::Conflict),
        "{late:?}"
    );
    assert_eq!(chat.asked.load(Ordering::SeqCst), 1);
    let _ = &f.gateway;
}

/// A surface that shows nothing (the test turn's own platform).
struct Quiet;

#[async_trait]
impl aidaemon_channels::turns::TurnSurface for Quiet {
    fn platform(&self) -> &'static str {
        "test"
    }
    async fn say(&self, _: &str) -> anyhow::Result<Vec<String>> {
        Ok(Vec::new())
    }
    fn show_working(
        &self,
        _: tokio_util::sync::CancellationToken,
        _: Arc<std::sync::atomic::AtomicU64>,
        _: u64,
    ) {
    }
}

// ---------------------------------------------------------------------------
// Pairing
// ---------------------------------------------------------------------------

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use p256::ecdsa::signature::Signer;
use p256::ecdsa::{Signature, SigningKey};
use p256::elliptic_curve::Generate;

/// A device: its key, and what it was given.
struct Device {
    key: SigningKey,
    device_id: String,
}

impl Fixture {
    fn http(&self) -> reqwest::Client {
        reqwest::Client::new()
    }

    async fn owner_post<T: serde::de::DeserializeOwned>(
        &self,
        path: &str,
        body: serde_json::Value,
    ) -> T {
        let response = self
            .http()
            .post(format!("http://{}{path}", self.url))
            .bearer_auth(&self.token)
            .json(&body)
            .send()
            .await
            .unwrap();
        assert!(
            response.status().is_success(),
            "{path}: {}",
            response.status()
        );
        response.json().await.unwrap()
    }

    async fn redeem(
        &self,
        offer: &PairingOffer,
        key: &SigningKey,
        scopes: Vec<Scope>,
    ) -> reqwest::Response {
        self.http()
            .post(format!("http://{}/client/v1/enrollments/redeem", self.url))
            .json(&RedeemRequest {
                offer_id: offer.offer_id.clone(),
                code: offer.code.to_lowercase(),
                device_name: "Synthetic Phone".into(),
                device_kind: ClientKind::Web,
                public_key: URL_SAFE_NO_PAD
                    .encode(key.verifying_key().to_sec1_point(false).as_bytes()),
                scopes,
            })
            .send()
            .await
            .unwrap()
    }

    /// Pair a device from a code shown on the owner's screen: redeeming it
    /// waits for the owner, who approves it on that screen.
    async fn pair(&self, scopes: Vec<Scope>) -> Device {
        let offer: PairingOffer = self
            .owner_post("/client/v1/pairing/offers", serde_json::json!({}))
            .await;
        let key = SigningKey::generate_from_rng(&mut rand::rng());
        let response = self.redeem(&offer, &key, scopes).await;
        assert_eq!(response.status(), 202);
        let enrollment: Enrollment = response.json().await.unwrap();
        assert_eq!(enrollment.state, EnrollmentState::Pending);
        let enrollment: Enrollment = self
            .owner_post(
                &format!("/client/v1/pairing/offers/{}/decision", offer.offer_id),
                serde_json::json!({"approve": true}),
            )
            .await;
        assert_eq!(enrollment.state, EnrollmentState::Approved);
        Device {
            key,
            device_id: enrollment.device_id.unwrap(),
        }
    }

    async fn sign_in(&self, device: &Device) -> reqwest::Response {
        self.sign_in_at(&self.url, device).await
    }

    /// Sign `device` in at `url` (another listener of this gateway).
    async fn sign_in_at(&self, url: &str, device: &Device) -> reqwest::Response {
        self.sign_in_for(url, device, &format!("http://{url}"))
            .await
    }

    /// Sign `device` in at `url` with a signature naming `audience` (the
    /// daemon it means to reach).
    async fn sign_in_for(&self, url: &str, device: &Device, audience: &str) -> reqwest::Response {
        let response = self
            .http()
            .post(format!("http://{url}/client/v1/sessions/challenge"))
            .json(&ChallengeRequest {
                device_id: device.device_id.clone(),
                endpoint: None,
            })
            .send()
            .await
            .unwrap();
        if !response.status().is_success() {
            return response;
        }
        let challenge: Challenge = response.json().await.unwrap();
        let signature: Signature = device.key.sign(
            challenge_message_v2(&challenge.challenge_id, &challenge.nonce, audience, None)
                .as_bytes(),
        );
        self.http()
            .post(format!("http://{url}/client/v1/sessions"))
            .json(&SessionRequest {
                challenge_id: challenge.challenge_id,
                signature: URL_SAFE_NO_PAD.encode(signature.to_bytes()),
                audience: Some(audience.to_string()),
            })
            .send()
            .await
            .unwrap()
    }

    async fn post_as(&self, token: &str, frame: &ClientFrame) -> ServerFrame {
        self.http()
            .post(format!("http://{}/client/v1/commands", self.url))
            .bearer_auth(token)
            .json(frame)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap()
    }
}

/// Through a tunnel the owner's local token, which is for this computer,
/// is refused in the header and in a socket's `hello`; on the loopback
/// listener it is refused too once a reverse proxy forwarded the request.
/// A paired device signs in and works as anywhere.
#[tokio::test]
async fn a_tunnel_takes_paired_devices_never_the_local_token() {
    let f = fixture(RiskLevel::Medium).await;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let tunnel = format!("127.0.0.1:{}", listener.local_addr().unwrap().port());
    let app = aidaemon_client_gateway::exposed_router(f.gateway.clone());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let glance = |url: &str, token: &str| {
        reqwest::Client::new()
            .post(format!("http://{url}/client/v1/commands"))
            .bearer_auth(token)
            .json(&command("r-tunnel", Command::GetGlance))
    };

    assert_eq!(glance(&f.url, &f.token).send().await.unwrap().status(), 200);
    assert_eq!(
        glance(&tunnel, &f.token).send().await.unwrap().status(),
        401
    );
    let forwarded = glance(&f.url, &f.token)
        .header("x-forwarded-for", "203.0.113.7")
        .send()
        .await
        .unwrap();
    assert_eq!(forwarded.status(), 401);

    let (mut socket, _) = tokio_tungstenite::connect_async(format!("ws://{tunnel}/client/v1/ws"))
        .await
        .unwrap();
    let hello = ClientFrame::Hello {
        version: ProtocolVersion::CURRENT,
        client: ClientInfo {
            kind: ClientKind::Web,
            name: "test".into(),
            version: None,
            device: None,
        },
        capabilities: Vec::new(),
        resume_from: None,
        token: Some(f.token.clone()),
    };
    socket
        .send(tokio_tungstenite::tungstenite::Message::text(
            serde_json::to_string(&hello).unwrap(),
        ))
        .await
        .unwrap();
    let reply = socket.next().await.unwrap().unwrap();
    let frame: ServerFrame = serde_json::from_str(reply.to_text().unwrap()).unwrap();
    assert!(
        matches!(
            frame,
            ServerFrame::Error { ref error, .. } if error.code == ErrorCode::Unauthorized
        ),
        "{frame:?}"
    );

    let phone = f.pair(vec![Scope::Observe, Scope::Chat]).await;
    let grant: AccessGrant = f.sign_in(&phone).await.json().await.unwrap();
    let works = glance(&tunnel, &grant.access_token).send().await.unwrap();
    assert_eq!(works.status(), 200);
}

/// iroh is one transport of several: any transport that puts its peer's
/// key on each request gets the same guard. Here a stand-in transport
/// (a fixed 32-byte key) serves the routes; the local token is refused and
/// a paired device's token works only from the key that signed in for it.
#[tokio::test]
async fn any_transport_with_a_peer_key_gets_the_remote_guard() {
    #[derive(Clone)]
    struct Key([u8; 32]);
    async fn tag(
        axum::extract::State(key): axum::extract::State<Key>,
        mut request: axum::extract::Request,
        next: axum::middleware::Next,
    ) -> axum::response::Response {
        request.extensions_mut().insert(key.0);
        next.run(request).await
    }
    let f = fixture(RiskLevel::Medium).await;
    let serve = |key: [u8; 32]| {
        let app = aidaemon_client_gateway::remote_router::<[u8; 32]>(f.gateway.clone())
            .layer(axum::middleware::from_fn_with_state(Key(key), tag));
        async move {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("127.0.0.1:{}", listener.local_addr().unwrap().port());
            tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            url
        }
    };
    let daemon = "6b".repeat(32);
    f.gateway
        .pairing()
        .set_remote_url(Some(format!("iroh://{daemon}@relay.example.test")));
    let mine = serve([7; 32]).await;
    let other = serve([8; 32]).await;
    let glance = |url: &str, token: &str| {
        reqwest::Client::new()
            .post(format!("http://{url}/client/v1/commands"))
            .bearer_auth(token)
            .json(&command("r-any", Command::GetGlance))
    };
    assert_eq!(glance(&mine, &f.token).send().await.unwrap().status(), 401);

    let phone = f.pair(vec![Scope::Observe, Scope::Chat]).await;
    let grant: AccessGrant = f
        .sign_in_for(&mine, &phone, &format!("iroh:{daemon}"))
        .await
        .json()
        .await
        .unwrap();
    assert_eq!(
        glance(&mine, &grant.access_token)
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    assert_eq!(
        glance(&other, &grant.access_token)
            .send()
            .await
            .unwrap()
            .status(),
        401
    );
}

/// Over a peer-to-peer transport the client socket signs itself in: its
/// upgrade carries a proof for this daemon and the peer's key, and opens
/// with no token at all. The same proof again, a proof sent from another
/// peer, and one before the device ever signed in from that peer are
/// refused (the client then signs in with a challenge).
#[tokio::test]
async fn a_socket_signs_itself_in_once_from_its_own_peer() {
    #[derive(Clone)]
    struct Key([u8; 32]);
    async fn tag(
        axum::extract::State(key): axum::extract::State<Key>,
        mut request: axum::extract::Request,
        next: axum::middleware::Next,
    ) -> axum::response::Response {
        request.extensions_mut().insert(key.0);
        next.run(request).await
    }
    let f = fixture(RiskLevel::Medium).await;
    let daemon = "5a".repeat(32);
    f.gateway
        .pairing()
        .set_remote_url(Some(format!("iroh://{daemon}@relay.example.test")));
    let serve = |key: [u8; 32]| {
        let app = aidaemon_client_gateway::remote_router::<[u8; 32]>(f.gateway.clone())
            .layer(axum::middleware::from_fn_with_state(Key(key), tag));
        async move {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("127.0.0.1:{}", listener.local_addr().unwrap().port());
            tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            url
        }
    };
    let (mine_key, other_key) = ([7u8; 32], [8u8; 32]);
    let mine = serve(mine_key).await;
    let other = serve(other_key).await;
    let phone = f.pair(vec![Scope::Observe, Scope::Chat]).await;
    let proof = |endpoint: [u8; 32]| {
        let nonce = format!("{:032x}", rand::random::<u128>());
        let at = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis() as u64;
        let message = socket_sign_in_message(
            &daemon,
            &hex::encode(endpoint),
            &phone.device_id,
            at,
            &nonce,
        );
        let signature: Signature = phone.key.sign(message.as_bytes());
        serde_json::to_string(&SocketSignIn {
            device_id: phone.device_id.clone(),
            issued_at_ms: at,
            nonce,
            signature: URL_SAFE_NO_PAD.encode(signature.to_bytes()),
        })
        .unwrap()
    };
    let open = |url: String, proof: String| async move {
        let mut request =
            tokio_tungstenite::tungstenite::client::IntoClientRequest::into_client_request(
                format!("ws://{url}/client/v1/ws"),
            )
            .unwrap();
        request
            .headers_mut()
            .insert(SOCKET_SIGN_IN_HEADER, proof.parse().unwrap());
        tokio_tungstenite::connect_async(request).await
    };
    let refused = |result: Result<_, tokio_tungstenite::tungstenite::Error>| match result {
        Err(tokio_tungstenite::tungstenite::Error::Http(response)) => response.status().as_u16(),
        Err(other) => panic!("{other}"),
        Ok(_) => panic!("opened"),
    };

    // Never signed in from this peer: a challenge first.
    assert_eq!(refused(open(mine.clone(), proof(mine_key)).await), 401);
    let first: AccessGrant = f
        .sign_in_for(&mine, &phone, &format!("iroh:{daemon}"))
        .await
        .json()
        .await
        .unwrap();
    assert!(!first.access_token.is_empty());

    // Now one round trip: no token in the upgrade or the hello.
    let signed = proof(mine_key);
    let (mut socket, _) = open(mine.clone(), signed.clone()).await.unwrap();
    let hello = ClientFrame::Hello {
        version: ProtocolVersion::CURRENT,
        client: ClientInfo {
            kind: ClientKind::Web,
            name: "test".into(),
            version: None,
            device: None,
        },
        capabilities: Vec::new(),
        resume_from: None,
        token: None,
    };
    socket
        .send(Message::text(serde_json::to_string(&hello).unwrap()))
        .await
        .unwrap();
    let frame = next(&mut socket).await;
    assert!(matches!(frame, ServerFrame::Welcome { .. }), "{frame:?}");

    // The same proof again: refused.
    assert_eq!(refused(open(mine.clone(), signed).await), 401);
    // A proof made for this peer, sent from another: refused.
    assert_eq!(refused(open(other.clone(), proof(mine_key)).await), 401);
    // Malformed: refused.
    assert_eq!(refused(open(mine.clone(), "{}".into()).await), 401);
}

/// The daemon's iroh handshake admits only what pairing admits: a stranger
/// is dropped while nothing is pairing, and let through to pair while an
/// offer is open.
#[tokio::test]
async fn over_iroh_a_stranger_is_dropped_unless_a_pairing_is_open() {
    use aidaemon_remote::{Access, Relays, RemoteClient, RemoteListener, RemotePeer, SecretKey};
    let f = fixture(RiskLevel::Medium).await;
    f.gateway.pairing().load_admission().await.unwrap();
    let pairing = f.gateway.pairing().clone();
    let listener = RemoteListener::bind(
        SecretKey::generate(),
        &Relays::Disabled,
        Access::Only(Arc::new(move |peer| {
            pairing.admits(&aidaemon_remote::endpoint_hex(peer))
        })),
        aidaemon_client_gateway::remote_router::<RemotePeer>(f.gateway.clone()),
    )
    .await
    .unwrap();

    let stranger = RemoteClient::bind(SecretKey::generate(), &Relays::Disabled)
        .await
        .unwrap();
    let dropped = match stranger.connect(listener.addr()).await {
        Ok(conn) => conn.send(glance_request("acs_none")).await.is_err(),
        Err(_) => true,
    };
    assert!(dropped, "a stranger got past the handshake");

    f.gateway.pairing().offer(None).await.unwrap();
    let pairer = RemoteClient::bind(SecretKey::generate(), &Relays::Disabled)
        .await
        .unwrap();
    let conn = pairer.connect(listener.addr()).await.unwrap();
    let response = conn.send(glance_request("acs_none")).await.unwrap();
    // Through the handshake; the peer guard still wants a sign-in.
    assert_eq!(response.status(), 401);
}

/// Redeeming an offer over iroh closes the handshake to every other key:
/// a stranger arriving after the redeem is dropped, and once the owner
/// approves, the redeemer's key is the new device's and still let in.
#[tokio::test]
async fn over_iroh_redeeming_an_offer_admits_only_the_redeemer() {
    use aidaemon_remote::{
        Access, Relays, RemoteClient, RemoteListener, RemotePeer, SecretKey, endpoint_hex,
    };
    let f = fixture(RiskLevel::Medium).await;
    f.gateway.pairing().load_admission().await.unwrap();
    let pairing = f.gateway.pairing().clone();
    let listener = RemoteListener::bind(
        SecretKey::generate(),
        &Relays::Disabled,
        Access::Only(Arc::new(move |peer| pairing.admits(&endpoint_hex(peer)))),
        aidaemon_client_gateway::remote_router::<RemotePeer>(f.gateway.clone()),
    )
    .await
    .unwrap();
    let dropped = |client: RemoteClient| {
        let addr = listener.addr();
        async move {
            match client.connect(addr).await {
                Ok(conn) => conn.send(glance_request("acs_none")).await.is_err(),
                Err(_) => true,
            }
        }
    };

    let offer = f.gateway.pairing().offer(None).await.unwrap();
    let phone_key = SecretKey::generate();
    let phone_id = endpoint_hex(&phone_key.public());
    let phone = RemoteClient::bind(phone_key, &Relays::Disabled)
        .await
        .unwrap();
    let conn = phone.connect(listener.addr()).await.unwrap();
    let key = SigningKey::generate_from_rng(&mut rand::rng());
    let redeem = http::Request::post("/client/v1/enrollments/redeem")
        .header("content-type", "application/json")
        .body(http_body_util::Full::new(bytes::Bytes::from(
            serde_json::to_vec(&RedeemRequest {
                offer_id: offer.offer_id.clone(),
                code: offer.code.clone(),
                device_name: "Synthetic Phone".into(),
                device_kind: ClientKind::Mobile,
                public_key: URL_SAFE_NO_PAD
                    .encode(key.verifying_key().to_sec1_point(false).as_bytes()),
                scopes: Vec::new(),
            })
            .unwrap(),
        )))
        .unwrap();
    let response = conn.send(redeem).await.unwrap();
    assert!(response.status().is_success(), "{}", response.status());

    let stranger = RemoteClient::bind(SecretKey::generate(), &Relays::Disabled)
        .await
        .unwrap();
    assert!(
        dropped(stranger).await,
        "a stranger got in after the redeem"
    );
    assert!(f.gateway.pairing().admits(&phone_id), "the redeemer waits");

    f.gateway
        .pairing()
        .decide(&offer.offer_id, true)
        .await
        .unwrap();
    assert!(f.gateway.pairing().admits(&phone_id));
    let late = RemoteClient::bind(SecretKey::generate(), &Relays::Disabled)
        .await
        .unwrap();
    assert!(dropped(late).await, "the pairing left the door open");
}

#[tokio::test]
async fn the_loopback_listener_refuses_a_rebound_host() {
    let f = fixture(RiskLevel::Medium).await;
    let page = |host: &'static str| {
        f.http()
            .get(format!("http://{}/client/v1/pair", f.url))
            .header("host", host)
            .send()
    };
    // A page on its own domain, pointed at this computer, reads nothing.
    assert_eq!(page("attacker.example").await.unwrap().status(), 403);
    assert_eq!(page("localhost").await.unwrap().status(), 200);
    let own = f
        .http()
        .get(format!("http://{}/client/v1/pair", f.url))
        .send()
        .await
        .unwrap();
    assert_eq!(own.status(), 200);
}

#[tokio::test]
async fn a_code_shown_on_the_owners_screen_waits_for_the_owner() {
    let f = fixture(RiskLevel::Medium).await;
    let offer: PairingOffer = f
        .owner_post("/client/v1/pairing/offers", serde_json::json!({}))
        .await;
    // Whoever saw the code (over a shoulder, on a shared screen) redeems it
    // first: it is not paired until the owner says so.
    let key = SigningKey::generate_from_rng(&mut rand::rng());
    let response = f.redeem(&offer, &key, Vec::new()).await;
    assert_eq!(response.status(), 202);
    let enrollment: Enrollment = response.json().await.unwrap();
    assert_eq!(enrollment.state, EnrollmentState::Pending);
    assert_eq!(enrollment.device_id, None);
    // A phone with the default scopes would get a shell: the prompt says so.
    assert!(enrollment.grants_shell());
    let denied: Enrollment = f
        .owner_post(
            &format!("/client/v1/pairing/offers/{}/decision", offer.offer_id),
            serde_json::json!({"approve": false}),
        )
        .await;
    assert_eq!(denied.state, EnrollmentState::Denied);
    assert_eq!(denied.device_id, None);
}

#[tokio::test]
async fn a_device_pairs_signs_in_and_is_held_to_its_scopes() {
    let f = fixture(RiskLevel::Medium).await;
    // A wrong code does not redeem.
    let offer: PairingOffer = f
        .owner_post("/client/v1/pairing/offers", serde_json::json!({}))
        .await;
    assert!(offer.link.starts_with("aidaemon-pair:?gateway="));
    let mut wrong = offer.clone();
    wrong.code = "AAAA-AAAA".into();
    let key = SigningKey::generate_from_rng(&mut rand::rng());
    assert_eq!(f.redeem(&wrong, &key, Vec::new()).await.status(), 401);

    // A screen that may only watch.
    let kiosk = f.pair(vec![Scope::Observe]).await;
    let grant: AccessGrant = f.sign_in(&kiosk).await.json().await.unwrap();
    assert_eq!(grant.scopes, vec![Scope::Observe]);
    let refused = f
        .post_as(&grant.access_token, &command("k-1", send("hi")))
        .await;
    assert!(
        matches!(&refused, ServerFrame::Error { error, .. } if error.code == ErrorCode::Forbidden),
        "{refused:?}"
    );
    let glance = f
        .post_as(&grant.access_token, &command("k-2", Command::GetGlance))
        .await;
    assert!(matches!(glance, ServerFrame::Ack { .. }), "{glance:?}");
    // Devices cannot manage devices.
    let response = f
        .http()
        .get(format!("http://{}/client/v1/devices", f.url))
        .bearer_auth(&grant.access_token)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 403);

    // A signature from another key does not sign in.
    let impostor = Device {
        key: SigningKey::generate_from_rng(&mut rand::rng()),
        device_id: kiosk.device_id.clone(),
    };
    assert_eq!(f.sign_in(&impostor).await.status(), 401);

    let devices: Vec<DeviceInfo> = f
        .http()
        .get(format!("http://{}/client/v1/devices", f.url))
        .bearer_auth(&f.token)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(devices.len(), 1);
    assert_eq!(devices[0].name, "Synthetic Phone");
    assert!(devices[0].last_seen_ms.is_some());
}

/// A headset shows a code; the owner types it on a device they already
/// use; the headset finds its pairing link, sealed for that code, in its
/// mailbox, redeems the offer as a headset and is paired at once.
#[tokio::test]
async fn a_headset_pairs_by_the_code_it_shows() {
    use aidaemon_client_gateway::headset_code;
    let f = fixture(RiskLevel::Medium).await;
    let refused = f
        .post_as(
            &f.token,
            &command(
                "h-0",
                Command::PairHeadset {
                    code: "K7Q2".into(),
                },
            ),
        )
        .await;
    assert!(
        matches!(&refused, ServerFrame::Error { error, .. } if error.code == ErrorCode::Invalid),
        "{refused:?}"
    );
    let typed = "k7q2 9f4m xw3t";
    let code = headset_code::parse(typed).unwrap();
    let mailbox = format!("http://{}/client/v1/headset-pair/{}", f.url, code.nameplate);
    let key = SigningKey::generate_from_rng(&mut rand::rng());
    let headset = async {
        // The headset waits on its mailbox.
        let sealed = loop {
            let response = f.http().get(&mailbox).send().await.unwrap();
            if response.status().is_success() {
                break response.text().await.unwrap();
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        };
        let other = headset_code::parse("K7Q2 9F4M XW3V").unwrap();
        assert!(
            headset_code::open(&other, &sealed).is_none(),
            "only its code opens it"
        );
        let link: serde_json::Value =
            serde_json::from_slice(&headset_code::open(&code, &sealed).unwrap()).unwrap();
        let redeem = |kind: ClientKind, key: &SigningKey| RedeemRequest {
            offer_id: link["offer"].as_str().unwrap().into(),
            code: link["code"].as_str().unwrap().into(),
            device_name: "Synthetic Quest".into(),
            device_kind: kind,
            public_key: URL_SAFE_NO_PAD.encode(key.verifying_key().to_sec1_point(false).as_bytes()),
            scopes: Vec::new(),
        };
        // The link pairs a headset only, never a phone with a shell.
        let phone = f
            .http()
            .post(format!("http://{}/client/v1/enrollments/redeem", f.url))
            .json(&redeem(ClientKind::Web, &key))
            .send()
            .await
            .unwrap();
        assert_eq!(phone.status(), 400);
        let response = f
            .http()
            .post(format!("http://{}/client/v1/enrollments/redeem", f.url))
            .json(&redeem(ClientKind::Headset, &key))
            .send()
            .await
            .unwrap();
        assert!(response.status().is_success(), "{}", response.status());
        let enrollment: Enrollment = response.json().await.unwrap();
        assert_eq!(enrollment.state, EnrollmentState::Approved);
        enrollment.device_id.unwrap()
    };
    let pair = command("h-1", Command::PairHeadset { code: typed.into() });
    let owner = f.post_as(&f.token, &pair);
    let (paired, device_id) = tokio::join!(owner, headset);
    assert!(
        matches!(&paired, ServerFrame::Ack { result: CommandResult::HeadsetPaired { name }, .. } if name == "Synthetic Quest"),
        "{paired:?}"
    );
    // Its reach is a headset's: watch, talk, approve.
    let grant: AccessGrant = f
        .sign_in(&Device { key, device_id })
        .await
        .json()
        .await
        .unwrap();
    assert_eq!(
        grant.scopes,
        vec![Scope::Observe, Scope::Chat, Scope::Approve]
    );
    // The mailbox is empty again.
    assert_eq!(f.http().get(&mailbox).send().await.unwrap().status(), 404);
}

#[tokio::test]
async fn revoking_a_device_closes_its_socket_and_its_tokens() {
    let f = fixture(RiskLevel::Medium).await;
    let phone = f.pair(Vec::new()).await;
    let grant: AccessGrant = f.sign_in(&phone).await.json().await.unwrap();
    let (mut socket, _) = tokio_tungstenite::connect_async(format!("ws://{}/client/v1/ws", f.url))
        .await
        .unwrap();
    let hello = ClientFrame::Hello {
        version: ProtocolVersion::CURRENT,
        client: ClientInfo {
            kind: ClientKind::Web,
            name: "web".into(),
            version: None,
            device: None,
        },
        capabilities: Vec::new(),
        resume_from: None,
        token: Some(grant.access_token.clone()),
    };
    socket
        .send(Message::text(serde_json::to_string(&hello).unwrap()))
        .await
        .unwrap();
    assert!(matches!(
        next(&mut socket).await,
        ServerFrame::Welcome { .. }
    ));
    let _: Vec<DeviceInfo> = f
        .owner_post(
            &format!("/client/v1/devices/{}/revoke", phone.device_id),
            serde_json::json!({}),
        )
        .await;
    loop {
        let frame = next(&mut socket).await;
        if let ServerFrame::Error { error, .. } = frame {
            assert_eq!(error.code, ErrorCode::Unauthorized);
            break;
        }
    }
    let response = f
        .http()
        .post(format!("http://{}/client/v1/commands", f.url))
        .bearer_auth(&grant.access_token)
        .json(&command("r-1", Command::GetGlance))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 401);
    assert_eq!(f.sign_in(&phone).await.status(), 401);
}

/// An offer made in a chat is confirmed there, with an approval card.
#[tokio::test]
async fn a_pairing_made_in_a_chat_is_confirmed_there() {
    let f = fixture(RiskLevel::Medium).await;
    let (answer_tx, answer_rx) = oneshot::channel();
    let chat = Arc::new(Chat {
        answer: Mutex::new(Some(answer_rx)),
        asked: AtomicUsize::new(0),
    });
    f.hub.register_channel(chat.clone()).await;
    aidaemon_channels::turns::TurnRunner::new(f.deps.clone())
        .register_session("telegram:synthetic-user-1", "telegram")
        .await;
    let offer: PairingOffer = f
        .owner_post(
            "/client/v1/pairing/offers",
            serde_json::json!({"confirm_in_session": "telegram:synthetic-user-1"}),
        )
        .await;
    let key = SigningKey::generate_from_rng(&mut rand::rng());
    let pending: Enrollment = f
        .redeem(&offer, &key, Vec::new())
        .await
        .json()
        .await
        .unwrap();
    assert_eq!(pending.state, EnrollmentState::Pending);
    assert_eq!(pending.fingerprint, offer.fingerprint);
    for _ in 0..200 {
        if chat.asked.load(Ordering::SeqCst) > 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    answer_tx.send(ApprovalResponse::AllowOnce).unwrap();
    let mut state = EnrollmentState::Pending;
    for _ in 0..200 {
        let enrollment: Enrollment = f
            .http()
            .get(format!(
                "http://{}/client/v1/enrollments/{}",
                f.url, offer.offer_id
            ))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        state = enrollment.state;
        if state != EnrollmentState::Pending {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(state, EnrollmentState::Approved);
}

/// Without an installed web build, `/client/v1/app` says so and how to get
/// it; the old built-in client's modules are gone.
#[tokio::test]
async fn the_app_path_explains_a_missing_web_build() {
    let f = fixture(RiskLevel::Medium).await;
    let page = f
        .http()
        .get(format!("http://{}/client/v1/app", f.url))
        .send()
        .await
        .unwrap();
    assert_eq!(page.status(), 200);
    assert!(
        page.headers()["content-security-policy"]
            .to_str()
            .unwrap()
            .contains("default-src 'none'")
    );
    let text = page.text().await.unwrap();
    assert!(text.contains("not installed"));
    assert!(text.contains("nsh package --target web"));
    assert!(!text.contains("<script"));
    let gone = f
        .http()
        .get(format!("http://{}/client/v1/app/app.js", f.url))
        .send()
        .await
        .unwrap();
    assert_eq!(gone.status(), 404);
}

/// A pairing link opens the gateway's own page, which hands the offer in
/// its fragment to the phone app or the web app; nothing else serves it.
#[tokio::test]
async fn the_pairing_page_is_served_by_the_gateway() {
    let f = fixture(RiskLevel::Medium).await;
    let page = f
        .http()
        .get(format!("http://{}/client/v1/pair", f.url))
        .send()
        .await
        .unwrap();
    assert_eq!(page.status(), 200);
    assert_eq!(page.headers()["referrer-policy"], "no-referrer");
    let text = page.text().await.unwrap();
    assert!(text.contains("scheme=aidaemon-pair"));
    assert!(text.contains("'/client/v1/app#offer='"));
    assert!(!text.contains("__WEB_APP__"));
}

/// The shared client core pairs a device with its own key, signs in with a
/// signed challenge and holds a socket on the grant, against this router.
#[tokio::test]
async fn the_client_core_pairs_and_signs_in_with_a_device_key() {
    use aidaemon_client_core::keystore::{KeyStore, MemoryKeyStore};
    use aidaemon_client_core::link::{self, Auth, ClientIdentity, LinkConfig, Update};
    use aidaemon_client_core::signin::{self, PairRequest};

    let f = fixture(RiskLevel::Medium).await;
    let offer: PairingOffer = f
        .owner_post("/client/v1/pairing/offers", serde_json::json!({}))
        .await;
    let base = format!("http://{}", f.url);
    let request = PairRequest {
        gateway: base.clone(),
        offer_id: offer.offer_id.clone(),
        code: offer.code.clone(),
        device_name: "Synthetic Desktop".into(),
        device_kind: ClientKind::Desktop,
        fingerprint: Some(offer.fingerprint.clone()),
    };
    // A code shown on the owner's screen waits for the owner there.
    let pairing = tokio::spawn({
        let request = request.clone();
        async move { signin::pair(&reqwest::Client::new(), &request, Duration::from_millis(20)).await }
    });
    let decision = format!("/client/v1/pairing/offers/{}/decision", offer.offer_id);
    let mut approved = false;
    for _ in 0..500 {
        let status: Enrollment = f
            .http()
            .get(format!(
                "http://{}/client/v1/pairing/offers/{}",
                f.url, offer.offer_id
            ))
            .bearer_auth(&f.token)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        if status.state == EnrollmentState::Pending {
            let _: Enrollment = f
                .owner_post(&decision, serde_json::json!({"approve": true}))
                .await;
            approved = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(approved, "the redeemed offer never waited for the owner");
    let device = pairing.await.unwrap().unwrap();
    assert_eq!(device.gateway, base);

    // A direct sign-in gets a grant for this device.
    let grant = signin::sign_in(&reqwest::Client::new(), &device)
        .await
        .unwrap();
    assert_eq!(grant.device_id, device.device_id);

    // The link signs in by itself and speaks the protocol on the grant.
    let store = Arc::new(MemoryKeyStore::default());
    store.save(&device).unwrap();
    let (updates_tx, mut updates) = mpsc::unbounded_channel();
    let commands = link::spawn(
        LinkConfig {
            url: format!("ws://{}/client/v1/ws", f.url),
            auth: Auth::Device(store),
            client: ClientIdentity {
                kind: ClientKind::Desktop,
                name: "synthetic-desktop".into(),
                version: None,
            },
            device: None,
            capabilities: Vec::new(),
        },
        updates_tx,
    );
    commands
        .send(("core-1".into(), Command::GetGlance))
        .unwrap();
    let mut welcomed = false;
    loop {
        let update = tokio::time::timeout(Duration::from_secs(10), updates.recv())
            .await
            .expect("an update in time")
            .expect("the link runs");
        match update {
            Update::Disconnected(disconnect) => panic!("dropped: {disconnect:?}"),
            Update::Frame(ServerFrame::Welcome { .. }) => welcomed = true,
            Update::Frame(ServerFrame::Ack { request_id, .. }) if request_id == "core-1" => break,
            _ => {}
        }
    }
    assert!(welcomed);
}

// ---------------------------------------------------------------------------
// The agent-driven view
// ---------------------------------------------------------------------------

/// A socket with these capabilities, past its welcome.
async fn socket_with(f: &Fixture, capabilities: Vec<Capability>) -> Socket {
    let (mut socket, _) = tokio_tungstenite::connect_async(format!("ws://{}/client/v1/ws", f.url))
        .await
        .unwrap();
    let hello = ClientFrame::Hello {
        version: ProtocolVersion::CURRENT,
        client: ClientInfo {
            kind: ClientKind::Tui,
            name: "test".into(),
            version: None,
            device: None,
        },
        capabilities,
        resume_from: Some(0),
        token: Some(f.token.clone()),
    };
    socket
        .send(Message::text(serde_json::to_string(&hello).unwrap()))
        .await
        .unwrap();
    let ServerFrame::Welcome {
        server_capabilities,
        ..
    } = next(&mut socket).await
    else {
        panic!("welcome first");
    };
    assert!(server_capabilities.contains(&Capability::ViewActions));
    socket
}

/// Send `frame` on `socket` and read until its ack; every frame before it.
async fn command_on(socket: &mut Socket, frame: &ClientFrame) -> (CommandResult, Vec<ServerFrame>) {
    socket
        .send(Message::text(serde_json::to_string(frame).unwrap()))
        .await
        .unwrap();
    let mut seen = Vec::new();
    loop {
        match next(socket).await {
            ServerFrame::Ack { result, .. } => return (result, seen),
            other => seen.push(other),
        }
    }
}

/// Every view action the socket gets within `wait`.
async fn view_actions_within(socket: &mut Socket, wait: Duration) -> Vec<ViewAction> {
    let mut actions = Vec::new();
    let until = tokio::time::Instant::now() + wait;
    while let Ok(Some(Ok(message))) = tokio::time::timeout_at(until, socket.next()).await {
        if let Message::Text(text) = message
            && let ServerFrame::Event {
                event: Event::ViewAction { action, .. },
                seq,
                ..
            } = serde_json::from_str(&text).unwrap()
        {
            assert_eq!(seq, None, "view actions are never logged");
            actions.push(action);
        }
    }
    actions
}

/// The view action goes to the connection that sent the turn's message and
/// declared the capability; a client without it, or one that only watches,
/// is never sent the event, and a message from a client that cannot be
/// moved leaves the session without a target.
#[tokio::test]
async fn a_view_action_reaches_only_the_capable_sender() {
    let f = fixture(RiskLevel::Medium).await;
    let mut sender = socket_with(&f, vec![Capability::ViewActions]).await;
    let mut plain = socket_with(&f, Vec::new()).await;
    let mut watcher = socket_with(&f, vec![Capability::ViewActions]).await;
    let (result, _) =
        command_on(&mut sender, &command("v-1", send("Show me what's waiting"))).await;
    let CommandResult::MessageAccepted { session_id, .. } = result else {
        panic!("accepted");
    };
    assert!(f.gateway.views().can_show(&session_id));
    f.gateway
        .views()
        .show(
            &session_id,
            ViewAction::OpenSession {
                session_id: session_id.clone(),
            },
            "You asked to see it",
        )
        .unwrap();
    assert_eq!(
        view_actions_within(&mut sender, Duration::from_millis(500)).await,
        vec![ViewAction::OpenSession {
            session_id: session_id.clone()
        }]
    );
    assert!(
        view_actions_within(&mut plain, Duration::from_millis(300))
            .await
            .is_empty()
    );
    assert!(
        view_actions_within(&mut watcher, Duration::from_millis(300))
            .await
            .is_empty()
    );
    // Nothing of it reached the log, so no later replay can move a view.
    let logged = f.gateway.bus().after(0, 500).await.unwrap();
    assert!(!logged.iter().any(|frame| matches!(
        frame,
        ServerFrame::Event {
            event: Event::ViewAction { .. },
            ..
        }
    )));

    // A message into the same session over HTTP (no capability) clears the
    // target: the next turn cannot move anyone.
    let ack = f
        .post(
            &[],
            &command(
                "v-2",
                Command::SendMessage {
                    session_id: Some(session_id.clone()),
                    text: "Carry on".into(),
                    attachments: Vec::new(),
                    mid_run: None,
                    project_id: None,
                    model: None,
                    effort: None,
                    in_run: None,
                    fresh_agent_session: false,
                    start_from: None,
                    worktree: None,
                },
            ),
        )
        .await;
    assert!(matches!(ack, ServerFrame::Ack { .. }), "{ack:?}");
    assert!(!f.gateway.views().can_show(&session_id));
    assert_eq!(
        f.gateway
            .views()
            .show(&session_id, ViewAction::NewSession, "again"),
        Err(aidaemon_client_gateway::ViewError::NoClient)
    );
    // A session of another chat never has a target.
    assert!(!f.gateway.views().can_show("telegram:synthetic-user-1"));
}

/// No view action can resolve an approval: with a card waiting, every kind
/// of view action (pointing at that very card where it can) is delivered,
/// and the card is still pending, no answer is logged and the turn that
/// asked is still waiting for the owner.
#[tokio::test]
async fn no_view_action_can_resolve_an_approval() {
    let f = fixture(RiskLevel::Medium).await;
    let mut socket = socket_with(&f, vec![Capability::ViewActions]).await;
    let (result, _) = command_on(&mut socket, &command("v-1", send("Please approve this"))).await;
    let CommandResult::MessageAccepted { session_id, .. } = result else {
        panic!("accepted");
    };
    let approval_id = loop {
        if let ServerFrame::Event {
            event: Event::ApprovalRequested { approval },
            ..
        } = next(&mut socket).await
        {
            break approval.id;
        }
    };
    let every_action = [
        ViewAction::OpenSession {
            session_id: session_id.clone(),
        },
        ViewAction::ShowApproval {
            approval_id: approval_id.clone(),
        },
        ViewAction::ShowTask {
            task_id: "any".into(),
        },
        ViewAction::FocusPane {
            pane: Pane::Approvals,
        },
        ViewAction::NewSession,
        ViewAction::ShowDevices,
        ViewAction::ShowSurface {
            surface_id: "srf_synthetic".into(),
        },
        ViewAction::Unknown,
    ];
    // The list is every kind there is: adding one fails to compile here.
    for action in &every_action {
        match action {
            ViewAction::OpenSession { .. }
            | ViewAction::ShowApproval { .. }
            | ViewAction::ShowTask { .. }
            | ViewAction::FocusPane { .. }
            | ViewAction::NewSession
            | ViewAction::ShowDevices
            | ViewAction::ShowSurface { .. }
            | ViewAction::Unknown => {}
        }
    }
    for action in &every_action {
        f.gateway
            .views()
            .show(&session_id, action.clone(), "Look at this")
            .unwrap();
    }
    let delivered = view_actions_within(&mut socket, Duration::from_millis(800)).await;
    assert_eq!(delivered, every_action.to_vec());
    let (_, snapshot) = f.gateway.snapshot().await;
    assert!(
        snapshot
            .pending_approvals
            .iter()
            .any(|a| a.id == approval_id),
        "the card is still waiting"
    );
    // The turn waiting on it still runs: a client connecting now sees it.
    assert!(
        snapshot
            .live_turns
            .iter()
            .any(|turn| turn.session_id == session_id),
        "the waiting turn is live in the snapshot"
    );
    let logged = f.gateway.bus().after(0, 500).await.unwrap();
    assert!(!logged.iter().any(|frame| matches!(
        frame,
        ServerFrame::Event {
            event: Event::ApprovalResolved { .. } | Event::TurnCompleted { .. },
            ..
        }
    )));
    // Only the owner's own command answers it.
    let (result, _) = command_on(
        &mut socket,
        &command(
            "v-2",
            Command::ResolveApproval {
                approval_id: approval_id.clone(),
                decision: ApprovalDecision::Deny,
            },
        ),
    )
    .await;
    assert!(
        matches!(result, CommandResult::ApprovalResolved { .. }),
        "{result:?}"
    );
}

#[tokio::test]
async fn a_marked_up_picture_tells_the_agent_where_the_unmarked_one_is() {
    use base64::Engine as _;
    let f = fixture(RiskLevel::Medium).await;
    let upload = |id: &'static str, name: &'static str, marked_from: Option<String>| {
        command(
            id,
            Command::UploadFile {
                name: name.into(),
                mime: None,
                data: base64::engine::general_purpose::STANDARD.encode(
                    [b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR".as_slice(), name.as_bytes()].concat(),
                ),
                marked_from,
            },
        )
    };
    let uploaded = |ack: ServerFrame| match ack {
        ServerFrame::Ack {
            result: CommandResult::Uploaded { attachment },
            ..
        } => attachment,
        other => panic!("{other:?}"),
    };
    let original = uploaded(f.post(&[], &upload("up-1", "shot.png", None)).await);
    let marked = uploaded(
        f.post(
            &[],
            &upload("up-2", "shot-marked.jpg", Some(original.id.clone())),
        )
        .await,
    );
    assert_eq!(marked.marked_from.as_deref(), Some(original.id.as_str()));
    // A file the gateway does not have is not noted.
    let stray = uploaded(
        f.post(&[], &upload("up-3", "other.png", Some("0".repeat(24))))
            .await,
    );
    assert_eq!(stray.marked_from, None);

    let ack = f
        .post(
            &[],
            &command(
                "r-marked",
                Command::SendMessage {
                    session_id: None,
                    text: "What is this part?".into(),
                    attachments: vec![marked.clone()],
                    mid_run: None,
                    project_id: None,
                    model: None,
                    effort: None,
                    in_run: None,
                    fresh_agent_session: false,
                    start_from: None,
                    worktree: None,
                },
            ),
        )
        .await;
    assert!(
        matches!(
            ack,
            ServerFrame::Ack {
                result: CommandResult::MessageAccepted { .. },
                ..
            }
        ),
        "{ack:?}"
    );
    let mut since = 0;
    let events = f
        .poll_until(&[], &mut since, |e| {
            matches!(e, Event::TurnCompleted { .. })
        })
        .await;
    // The agent's file names the unmarked picture.
    let got = f.agent.files.lock().unwrap().clone();
    assert_eq!(got.len(), 1);
    let unmarked = got[0].marked_up_from.clone().expect("noted as marked up");
    assert!(unmarked.ends_with("shot.png"), "{unmarked}");
    // Clients see the owner's words and the marked picture, still marked.
    let shown = events
        .iter()
        .find_map(|e| match e {
            Event::UserMessage {
                text, attachments, ..
            } => Some((text.clone(), attachments.clone())),
            _ => None,
        })
        .unwrap();
    assert_eq!(shown.0, "What is this part?");
    assert_eq!(
        shown.1[0].marked_from.as_deref(),
        Some(original.id.as_str())
    );
}

#[tokio::test]
async fn an_uploaded_picture_goes_to_the_agent_and_back_to_clients() {
    use base64::Engine as _;
    let f = fixture(RiskLevel::Medium).await;
    let png = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDRsynthetic";
    let ack = f
        .post(
            &[],
            &command(
                "up-1",
                Command::UploadFile {
                    name: "receipt.png".into(),
                    mime: None,
                    data: base64::engine::general_purpose::STANDARD.encode(png),
                    marked_from: None,
                },
            ),
        )
        .await;
    let ServerFrame::Ack {
        result: CommandResult::Uploaded { attachment },
        ..
    } = ack
    else {
        panic!("{ack:?}");
    };
    assert_eq!(attachment.mime.as_deref(), Some("image/png"));
    let url = attachment.url.clone().unwrap();

    // Served at its link with no token, as a picture; a wrong link is not.
    let fetched = reqwest::get(format!("http://{}{url}", f.url))
        .await
        .unwrap();
    assert_eq!(fetched.status(), 200);
    assert_eq!(fetched.headers()["content-type"], "image/png");
    assert!(
        fetched.headers()["content-disposition"]
            .to_str()
            .unwrap()
            .starts_with("inline")
    );
    assert_eq!(fetched.bytes().await.unwrap().as_ref(), png);
    let forged = url.replacen(&attachment.id, &"0".repeat(24), 1);
    assert_eq!(
        reqwest::get(format!("http://{}{forged}", f.url))
            .await
            .unwrap()
            .status(),
        404
    );

    // A message with only the picture.
    let ack = f
        .post(
            &[],
            &command(
                "r-files",
                Command::SendMessage {
                    session_id: None,
                    text: String::new(),
                    attachments: vec![attachment.clone()],
                    mid_run: None,
                    project_id: None,
                    model: None,
                    effort: None,
                    in_run: None,
                    fresh_agent_session: false,
                    start_from: None,
                    worktree: None,
                },
            ),
        )
        .await;
    assert!(
        matches!(
            ack,
            ServerFrame::Ack {
                result: CommandResult::MessageAccepted { .. },
                ..
            }
        ),
        "{ack:?}"
    );
    let mut since = 0;
    let events = f
        .poll_until(&[], &mut since, |e| {
            matches!(e, Event::TurnCompleted { .. })
        })
        .await;
    let shown = events
        .iter()
        .find_map(|e| match e {
            Event::UserMessage {
                text, attachments, ..
            } => Some((text.clone(), attachments.clone())),
            _ => None,
        })
        .unwrap();
    // Clients see the picture, not the note the agent read about it.
    assert_eq!(shown.0, "");
    assert_eq!(shown.1, vec![attachment]);
    let got = f.agent.files.lock().unwrap().clone();
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].mime_type, "image/png");
    assert_eq!(std::fs::read(&got[0].local_path).unwrap(), png);

    // An unknown file is refused, and nothing is sent.
    let ack = f
        .post(
            &[],
            &command(
                "r-missing",
                Command::SendMessage {
                    session_id: None,
                    text: "and this".into(),
                    attachments: vec![AttachmentRef {
                        marked_from: None,
                        height: None,
                        width: None,
                        id: "0".repeat(24),
                        name: "gone.png".into(),
                        mime: None,
                        size_bytes: None,
                        url: None,
                    }],
                    mid_run: None,
                    project_id: None,
                    model: None,
                    effort: None,
                    in_run: None,
                    fresh_agent_session: false,
                    start_from: None,
                    worktree: None,
                },
            ),
        )
        .await;
    assert!(matches!(ack, ServerFrame::Error { .. }), "{ack:?}");
}

#[tokio::test]
async fn a_picture_the_agent_sends_reaches_clients() {
    let f = fixture(RiskLevel::Medium).await;
    let session = "app:synthetic-media";
    aidaemon_channels::turns::TurnRunner::new(f.deps.clone())
        .register_session(session, aidaemon_client_gateway::APP_CHANNEL)
        .await;
    f.hub
        .send_media(
            session,
            &MediaMessage {
                session_id: session.into(),
                caption: "The chart".into(),
                kind: aidaemon_channels::hub::MediaKind::Photo {
                    data: b"\x89PNG\r\n\x1a\n\0\0\0\rIHDRchart".to_vec(),
                },
                result_tx: None,
            },
        )
        .await
        .unwrap();
    let mut since = 0;
    let events = f
        .poll_until(
            &[],
            &mut since,
            |e| matches!(e, Event::AssistantMessage { attachments, .. } if !attachments.is_empty()),
        )
        .await;
    let Some(Event::AssistantMessage {
        text, attachments, ..
    }) = events.last()
    else {
        panic!()
    };
    assert_eq!(text, "The chart");
    assert!(attachments[0].is_image());
}

/// A conversation of another chat keeps that chat's model: setting one
/// there, alone or with a message, is refused; reading one answers
/// automatic.
#[tokio::test]
async fn only_app_conversations_take_a_model() {
    let f = fixture(RiskLevel::Medium).await;
    let pin = || ModelChoice::Pinned {
        provider: "main".into(),
        model: "synthetic-model-large".into(),
    };
    let refused = f
        .post(
            &[],
            &command(
                "m-1",
                Command::SetSessionModel {
                    session_id: "telegram:synthetic-user-1".into(),
                    model: Some(pin()),
                    effort: None,
                },
            ),
        )
        .await;
    assert!(
        matches!(&refused, ServerFrame::Error { error, .. } if error.code == ErrorCode::Invalid),
        "{refused:?}"
    );
    let refused = f
        .post(
            &[],
            &command(
                "m-2",
                Command::SendMessage {
                    session_id: Some("telegram:synthetic-user-1".into()),
                    text: "hello".into(),
                    attachments: Vec::new(),
                    mid_run: None,
                    project_id: None,
                    model: None,
                    effort: Some(Effort::High),
                    in_run: None,
                    fresh_agent_session: false,
                    start_from: None,
                    worktree: None,
                },
            ),
        )
        .await;
    assert!(
        matches!(&refused, ServerFrame::Error { error, .. } if error.code == ErrorCode::Invalid),
        "{refused:?}"
    );
    let read = f
        .post(
            &[],
            &command(
                "m-3",
                Command::GetSessionModel {
                    session_id: "app:synthetic".into(),
                },
            ),
        )
        .await;
    assert!(
        matches!(&read, ServerFrame::Ack { result: CommandResult::SessionModel { session_model }, .. }
            if session_model.model == ModelChoice::Auto && session_model.effort == Effort::Auto),
        "{read:?}"
    );
}

// ---------------------------------------------------------------------------
// Live surfaces (protocol 1.30)
// ---------------------------------------------------------------------------

use aidaemon_client_protocol::media::{self, MediaClientMessage, MediaHeader, SurfaceInput};
use aidaemon_surfaces::testing::MockSurface;
use aidaemon_surfaces::{SurfaceRegistry, SurfacesConfig};

async fn with_surfaces(f: &Fixture) -> (SurfaceRegistry, MockSurface, String) {
    let registry = SurfaceRegistry::new(SurfacesConfig::default());
    let mock = MockSurface::new();
    mock.set_notifier(registry.notifier());
    registry.add_backend(Arc::new(mock.clone()));
    let id = mock.add("app:surface-test", "tab-1");
    registry.refresh().await;
    f.gateway.attach_surfaces(registry.clone());
    (registry, mock, id.to_string())
}

async fn media_socket(f: &Fixture, transport: &SurfaceTransport, ticket: &str) -> Socket {
    let (mut socket, _) =
        tokio_tungstenite::connect_async(format!("ws://{}{}", f.url, transport.url))
            .await
            .unwrap();
    let auth = MediaClientMessage::Auth {
        ticket: ticket.into(),
    };
    socket
        .send(Message::text(serde_json::to_string(&auth).unwrap()))
        .await
        .unwrap();
    socket
}

/// The next binary message's header and payload.
async fn media_next(socket: &mut Socket) -> (MediaHeader, Vec<u8>) {
    loop {
        let message = tokio::time::timeout(Duration::from_secs(5), socket.next())
            .await
            .expect("a media message in time")
            .expect("the socket open")
            .unwrap();
        if let Message::Binary(bytes) = message {
            let (header, payload) = media::decode(&bytes).unwrap();
            return (header, payload.to_vec());
        }
    }
}

async fn media_until_frame(socket: &mut Socket) -> (u64, Vec<u8>) {
    loop {
        if let (MediaHeader::Frame { seq, .. }, payload) = media_next(socket).await {
            return (seq, payload);
        }
    }
}

async fn media_send(socket: &mut Socket, message: &MediaClientMessage) {
    socket
        .send(Message::text(serde_json::to_string(message).unwrap()))
        .await
        .unwrap();
}

fn opened(result: CommandResult) -> (String, SurfaceTransport) {
    let CommandResult::SurfaceOpened {
        live_id,
        mut transports,
        ..
    } = result
    else {
        panic!("surface_opened, got {result:?}");
    };
    (live_id, transports.remove(0))
}

#[tokio::test]
async fn a_surface_streams_the_newest_frame_and_takes_input_only_under_control() {
    let f = fixture(RiskLevel::Medium).await;
    let (registry, mock, surface_id) = with_surfaces(&f).await;
    let mut socket = socket_with(&f, vec![Capability::ViewActions, Capability::Surfaces]).await;
    let (listed, _) = command_on(&mut socket, &command("s-1", Command::ListSurfaces)).await;
    assert!(
        matches!(&listed, CommandResult::Surfaces { surfaces } if surfaces.len() == 1 && surfaces[0].id == surface_id),
        "{listed:?}"
    );
    let (result, _) = command_on(
        &mut socket,
        &command(
            "s-2",
            Command::OpenSurface {
                surface_id: surface_id.clone(),
                mode: SurfaceMode::View,
                accept: StreamAccept::default(),
            },
        ),
    )
    .await;
    let (live_id, transport) = opened(result);
    assert!(
        !transport.url.contains(&transport.ticket),
        "never in the URL"
    );

    // A wrong ticket is refused.
    let mut wrong = media_socket(&f, &transport, "tkt_wrong").await;
    assert!(matches!(
        media_next(&mut wrong).await.0,
        MediaHeader::Closed { .. }
    ));

    let mut media = media_socket(&f, &transport, &transport.ticket).await;
    assert!(matches!(
        media_next(&mut media).await.0,
        MediaHeader::Ready { .. }
    ));
    assert!(matches!(
        media_next(&mut media).await.0,
        MediaHeader::Controller {
            controller: SurfaceController::Agent
        }
    ));
    // The ticket works once.
    let mut again = media_socket(&f, &transport, &transport.ticket).await;
    assert!(matches!(
        media_next(&mut again).await.0,
        MediaHeader::Closed { .. }
    ));

    let surface = aidaemon_surfaces::SurfaceId::from_string(surface_id.clone());
    assert!(mock.push_frame(&surface, b"first"));
    let (seq, payload) = media_until_frame(&mut media).await;
    assert_eq!(payload, b"first");
    // Unacked: newer frames wait, and only the newest is sent after the ack.
    mock.push_frame(&surface, b"second");
    mock.push_frame(&surface, b"third");
    assert!(
        tokio::time::timeout(Duration::from_millis(300), media_until_frame(&mut media))
            .await
            .is_err(),
        "no frame before the ack"
    );
    media_send(&mut media, &MediaClientMessage::Ack { seq }).await;
    let (_, payload) = media_until_frame(&mut media).await;
    assert_eq!(payload, b"third");

    // Watching sends no input.
    let typed = MediaClientMessage::Input {
        event: SurfaceInput::Text {
            text: "synthetic-secret".into(),
        },
    };
    media_send(&mut media, &typed).await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(mock.inputs().is_empty());

    // Under control it does.
    let (result, _) = command_on(
        &mut socket,
        &command(
            "s-3",
            Command::TakeControl {
                surface_id: surface_id.clone(),
            },
        ),
    )
    .await;
    assert!(
        matches!(&result, CommandResult::SurfaceControl { surface } if matches!(surface.controller, SurfaceController::Owner { .. })),
        "{result:?}"
    );
    media_send(&mut media, &typed).await;
    for _ in 0..50 {
        if !mock.inputs().is_empty() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(mock.inputs().len(), 1);
    // After typing, the view is told where the typing went (never what).
    let focus = loop {
        if let (
            MediaHeader::Focus {
                what,
                label,
                rect,
                typing,
            },
            _,
        ) = media_next(&mut media).await
        {
            assert!(rect.is_some(), "the field's place comes with it");
            assert_eq!(typing, Some(media::FocusTyping::Text), "a field takes text");
            break (what, label);
        }
    };
    assert_eq!(
        focus,
        (Some("a text field".into()), Some("Username".into()))
    );

    // The phone turns while in control: the page is laid out for its new
    // room.
    media_send(&mut media, &MediaClientMessage::Fit { w: 800, h: 300 }).await;
    // ...and the field with the keyboard is placed again on the new layout,
    // so the phone's outline follows it.
    loop {
        if let (MediaHeader::Focus { what, rect, .. }, _) = media_next(&mut media).await {
            assert_eq!(what.as_deref(), Some("a text field"));
            assert!(rect.is_some(), "the field's new place comes with it");
            break;
        }
    }
    let turned = Some(aidaemon_surfaces::Size { w: 800, h: 300 });
    for _ in 0..50 {
        if mock.fits().iter().any(|(room, _)| *room == turned) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(
        mock.fits().iter().any(|(room, _)| *room == turned),
        "{:?}",
        mock.fits()
    );

    // Closing the view ends the stream; nothing typed was kept by the gateway.
    let (result, _) = command_on(
        &mut socket,
        &command("s-4", Command::CloseSurface { live_id }),
    )
    .await;
    assert!(matches!(result, CommandResult::Reply { .. }));
    let (_, snapshot) = f.gateway.snapshot().await;
    let snapshot = serde_json::to_string(&snapshot).unwrap();
    assert!(!snapshot.contains("synthetic-secret"));
    drop(registry);
}

#[tokio::test]
async fn surfaces_need_the_control_scope_and_a_scope_change_applies_at_once() {
    let f = fixture(RiskLevel::Medium).await;
    let (_registry, _mock, surface_id) = with_surfaces(&f).await;
    let phone = f
        .pair(vec![Scope::Observe, Scope::Chat, Scope::Approve])
        .await;
    let grant: AccessGrant = f.sign_in(&phone).await.json().await.unwrap();
    let open = command(
        "c-1",
        Command::OpenSurface {
            surface_id: surface_id.clone(),
            mode: SurfaceMode::View,
            accept: StreamAccept::default(),
        },
    );
    let refused = f.post_as(&grant.access_token, &open).await;
    assert!(
        matches!(&refused, ServerFrame::Error { error, .. } if error.code == ErrorCode::Forbidden),
        "{refused:?}"
    );
    let snapshot = f
        .post_as(&grant.access_token, &command("c-2", Command::GetSnapshot))
        .await;
    assert!(
        matches!(&snapshot, ServerFrame::Ack { result: CommandResult::Snapshot { state, .. }, .. } if state.surfaces.is_empty()),
        "a device without control sees no surfaces"
    );
    // The owner grants it: the same token may now.
    let devices: Vec<DeviceInfo> = f
        .owner_post(
            &format!("/client/v1/devices/{}/scopes", phone.device_id),
            serde_json::json!({"scopes": ["observe", "chat", "approve", "control"]}),
        )
        .await;
    assert!(devices[0].scopes.contains(&Scope::Control));
    let allowed = f
        .post_as(
            &grant.access_token,
            &command(
                "c-3",
                Command::OpenSurface {
                    surface_id,
                    mode: SurfaceMode::View,
                    accept: StreamAccept::default(),
                },
            ),
        )
        .await;
    assert!(
        matches!(
            &allowed,
            ServerFrame::Ack {
                result: CommandResult::SurfaceOpened { .. },
                ..
            }
        ),
        "{allowed:?}"
    );
}

#[tokio::test]
async fn a_phone_pairs_with_control_by_default() {
    let f = fixture(RiskLevel::Medium).await;
    let phone = f.pair(Vec::new()).await;
    let grant: AccessGrant = f.sign_in(&phone).await.json().await.unwrap();
    assert!(grant.scopes.contains(&Scope::Control));
}

#[tokio::test]
async fn a_handoff_brings_the_surface_forward_and_control_waits_for_it_when_off() {
    let f = fixture(RiskLevel::Medium).await;
    let registry = SurfaceRegistry::new(SurfacesConfig {
        control_anytime: false,
        ..SurfacesConfig::default()
    });
    let mock = MockSurface::new();
    mock.set_notifier(registry.notifier());
    registry.add_backend(Arc::new(mock.clone()));
    f.gateway.attach_surfaces(registry.clone());
    let mut socket = socket_with(&f, vec![Capability::ViewActions, Capability::Surfaces]).await;
    // A message makes this socket the session's view target.
    let (accepted, _) = command_on(&mut socket, &command("h-0", send("open the site"))).await;
    let CommandResult::MessageAccepted { session_id, .. } = accepted else {
        panic!("{accepted:?}");
    };
    let surface = mock.add(&session_id, "tab-1");
    registry.refresh().await;
    let take = command(
        "h-1",
        Command::TakeControl {
            surface_id: surface.to_string(),
        },
    );
    let refused = f.post(&[], &take).await;
    assert!(
        matches!(&refused, ServerFrame::Error { error, .. } if error.code == ErrorCode::Forbidden),
        "{refused:?}"
    );
    registry.begin_handoff(&surface).unwrap();
    let actions = view_actions_within(&mut socket, Duration::from_millis(800)).await;
    assert!(
        actions.contains(&ViewAction::ShowSurface {
            surface_id: surface.to_string()
        }),
        "{actions:?}"
    );
    let allowed = f
        .post(
            &[],
            &command(
                "h-2",
                Command::TakeControl {
                    surface_id: surface.to_string(),
                },
            ),
        )
        .await;
    assert!(matches!(allowed, ServerFrame::Ack { .. }), "{allowed:?}");
}

#[tokio::test]
async fn only_the_daemons_own_computer_changes_what_a_device_may_do() {
    let f = fixture(RiskLevel::Medium).await;
    let phone = f.pair(Vec::new()).await;
    let grant: AccessGrant = f.sign_in(&phone).await.json().await.unwrap();
    let listed = f
        .post_as(&grant.access_token, &command("d-1", Command::ListDevices))
        .await;
    assert!(
        matches!(&listed, ServerFrame::Ack { result: CommandResult::Devices { devices, can_change: false, .. }, .. } if devices.len() == 1),
        "{listed:?}"
    );
    let narrow = Command::SetDeviceScopes {
        device_id: phone.device_id.clone(),
        scopes: vec![Scope::Observe, Scope::Chat, Scope::Approve],
    };
    let refused = f
        .post_as(&grant.access_token, &command("d-2", narrow.clone()))
        .await;
    assert!(
        matches!(&refused, ServerFrame::Error { error, .. } if error.code == ErrorCode::Forbidden),
        "{refused:?}"
    );
    let changed = f.post(&[], &command("d-3", narrow)).await;
    assert!(
        matches!(&changed, ServerFrame::Ack { result: CommandResult::Devices { devices, can_change: true, .. }, .. }
            if !devices[0].scopes.contains(&Scope::Control)),
        "{changed:?}"
    );
}

#[tokio::test]
async fn a_paired_device_cannot_pair_or_unpair_devices_by_slash_command() {
    let f = fixture(RiskLevel::Medium).await;
    let phone = f.pair(Vec::new()).await;
    let grant: AccessGrant = f.sign_in(&phone).await.json().await.unwrap();
    let pair = command(
        "s-1",
        Command::RunSlash {
            session_id: "app:synthetic".into(),
            command: "/pair_device".into(),
            args: String::new(),
        },
    );
    let refused = f.post_as(&grant.access_token, &pair).await;
    assert!(
        matches!(&refused, ServerFrame::Error { error, .. } if error.code == ErrorCode::Forbidden),
        "{refused:?}"
    );
    let owner = f.post(&[], &pair).await;
    assert!(
        matches!(
            &owner,
            ServerFrame::Ack {
                result: CommandResult::Reply { .. },
                ..
            }
        ),
        "{owner:?}"
    );
}

#[tokio::test]
async fn pointing_sends_the_agent_what_is_there_as_the_owners_message() {
    let f = fixture(RiskLevel::Medium).await;
    let registry = SurfaceRegistry::new(SurfacesConfig::default());
    let mock = MockSurface::new();
    mock.set_notifier(registry.notifier());
    registry.add_backend(Arc::new(mock.clone()));
    f.gateway.attach_surfaces(registry.clone());
    let mut socket = socket_with(&f, vec![Capability::ViewActions, Capability::Surfaces]).await;
    let (accepted, _) = command_on(&mut socket, &command("p-0", send("open the site"))).await;
    let CommandResult::MessageAccepted { session_id, .. } = accepted else {
        panic!("{accepted:?}");
    };
    let surface = mock.add(&session_id, "tab-1");
    registry.refresh().await;
    let (pointed, seen) = command_on(
        &mut socket,
        &command(
            "p-1",
            Command::PointAt {
                surface_id: surface.to_string(),
                x: 0.4,
                y: 0.6,
                note: Some("Click this one".into()),
            },
        ),
    )
    .await;
    assert!(
        matches!(&pointed, CommandResult::MessageAccepted { session_id: s, .. } if *s == session_id),
        "{pointed:?}"
    );
    let mut said = seen;
    for _ in 0..20 {
        if said.iter().any(|f| matches!(f, ServerFrame::Event { event: Event::UserMessage { text, .. }, .. } if text.contains("Click this one"))) {
            break;
        }
        said.push(next(&mut socket).await);
    }
    let text = said
        .iter()
        .find_map(|f| match f {
            ServerFrame::Event {
                event: Event::UserMessage { text, .. },
                ..
            } if text.contains("Click this one") => Some(text.clone()),
            _ => None,
        })
        .expect("the owner's message");
    assert!(
        text.contains("a button “Sign in” on browser tab tab-1 (selector `#signin`)"),
        "{text}"
    );
}

/// A fake screen on "another computer": one picture, input recorded.
struct FakeScreen {
    inputs: Arc<std::sync::Mutex<Vec<String>>>,
    controlled: Arc<std::sync::Mutex<Vec<bool>>>,
}

impl aidaemon_client_core::screen_share::ScreenSource for FakeScreen {
    fn size(&self) -> (u32, u32) {
        (1920, 1080)
    }
    fn capture(
        &mut self,
        _max_w: u32,
        _max_h: u32,
        _quality: u8,
    ) -> Result<aidaemon_client_core::screen_share::Captured, String> {
        Ok(aidaemon_client_core::screen_share::Captured {
            codec: "jpeg",
            w: 4,
            h: 2,
            bytes: b"remote-frame".to_vec(),
        })
    }
    fn input(&mut self, event: SurfaceInput) -> Result<(), String> {
        let kind = match event {
            SurfaceInput::Text { text } => format!("text:{text}"),
            other => format!("{other:?}"),
        };
        self.inputs.lock().unwrap().push(kind);
        Ok(())
    }
    fn controlled(&mut self, on: bool) {
        self.controlled.lock().unwrap().push(on);
    }
}

#[tokio::test]
async fn another_computer_shares_its_screen_and_the_owner_drives_it() {
    let f = fixture(RiskLevel::Medium).await;
    let registry = SurfaceRegistry::new(SurfacesConfig::default());
    registry.start();
    f.gateway.attach_surfaces(registry.clone());
    let inputs = Arc::new(std::sync::Mutex::new(Vec::new()));
    let controlled = Arc::new(std::sync::Mutex::new(Vec::new()));
    let screen = FakeScreen {
        inputs: inputs.clone(),
        controlled: controlled.clone(),
    };
    let base = format!("http://{}", f.url);
    let auth = aidaemon_client_core::Auth::LocalToken(f.token.clone());
    tokio::spawn(async move {
        let _ = aidaemon_client_core::screen_share::share(
            &base,
            &auth,
            "Synthetic studio Mac",
            Box::new(screen),
            |_| {},
        )
        .await;
    });
    // The shared screen appears as a surface.
    let mut surface_id = None;
    for _ in 0..100 {
        registry.refresh().await;
        if let Some(found) = registry
            .list()
            .into_iter()
            .find(|s| s.title == "Synthetic studio Mac")
        {
            surface_id = Some(found.id.to_string());
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let surface_id = surface_id.expect("the shared screen is listed");

    let mut socket = socket_with(&f, vec![Capability::ViewActions, Capability::Surfaces]).await;
    let (result, _) = command_on(
        &mut socket,
        &command(
            "r-1",
            Command::OpenSurface {
                surface_id: surface_id.clone(),
                mode: SurfaceMode::Control,
                accept: StreamAccept::default(),
            },
        ),
    )
    .await;
    let (_, transport) = opened(result);
    let mut media = media_socket(&f, &transport, &transport.ticket).await;
    let (_, payload) = media_until_frame(&mut media).await;
    assert_eq!(payload, b"remote-frame");
    media_send(
        &mut media,
        &MediaClientMessage::Input {
            event: SurfaceInput::Text {
                text: "synthetic".into(),
            },
        },
    )
    .await;
    for _ in 0..100 {
        if !inputs.lock().unwrap().is_empty() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(inputs.lock().unwrap().as_slice(), ["text:synthetic"]);
    assert_eq!(
        controlled.lock().unwrap().first(),
        Some(&true),
        "the computer is told"
    );
}

/// Opening a conversation shell, typing into it on its socket and reading
/// what it writes; a device that may not answer approvals is refused.
#[cfg(unix)]
#[tokio::test]
async fn a_conversation_shell_opens_on_its_socket_and_only_for_a_trusted_device() {
    use aidaemon_client_protocol::shell::{ShellClientMessage, ShellServerMessage};

    let f = fixture(RiskLevel::Medium).await;
    let shells = aidaemon_shells::ShellRegistry::new(aidaemon_shells::ShellsConfig::default());
    f.gateway.attach_shells(shells.clone());

    let mut main = socket_with(&f, vec![Capability::Shells]).await;
    let (result, _) = command_on(
        &mut main,
        &command(
            "sh-1",
            Command::OpenShell {
                session_id: "app:shell-test".into(),
                cols: 80,
                rows: 24,
            },
        ),
    )
    .await;
    let CommandResult::ShellOpened { shell, transport } = result else {
        panic!("expected shell_opened, got {result:?}");
    };
    assert_eq!(shell.session_id, "app:shell-test");
    assert!(transport.url.starts_with("/client/v1/shells/"));

    let (mut term, _) =
        tokio_tungstenite::connect_async(format!("ws://{}{}", f.url, transport.url))
            .await
            .unwrap();
    let say = |m: ShellClientMessage| Message::text(serde_json::to_string(&m).unwrap());
    term.send(say(ShellClientMessage::Auth {
        ticket: transport.ticket.clone(),
    }))
    .await
    .unwrap();
    term.send(say(ShellClientMessage::Input {
        data: "printf 'sum:%s\\n' $((40+2))\n".into(),
    }))
    .await
    .unwrap();
    let mut seen = String::new();
    let mut ready = false;
    let read = tokio::time::timeout(Duration::from_secs(30), async {
        while !seen.contains("sum:42") {
            let text = match term.next().await {
                Some(Ok(Message::Text(text))) => text,
                Some(Ok(Message::Ping(_) | Message::Pong(_))) => continue,
                other => panic!("the shell socket closed ({other:?}); it wrote {seen:?}"),
            };
            match serde_json::from_str::<ShellServerMessage>(&text).unwrap() {
                ShellServerMessage::Ready { .. } => ready = true,
                ShellServerMessage::Output { data } => seen.push_str(&data),
                // The shell's size, for a screen of another size (1.68).
                ShellServerMessage::Size { .. } => {}
                other => panic!("unexpected {other:?}"),
            }
        }
    })
    .await;
    assert!(read.is_ok(), "no output; saw {seen:?}");
    assert!(ready, "ready comes first");

    // The ticket was single use.
    let (mut again, _) =
        tokio_tungstenite::connect_async(format!("ws://{}{}", f.url, transport.url))
            .await
            .unwrap();
    again
        .send(say(ShellClientMessage::Auth {
            ticket: transport.ticket,
        }))
        .await
        .unwrap();
    let Some(Ok(Message::Text(text))) = again.next().await else {
        panic!("expected a refusal");
    };
    assert!(matches!(
        serde_json::from_str::<ShellServerMessage>(&text).unwrap(),
        ShellServerMessage::Closed { .. }
    ));

    // A phone that may chat and approve but not control: refused.
    let phone = f
        .pair(vec![Scope::Observe, Scope::Chat, Scope::Approve])
        .await;
    let grant: AccessGrant = f.sign_in(&phone).await.json().await.unwrap();
    let refused = f
        .post_as(
            &grant.access_token,
            &command(
                "sh-2",
                Command::OpenShell {
                    session_id: "app:shell-test".into(),
                    cols: 80,
                    rows: 24,
                },
            ),
        )
        .await;
    assert!(
        matches!(&refused, ServerFrame::Error { error, .. } if error.code == ErrorCode::Forbidden),
        "{refused:?}"
    );

    // Closing it ends it.
    let (_, _) = command_on(
        &mut main,
        &command(
            "sh-3",
            Command::CloseShell {
                shell_id: shell.id.clone(),
            },
        ),
    )
    .await;
    assert!(shells.list().is_empty());
}

/// The owner's own terminals: each `open_terminal` starts a new one tied
/// to no conversation, `attach_shell` reconnects with a fresh ticket, and
/// an unknown program or a folder that is not one is refused.
#[cfg(unix)]
#[tokio::test]
async fn terminals_open_in_a_folder_and_attach_again_by_id() {
    let f = fixture(RiskLevel::Medium).await;
    let shells = aidaemon_shells::ShellRegistry::new(aidaemon_shells::ShellsConfig::default());
    f.gateway.attach_shells(shells.clone());
    let folder = tempfile::tempdir().unwrap();
    let folder_path = folder.path().display().to_string();

    let mut main = socket_with(&f, vec![Capability::Shells, Capability::Terminals]).await;
    let open = |id: &str| {
        command(
            id,
            Command::OpenTerminal {
                program: None,
                folder: Some(folder_path.clone()),
                cols: 80,
                rows: 24,
            },
        )
    };
    let (first, _) = command_on(&mut main, &open("t-1")).await;
    let (second, _) = command_on(&mut main, &open("t-2")).await;
    let (
        CommandResult::ShellOpened {
            shell: first,
            transport: first_transport,
        },
        CommandResult::ShellOpened { shell: second, .. },
    ) = (first, second)
    else {
        panic!("expected two shell_opened");
    };
    assert_ne!(first.id, second.id);
    assert!(first.session_id.is_empty() && first.program.is_none());
    assert_eq!(first.folder, folder_path);

    let (attached, _) = command_on(
        &mut main,
        &command(
            "t-3",
            Command::AttachShell {
                shell_id: first.id.clone(),
                cols: 100,
                rows: 30,
            },
        ),
    )
    .await;
    let CommandResult::ShellOpened { shell, transport } = attached else {
        panic!("expected shell_opened, got {attached:?}");
    };
    assert_eq!((shell.id.as_str(), shell.cols), (first.id.as_str(), 100));
    assert_ne!(transport.ticket, first_transport.ticket);

    let (options, _) = command_on(&mut main, &command("t-4", Command::GetTerminalOptions)).await;
    let CommandResult::TerminalOptions { options } = options else {
        panic!("expected terminal_options, got {options:?}");
    };
    if let Some(home) = dirs::home_dir() {
        assert!(options.folders.contains(&home.display().to_string()));
    }

    for (id, program, folder) in [
        ("t-5", Some("not-installed".to_string()), None),
        ("t-6", None, Some("relative/folder".to_string())),
    ] {
        let refused = f
            .post_as(
                &f.token,
                &command(
                    id,
                    Command::OpenTerminal {
                        program,
                        folder,
                        cols: 80,
                        rows: 24,
                    },
                ),
            )
            .await;
        assert!(
            matches!(&refused, ServerFrame::Error { error, .. } if error.code == ErrorCode::Invalid),
            "{refused:?}"
        );
    }
    assert_eq!(shells.list().len(), 2);

    // As text, for a client without a live terminal (an e-ink reader).
    let listed = f.post(&[], &command("t-7", Command::ListTerminals)).await;
    assert!(
        matches!(&listed, ServerFrame::Ack { result: CommandResult::Terminals { terminals }, .. } if terminals.len() == 2),
        "{listed:?}"
    );
    let typed = f
        .post(
            &[],
            &command(
                "t-8",
                Command::TypeInTerminal {
                    shell_id: first.id.clone(),
                    input: TerminalInput::Line {
                        text: "echo text:$((40+2))".into(),
                    },
                },
            ),
        )
        .await;
    assert!(
        matches!(
            &typed,
            ServerFrame::Ack {
                result: CommandResult::TerminalScreen { .. },
                ..
            }
        ),
        "{typed:?}"
    );
    let mut shown = String::new();
    for attempt in 0..60 {
        let read = f
            .post(
                &[],
                &command(
                    &format!("t-9-{attempt}"),
                    Command::ReadTerminal {
                        shell_id: first.id.clone(),
                    },
                ),
            )
            .await;
        if let ServerFrame::Ack {
            result: CommandResult::TerminalScreen { screen },
            ..
        } = read
        {
            shown = screen.lines.join("\n");
            if shown.lines().any(|l| l.trim() == "text:42") {
                break;
            }
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    assert!(shown.lines().any(|l| l.trim() == "text:42"), "{shown}");
    // A line with a control character is refused, not typed.
    let refused = f
        .post(
            &[],
            &command(
                "t-10",
                Command::TypeInTerminal {
                    shell_id: first.id.clone(),
                    input: TerminalInput::Line {
                        text: "ls\u{3}".into(),
                    },
                },
            ),
        )
        .await;
    assert!(
        matches!(&refused, ServerFrame::Error { error, .. } if error.code == ErrorCode::Invalid),
        "{refused:?}"
    );
}

/// `/trustall on` from an app takes Settings' check: a device that is the
/// only one paired confirms it itself (a chat cannot answer the card, so it
/// does not count), and with another device paired, only that one may.
#[tokio::test]
async fn trust_all_on_from_an_app_asks_like_settings() {
    let f = fixture(RiskLevel::Medium).await;
    // A chat is connected, but it cannot answer this card.
    let (_answer_tx, answer_rx) = oneshot::channel();
    f.hub
        .register_channel(Arc::new(Chat {
            answer: Mutex::new(Some(answer_rx)),
            asked: AtomicUsize::new(0),
        }))
        .await;
    let phone = f.pair(vec![Scope::Chat, Scope::Control]).await;
    let grant: AccessGrant = f.sign_in(&phone).await.json().await.unwrap();
    let trust_all = |id: &str| {
        command(
            id,
            Command::RunSlash {
                session_id: "app:synthetic".into(),
                command: "/trustall".into(),
                args: "on".into(),
            },
        )
    };
    let reply = |frame: ServerFrame| match frame {
        ServerFrame::Ack {
            result: CommandResult::Reply { text },
            ..
        } => text,
        other => panic!("{other:?}"),
    };
    let alone = reply(f.post_as(&grant.access_token, &trust_all("t-1")).await);
    assert!(alone.contains("Confirm it on the card"), "{alone}");

    let _laptop = f.pair(vec![Scope::Chat]).await;
    let other = reply(f.post_as(&grant.access_token, &trust_all("t-2")).await);
    assert!(other.contains("another of your devices"), "{other}");
}

/// The owner's private chat with a bot: records what it is told and every
/// card it is asked.
#[derive(Default)]
struct OwnerChat {
    told: std::sync::Mutex<Vec<(String, String)>>,
    asked: AtomicUsize,
}

#[async_trait]
impl HubChannel for OwnerChat {
    fn name(&self) -> String {
        "telegram".into()
    }
    fn capabilities(&self) -> ChannelCapabilities {
        ChannelCapabilities {
            markdown: true,
            inline_buttons: true,
            media: true,
            max_message_len: 4096,
        }
    }
    async fn owner_chats(&self) -> Vec<String> {
        vec!["telegram:synthetic-owner".into()]
    }
    async fn send_text(&self, session_id: &str, text: &str) -> anyhow::Result<()> {
        self.told
            .lock()
            .unwrap()
            .push((session_id.to_string(), text.to_string()));
        Ok(())
    }
    async fn send_media(&self, _: &str, _: &MediaMessage) -> anyhow::Result<()> {
        Ok(())
    }
    async fn request_approval(
        &self,
        _: &str,
        _: &str,
        _: RiskLevel,
        _: &[String],
        _: PermissionMode,
        _: bool,
    ) -> anyhow::Result<ApprovalResponse> {
        self.asked.fetch_add(1, Ordering::SeqCst);
        std::future::pending().await
    }
}

/// A settings change waiting on another device: after the reach delay the
/// owner's chats are told it waits, with no card to answer, since a chat
/// never approves a settings change.
#[tokio::test]
async fn a_waiting_settings_change_is_told_to_the_owners_chats_not_asked_there() {
    let f = fixture_with(
        RiskLevel::Medium,
        &[],
        Arc::new(Host),
        Some(Duration::from_millis(50)),
    )
    .await;
    let chat = Arc::new(OwnerChat::default());
    f.hub.register_channel(chat.clone()).await;
    let phone = f.pair(vec![Scope::Chat, Scope::Control]).await;
    let _laptop = f.pair(vec![Scope::Chat]).await;
    let grant: AccessGrant = f.sign_in(&phone).await.json().await.unwrap();
    let frame = command(
        "t-1",
        Command::RunSlash {
            session_id: "app:synthetic".into(),
            command: "/trustall".into(),
            args: "on".into(),
        },
    );
    f.post_as(&grant.access_token, &frame).await;

    let mut told = Vec::new();
    for _ in 0..100 {
        told = chat.told.lock().unwrap().clone();
        if !told.is_empty() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(told.len(), 1, "{told:?}");
    assert_eq!(told[0].0, "telegram:synthetic-owner");
    assert!(
        told[0].1.contains("Give AIDaemon full access")
            && told[0].1.contains("a chat can't approve settings"),
        "{}",
        told[0].1
    );
    assert_eq!(chat.asked.load(Ordering::SeqCst), 0, "no card in the chat");
}

/// A chat that answers every question (elicitation) it is shown with
/// `ALLOW_ONCE`, after a moment.
struct AnsweringChat;

#[async_trait]
impl HubChannel for AnsweringChat {
    fn name(&self) -> String {
        "telegram".into()
    }
    fn capabilities(&self) -> ChannelCapabilities {
        ChannelCapabilities {
            markdown: true,
            inline_buttons: true,
            media: true,
            max_message_len: 4096,
        }
    }
    async fn send_text(&self, _: &str, _: &str) -> anyhow::Result<()> {
        Ok(())
    }
    async fn send_media(&self, _: &str, _: &MediaMessage) -> anyhow::Result<()> {
        Ok(())
    }
    async fn request_approval(
        &self,
        _: &str,
        _: &str,
        _: RiskLevel,
        _: &[String],
        _: PermissionMode,
        _: bool,
    ) -> anyhow::Result<ApprovalResponse> {
        std::future::pending().await
    }
    async fn request_elicitation(
        &self,
        req: aidaemon_channels::hub::ElicitationRequest,
    ) -> anyhow::Result<()> {
        tokio::time::sleep(Duration::from_millis(200)).await;
        let _ = req.response_tx.send(Some("ALLOW_ONCE".into()));
        Ok(())
    }
}

/// A question asked in a chat shows in the apps from the start, and when
/// the chat answers it, the apps' card closes with that answer and who gave
/// it, not as withdrawn.
#[tokio::test]
async fn a_question_asked_in_a_chat_shows_in_the_apps_and_closes_with_the_chats_answer() {
    let f = fixture(RiskLevel::Medium).await;
    f.hub.register_channel(Arc::new(AnsweringChat)).await;
    f.hub
        .session_map()
        .write()
        .await
        .insert("telegram:synthetic-chat".into(), "telegram".into());
    let (tx, answer) = oneshot::channel();
    let req = aidaemon_channels::hub::ElicitationRequest::new(
        "q-1",
        "telegram:synthetic-chat",
        "synthetic-mail",
        "trash_message",
        "Trash this message?",
        "From Alice Rivera",
        vec![
            aidaemon_channels::hub::ElicitationChoiceItem::new("ALLOW_ONCE", "Allow once"),
            aidaemon_channels::hub::ElicitationChoiceItem::new("DENY_ONCE", "Deny"),
        ],
        None,
        tx,
    );
    let hub = f.hub.clone();
    tokio::spawn(async move { hub.request_elicitation(req).await });
    assert_eq!(answer.await.unwrap().as_deref(), Some("ALLOW_ONCE"));

    let mut since = 0;
    let events = f
        .poll_until(&[], &mut since, |e| {
            matches!(e, Event::ApprovalResolved { .. })
        })
        .await;
    assert!(
        events.iter().any(|e| matches!(
            e,
            Event::ApprovalRequested { approval } if approval.session_id == "telegram:synthetic-chat"
        )),
        "{events:?}"
    );
    assert!(
        events.iter().any(|e| matches!(
            e,
            Event::ApprovalResolved {
                outcome: ApprovalOutcome::ApprovedOnce,
                resolved_by: Some(ResolvedBy { channel, device: None }),
                ..
            } if channel == "telegram"
        )),
        "{events:?}"
    );
}

/// `/trustall on` from a chat: the owner's paired devices approve it, never
/// the chat; with no paired device there is no one to ask here.
#[tokio::test]
async fn trust_all_on_from_a_chat_asks_the_paired_devices() {
    let f = fixture(RiskLevel::Medium).await;
    let change = || SettingsChange::SetPermissionLevel {
        level: PermissionLevel::FullAccess,
    };
    let chat = "telegram:synthetic-user-1";
    assert!(
        f.gateway
            .ask_devices_for_chat(change(), chat)
            .await
            .is_none()
    );
    let _phone = f.pair(vec![Scope::Chat]).await;
    let asked = f
        .gateway
        .ask_devices_for_chat(change(), chat)
        .await
        .expect("a paired device is asked")
        .unwrap();
    assert!(asked.contains("Approve it in the AIDaemon app"), "{asked}");
}

/// Pairs any code it is given, as the bridge connector would once the
/// reader finished its handshake.
struct FakeBridgePairer;

#[async_trait]
impl aidaemon_client_gateway::pairing::BridgePairer for FakeBridgePairer {
    async fn pair(&self, code: &str) -> Result<String, ProtocolError> {
        assert_eq!(code, "K7F2-9QXM4HTAPZ6CR-VTPVXVT2");
        Ok("Synthetic Kindle".into())
    }
}

#[tokio::test]
async fn the_owner_or_a_device_that_may_answer_every_approval_pairs_an_eink_reader() {
    let f = fixture(RiskLevel::Medium).await;
    let pair = |id: &str| {
        command(
            id,
            Command::PairEinkDevice {
                code: "K7F2-9QXM4HTAPZ6CR-VTPVXVT2".into(),
            },
        )
    };
    // E-ink access off: nothing to pair with.
    let off = f.post(&[], &pair("e-1")).await;
    assert!(
        matches!(&off, ServerFrame::Error { error, .. } if error.code == ErrorCode::Conflict),
        "{off:?}"
    );
    f.gateway
        .pairing()
        .set_bridge_pairer(Some(Arc::new(FakeBridgePairer)));
    let owner = f.post(&[], &pair("e-2")).await;
    assert!(
        matches!(&owner, ServerFrame::Ack { result: CommandResult::EinkPaired { name }, .. } if name == "Synthetic Kindle"),
        "{owner:?}"
    );
    let phone = f.pair(Vec::new()).await;
    let grant: AccessGrant = f.sign_in(&phone).await.json().await.unwrap();
    let paired = f.post_as(&grant.access_token, &pair("e-3")).await;
    assert!(
        matches!(
            &paired,
            ServerFrame::Ack {
                result: CommandResult::EinkPaired { .. },
                ..
            }
        ),
        "{paired:?}"
    );
    let observer = f.pair(vec![Scope::Observe, Scope::Chat]).await;
    let grant: AccessGrant = f.sign_in(&observer).await.json().await.unwrap();
    let refused = f.post_as(&grant.access_token, &pair("e-4")).await;
    assert!(
        matches!(&refused, ServerFrame::Error { error, .. } if error.code == ErrorCode::Forbidden),
        "{refused:?}"
    );
}

/// A reader's level changes at once, raised or lowered, from the owner's
/// computer or a trusted device; a device that may only look cannot.
#[tokio::test]
async fn an_eink_readers_level_changes_at_once_from_a_trusted_device() {
    let f = fixture(RiskLevel::Medium).await;
    let reader = f
        .gateway
        .pairing()
        .add_bridge_device("Synthetic Kindle", &[4u8; 65])
        .await
        .unwrap();
    let set = |id: &str, level| {
        command(
            id,
            Command::SetEinkAccess {
                device_id: reader.clone(),
                level,
            },
        )
    };
    let level = || async { f.gateway.pairing().eink_access(&reader).await.unwrap() };
    assert_eq!(level().await, Some(EinkAccess::Full), "paired at Full");
    let changed = |frame: &ServerFrame, want: EinkAccess| {
        matches!(
            frame,
            ServerFrame::Ack {
                result: CommandResult::EinkAccessChanged {
                    level,
                    awaiting_approval: None,
                    other_device: false,
                    ..
                },
                ..
            } if *level == want
        )
    };
    let lowered = f.post(&[], &set("l-1", EinkAccess::ViewOnly)).await;
    assert!(changed(&lowered, EinkAccess::ViewOnly), "{lowered:?}");
    assert_eq!(level().await, Some(EinkAccess::ViewOnly));
    // Raising from a phone that may answer every approval: at once, even
    // with another device paired.
    let phone = f.pair(Vec::new()).await;
    let _other = f.pair(Vec::new()).await;
    let phone_grant: AccessGrant = f.sign_in(&phone).await.json().await.unwrap();
    let raised = f
        .post_as(&phone_grant.access_token, &set("l-2", EinkAccess::Full))
        .await;
    assert!(changed(&raised, EinkAccess::Full), "{raised:?}");
    assert_eq!(level().await, Some(EinkAccess::Full));
    // A device that may not answer approvals cannot change it.
    let viewer = f.pair(vec![Scope::Observe, Scope::Chat]).await;
    let viewer_grant: AccessGrant = f.sign_in(&viewer).await.json().await.unwrap();
    let refused = f
        .post_as(&viewer_grant.access_token, &set("l-3", EinkAccess::Limited))
        .await;
    assert!(
        matches!(&refused, ServerFrame::Error { error, .. } if error.code == ErrorCode::Forbidden),
        "{refused:?}"
    );
    assert_eq!(level().await, Some(EinkAccess::Full));
    // Not a reader: nothing to set.
    let missing = f
        .post(
            &[],
            &command(
                "l-4",
                Command::SetEinkAccess {
                    device_id: phone.device_id.clone(),
                    level: EinkAccess::ViewOnly,
                },
            ),
        )
        .await;
    assert!(
        matches!(&missing, ServerFrame::Error { error, .. } if error.code == ErrorCode::NotFound),
        "{missing:?}"
    );
}

/// A trusted device removes another from the list: its socket closes and
/// its token stops working. It may not remove itself.
#[tokio::test]
async fn a_trusted_device_removes_another_but_not_itself() {
    let f = fixture(RiskLevel::Medium).await;
    let phone = f.pair(Vec::new()).await;
    let laptop = f.pair(Vec::new()).await;
    let phone_grant: AccessGrant = f.sign_in(&phone).await.json().await.unwrap();
    let laptop_grant: AccessGrant = f.sign_in(&laptop).await.json().await.unwrap();
    let (mut socket, _) = tokio_tungstenite::connect_async(format!("ws://{}/client/v1/ws", f.url))
        .await
        .unwrap();
    let hello = ClientFrame::Hello {
        version: ProtocolVersion::CURRENT,
        client: ClientInfo {
            kind: ClientKind::Web,
            name: "web".into(),
            version: None,
            device: None,
        },
        capabilities: Vec::new(),
        resume_from: None,
        token: Some(laptop_grant.access_token.clone()),
    };
    socket
        .send(Message::text(serde_json::to_string(&hello).unwrap()))
        .await
        .unwrap();
    assert!(matches!(
        next(&mut socket).await,
        ServerFrame::Welcome { .. }
    ));
    let remove = |id: &str, device: &str| {
        command(
            id,
            Command::RevokeDevice {
                device_id: device.to_string(),
            },
        )
    };
    let itself = f
        .post_as(&phone_grant.access_token, &remove("v-1", &phone.device_id))
        .await;
    assert!(
        matches!(&itself, ServerFrame::Error { error, .. } if error.code == ErrorCode::Forbidden),
        "{itself:?}"
    );
    let removed = f
        .post_as(&phone_grant.access_token, &remove("v-2", &laptop.device_id))
        .await;
    assert!(
        matches!(
            &removed,
            ServerFrame::Ack {
                result: CommandResult::Devices { devices, this_device: Some(this), .. },
                ..
            } if *this == phone.device_id
                && devices.iter().any(|d| d.device_id == laptop.device_id && d.revoked)
        ),
        "{removed:?}"
    );
    loop {
        if let ServerFrame::Error { error, .. } = next(&mut socket).await {
            assert_eq!(error.code, ErrorCode::Unauthorized);
            break;
        }
    }
    assert_eq!(f.sign_in(&laptop).await.status(), 401);
    // The owner's computer removes any device; an unknown one is not found.
    let owner = f.post(&[], &remove("v-3", &phone.device_id)).await;
    assert!(matches!(&owner, ServerFrame::Ack { .. }), "{owner:?}");
    let missing = f.post(&[], &remove("v-4", "dv-synthetic-none")).await;
    assert!(
        matches!(&missing, ServerFrame::Error { error, .. } if error.code == ErrorCode::NotFound),
        "{missing:?}"
    );
}

/// Letting a reader use terminals is for a device that may use a shell
/// itself: one that may answer every approval but not control is refused;
/// stopping it is not; a trusted phone may.
#[tokio::test]
async fn only_a_device_that_may_use_a_shell_lets_a_reader_use_terminals() {
    let f = fixture(RiskLevel::Medium).await;
    let reader = f
        .gateway
        .pairing()
        .add_bridge_device("Synthetic Kindle", &[4u8; 65])
        .await
        .unwrap();
    let set = |id: &str, allowed| {
        command(
            id,
            Command::SetEinkTerminal {
                device_id: reader.clone(),
                allowed,
            },
        )
    };
    let approver = f
        .pair(vec![Scope::Observe, Scope::Chat, Scope::Approve])
        .await;
    let approver: AccessGrant = f.sign_in(&approver).await.json().await.unwrap();
    let refused = f.post_as(&approver.access_token, &set("g-1", true)).await;
    assert!(
        matches!(&refused, ServerFrame::Error { error, .. } if error.code == ErrorCode::Forbidden),
        "{refused:?}"
    );
    let stopped = f.post_as(&approver.access_token, &set("g-2", false)).await;
    assert!(
        matches!(
            &stopped,
            ServerFrame::Ack {
                result: CommandResult::Devices { .. },
                ..
            }
        ),
        "{stopped:?}"
    );
    let phone = f.pair(Vec::new()).await;
    let phone: AccessGrant = f.sign_in(&phone).await.json().await.unwrap();
    let allowed = f.post_as(&phone.access_token, &set("g-3", true)).await;
    assert!(
        matches!(
            &allowed,
            ServerFrame::Ack {
                result: CommandResult::Devices { .. },
                ..
            }
        ),
        "{allowed:?}"
    );
}

/// The terminal commands are refused to a device that may not use a
/// shell (no control here), before anything is read, typed or opened.
#[tokio::test]
async fn a_device_that_may_not_use_a_shell_gets_no_terminal_commands() {
    let f = fixture(RiskLevel::Medium).await;
    f.gateway.attach_shells(aidaemon_shells::ShellRegistry::new(
        aidaemon_shells::ShellsConfig::default(),
    ));
    let device = f
        .pair(vec![Scope::Observe, Scope::Chat, Scope::Approve])
        .await;
    let grant: AccessGrant = f.sign_in(&device).await.json().await.unwrap();
    let folder = tempfile::tempdir().unwrap();
    let commands = [
        Command::ListTerminals,
        Command::GetTerminalOptions,
        Command::ReadTerminal {
            shell_id: "sh_synthetic".into(),
        },
        Command::TypeInTerminal {
            shell_id: "sh_synthetic".into(),
            input: TerminalInput::Line { text: "id".into() },
        },
        Command::OpenTerminal {
            program: None,
            folder: Some(folder.path().display().to_string()),
            cols: 80,
            rows: 24,
        },
    ];
    for (n, cmd) in commands.into_iter().enumerate() {
        let frame = f
            .post_as(&grant.access_token, &command(&format!("tc-{n}"), cmd))
            .await;
        assert!(
            matches!(&frame, ServerFrame::Error { error, .. } if error.code == ErrorCode::Forbidden),
            "{frame:?}"
        );
    }
}

/// One terminal on two screens (a phone and a computer) has one size: the
/// screen that attached or typed last. A screen that only watches resizing
/// (its keyboard, its window) leaves it; typing there takes it over.
#[cfg(unix)]
#[tokio::test]
async fn the_screen_typed_on_holds_a_shared_terminals_size() {
    use aidaemon_client_protocol::shell::ShellClientMessage;
    let f = fixture(RiskLevel::Medium).await;
    let shells = aidaemon_shells::ShellRegistry::new(aidaemon_shells::ShellsConfig::default());
    f.gateway.attach_shells(shells.clone());
    let folder = tempfile::tempdir().unwrap();
    let mut main = socket_with(&f, vec![Capability::Shells, Capability::Terminals]).await;
    let (opened, _) = command_on(
        &mut main,
        &command(
            "s-1",
            Command::OpenTerminal {
                program: None,
                folder: Some(folder.path().display().to_string()),
                cols: 50,
                rows: 30,
            },
        ),
    )
    .await;
    let CommandResult::ShellOpened {
        shell,
        transport: phone_ticket,
    } = opened
    else {
        panic!("expected shell_opened, got {opened:?}");
    };
    let id = aidaemon_shells::ShellId::from_string(&shell.id);
    let size = || shells.get(&id).map(|i| (i.cols, i.rows)).unwrap();
    let say = |m: ShellClientMessage| Message::text(serde_json::to_string(&m).unwrap());
    let connect = |transport: ShellTransport| {
        let url = format!("ws://{}{}", f.url, transport.url);
        async move {
            let (mut socket, _) = tokio_tungstenite::connect_async(url).await.unwrap();
            socket
                .send(say(ShellClientMessage::Auth {
                    ticket: transport.ticket,
                }))
                .await
                .unwrap();
            socket
        }
    };
    let settle = || tokio::time::sleep(Duration::from_millis(300));
    let mut phone = connect(phone_ticket).await;
    settle().await;

    // The computer opens it: its size.
    let (attached, _) = command_on(
        &mut main,
        &command(
            "s-2",
            Command::AttachShell {
                shell_id: shell.id.clone(),
                cols: 110,
                rows: 40,
            },
        ),
    )
    .await;
    let CommandResult::ShellOpened {
        transport: desk_ticket,
        ..
    } = attached
    else {
        panic!("expected shell_opened, got {attached:?}");
    };
    let mut desk = connect(desk_ticket).await;
    settle().await;
    assert_eq!(size(), (110, 40));
    // The phone, already on it, is told the computer's size.
    assert_eq!(last_size(&mut phone).await, Some((110, 40)));

    // Typing on the phone takes it back, and the computer, watching, is
    // told the shell's new size (it draws the phone's cells scaled).
    phone
        .send(say(ShellClientMessage::Input { data: "x".into() }))
        .await
        .unwrap();
    settle().await;
    assert_eq!(size(), (50, 30));
    assert_eq!(last_size(&mut desk).await, Some((50, 30)));

    // The computer, watching, resizes its window: the shell keeps the
    // phone's size.
    desk.send(say(ShellClientMessage::Resize {
        cols: 120,
        rows: 40,
    }))
    .await
    .unwrap();
    settle().await;
    assert_eq!(size(), (50, 30));

    // Typing on the computer takes it over at its new size.
    desk.send(say(ShellClientMessage::Input { data: "y".into() }))
        .await
        .unwrap();
    settle().await;
    assert_eq!(size(), (120, 40));

    // The phone types again, then leaves: the computer's screen has its
    // size back without typing there.
    phone
        .send(say(ShellClientMessage::Input { data: "z".into() }))
        .await
        .unwrap();
    settle().await;
    assert_eq!(size(), (50, 30));
    phone.close(None).await.unwrap();
    drop(phone);
    settle().await;
    assert_eq!(size(), (120, 40));
    assert_eq!(last_size(&mut desk).await, Some((120, 40)));
    drop(desk);
}

/// A daemon with no model connected: conversations keep their model
/// setting, so one set to a coding agent can still be answered.
#[derive(Default)]
struct NoModelHost {
    models: std::sync::Mutex<std::collections::HashMap<String, ModelChoice>>,
}

#[async_trait]
impl ClientHost for NoModelHost {
    async fn sessions(&self) -> anyhow::Result<Vec<SessionSummary>> {
        Ok(Vec::new())
    }
    async fn history(&self, _: &str, _: usize) -> anyhow::Result<Vec<HistoryMessage>> {
        Ok(Vec::new())
    }
    async fn slash(&self, _: &str, _: &str, _: &str) -> Option<String> {
        None
    }
    fn model_connected(&self) -> bool {
        false
    }
    async fn session_model(&self, session_id: &str) -> anyhow::Result<SessionModel> {
        Ok(SessionModel {
            session_id: session_id.into(),
            model: self
                .models
                .lock()
                .unwrap()
                .get(session_id)
                .cloned()
                .unwrap_or_default(),
            effort: Effort::Auto,
        })
    }
    async fn set_session_model(
        &self,
        session_id: &str,
        model: Option<ModelChoice>,
        _: Option<Effort>,
    ) -> Result<SessionModel, String> {
        if let Some(model) = model {
            self.models
                .lock()
                .unwrap()
                .insert(session_id.to_string(), model);
        }
        self.session_model(session_id)
            .await
            .map_err(|error| error.to_string())
    }
    async fn set_session_project(&self, _: &str, _: Option<&str>) -> Result<(), String> {
        Ok(())
    }
    async fn model_setup_step(&self, _: SetupAction) -> Result<SetupState, String> {
        Ok(SetupState::default())
    }
}

async fn no_model_fixture() -> (Fixture, Arc<NoModelHost>) {
    let host = Arc::new(NoModelHost::default());
    (fixture_on(RiskLevel::Medium, &[], host.clone()).await, host)
}

/// `send(text)` to `session_id`, with the send's own model choice.
fn send_to(
    text: &str,
    session_id: Option<&str>,
    project: Option<&str>,
    model: Option<ModelChoice>,
) -> Command {
    Command::SendMessage {
        session_id: session_id.map(str::to_string),
        text: text.into(),
        attachments: Vec::new(),
        mid_run: None,
        project_id: project.map(str::to_string),
        model,
        effort: None,
        in_run: None,
        fresh_agent_session: false,
        start_from: None,
        worktree: None,
    }
}

/// No model: a send AIDaemon's model would answer is refused before
/// anything starts, in a sentence an older app (which shows only the text)
/// can act on (Review Focus 5); no conversation is made and no turn runs.
#[tokio::test]
async fn send_with_no_model_is_refused_and_nothing_is_stored() {
    let (f, _host) = no_model_fixture().await;
    let reply = f
        .post(&[], &command("r-no-model", send("Draw a logo")))
        .await;
    match reply {
        ServerFrame::Error { error, .. } => {
            assert_eq!(error.code, ErrorCode::NoModel);
            assert_eq!(
                error.message,
                "AIDaemon needs a model to answer here. Connect one in Settings, or set this \
                 conversation to a coding agent."
            );
        }
        other => panic!("not refused: {other:?}"),
    }
    // A pinned model of AIDaemon's is no way around it.
    let pinned = f
        .post(
            &[],
            &command(
                "r-no-model-2",
                send_to(
                    "Draw a logo",
                    Some("app:synthetic-auto"),
                    None,
                    Some(ModelChoice::Pinned {
                        provider: "main".into(),
                        model: "synthetic-model".into(),
                    }),
                ),
            ),
        )
        .await;
    assert!(
        matches!(&pinned, ServerFrame::Error { error, .. } if error.code == ErrorCode::NoModel),
        "{pinned:?}"
    );
    let page = f.events(&[], Some(0)).await;
    assert!(
        !page.frames.iter().any(|frame| matches!(
            frame,
            ServerFrame::Event {
                event: Event::SessionCreated { .. }
                    | Event::UserMessage { .. }
                    | Event::TurnStarted { .. }
                    | Event::AssistantMessage { .. }
                    | Event::TurnCompleted { .. },
                ..
            }
        )),
        "{page:?}"
    );
    assert_eq!(f.agent.turns.load(Ordering::SeqCst), 0);
}

/// Review Focus 1: a new conversation whose first send itself sets a coding
/// agent runs with no model: the choice is applied, then the check passes.
#[tokio::test]
async fn send_that_sets_an_agent_runs_with_no_model() {
    let (f, host) = no_model_fixture().await;
    let reply = f
        .post(
            &[],
            &command(
                "r-agent",
                send_to(
                    "Fix the synthetic build",
                    None,
                    Some("project-acme"),
                    Some(ModelChoice::Agent {
                        agent: "claude".into(),
                    }),
                ),
            ),
        )
        .await;
    let ServerFrame::Ack {
        result: CommandResult::MessageAccepted { session_id, .. },
        ..
    } = reply
    else {
        panic!("refused: {reply:?}");
    };
    assert!(matches!(
        host.models.lock().unwrap().get(&session_id),
        Some(ModelChoice::Agent { .. })
    ));
    let mut since = 0;
    f.poll_until(&[], &mut since, |e| {
        matches!(e, Event::TurnCompleted { .. })
    })
    .await;
    assert_eq!(f.agent.turns.load(Ordering::SeqCst), 1);
}

/// A conversation already set to a coding agent is answered with no model.
#[tokio::test]
async fn send_to_agent_conversation_runs_with_no_model() {
    let (f, host) = no_model_fixture().await;
    host.models.lock().unwrap().insert(
        "app:synthetic-agent".into(),
        ModelChoice::Agent {
            agent: "codex".into(),
        },
    );
    let reply = f
        .post(
            &[],
            &command(
                "r-agent-2",
                send_to("Run the tests", Some("app:synthetic-agent"), None, None),
            ),
        )
        .await;
    assert!(
        matches!(
            reply,
            ServerFrame::Ack {
                result: CommandResult::MessageAccepted { .. },
                ..
            }
        ),
        "{reply:?}"
    );
}

/// A message to an agent's thread goes to that agent's own session, never to
/// AIDaemon's model: it runs with no model even where AIDaemon answers the
/// conversation's other messages.
#[tokio::test]
async fn follow_up_in_an_agent_thread_runs_with_no_model() {
    let (f, _host) = no_model_fixture().await;
    let mut follow_up = send_to("Run the tests", Some("app:synthetic-auto"), None, None);
    if let Command::SendMessage { in_run, .. } = &mut follow_up {
        *in_run = Some("run-synthetic-1".into());
    }
    let reply = f.post(&[], &command("r-thread", follow_up)).await;
    assert!(
        matches!(
            reply,
            ServerFrame::Ack {
                result: CommandResult::MessageAccepted { .. },
                ..
            }
        ),
        "{reply:?}"
    );
    // The same conversation's message to AIDaemon is still refused.
    let to_aidaemon = f
        .post(
            &[],
            &command(
                "r-thread-2",
                send_to("Draw a logo", Some("app:synthetic-auto"), None, None),
            ),
        )
        .await;
    assert!(
        matches!(&to_aidaemon, ServerFrame::Error { error, .. } if error.code == ErrorCode::NoModel),
        "{to_aidaemon:?}"
    );
}

/// The welcome says no model is connected, and every client hears when one
/// is connected (or the last removed).
#[tokio::test]
async fn a_model_connection_change_reaches_clients() {
    let (f, _host) = no_model_fixture().await;
    let (mut socket, _) = tokio_tungstenite::connect_async(format!("ws://{}/client/v1/ws", f.url))
        .await
        .unwrap();
    let hello = ClientFrame::Hello {
        version: ProtocolVersion::CURRENT,
        client: ClientInfo {
            kind: ClientKind::Tui,
            name: "test".into(),
            version: None,
            device: None,
        },
        capabilities: Vec::new(),
        resume_from: Some(0),
        token: Some(f.token.clone()),
    };
    socket
        .send(Message::text(serde_json::to_string(&hello).unwrap()))
        .await
        .unwrap();
    let ServerFrame::Welcome {
        model_connected, ..
    } = next(&mut socket).await
    else {
        panic!("welcome first");
    };
    assert_eq!(model_connected, Some(false));
    f.gateway.model_connection_changed(true);
    loop {
        if let ServerFrame::Event {
            event: Event::ModelConnectionChanged { connected },
            ..
        } = next(&mut socket).await
        {
            assert!(connected);
            break;
        }
    }
}

/// A client that never gets a welcome (an e-ink reader) learns from its
/// glance whether a model is connected.
#[tokio::test]
async fn the_glance_says_whether_a_model_is_connected() {
    let (f, _host) = no_model_fixture().await;
    let reply = f.post(&[], &command("r-g-1", Command::GetGlance)).await;
    let ServerFrame::Ack {
        result: CommandResult::Glance { glance },
        ..
    } = reply
    else {
        panic!("{reply:?}");
    };
    assert_eq!(glance.model_connected, Some(false));
}

/// Connecting a model takes a shell's standing: a device that may only chat
/// is refused; one that may control and answer every approval is served.
#[tokio::test]
async fn model_setup_needs_a_shell_s_standing() {
    let (f, _host) = no_model_fixture().await;
    let step = |id: &str| {
        command(
            id,
            Command::ModelSetup {
                action: SetupAction::Detect,
            },
        )
    };
    let phone = f.pair(vec![Scope::Observe, Scope::Chat]).await;
    let grant: AccessGrant = f.sign_in(&phone).await.json().await.unwrap();
    let refused = f.post_as(&grant.access_token, &step("r-ms-1")).await;
    assert!(
        matches!(&refused, ServerFrame::Error { error, .. } if error.code == ErrorCode::Forbidden),
        "{refused:?}"
    );
    let laptop = f
        .pair(vec![
            Scope::Observe,
            Scope::Chat,
            Scope::Control,
            Scope::Approve,
        ])
        .await;
    let grant: AccessGrant = f.sign_in(&laptop).await.json().await.unwrap();
    let served = f.post_as(&grant.access_token, &step("r-ms-2")).await;
    assert!(
        matches!(
            served,
            ServerFrame::Ack {
                result: CommandResult::ModelSetup { .. },
                ..
            }
        ),
        "{served:?}"
    );
    // The owner's own computer may too.
    let own = f.post(&[], &step("r-ms-3")).await;
    assert!(
        matches!(
            own,
            ServerFrame::Ack {
                result: CommandResult::ModelSetup { .. },
                ..
            }
        ),
        "{own:?}"
    );
}

/// The welcome on a socket opened with `token`, and the socket.
async fn welcome_with(f: &Fixture, token: &str) -> (Socket, ServerFrame) {
    let (mut socket, _) = tokio_tungstenite::connect_async(format!("ws://{}/client/v1/ws", f.url))
        .await
        .unwrap();
    let hello = ClientFrame::Hello {
        version: ProtocolVersion::CURRENT,
        client: ClientInfo {
            kind: ClientKind::Web,
            name: "web".into(),
            version: None,
            device: None,
        },
        capabilities: Vec::new(),
        resume_from: None,
        token: Some(token.to_string()),
    };
    socket
        .send(Message::text(serde_json::to_string(&hello).unwrap()))
        .await
        .unwrap();
    let welcome = next(&mut socket).await;
    (socket, welcome)
}

fn may_connect_model(welcome: &ServerFrame) -> Option<bool> {
    let ServerFrame::Welcome {
        may_connect_model, ..
    } = welcome
    else {
        panic!("welcome first: {welcome:?}");
    };
    *may_connect_model
}

/// The welcome tells each device whether it may connect a model, by the
/// standing `model_setup` asks; a standing lowered closes the socket and
/// the next welcome says so.
#[tokio::test]
async fn the_welcome_says_whether_a_device_may_connect_a_model() {
    let (f, _host) = no_model_fixture().await;
    let (_own, welcome) = welcome_with(&f, &f.token).await;
    assert_eq!(
        may_connect_model(&welcome),
        Some(true),
        "the owner's computer"
    );

    let phone = f.pair(vec![Scope::Observe, Scope::Chat]).await;
    let grant: AccessGrant = f.sign_in(&phone).await.json().await.unwrap();
    let (_phone, welcome) = welcome_with(&f, &grant.access_token).await;
    assert_eq!(
        may_connect_model(&welcome),
        Some(false),
        "a chat-only phone"
    );

    let laptop = f
        .pair(vec![
            Scope::Observe,
            Scope::Chat,
            Scope::Control,
            Scope::Approve,
        ])
        .await;
    let grant: AccessGrant = f.sign_in(&laptop).await.json().await.unwrap();
    let (mut socket, welcome) = welcome_with(&f, &grant.access_token).await;
    assert_eq!(
        may_connect_model(&welcome),
        Some(true),
        "a shell's standing"
    );

    assert!(
        f.gateway
            .pairing()
            .set_scopes(&laptop.device_id, &[Scope::Observe, Scope::Chat])
            .await
            .unwrap()
    );
    loop {
        if let ServerFrame::Error { error, .. } = next(&mut socket).await {
            assert_eq!(error.code, ErrorCode::Unauthorized);
            break;
        }
    }
    let grant: AccessGrant = f.sign_in(&laptop).await.json().await.unwrap();
    let (_socket, welcome) = welcome_with(&f, &grant.access_token).await;
    assert_eq!(may_connect_model(&welcome), Some(false), "after lowering");
}

/// A connected device given more is disconnected without a refusal; it
/// opens again with the token it has, starts from a snapshot (what was held
/// back from it before) and hears it may now connect a model.
#[tokio::test]
async fn a_raised_device_reconnects_with_its_token_and_hears_its_standing() {
    let (f, _host) = no_model_fixture().await;
    let phone = f.pair(vec![Scope::Observe, Scope::Chat]).await;
    let grant: AccessGrant = f.sign_in(&phone).await.json().await.unwrap();
    let open = |resume_from: Option<u64>| {
        let token = grant.access_token.clone();
        let url = f.url.clone();
        async move {
            let (mut socket, _) =
                tokio_tungstenite::connect_async(format!("ws://{url}/client/v1/ws"))
                    .await
                    .unwrap();
            let hello = ClientFrame::Hello {
                version: ProtocolVersion::CURRENT,
                client: ClientInfo {
                    kind: ClientKind::Mobile,
                    name: "phone".into(),
                    version: None,
                    device: None,
                },
                capabilities: Vec::new(),
                resume_from,
                token: Some(token),
            };
            socket
                .send(Message::text(serde_json::to_string(&hello).unwrap()))
                .await
                .unwrap();
            socket
        }
    };
    let mut socket = open(None).await;
    assert_eq!(may_connect_model(&next(&mut socket).await), Some(false));
    assert!(matches!(
        next(&mut socket).await,
        ServerFrame::Snapshot { .. }
    ));

    assert!(
        f.gateway
            .pairing()
            .set_scopes(
                &phone.device_id,
                &[Scope::Observe, Scope::Chat, Scope::Control, Scope::Approve],
            )
            .await
            .unwrap()
    );
    // Closed with no error frame: an ordinary close the client resumes from.
    loop {
        let message = tokio::time::timeout(Duration::from_secs(10), socket.next())
            .await
            .expect("closed in time");
        match message {
            None | Some(Err(_)) | Some(Ok(Message::Close(_))) => break,
            Some(Ok(Message::Text(text))) => {
                let frame: ServerFrame = serde_json::from_str(&text).unwrap();
                assert!(
                    !matches!(frame, ServerFrame::Error { .. }),
                    "a raise is not a refusal: {frame:?}"
                );
            }
            Some(Ok(_)) => {}
        }
    }

    // The same token, resuming: a fresh welcome and a snapshot.
    let mut socket = open(Some(0)).await;
    assert_eq!(may_connect_model(&next(&mut socket).await), Some(true));
    assert!(matches!(
        next(&mut socket).await,
        ServerFrame::Snapshot { .. }
    ));
    // Owed once: the next socket resumes as usual.
    drop(socket);
    let mut socket = open(Some(0)).await;
    assert_eq!(may_connect_model(&next(&mut socket).await), Some(true));
    if let Ok(Some(Ok(Message::Text(text)))) =
        tokio::time::timeout(Duration::from_millis(300), socket.next()).await
    {
        let frame: ServerFrame = serde_json::from_str(&text).unwrap();
        assert!(
            !matches!(frame, ServerFrame::Snapshot { .. }),
            "resumed: {frame:?}"
        );
    }
}

/// First-run codes as a test runs them: fast, with each shown code kept.
fn first_run_codes(
    setup_done: Arc<std::sync::atomic::AtomicBool>,
    max_age: Duration,
) -> (
    aidaemon_client_gateway::first_run::FirstRunCodes,
    Arc<std::sync::Mutex<Vec<PairingOffer>>>,
) {
    let shown = Arc::new(std::sync::Mutex::new(Vec::new()));
    let keep = shown.clone();
    (
        aidaemon_client_gateway::first_run::FirstRunCodes {
            every: Duration::from_secs(60),
            max_age,
            poll: Duration::from_millis(20),
            setup_done: Arc::new(move || setup_done.load(Ordering::SeqCst)),
            show: Arc::new(move |offer, _link| keep.lock().unwrap().push(offer.clone())),
        },
        shown,
    )
}

async fn first_code(shown: &std::sync::Mutex<Vec<PairingOffer>>) -> PairingOffer {
    for _ in 0..200 {
        if let Some(offer) = shown.lock().unwrap().first().cloned() {
            return offer;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("no first-run code was shown");
}

type FirstRunTask = tokio::task::JoinHandle<aidaemon_client_gateway::first_run::FirstRunEnd>;

async fn ended(task: FirstRunTask) -> aidaemon_client_gateway::first_run::FirstRunEnd {
    tokio::time::timeout(Duration::from_secs(5), task)
        .await
        .expect("the first-run codes stopped")
        .unwrap()
}

/// Redeeming a printed code after the codes stopped waits for the owner.
async fn redeemed_waits_for_the_owner(f: &Fixture, offer: &PairingOffer) {
    let key = SigningKey::generate_from_rng(&mut rand::rng());
    let response = f
        .redeem(offer, &key, vec![Scope::Observe, Scope::Chat])
        .await;
    assert_eq!(response.status(), 202);
    tokio::time::sleep(Duration::from_millis(150)).await;
    let enrollment = f
        .gateway
        .pairing()
        .enrollment(&offer.offer_id)
        .await
        .unwrap();
    assert_eq!(enrollment.state, EnrollmentState::Pending);
}

/// A first run with no device: the printed code pairs the device that
/// redeems it, confirmed with no owner to ask, and the codes stop.
#[tokio::test]
async fn first_run_code_pairs_the_device_that_redeems_it() {
    use aidaemon_client_gateway::first_run::FirstRunEnd;
    let f = fixture(RiskLevel::Medium).await;
    let (codes, shown) = first_run_codes(Arc::default(), Duration::from_secs(60));
    let task = tokio::spawn(f.gateway.clone().first_run_codes(codes));
    let offer = first_code(&shown).await;
    let key = SigningKey::generate_from_rng(&mut rand::rng());
    let response = f
        .redeem(&offer, &key, vec![Scope::Observe, Scope::Chat])
        .await;
    assert_eq!(response.status(), 202);
    assert_eq!(ended(task).await, FirstRunEnd::Paired);
    let enrollment = f
        .gateway
        .pairing()
        .enrollment(&offer.offer_id)
        .await
        .unwrap();
    assert_eq!(enrollment.state, EnrollmentState::Approved);
}

/// The owner signed in at this computer with the local token: no more
/// codes, and a printed one is no longer confirmed by itself.
#[tokio::test]
async fn first_run_codes_stop_once_the_local_token_is_used() {
    use aidaemon_client_gateway::first_run::FirstRunEnd;
    let f = fixture(RiskLevel::Medium).await;
    let (codes, shown) = first_run_codes(Arc::default(), Duration::from_secs(60));
    let task = tokio::spawn(f.gateway.clone().first_run_codes(codes));
    let offer = first_code(&shown).await;
    f.post(&[], &command("r-first-run", Command::GetGlance))
        .await;
    assert!(f.gateway.local_token_used());
    assert_eq!(ended(task).await, FirstRunEnd::LocalOwner);
    redeemed_waits_for_the_owner(&f, &offer).await;
    assert_eq!(shown.lock().unwrap().len(), 1);
}

/// First-run setup done: the codes stop.
#[tokio::test]
async fn first_run_codes_stop_once_setup_is_done() {
    use aidaemon_client_gateway::first_run::FirstRunEnd;
    let f = fixture(RiskLevel::Medium).await;
    let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let (codes, shown) = first_run_codes(done.clone(), Duration::from_secs(60));
    let task = tokio::spawn(f.gateway.clone().first_run_codes(codes));
    let offer = first_code(&shown).await;
    done.store(true, Ordering::SeqCst);
    assert_eq!(ended(task).await, FirstRunEnd::SetupDone);
    redeemed_waits_for_the_owner(&f, &offer).await;
}

/// An hour (here a moment) after the first code: the codes stop.
#[tokio::test]
async fn first_run_codes_stop_when_they_expire() {
    use aidaemon_client_gateway::first_run::FirstRunEnd;
    let f = fixture(RiskLevel::Medium).await;
    let (codes, shown) = first_run_codes(Arc::default(), Duration::from_millis(200));
    let task = tokio::spawn(f.gateway.clone().first_run_codes(codes));
    let offer = first_code(&shown).await;
    assert_eq!(ended(task).await, FirstRunEnd::Expired);
    redeemed_waits_for_the_owner(&f, &offer).await;
}

/// A device paired the usual way: the codes stop.
#[tokio::test]
async fn first_run_codes_stop_once_a_device_is_paired() {
    use aidaemon_client_gateway::first_run::FirstRunEnd;
    let f = fixture(RiskLevel::Medium).await;
    let (codes, shown) = first_run_codes(Arc::default(), Duration::from_secs(60));
    // Paired before the codes start, confirmed by the owner (not with the
    // local token): no code is shown.
    let offer = f.gateway.pairing().offer(None).await.unwrap();
    let key = SigningKey::generate_from_rng(&mut rand::rng());
    assert_eq!(
        f.redeem(&offer, &key, vec![Scope::Observe, Scope::Chat])
            .await
            .status(),
        202
    );
    f.gateway
        .pairing()
        .decide(&offer.offer_id, true)
        .await
        .unwrap();
    assert!(!f.gateway.local_token_used());
    assert_eq!(
        f.gateway.clone().first_run_codes(codes).await,
        FirstRunEnd::DevicePaired
    );
    assert!(shown.lock().unwrap().is_empty());
}

/// The last shell size a shell socket was told, of what it has been sent.
#[cfg(unix)]
async fn last_size<S>(socket: &mut S) -> Option<(u16, u16)>
where
    S: futures::Stream<Item = Result<Message, tokio_tungstenite::tungstenite::Error>> + Unpin,
{
    use aidaemon_client_protocol::shell::ShellServerMessage;
    let mut last = None;
    while let Ok(Some(Ok(message))) =
        tokio::time::timeout(Duration::from_millis(200), socket.next()).await
    {
        if let Message::Text(text) = message
            && let Ok(ShellServerMessage::Size { cols, rows }) = serde_json::from_str(&text)
        {
            last = Some((cols, rows));
        }
    }
    last
}

/// SSH over remote access, end to end over iroh (no relay): a paired
/// device that may use a shell reaches this computer's SSH server through
/// the pipe (an echo server stands in for `sshd`) and the daemon's own SSH
/// server's terminals with a real SSH client: it opens a terminal, types
/// into it, leaves it running and finds it again. A stranger's key, and the
/// device once revoked, get neither.
#[cfg(feature = "ssh")]
#[tokio::test]
async fn over_iroh_ssh_reaches_sshd_and_the_terminals_for_a_device_that_may_use_a_shell() {
    use aidaemon_client_gateway::ssh::{SshServer, tunnel};
    use aidaemon_remote::{
        Access, Relays, RemoteClient, RemoteListener, RemotePeer, SSH_ALPN, SSH_TERMINALS_ALPN,
        SecretKey, StreamService, endpoint_hex,
    };
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let f = fixture(RiskLevel::Medium).await;
    let shells = aidaemon_shells::ShellRegistry::new(aidaemon_shells::ShellsConfig::default());
    f.gateway.attach_shells(shells.clone());

    // An echo server where `sshd` would be.
    let sshd = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let sshd_addr = sshd.local_addr().unwrap();
    tokio::spawn(async move {
        while let Ok((mut conn, _)) = sshd.accept().await {
            tokio::spawn(async move {
                let (mut r, mut w) = conn.split();
                let _ = tokio::io::copy(&mut r, &mut w).await;
            });
        }
    });

    let dir = tempfile::tempdir().unwrap();
    let server = Arc::new(SshServer::load_or_create(&dir.path().join("ssh-host-key")).unwrap());
    let host_key = server.host_key();
    let (gw_tunnel, gw_terms) = (f.gateway.clone(), f.gateway.clone());
    // Whether the owner has the terminals on: turning them off ends the
    // sessions open on them.
    let (terminals_on, on_rx) = tokio::sync::watch::channel(true);
    let services = vec![
        StreamService::new(SSH_ALPN, move |peer, stream| {
            tunnel(
                gw_tunnel.clone(),
                endpoint_hex(&peer),
                stream,
                sshd_addr,
                std::future::pending(),
            )
        }),
        StreamService::new(SSH_TERMINALS_ALPN, move |peer, stream| {
            let (server, gateway) = (server.clone(), gw_terms.clone());
            let mut on = on_rx.clone();
            async move {
                let off = async move {
                    let _ = on.wait_for(|on| !on).await;
                };
                server
                    .serve(gateway, endpoint_hex(&peer), stream, off)
                    .await
            }
        }),
    ];
    let listener = RemoteListener::bind_with(
        SecretKey::generate(),
        &Relays::Disabled,
        Access::Any,
        aidaemon_client_gateway::remote_router::<RemotePeer>(f.gateway.clone()),
        services,
    )
    .await
    .unwrap();
    f.gateway
        .pairing()
        .set_remote_url(Some(listener.url().to_string()));

    // Pair, let the device use a shell, and sign in once from the key it
    // dials with, which records that key as the device's.
    let device = pair_over_iroh(&f, &listener).await;
    assert!(
        f.gateway
            .pairing()
            .set_scopes(
                &device.device_id,
                &[Scope::Observe, Scope::Chat, Scope::Control, Scope::Approve],
            )
            .await
            .unwrap()
    );
    let seed = URL_SAFE_NO_PAD.decode(device.secret_key.trim()).unwrap();
    let key = aidaemon_remote::derive_key(&seed);
    let laptop = RemoteClient::bind(key.clone(), &Relays::Disabled)
        .await
        .unwrap();
    let conn = laptop.connect(listener.addr()).await.unwrap();
    aidaemon_client_core::signin::sign_in_with(&IrohHttp(conn), &device)
        .await
        .unwrap();
    assert!(
        f.gateway
            .pairing()
            .principal_for_endpoint(&endpoint_hex(&key.public()))
            .await
            .is_some()
    );

    // Through to sshd.
    let ssh = laptop
        .connect_with(listener.addr(), SSH_ALPN)
        .await
        .unwrap();
    let mut pipe = ssh.open_stream().await.unwrap();
    pipe.write_all(b"SSH-2.0-synthetic\r\n").await.unwrap();
    let mut echoed = [0u8; 19];
    pipe.read_exact(&mut echoed).await.unwrap();
    assert_eq!(&echoed, b"SSH-2.0-synthetic\r\n");

    // The terminals, with a real SSH client.
    struct Client(String);
    impl russh::client::Handler for Client {
        type Error = russh::Error;
        async fn check_server_key(
            &mut self,
            key: &russh::keys::PublicKeyOrCertificate,
        ) -> Result<bool, Self::Error> {
            Ok(matches!(
                key,
                russh::keys::PublicKeyOrCertificate::PublicKey { key, .. }
                    if key.to_openssh().unwrap() == self.0
            ))
        }
    }
    let ssh_session = |client: RemoteClient, host_key: String, listener_addr| async move {
        let conn = client
            .connect_with(listener_addr, SSH_TERMINALS_ALPN)
            .await
            .unwrap();
        let stream = conn.open_stream().await.unwrap();
        let mut session = russh::client::connect_stream(
            Arc::new(russh::client::Config::default()),
            stream,
            Client(host_key),
        )
        .await?;
        let auth = session.authenticate_none("owner").await?;
        assert!(auth.success(), "{auth:?}");
        // The endpoint and connection live as long as the session.
        Ok::<_, russh::Error>((session, (conn, client)))
    };
    let (session, _keep) = ssh_session(laptop, host_key.clone(), listener.addr())
        .await
        .unwrap();
    let mut channel = session.channel_open_session().await.unwrap();
    channel
        .request_pty(true, "xterm-256color", 100, 30, 0, 0, &[])
        .await
        .unwrap();
    channel.exec(true, "new").await.unwrap();
    channel
        .data_bytes(&b"printf 'sum:%s\\n' $((40+2))\n"[..])
        .await
        .unwrap();
    let mut seen = String::new();
    let read = tokio::time::timeout(Duration::from_secs(30), async {
        while !seen.contains("sum:42") {
            match channel.wait().await {
                Some(russh::ChannelMsg::Data { data }) => {
                    seen.push_str(&String::from_utf8_lossy(&data));
                }
                Some(_) => {}
                None => break,
            }
        }
    })
    .await;
    assert!(read.is_ok() && seen.contains("sum:42"), "saw: {seen:?}");
    let terminals: Vec<_> = shells
        .list()
        .into_iter()
        .filter(|s| s.standalone() && s.running())
        .collect();
    assert_eq!(terminals.len(), 1);
    assert_eq!((terminals[0].cols, terminals[0].rows), (100, 30));

    // Leaving keeps the terminal running; `list` on a new connection (one
    // terminal per connection) finds it again.
    channel.eof().await.unwrap();
    drop(channel);
    drop(session);
    let again = RemoteClient::bind(key.clone(), &Relays::Disabled)
        .await
        .unwrap();
    let (session, _keep) = ssh_session(again, host_key.clone(), listener.addr())
        .await
        .unwrap();
    let mut listing = session.channel_open_session().await.unwrap();
    listing.exec(true, "list").await.unwrap();
    let mut listed = String::new();
    let _ = tokio::time::timeout(Duration::from_secs(10), async {
        while let Some(msg) = listing.wait().await {
            if let russh::ChannelMsg::Data { data } = msg {
                listed.push_str(&String::from_utf8_lossy(&data));
            }
        }
    })
    .await;
    assert!(
        listed.contains(terminals[0].id.as_str()),
        "listed: {listed:?}"
    );
    assert!(
        shells
            .get(&terminals[0].id)
            .is_some_and(|info| info.running())
    );

    // A stranger's key gets neither.
    let stranger = RemoteClient::bind(SecretKey::generate(), &Relays::Disabled)
        .await
        .unwrap();
    let refused = stranger
        .connect_with(listener.addr(), SSH_ALPN)
        .await
        .unwrap();
    let mut pipe = refused.open_stream().await.unwrap();
    let _ = pipe.write_all(b"hello").await;
    let mut buf = [0u8; 5];
    let got = tokio::time::timeout(Duration::from_secs(10), pipe.read(&mut buf)).await;
    assert!(
        !matches!(got, Ok(Ok(n)) if n > 0),
        "a stranger reached sshd"
    );
    assert!(
        ssh_session(stranger, host_key.clone(), listener.addr())
            .await
            .is_err(),
        "a stranger reached the terminals"
    );

    // Turned off, the terminals end the session open on them.
    let open = RemoteClient::bind(key.clone(), &Relays::Disabled)
        .await
        .unwrap();
    let (open, _keep_open) = ssh_session(open, host_key.clone(), listener.addr())
        .await
        .unwrap();
    terminals_on.send_replace(false);
    let ended = tokio::time::timeout(Duration::from_secs(10), async {
        while !open.is_closed() {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await;
    assert!(
        ended.is_ok(),
        "turning the terminals off left a session open"
    );
    terminals_on.send_replace(true);

    // Revoked, the device's open session ends and it gets no new one.
    let live = RemoteClient::bind(key.clone(), &Relays::Disabled)
        .await
        .unwrap();
    let (live, _keep_live) = ssh_session(live, host_key.clone(), listener.addr())
        .await
        .unwrap();
    f.gateway.pairing().revoke(&device.device_id).await.unwrap();
    let ended = tokio::time::timeout(Duration::from_secs(10), async {
        while !live.is_closed() {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await;
    assert!(ended.is_ok(), "the revoked device's session stayed open");
    let revoked = RemoteClient::bind(key, &Relays::Disabled).await.unwrap();
    assert!(
        ssh_session(revoked, host_key, listener.addr())
            .await
            .is_err(),
        "a revoked device reached the terminals"
    );
    listener.close().await;
}

/// A guard that takes the signature `yes`, and enrolls when told to.
#[derive(Default)]
struct FakeGuard {
    asked: AtomicUsize,
    enrolled: std::sync::atomic::AtomicBool,
    key: std::sync::Mutex<Vec<u8>>,
}

/// A message as `guard.c` makes it, over `text`.
fn guard_message(nonce: u8, text: &str) -> Vec<u8> {
    let mut message = b"aidaemon-unlock-v1\0".to_vec();
    message.extend([7; 16]);
    message.extend([nonce; 32]);
    message.extend(u16::try_from(text.len()).unwrap().to_be_bytes());
    message.extend(text.as_bytes());
    message
}

#[async_trait]
impl aidaemon_client_gateway::unlock::UnlockGuard for FakeGuard {
    async fn status(&self) -> aidaemon_client_gateway::unlock::GuardStatus {
        use aidaemon_client_gateway::unlock::GuardStatus;
        match self.enrolled.load(Ordering::SeqCst) {
            true => GuardStatus::Ready,
            false => GuardStatus::NoPhone,
        }
    }
    async fn request(
        &self,
        text: &str,
    ) -> Result<Vec<u8>, aidaemon_client_gateway::unlock::GuardError> {
        self.asked.fetch_add(1, Ordering::SeqCst);
        Ok(guard_message(2, text))
    }
    async fn approve(
        &self,
        answer: &[u8],
    ) -> Result<(), aidaemon_client_gateway::unlock::GuardError> {
        match answer.ends_with(b"yes") {
            true => Ok(()),
            false => Err(aidaemon_client_gateway::unlock::GuardError::Refused),
        }
    }
    async fn revoke(&self) {}
    async fn keep_phone_key(&self, key: &[u8]) -> std::io::Result<()> {
        *self.key.lock().unwrap() = key.to_vec();
        Ok(())
    }
}

fn b64(bytes: &[u8]) -> String {
    use base64::Engine;
    base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(bytes)
}

fn unlock_answer(request: &str, approval_id: &str, signature: &[u8]) -> ClientFrame {
    command(
        request,
        Command::AnswerUnlock {
            approval_id: approval_id.into(),
            answer: aidaemon_client_protocol::unlock::UnlockAnswer::Signature {
                authenticator_data: b64(b"auth"),
                client_data: b64(b"data"),
                signature: b64(signature),
            },
        },
    )
}

/// Only what the guard takes allows a card about unlocking the Mac: an
/// ordinary Allow is refused, and a refused signature leaves the card open
/// with a new message to sign.
#[tokio::test]
async fn an_unlock_card_is_allowed_by_the_guard_alone() {
    use aidaemon_client_protocol::CardAction as Wire;
    let f = fixture(RiskLevel::High).await;
    f.deps
        .session_map
        .write()
        .await
        .insert("app:synthetic-unlock".into(), "app".into());
    let ask = |action| {
        let (response_tx, response_rx) = oneshot::channel();
        let request = ApprovalRequest {
            command: "unlock".into(),
            session_id: "app:synthetic-unlock".into(),
            risk_level: RiskLevel::High,
            warnings: Vec::new(),
            permission_mode: PermissionMode::Default,
            response_tx,
            kind: CardKind::Command,
            card: Some(Box::new(aidaemon_core::ApprovalCard::new(action))),
            expires_at_ms: None,
        };
        (request, response_rx)
    };
    let mut since = 0;
    let (request, answered) = ask(aidaemon_core::CardAction::Unlock {
        message: b64(&guard_message(
            1,
            r#"{"task":"Add 239 and 139","apps":["Calculator"]}"#,
        )),
        expires_at_ms: u64::MAX,
    });
    f.agent.approvals.send(request).await.unwrap();
    let is_card = |e: &Event| matches!(e, Event::ApprovalRequested { .. });
    let events = f.poll_until(&[], &mut since, is_card).await;
    let Event::ApprovalRequested { approval } = events.last().unwrap() else {
        unreachable!()
    };
    assert_eq!(approval.options, [ApprovalDecision::Deny]);
    let id = approval.id.clone();
    let code = |frame: &ServerFrame| match frame {
        ServerFrame::Error { error, .. } => Some(error.code),
        _ => None,
    };

    // No guard: nothing can allow it.
    let refused = f.post(&[], &unlock_answer("u-1", &id, b"yes")).await;
    assert_eq!(code(&refused), Some(ErrorCode::NotFound), "{refused:?}");
    let guard = Arc::new(FakeGuard::default());
    f.gateway.attach_unlock_guard(guard.clone());
    let allow = Command::ResolveApproval {
        approval_id: id.clone(),
        decision: ApprovalDecision::ApproveOnce,
    };
    let refused = f.post(&[], &command("u-2", allow)).await;
    assert!(code(&refused).is_some(), "{refused:?}");

    // Above a watch's ceiling.
    let watch = [("x-aidaemon-client", "watch")];
    let refused = f.post(&watch, &unlock_answer("u-3", &id, b"yes")).await;
    assert_eq!(code(&refused), Some(ErrorCode::Forbidden), "{refused:?}");
    assert_eq!(guard.asked.load(Ordering::SeqCst), 0);

    let refused = f.post(&[], &unlock_answer("u-4", &id, b"no")).await;
    assert_eq!(code(&refused), Some(ErrorCode::Forbidden), "{refused:?}");
    let events = f.poll_until(&[], &mut since, is_card).await;
    let Event::ApprovalRequested { approval } = events.last().unwrap() else {
        unreachable!()
    };
    assert_eq!(approval.id, id);
    let expected = b64(&guard_message(
        2,
        r#"{"task":"Add 239 and 139","apps":["Calculator"]}"#,
    ));
    assert_eq!(
        approval.card.as_ref().map(|card| &card.action),
        Some(&Wire::Unlock { message: expected })
    );

    let allowed = f.post(&[], &unlock_answer("u-5", &id, b"yes")).await;
    assert_eq!(code(&allowed), None, "{allowed:?}");
    assert!(matches!(
        answered.await.unwrap(),
        ApprovalResponse::AllowOnce
    ));

    // A key settles its card only once the owner enrolled it on the Mac.
    let (request, mut answered) = ask(aidaemon_core::CardAction::SetUpUnlock);
    f.agent.approvals.send(request).await.unwrap();
    let events = f.poll_until(&[], &mut since, is_card).await;
    let Event::ApprovalRequested { approval } = events.last().unwrap() else {
        unreachable!()
    };
    let key = Command::AnswerUnlock {
        approval_id: approval.id.clone(),
        answer: aidaemon_client_protocol::unlock::UnlockAnswer::Key {
            public_key: b64(&[4; 65]),
        },
    };
    let kept = f.post(&[], &command("u-6", key)).await;
    assert!(
        matches!(
            kept,
            ServerFrame::Ack {
                result: CommandResult::UnlockKeyKept,
                ..
            }
        ),
        "{kept:?}"
    );
    assert_eq!(*guard.key.lock().unwrap(), [4; 65]);
    assert!(answered.try_recv().is_err(), "not enrolled yet");
    guard.enrolled.store(true, Ordering::SeqCst);
    assert!(matches!(
        answered.await.unwrap(),
        ApprovalResponse::AllowOnce
    ));
}

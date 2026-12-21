//! What the client knows, built only from server frames: sessions, each
//! session's transcript, the approvals waiting, the work running, and the
//! last `seq` applied (the `resume_from` of the next connection).

use std::collections::BTreeMap;

use serde::Serialize;

use aidaemon_client_protocol::{
    Approval, AttachmentRef, BoardPost, CommandResult, ErrorCode, Event, Feature, HistoryMessage,
    ProjectSummary, RunSummary, ServedBy, ServerFrame, SessionSummary, SetupState, ShellInfo,
    Snapshot, SurfaceInfo, TaskState, TaskSummary, TeamSummary, ToolCallInfo, TurnState,
    TurnStatus, ViewAction,
};

/// One line of a transcript.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Line {
    User {
        text: String,
        origin: String,
        /// When it was said (ms since the epoch); 0 when unknown.
        #[serde(default, skip_serializing_if = "is_zero")]
        at_ms: u64,
        /// Files sent with it.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        attachments: Vec<AttachmentRef>,
        /// The coding agent's thread it was sent to (protocol 1.87): sent
        /// again, it goes there.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        thread: Option<String>,
    },
    Assistant {
        text: String,
        #[serde(default, skip_serializing_if = "is_zero")]
        at_ms: u64,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        attachments: Vec<AttachmentRef>,
        /// It only says the turn's work went on in the background; the
        /// report comes later as its own reply.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        handed_off: bool,
        /// The provider and model that wrote it, when the daemon said.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        served_by: Option<ServedBy>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        outcome: Option<aidaemon_client_protocol::WorkOutcome>,
    },
    /// A message another conversation's lead sent this conversation: the
    /// other agent's words (data), and who sent it.
    FromConversation {
        text: String,
        #[serde(default, skip_serializing_if = "is_zero")]
        at_ms: u64,
        from: aidaemon_client_protocol::ConversationFrom,
    },
    /// A message this conversation's lead sent another conversation: its
    /// words (data), and where they went.
    ToConversation {
        text: String,
        #[serde(default, skip_serializing_if = "is_zero")]
        at_ms: u64,
        to: aidaemon_client_protocol::ConversationFrom,
    },
    /// The owner made another coding agent this conversation's lead here.
    LeadChange {
        /// The daemon's words for it, as history keeps them.
        #[serde(default)]
        text: String,
        #[serde(default, skip_serializing_if = "is_zero")]
        at_ms: u64,
        change: aidaemon_client_protocol::LeadChange,
    },
    /// A note from the client itself (a stopped turn, an error).
    Note {
        text: String,
        /// The turn end this note reports (`cancelled`, `failed`); none
        /// for any other note. Retry reads this, never the text.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ended: Option<TurnState>,
    },
    /// What the turn behind the next reply did: the tools it used, in
    /// order, and how long it took when known.
    Activity {
        tools: Vec<String>,
        #[serde(default, skip_serializing_if = "is_zero")]
        secs: u64,
        /// What each tool was given and gave back, in the same order, as
        /// far as known: a daemon's full record from history, the live
        /// status summaries for a turn seen running. May be shorter than
        /// `tools`.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        calls: Vec<ToolCallInfo>,
    },
}

fn is_zero(n: &u64) -> bool {
    *n == 0
}

/// A turn running now: its streamed text and its latest status.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct LiveTurn {
    pub turn_id: String,
    pub streamed: String,
    pub status: Option<String>,
    /// The step it last began ([`begun_step`]): unlike `status`, not its
    /// thinking, a call's output or a call's end.
    #[serde(skip)]
    pub step: Option<String>,
    /// The tools the turn has started, in order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<String>,
    /// What each started tool was doing (its start summary) and how it
    /// ended (its completion summary), in the same order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub calls: Vec<ToolCallInfo>,
    /// When the turn started (ms since the epoch); 0 when unknown.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub started_ms: u64,
    /// It started while the conversation waited on work handed to the
    /// background: it is that work's report.
    #[serde(skip)]
    pub after_background: bool,
}

/// How long a turn runs before its end is worth a notification to an owner
/// who left the app.
pub const NOTABLE_TURN_MS: u64 = 60_000;

#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct SessionView {
    pub summary: Option<SessionSummary>,
    pub lines: Vec<Line>,
    pub live: Option<LiveTurn>,
    /// What the owner might ask next, offered under the last reply until
    /// they say something.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub suggestions: Vec<String>,
    /// Its last turn handed work off to run in the background, whose
    /// report has not come yet: the conversation is working, not idle.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub background: bool,
    /// Its history has been read at least once: before that, an empty
    /// conversation is one still loading, not one with nothing in it.
    #[serde(skip)]
    pub history_read: bool,
}

/// The client's view. Its JSON form (`serde_json::to_value`) is what the
/// shared reducer fixtures (`tests/fixtures/reducer/`) compare.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct State {
    /// The last durable `seq` applied.
    pub last_seq: Option<u64>,
    pub sessions: BTreeMap<String, SessionView>,
    /// Session ids, newest activity first, as the list shows them.
    pub order: Vec<String>,
    pub approvals: BTreeMap<String, Approval>,
    pub tasks: BTreeMap<String, TaskSummary>,
    /// The owner's projects, by id (protocol 1.10).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub projects: BTreeMap<String, ProjectSummary>,
    /// The latest error or notice from the gateway, shown in the status bar.
    pub notice: Option<String>,
    /// The latest view move the agent asked this client for, until the
    /// client takes it ([`State::take_view_request`]). Never touches the
    /// approvals, the work or the transcripts.
    pub view_request: Option<ViewRequest>,
    /// First-run setup still to finish, as the daemon last said; `None`
    /// once it is set up.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub setup: Option<SetupState>,
    /// The daemon said no model of its own is connected (protocol 1.68).
    /// False for an older daemon, which always has one: read it through
    /// [`State::model_connected`].
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub model_missing: bool,
    /// Connecting a model on the running daemon, as it last answered: the
    /// connect panel's state. Never the first-run setup page's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_setup: Option<SetupState>,
    /// Features the agent asked for and the owner has not answered.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub feature_requests: Vec<FeatureRequest>,
    /// Live surfaces, by id (protocol 1.30, capability `surfaces`): the
    /// screens the agent works on that the owner can watch or control.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub surfaces: BTreeMap<String, SurfaceInfo>,
    /// Conversation shells, by conversation (protocol 1.42, capability
    /// `shells`): one per conversation at most.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub shells: BTreeMap<String, ShellInfo>,
    /// The owner's own terminals, by shell id (protocol 1.64, capability
    /// `terminals`): shells tied to no conversation.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub terminals: BTreeMap<String, ShellInfo>,
    /// Helper runs, by id (protocol 1.46): sub-agents, launched coding
    /// agents and background commands, running or recently ended
    /// ([`MAX_ENDED_RUNS`] ended ones per conversation).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub runs: BTreeMap<String, RunSummary>,
    /// Ended runs a conversation's history brought back, by id: as the
    /// daemon kept them when each ended, past a restart. A snapshot does
    /// not clear them; a run in [`Self::runs`] wins over its kept record.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub past_runs: BTreeMap<String, RunSummary>,
    /// The names the owner gave agents, by thread (protocol 1.48).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub agent_names: BTreeMap<String, String>,
    /// Teams of coding agents, by tree (protocol 1.73).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub teams: BTreeMap<String, TeamSummary>,
    /// Their boards' posts, by tree then seq (protocol 1.73).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub board: BTreeMap<String, BTreeMap<u64, BoardPost>>,
    /// When each running run last reported progress (its start, a step or
    /// any change), by id: how long a working agent has been quiet.
    #[serde(skip)]
    pub moved: BTreeMap<String, u64>,
}

/// Whether `incoming` is a newer record of a run than `kept`: an ended run
/// never goes back to running, and of two ends the later one stands. Two
/// running copies keep the one already kept (live updates replace it).
pub fn newer_run(incoming: &RunSummary, kept: &RunSummary) -> bool {
    match (incoming.phase.is_running(), kept.phase.is_running()) {
        (false, true) => true,
        (true, _) => false,
        (false, false) => incoming.ended_at_ms >= kept.ended_at_ms,
    }
}

/// How many ended runs a conversation keeps on show from the daemon's
/// live records (its history brings back the rest).
pub const MAX_ENDED_RUNS: usize = 50;

/// The agent needs a feature that is off.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FeatureRequest {
    pub session_id: String,
    pub feature: Feature,
    pub reason: String,
}

/// A view move the agent asked for, and why.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ViewRequest {
    pub action: ViewAction,
    pub reason: String,
}

/// A turn status in a few words.
pub fn status_text(status: &TurnStatus) -> String {
    match status {
        TurnStatus::Thinking => "Thinking...".into(),
        TurnStatus::ToolStarted { name, summary, .. } if summary.is_empty() => {
            format!("{name}...")
        }
        TurnStatus::ToolStarted { name, summary, .. } => format!("{name}: {summary}..."),
        // The output's latest line as a reader sees it, never its escapes.
        TurnStatus::ToolProgress { name, chunk } => {
            let plain = crate::text::plain_output(chunk);
            let last = plain
                .lines()
                .rev()
                .find(|line| !line.trim().is_empty())
                .unwrap_or_default();
            format!(
                "{name}: {}",
                last.trim().chars().take(80).collect::<String>()
            )
        }
        TurnStatus::ToolCompleted { name, summary, .. } => format!("✓ {name} {summary}"),
        TurnStatus::PlanStep {
            step,
            total,
            description,
            ..
        } => format!("Step {} of {total}: {description}", step + 1),
        TurnStatus::Checklist { .. } => "Updated the plan".into(),
        TurnStatus::Note { text } | TurnStatus::ToolHandedOff { text, .. } => text.clone(),
        TurnStatus::Unknown => "Working...".into(),
    }
}

/// The step a status begins, in a few words: a call, a step of a plan, or
/// the agent's own note of what it does.
pub fn begun_step(status: &TurnStatus) -> Option<String> {
    matches!(
        status,
        TurnStatus::ToolStarted { .. } | TurnStatus::PlanStep { .. } | TurnStatus::Note { .. }
    )
    .then(|| status_text(status))
}

impl State {
    fn set_setup(&mut self, setup: SetupState) {
        self.setup = (setup.step != aidaemon_client_protocol::SetupStep::Done).then_some(setup);
    }

    /// Whether a model of AIDaemon's own is connected; an older daemon,
    /// which does not say, always has one.
    pub fn model_connected(&self) -> bool {
        !self.model_missing
    }

    fn set_model_connected(&mut self, connected: bool) {
        self.model_missing = !connected;
        if connected {
            // Another device (or this one) connected one: the panel is done.
            self.model_setup = None;
        }
    }

    fn set_model_setup(&mut self, setup: SetupState) {
        // A step that connected the model ends at `done`; the event that
        // follows says so too.
        if setup.step == aidaemon_client_protocol::SetupStep::Done {
            self.set_model_connected(true);
        } else {
            self.model_setup = Some(setup);
        }
    }

    /// The owner answered the request for `feature` (turned it on or not).
    pub fn settle_feature(&mut self, feature: Feature) {
        self.feature_requests.retain(|r| r.feature != feature);
    }

    fn session(&mut self, id: &str) -> &mut SessionView {
        if !self.sessions.contains_key(id) {
            self.order.insert(0, id.to_string());
        }
        self.sessions.entry(id.to_string()).or_default()
    }

    /// Move `id` to the top of the list.
    fn touch(&mut self, id: &str) {
        self.session(id);
        self.order.retain(|other| other != id);
        self.order.insert(0, id.to_string());
    }

    fn reset(&mut self, seq: u64, state: Snapshot) {
        let transcripts = std::mem::take(&mut self.sessions);
        self.order.clear();
        self.approvals.clear();
        self.tasks.clear();
        self.surfaces = state
            .surfaces
            .into_iter()
            .map(|surface| (surface.id.clone(), surface))
            .collect();
        let (terminals, shells): (Vec<ShellInfo>, Vec<ShellInfo>) = state
            .shells
            .into_iter()
            .partition(|shell| shell.session_id.is_empty());
        self.shells = shells
            .into_iter()
            .map(|shell| (shell.session_id.clone(), shell))
            .collect();
        self.terminals = terminals
            .into_iter()
            .map(|shell| (shell.id.clone(), shell))
            .collect();
        for summary in state.sessions {
            let id = summary.id.clone();
            let mut view = transcripts.get(&id).cloned().unwrap_or_default();
            view.summary = Some(summary);
            view.live = None;
            self.sessions.insert(id.clone(), view);
            self.order.push(id);
        }
        for approval in state.pending_approvals {
            self.approvals.insert(approval.id.clone(), approval);
        }
        for task in state.running_tasks {
            self.tasks.insert(task.id.clone(), task);
        }
        for team in state.teams {
            self.teams.insert(team.tree.clone(), team);
        }
        self.runs.clear();
        for run in state.runs {
            self.put_run(run);
        }
        // Ended runs a history brought back stay past a snapshot, but not a
        // conversation's the snapshot no longer lists (erased while this
        // client was away); a listed one's history brings its own again.
        let listed: std::collections::HashSet<String> = self.sessions.keys().cloned().collect();
        self.past_runs
            .retain(|_, run| listed.contains(&run.session_id));
        // What running turns have got to: the working line comes back after
        // a reload or a dropped connection, and later status events find
        // their turn.
        for mut turn in state.live_turns {
            // The app pairs a tool with its call by position: an older
            // daemon sends no calls, and the steps after the snapshot must
            // still land at their own index.
            if turn.calls.len() != turn.tools.len() {
                turn.calls = turn
                    .tools
                    .iter()
                    .map(|name| ToolCallInfo {
                        name: name.clone(),
                        ..ToolCallInfo::default()
                    })
                    .collect();
            }
            self.session(&turn.session_id).live = Some(LiveTurn {
                turn_id: turn.turn_id,
                streamed: turn.streamed,
                status: turn.status.as_ref().map(status_text),
                step: turn.status.as_ref().and_then(begun_step),
                tools: turn.tools,
                calls: turn.calls,
                started_ms: turn.started_at_ms,
                // A turn joined from a snapshot: whether it reports
                // background work is not known here.
                after_background: false,
            });
        }
        self.last_seq = Some(seq);
    }

    /// Apply one frame from the gateway. Durable events at or below the
    /// last `seq` applied are ignored, so a replay never doubles a line.
    pub fn apply(&mut self, frame: ServerFrame) {
        match frame {
            ServerFrame::Snapshot { seq, state }
            | ServerFrame::Ack {
                result: CommandResult::Snapshot { seq, state },
                ..
            } => self.reset(seq, state),
            ServerFrame::Event {
                seq,
                session_id,
                event,
                at_ms,
            } => {
                if let Some(seq) = seq {
                    if self.last_seq.is_some_and(|last| seq <= last) {
                        return;
                    }
                    self.last_seq = Some(seq);
                }
                self.apply_event(session_id, event, at_ms);
            }
            ServerFrame::Ack { result, .. } => self.apply_result(result),
            // A refused sign-in is the connection's to say (the link signs
            // in again, or goes offline as refused): not a note that stays
            // on the page after the link is back.
            ServerFrame::Error {
                request_id: None,
                error,
            } if matches!(
                error.code,
                ErrorCode::Unauthorized | ErrorCode::VersionUnsupported
            ) => {}
            ServerFrame::Error { error, .. } => self.notice = Some(error.message),
            ServerFrame::Welcome {
                setup,
                model_connected,
                ..
            } => {
                self.setup = setup.filter(|s| s.step != aidaemon_client_protocol::SetupStep::Done);
                self.set_model_connected(model_connected.unwrap_or(true));
            }
            ServerFrame::Pong => {}
        }
    }

    /// A note from the client in conversation `session` (not a turn's end).
    pub(crate) fn note(&mut self, session: &str, text: String) {
        self.session(session)
            .lines
            .push(Line::Note { text, ended: None });
    }

    fn apply_result(&mut self, result: CommandResult) {
        match result {
            CommandResult::Sessions { sessions, .. } => {
                for summary in sessions {
                    let id = summary.id.clone();
                    self.session(&id).summary = Some(summary);
                }
            }
            CommandResult::History {
                session_id,
                messages,
                runs,
                agent_names,
                ..
            } => {
                // A history answer can come after newer updates of a run
                // (records are kept while runs go on): it never replaces
                // a newer copy.
                for run in runs {
                    match self.past_runs.get(&run.id) {
                        Some(kept) if !newer_run(&run, kept) => {}
                        _ => {
                            self.past_runs.insert(run.id.clone(), run);
                        }
                    }
                }
                self.agent_names.extend(agent_names);
                self.set_history(&session_id, messages)
            }
            CommandResult::Board { teams, posts, .. } => {
                for team in teams {
                    self.teams.insert(team.tree.clone(), team);
                }
                for post in posts {
                    self.put_post(post);
                }
            }
            CommandResult::Stopped { report } | CommandResult::Reply { text: report } => {
                self.notice = Some(report)
            }
            CommandResult::Setup { setup } => self.set_setup(setup),
            CommandResult::ModelSetup { setup } => self.set_model_setup(setup),
            CommandResult::Projects { projects } => {
                self.projects = projects.into_iter().map(|p| (p.id.clone(), p)).collect();
            }
            CommandResult::Project { project } => {
                self.projects.insert(project.id.clone(), project);
            }
            _ => {}
        }
    }

    fn set_history(&mut self, session_id: &str, messages: Vec<HistoryMessage>) {
        let view = self.session(session_id);
        view.history_read = true;
        let mut lines: Vec<Line> = Vec::with_capacity(messages.len());
        for m in messages {
            match m.role.as_str() {
                "user" => lines.push(Line::User {
                    text: m.text,
                    origin: String::new(),
                    at_ms: m.at_ms,
                    attachments: m.attachments,
                    thread: m.in_run,
                }),
                _ if m.from_conversation.is_some()
                    || m.to_conversation.is_some()
                    || m.lead_change.is_some() =>
                {
                    lines.extend(marked_line(m));
                }
                _ => {
                    if !m.tools.is_empty() {
                        lines.push(Line::Activity {
                            tools: m.tools,
                            secs: 0,
                            calls: m.calls,
                        });
                    }
                    lines.push(Line::Assistant {
                        text: m.text,
                        at_ms: m.at_ms,
                        attachments: m.attachments,
                        handed_off: m.handed_off,
                        served_by: m.served_by,
                        outcome: m.outcome,
                    });
                }
            }
        }
        // The files' links as history has them now: the gateway's links
        // expire, so what is shown takes the freshly signed one.
        let links: BTreeMap<String, String> = lines
            .iter()
            .flat_map(line_attachments)
            .filter_map(|a| Some((a.id.clone(), a.url.clone()?)))
            .collect();
        view.lines = merge_history(lines, std::mem::take(&mut view.lines));
        for line in &mut view.lines {
            if let Line::User { attachments, .. } | Line::Assistant { attachments, .. } = line {
                for file in attachments {
                    if let Some(url) = links.get(&file.id) {
                        file.url = Some(url.clone());
                    }
                }
            }
        }
    }

    fn live_turn<'a>(&'a mut self, turn_id: &str) -> Option<&'a mut LiveTurn> {
        self.sessions
            .values_mut()
            .filter_map(|view| view.live.as_mut())
            .find(|live| live.turn_id == turn_id)
    }

    fn apply_event(&mut self, session_id: Option<String>, event: Event, at_ms: u64) {
        match event {
            Event::SessionCreated { session } | Event::SessionUpdated { session } => {
                let id = session.id.clone();
                self.touch(&id);
                self.session(&id).summary = Some(session);
            }
            Event::UserMessage {
                session_id,
                text,
                origin,
                attachments,
                in_run,
            } => {
                self.touch(&session_id);
                let view = self.session(&session_id);
                view.suggestions.clear();
                view.lines.push(Line::User {
                    text,
                    origin,
                    at_ms,
                    attachments,
                    thread: in_run,
                });
            }
            Event::AssistantMessage {
                session_id,
                text,
                suggestions,
                attachments,
            } => {
                let view = self.session(&session_id);
                view.lines.push(Line::Assistant {
                    text,
                    at_ms,
                    attachments,
                    handed_off: false,
                    outcome: None,
                    served_by: None,
                });
                view.suggestions = suggestions;
                // A message after a hand-off is its report.
                view.background = false;
            }
            Event::SetupUpdated { setup } => self.set_setup(setup),
            Event::ModelConnectionChanged { connected } => self.set_model_connected(connected),
            Event::ModelSetupUpdated { setup } => self.set_model_setup(setup),
            Event::FeatureRequested {
                session_id,
                feature,
                reason,
            } => {
                self.feature_requests
                    .retain(|r| !(r.session_id == session_id && r.feature == feature));
                self.feature_requests.push(FeatureRequest {
                    session_id,
                    feature,
                    reason,
                });
            }
            Event::SurfaceUpdated { surface } => {
                self.surfaces.insert(surface.id.clone(), surface);
            }
            Event::SurfaceClosed { surface_id } => {
                self.surfaces.remove(&surface_id);
            }
            Event::ShellUpdated { shell } if shell.session_id.is_empty() => {
                self.terminals.insert(shell.id.clone(), shell);
            }
            Event::ShellUpdated { shell } => {
                self.shells.insert(shell.session_id.clone(), shell);
            }
            Event::ShellClosed {
                shell_id,
                session_id,
            } if session_id.is_empty() => {
                self.terminals.remove(&shell_id);
            }
            Event::ShellClosed {
                shell_id,
                session_id,
            } => {
                if self
                    .shells
                    .get(&session_id)
                    .is_some_and(|shell| shell.id == shell_id)
                {
                    self.shells.remove(&session_id);
                }
            }
            Event::TurnStarted {
                turn_id,
                session_id,
                ..
            } => {
                let view = self.session(&session_id);
                let after_background = view.background;
                view.background = false;
                view.live = Some(LiveTurn {
                    turn_id,
                    started_ms: at_ms,
                    after_background,
                    ..LiveTurn::default()
                });
            }
            Event::TurnDelta { turn_id, text } => {
                if let Some(live) = self.live_turn(&turn_id) {
                    live.streamed.push_str(&text);
                }
            }
            Event::TurnStatus { turn_id, status } => {
                if let Some(live) = self.live_turn(&turn_id) {
                    match &status {
                        TurnStatus::ToolStarted { name, activity, .. } => {
                            live.tools.push(name.clone());
                            live.calls.push(ToolCallInfo {
                                name: name.clone(),
                                input: status.call_detail().unwrap_or_default().to_string(),
                                output: String::new(),
                                kind: *activity,
                            });
                        }
                        // The latest call of that name still running; one
                        // that handed its work off shows its launch result.
                        TurnStatus::ToolCompleted { name, .. }
                        | TurnStatus::ToolHandedOff { name, .. } => {
                            if let Some(call) = live
                                .calls
                                .iter_mut()
                                .rev()
                                .find(|c| &c.name == name && c.output.is_empty())
                            {
                                call.output = status.call_detail().unwrap_or_default().to_string();
                            }
                        }
                        _ => {}
                    }
                    live.status = Some(status_text(&status));
                    if let Some(step) = begun_step(&status) {
                        live.step = Some(step);
                    }
                }
            }
            Event::UserActionRequired { message, .. } => {
                if let Some(session_id) = session_id {
                    self.session(&session_id).lines.push(Line::Note {
                        text: message,
                        ended: None,
                    });
                }
            }
            Event::TurnCompleted {
                turn_id,
                text,
                state,
                error,
                attachments,
                served_by,
                outcome,
            } => {
                // Whether the turn's background work already ended: it
                // started runs and every one of them ended (a coding
                // agent's team that finished before its turn reported).
                // With no run of it known, it is working until its report.
                let ended_already = self
                    .sessions
                    .iter()
                    .find_map(|(id, view)| {
                        let live = view.live.as_ref()?;
                        (live.turn_id == turn_id).then(|| (id.clone(), live.started_ms))
                    })
                    .is_some_and(|(id, began)| {
                        let mut its = self
                            .runs
                            .values()
                            .filter(|run| run.session_id == id && run.started_at_ms >= began);
                        let mut any = false;
                        let all_ended = its.all(|run| {
                            any = true;
                            !run.phase.is_running()
                        });
                        any && all_ended
                    });
                let Some(view) = self.sessions.values_mut().find(|view| {
                    view.live
                        .as_ref()
                        .is_some_and(|live| live.turn_id == turn_id)
                }) else {
                    // Its start was before this client's window.
                    if let Some(session_id) = session_id
                        && !text.is_empty()
                    {
                        self.session(&session_id).lines.push(Line::Assistant {
                            text,
                            at_ms,
                            attachments,
                            handed_off: state == TurnState::HandedOff,
                            served_by,
                            outcome,
                        });
                    }
                    return;
                };
                // A history read can land between the daemon storing this
                // turn's reply and this event: the reply is shown already
                // (with its tool line), so it is not added again (live
                // 2026-12-05: a launch line stood under the agent's answer).
                let began = view.live.as_ref().map_or(0, |live| live.started_ms);
                let shown = reply_shown(&mut view.lines, &text, began, outcome);
                if let Some(live) = view.live.take()
                    && !live.tools.is_empty()
                    && !shown
                {
                    let secs = if live.started_ms > 0 && at_ms > live.started_ms {
                        (at_ms - live.started_ms) / 1000
                    } else {
                        0
                    };
                    view.lines.push(Line::Activity {
                        tools: live.tools,
                        calls: live.calls,
                        secs,
                    });
                }
                if (!text.is_empty() || !attachments.is_empty()) && !shown {
                    view.lines.push(Line::Assistant {
                        text,
                        at_ms,
                        attachments,
                        handed_off: state == TurnState::HandedOff,
                        served_by,
                        outcome,
                    });
                }
                view.background = state == TurnState::HandedOff && !ended_already;
                match state {
                    TurnState::Cancelled => view.lines.push(Line::Note {
                        text: "Stopped.".into(),
                        ended: Some(TurnState::Cancelled),
                    }),
                    TurnState::Failed => view.lines.push(Line::Note {
                        text: format!("Failed: {}", error.unwrap_or_default()),
                        ended: Some(TurnState::Failed),
                    }),
                    _ => {}
                }
            }
            Event::ApprovalRequested { approval } => {
                self.approvals.insert(approval.id.clone(), approval);
            }
            Event::ApprovalResolved { approval_id, .. } => {
                self.approvals.remove(&approval_id);
            }
            Event::ProjectUpdated { project } => {
                self.projects.insert(project.id.clone(), project);
            }
            Event::ProjectDeleted { project_id } => {
                self.projects.remove(&project_id);
                for view in self.sessions.values_mut() {
                    if let Some(summary) = view.summary.as_mut()
                        && summary.project_id.as_deref() == Some(project_id.as_str())
                    {
                        summary.project_id = None;
                    }
                }
            }
            // Erased (deleted, or wiped): nothing of it stays on show.
            Event::SessionDeleted { session_id } => {
                self.sessions.remove(&session_id);
                self.order.retain(|id| id != &session_id);
                self.approvals
                    .retain(|_, approval| approval.session_id != session_id);
                self.tasks.retain(|_, task| task.session_id != session_id);
                self.runs.retain(|_, run| run.session_id != session_id);
                self.past_runs.retain(|_, run| run.session_id != session_id);
                let trees: Vec<String> = self
                    .teams
                    .values()
                    .filter(|team| team.session_id == session_id)
                    .map(|team| team.tree.clone())
                    .collect();
                for tree in trees {
                    self.teams.remove(&tree);
                    self.board.remove(&tree);
                }
                self.feature_requests
                    .retain(|request| request.session_id != session_id);
                self.shells.remove(&session_id);
            }
            Event::TaskUpdated { task } => {
                if matches!(task.state, TaskState::Running | TaskState::Cancelling) {
                    self.tasks.insert(task.id.clone(), task);
                } else {
                    self.tasks.remove(&task.id);
                }
            }
            Event::RunUpdated { run } => {
                if run.phase.is_running() {
                    self.moved.insert(run.id.clone(), at_ms);
                }
                self.put_run(run)
            }
            Event::TeamUpdated { team } => {
                self.teams.insert(team.tree.clone(), team);
            }
            Event::BoardPosted { post } => self.put_post(post),
            Event::HistoryMarked {
                session_id,
                message,
            } => {
                if let Some(line) = marked_line(message) {
                    self.session(&session_id).lines.push(line);
                }
            }
            Event::AgentRenamed { thread, name, .. } => match name {
                Some(name) => {
                    self.agent_names.insert(thread, name);
                }
                None => {
                    self.agent_names.remove(&thread);
                }
            },
            // A step for a run this client never heard start (it joined
            // late) waits for the run's own record.
            Event::RunStep {
                run_id, step, kind, ..
            } => {
                if let Some(run) = self.runs.get_mut(&run_id)
                    && run.phase.is_running()
                {
                    // A step report is a step starting: it holds from now
                    // and is open until the run's record says it ended.
                    if run.step != step || run.step_kind != kind || run.between_steps {
                        run.step_since_ms = Some(at_ms);
                    }
                    run.between_steps = false;
                    run.step = step;
                    run.step_kind = kind;
                    self.moved.insert(run_id, at_ms);
                }
            }
            // Kinds this client does not know are ignored.
            Event::ViewAction {
                action: ViewAction::Unknown,
                ..
            } => {}
            Event::ViewAction { action, reason } => {
                self.view_request = Some(ViewRequest { action, reason });
            }
            // The app reads the settings again (its store, not this state).
            Event::GoalUpdated { .. } | Event::SettingsUpdated { .. } | Event::Unknown => {}
        }
    }

    /// The view move asked for, once.
    pub fn take_view_request(&mut self) -> Option<ViewRequest> {
        self.view_request.take()
    }

    /// The oldest approval waiting, which the card shows.
    pub fn next_approval(&self) -> Option<&Approval> {
        self.approvals.values().min_by_key(|a| a.requested_at_ms)
    }

    /// Keep `run`'s record, and only the newest [`MAX_ENDED_RUNS`] ended
    /// runs of its conversation.
    fn put_run(&mut self, run: RunSummary) {
        let session = run.session_id.clone();
        let ended = !run.phase.is_running();
        // A history may have brought it back as it stood then (records are
        // kept while runs go on): its copy follows, so the live one leaving
        // this map later never shows an older state.
        if let Some(past) = self.past_runs.get_mut(&run.id) {
            *past = run.clone();
        }
        self.runs.insert(run.id.clone(), run);
        // Its last background run ended and no turn runs: the conversation
        // is not working any more, though no report turn may come (a run
        // stopped by its owner reports nothing).
        if ended
            && !self
                .runs
                .values()
                .any(|run| run.session_id == session && run.phase.is_running())
            && let Some(view) = self.sessions.get_mut(&session)
            && view.live.is_none()
        {
            view.background = false;
        }
        let mut ended: Vec<(u64, String)> = self
            .runs
            .values()
            .filter(|run| run.session_id == session && !run.phase.is_running())
            .map(|run| (run.ended_at_ms.unwrap_or(run.started_at_ms), run.id.clone()))
            .collect();
        ended.sort();
        let excess = ended.len().saturating_sub(MAX_ENDED_RUNS);
        for (_, id) in ended.into_iter().take(excess) {
            self.runs.remove(&id);
        }
    }

    /// Every run on record: the daemon's live ones, then those a history
    /// brought back that it no longer holds, each in its newest copy (a
    /// live copy left running when its end came only through a history
    /// gives way to the end).
    pub fn all_runs(&self) -> impl Iterator<Item = &RunSummary> {
        self.runs
            .values()
            .map(|run| match self.past_runs.get(&run.id) {
                Some(past) if newer_run(past, run) => past,
                _ => run,
            })
            .chain(
                self.past_runs
                    .values()
                    .filter(|run| !self.runs.contains_key(&run.id)),
            )
    }

    /// Keep one board post (once per tree and seq).
    fn put_post(&mut self, post: BoardPost) {
        self.board
            .entry(post.tree.clone())
            .or_default()
            .insert(post.seq, post);
    }

    /// A conversation's teams, the one started first first.
    pub fn teams_for(&self, session_id: &str) -> Vec<&TeamSummary> {
        let mut teams: Vec<&TeamSummary> = self
            .teams
            .values()
            .filter(|team| team.session_id == session_id)
            .collect();
        teams.sort_by_key(|team| {
            team.members
                .first()
                .and_then(|lead| lead.started_at_ms)
                .unwrap_or(0)
        });
        teams
    }

    /// Team `tree`'s posts, in order.
    pub fn posts_of(&self, tree: &str) -> Vec<&BoardPost> {
        self.board
            .get(tree)
            .map(|posts| posts.values().collect())
            .unwrap_or_default()
    }

    /// A conversation's runs, oldest first.
    pub fn runs_for(&self, session_id: &str) -> Vec<&RunSummary> {
        let mut runs: Vec<&RunSummary> = self
            .all_runs()
            .filter(|run| run.session_id == session_id)
            .collect();
        runs.sort_by_key(|run| run.started_at_ms);
        runs
    }

    /// Running tasks, oldest first.
    pub fn running(&self) -> Vec<&TaskSummary> {
        let mut tasks: Vec<&TaskSummary> = self.tasks.values().collect();
        tasks.sort_by_key(|t| t.started_at_ms);
        tasks
    }

    pub fn title(&self, id: &str) -> String {
        let summary = self.sessions.get(id).and_then(|v| v.summary.as_ref());
        match summary {
            Some(SessionSummary {
                title: Some(title), ..
            }) => title.clone(),
            Some(summary) => format!("{} ({})", short(id), summary.channel),
            None => short(id),
        }
    }
}

fn short(id: &str) -> String {
    if id.chars().count() > 24 {
        format!("{}…", id.chars().take(23).collect::<String>())
    } else {
        id.to_string()
    }
}

/// A said message's identity across history and the live stream: who said
/// it and its words (history has no event ids to match on).
fn line_attachments(line: &Line) -> &[AttachmentRef] {
    match line {
        Line::User { attachments, .. } | Line::Assistant { attachments, .. } => attachments,
        _ => &[],
    }
}

fn said(line: &Line) -> Option<(bool, &str)> {
    match line {
        Line::User { text, .. } => Some((true, text)),
        // Another conversation's message and a change of lead come both
        // live and from history, kept as messages are: never doubled.
        Line::Assistant { text, .. }
        | Line::FromConversation { text, .. }
        | Line::ToConversation { text, .. }
        | Line::LeadChange { text, .. } => Some((false, text)),
        _ => None,
    }
}

fn said_at(line: &Line) -> u64 {
    match line {
        Line::User { at_ms, .. }
        | Line::Assistant { at_ms, .. }
        | Line::FromConversation { at_ms, .. }
        | Line::ToConversation { at_ms, .. }
        | Line::LeadChange { at_ms, .. } => *at_ms,
        _ => 0,
    }
}

/// The line a message the daemon marked shows as: another conversation's
/// message, or a change of lead; `None` for any other message.
fn marked_line(m: HistoryMessage) -> Option<Line> {
    if let Some(from) = m.from_conversation {
        return Some(Line::FromConversation {
            text: m.text,
            at_ms: m.at_ms,
            from,
        });
    }
    if let Some(to) = m.to_conversation {
        return Some(Line::ToConversation {
            text: m.text,
            at_ms: m.at_ms,
            to,
        });
    }
    m.lead_change.map(|change| Line::LeadChange {
        text: m.text,
        at_ms: m.at_ms,
        change,
    })
}

/// Whether the reply `text` of a turn that began at `began` is shown
/// already: a reply with its words, stored since then, after the owner's
/// last message. History has no event ids to match on (see [`said`]); the
/// time keeps an earlier turn's same words from counting.
fn reply_shown(
    lines: &mut [Line],
    text: &str,
    began: u64,
    outcome: Option<aidaemon_client_protocol::WorkOutcome>,
) -> bool {
    if text.is_empty() || began == 0 {
        return false;
    }
    for line in lines.iter_mut().rev() {
        match line {
            Line::User { .. } => break,
            Line::Assistant {
                text: shown,
                at_ms,
                outcome: recorded,
                ..
            } if shown == text && *at_ms >= began => {
                *recorded = outcome.or(*recorded);
                return true;
            }
            _ => {}
        }
    }
    false
}

/// The transcript after a history read (`history`, the latest page, oldest
/// first) meets what the client already shows (`shown`).
///
/// - Nothing said shown yet: history goes first, before anything live.
/// - The newest shown message is in history: what history has after it is
///   what this client missed (a frozen page, a dropped stream); it goes
///   after, and the client's own notes and the live tool lines stay.
///   Shown lines after that point that history also has are not doubled.
/// - None shown is in history: the page is older than all of history's
///   window (it was away long), so history replaces it; else (the read
///   is older than what arrived live) history goes first.
fn merge_history(history: Vec<Line>, shown: Vec<Line>) -> Vec<Line> {
    if !shown.iter().any(|l| said(l).is_some()) {
        let mut lines = history;
        lines.extend(shown);
        return lines;
    }
    // The newest shown message history also has, and where.
    let found = shown.iter().enumerate().rev().find_map(|(i, line)| {
        let key = said(line)?;
        let at = history.iter().rposition(|h| said(h) == Some(key))?;
        Some((i, at))
    });
    let Some((upto, at)) = found else {
        let newest_shown = shown.iter().map(said_at).max().unwrap_or(0);
        let oldest_read = history
            .iter()
            .map(said_at)
            .filter(|&t| t > 0)
            .min()
            .unwrap_or(0);
        if newest_shown > 0 && oldest_read > 0 && newest_shown < oldest_read {
            return history;
        }
        let mut lines = history;
        lines.extend(shown);
        return lines;
    };
    let mut lines = shown;
    let mut tail = lines.split_off(upto + 1);
    // Notes already shown right after it were there before what was missed.
    let notes = tail
        .iter()
        .take_while(|l| matches!(l, Line::Note { .. }))
        .count();
    lines.extend(tail.drain(..notes));
    let missed: Vec<Line> = history.into_iter().skip(at + 1).collect();
    let known: Vec<(bool, String)> = missed
        .iter()
        .filter_map(|l| said(l).map(|(u, t)| (u, t.to_owned())))
        .collect();
    lines.extend(missed);
    // What was shown after that point: notes stay, messages history just
    // brought are not doubled, and a tool line goes with its message.
    let mut activity = None;
    for line in tail {
        match said(&line) {
            Some((user, text)) => {
                let doubled = known.iter().any(|(u, t)| *u == user && t == text);
                if doubled {
                    activity = None;
                } else {
                    lines.extend(activity.take());
                    lines.push(line);
                }
            }
            None if matches!(line, Line::Activity { .. }) => {
                lines.extend(activity.replace(line));
            }
            None => lines.push(line),
        }
    }
    lines.extend(activity);
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use aidaemon_client_protocol::ProtocolError;

    fn event(seq: Option<u64>, event: Event) -> ServerFrame {
        ServerFrame::Event {
            seq,
            at_ms: 1,
            session_id: Some("app:s1".into()),
            event,
        }
    }

    fn welcome(model_connected: Option<bool>) -> ServerFrame {
        ServerFrame::Welcome {
            version: aidaemon_client_protocol::ProtocolVersion::CURRENT,
            server_capabilities: Vec::new(),
            owner: Default::default(),
            latest_seq: 0,
            setup: None,
            model_connected,
            may_connect_model: None,
        }
    }

    #[test]
    fn welcome_without_model_connected_means_connected() {
        let mut state = State::default();
        assert!(state.model_connected());
        state.apply(welcome(Some(false)));
        assert!(!state.model_connected());
        // An older daemon does not say: it always has a model.
        state.apply(welcome(None));
        assert!(state.model_connected());
    }

    #[test]
    fn model_connection_changed_updates_state() {
        let mut state = State::default();
        state.apply(welcome(Some(false)));
        state.apply(ServerFrame::Ack {
            request_id: "m".into(),
            result: CommandResult::ModelSetup {
                setup: SetupState::default(),
            },
        });
        assert!(state.model_setup.is_some());
        state.apply(event(
            None,
            Event::ModelConnectionChanged { connected: true },
        ));
        assert!(state.model_connected());
        assert!(state.model_setup.is_none(), "the panel is done");
        state.apply(event(
            None,
            Event::ModelConnectionChanged { connected: false },
        ));
        assert!(!state.model_connected());
    }

    #[test]
    fn model_setup_result_does_not_set_setup() {
        let mut state = State::default();
        state.apply(welcome(Some(false)));
        let step = SetupState {
            step: aidaemon_client_protocol::SetupStep::Model,
            ..SetupState::default()
        };
        state.apply(ServerFrame::Ack {
            request_id: "m".into(),
            result: CommandResult::ModelSetup {
                setup: step.clone(),
            },
        });
        state.apply(event(
            None,
            Event::ModelSetupUpdated {
                setup: step.clone(),
            },
        ));
        assert!(state.setup.is_none(), "never the first-run setup page");
        assert_eq!(state.model_setup, Some(step));
    }

    /// A client away while a conversation was erased, catching up by a
    /// snapshot (its place in the log was trimmed), keeps nothing of it:
    /// not its lines, not the ended runs its history brought.
    #[test]
    fn a_snapshot_drops_a_conversation_erased_while_away() {
        use aidaemon_client_protocol::RunPhase;
        let mut state = State::default();
        let history = |session: &str, run_id: &str| ServerFrame::Ack {
            request_id: "h".into(),
            result: CommandResult::History {
                session_id: session.into(),
                messages: Vec::new(),
                more: false,
                runs: vec![RunSummary {
                    session_id: session.into(),
                    ..run(run_id, RunPhase::Succeeded, 10)
                }],
                agent_names: Default::default(),
            },
        };
        state.apply(history("app:s1", "r-erased"));
        state.apply(history("app:s2", "r-kept"));
        let listed: SessionSummary = serde_json::from_value(serde_json::json!({
            "id": "app:s2", "channel": "app", "title": "Kept", "writable": true
        }))
        .unwrap();
        state.apply(ServerFrame::Snapshot {
            seq: 9,
            state: aidaemon_client_protocol::Snapshot {
                sessions: vec![listed],
                ..Default::default()
            },
        });
        assert!(!state.sessions.contains_key("app:s1"));
        assert!(!state.past_runs.contains_key("r-erased"));
        assert!(state.past_runs.contains_key("r-kept"));
    }

    /// An erased conversation leaves nothing on show; another one stays.
    #[test]
    fn a_deleted_conversation_is_dropped_whole() {
        use aidaemon_client_protocol::RunPhase;
        let mut state = State::default();
        let say = |session: &str, text: &str| ServerFrame::Event {
            seq: None,
            at_ms: 1,
            session_id: Some(session.into()),
            event: Event::AssistantMessage {
                session_id: session.into(),
                text: text.into(),
                attachments: Vec::new(),
                suggestions: Vec::new(),
            },
        };
        state.apply(say("app:s1", "erased"));
        state.apply(say("app:s2", "kept"));
        state.apply(event(
            Some(1),
            Event::RunUpdated {
                run: run("r1", RunPhase::Succeeded, 10),
            },
        ));
        assert!(state.sessions.contains_key("app:s1"));
        assert_eq!(state.runs_for("app:s1").len(), 1);
        state.apply(ServerFrame::Event {
            seq: Some(2),
            at_ms: 2,
            session_id: None,
            event: Event::SessionDeleted {
                session_id: "app:s1".into(),
            },
        });
        assert!(!state.sessions.contains_key("app:s1"));
        assert!(!state.order.iter().any(|id| id == "app:s1"));
        assert!(state.runs_for("app:s1").is_empty());
        assert!(state.sessions.contains_key("app:s2"));
        assert_eq!(state.last_seq, Some(2));
    }

    fn run(id: &str, phase: aidaemon_client_protocol::RunPhase, at: u64) -> RunSummary {
        RunSummary {
            id: id.into(),
            session_id: "app:s1".into(),
            label: "Claude Code: synthetic release".into(),
            agent: None,
            agent_mark: None,
            phase,
            background: true,
            step: String::new(),
            step_kind: Default::default(),
            step_since_ms: None,
            between_steps: false,
            said: None,
            output_at_ms: None,
            started_at_ms: at,
            ended_at_ms: (!phase.is_running()).then_some(at + 1),
            took: None,
            reason: None,
            stopped_by_owner: false,
            out_of_usage: None,
            group: None,
            edited: Vec::new(),
            continues: None,
            thread: None,
            can_continue: false,
            accepts_mid_run: false,
            keeps_session: None,
            queued: false,
            result: None,
            asked: None,
            team: None,
            seen_checks: Vec::new(),
            tokens: None,
            wrote: Vec::new(),
        }
    }

    /// A run is shown from its start, its step follows it while it runs,
    /// and it stays on show once it ended: the work after a turn is over is
    /// never silent.
    #[test]
    fn a_run_is_followed_from_start_to_end() {
        use aidaemon_client_protocol::RunPhase;
        let mut state = State::default();
        state.apply(event(
            Some(1),
            Event::RunUpdated {
                run: run("r1", RunPhase::Running, 10),
            },
        ));
        state.apply(event(
            None,
            Event::RunStep {
                run_id: "r1".into(),
                session_id: "app:s1".into(),
                step: "Running a command".into(),
                kind: aidaemon_client_protocol::RunStepKind::Run,
                at_ms: 11,
            },
        ));
        assert_eq!(state.runs_for("app:s1")[0].step, "Running a command");
        assert_eq!(
            state.runs_for("app:s1")[0].step_kind,
            aidaemon_client_protocol::RunStepKind::Run
        );
        // A step for a run never heard of is not invented into one.
        state.apply(event(
            None,
            Event::RunStep {
                run_id: "unknown".into(),
                session_id: "app:s1".into(),
                step: "Running a command".into(),
                kind: Default::default(),
                at_ms: 12,
            },
        ));
        assert_eq!(state.runs.len(), 1);
        state.apply(event(
            Some(2),
            Event::RunUpdated {
                run: run("r1", RunPhase::Succeeded, 10),
            },
        ));
        let runs = state.runs_for("app:s1");
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].phase, RunPhase::Succeeded);
        assert!(runs[0].step.is_empty());
        // A late step does not bring an ended run back to life.
        state.apply(event(
            None,
            Event::RunStep {
                run_id: "r1".into(),
                session_id: "app:s1".into(),
                step: "Running a command".into(),
                kind: Default::default(),
                at_ms: 13,
            },
        ));
        assert!(state.runs_for("app:s1")[0].step.is_empty());
    }

    /// A conversation that handed work to the background stops working once
    /// its last run ended, even when no report turn comes (its owner
    /// stopped it).
    #[test]
    fn a_conversation_is_not_working_once_its_last_run_ended() {
        use aidaemon_client_protocol::RunPhase;
        let mut state = State::default();
        state.session("app:s1").background = true;
        state.apply(event(
            Some(1),
            Event::RunUpdated {
                run: run("r1", RunPhase::Running, 10),
            },
        ));
        assert!(state.sessions["app:s1"].background);
        state.apply(event(
            Some(2),
            Event::RunUpdated {
                run: run("r1", RunPhase::Stopped, 10),
            },
        ));
        assert!(!state.sessions["app:s1"].background);
    }

    /// A conversation keeps only its newest ended runs; running ones always
    /// stay.
    #[test]
    fn only_the_newest_ended_runs_stay() {
        use aidaemon_client_protocol::RunPhase;
        let mut state = State::default();
        state.apply(event(
            Some(1),
            Event::RunUpdated {
                run: run("live", RunPhase::Running, 1),
            },
        ));
        for n in 0..(MAX_ENDED_RUNS as u64 + 3) {
            state.apply(event(
                Some(n + 2),
                Event::RunUpdated {
                    run: run(&format!("done-{n}"), RunPhase::Failed, 100 + n),
                },
            ));
        }
        let runs = state.runs_for("app:s1");
        assert_eq!(runs.len(), MAX_ENDED_RUNS + 1);
        assert!(runs.iter().any(|run| run.id == "live"));
        assert!(!runs.iter().any(|run| run.id == "done-0"));
    }

    /// A history read again gives the files already shown their new
    /// links (the gateway's expire).
    #[test]
    fn a_history_read_again_signs_shown_files_again() {
        let history = |url: &str| {
            serde_json::from_value::<Vec<aidaemon_client_protocol::HistoryMessage>>(
                serde_json::json!([{
                    "id": "m1", "role": "user", "text": "the synthetic plan", "at_ms": 5,
                    "attachments": [{"id": "f_1", "name": "plan.png", "url": url}]
                }]),
            )
            .expect("history")
        };
        let mut state = State::default();
        for url in [
            "/client/v1/files/f_1?sig=old",
            "/client/v1/files/f_1?sig=new",
        ] {
            state.apply_result(CommandResult::History {
                session_id: "app:s1".into(),
                messages: history(url),
                more: false,
                runs: Vec::new(),
                agent_names: Default::default(),
            });
        }
        let lines = &state.sessions["app:s1"].lines;
        let urls: Vec<_> = lines
            .iter()
            .flat_map(line_attachments)
            .map(|a| a.url.as_deref())
            .collect();
        assert_eq!(urls, vec![Some("/client/v1/files/f_1?sig=new")]);
    }

    /// A history answer that lands after newer updates never brings an
    /// older copy of a run back, and an end a history carries beats a live
    /// copy left running.
    #[test]
    fn a_late_history_never_brings_back_an_older_run() {
        use aidaemon_client_protocol::RunPhase;
        let history = |phase| CommandResult::History {
            session_id: "app:s1".into(),
            messages: Vec::new(),
            more: false,
            runs: vec![run("r1", phase, 5)],
            agent_names: Default::default(),
        };
        let mut state = State::default();
        state.apply_result(history(RunPhase::Succeeded));
        // An older record, still running, arrives late.
        state.apply_result(history(RunPhase::Running));
        assert_eq!(state.past_runs["r1"].phase, RunPhase::Succeeded);

        // A live copy stuck running gives way to the end its history kept.
        let mut state = State::default();
        state.apply(event(
            Some(1),
            Event::RunUpdated {
                run: run("r2", RunPhase::Running, 5),
            },
        ));
        state.apply_result(CommandResult::History {
            session_id: "app:s1".into(),
            messages: Vec::new(),
            more: false,
            runs: vec![run("r2", RunPhase::Stopped, 5)],
            agent_names: Default::default(),
        });
        assert_eq!(state.runs_for("app:s1")[0].phase, RunPhase::Stopped);
    }

    /// Teams and their boards come from events and from `get_board`, a post
    /// kept once, and go with their conversation.
    #[test]
    fn teams_and_boards_are_kept_and_erased_with_their_conversation() {
        use aidaemon_client_protocol::{
            BoardPost, TEAM_LEAD, TeamMember, TeamMemberState, TeamSummary, TeamWorkspace,
        };
        let team = |state: TeamMemberState| TeamSummary {
            tree: "tree-1".into(),
            session_id: "app:s1".into(),
            lead_agent: "lead-agent".into(),
            members: vec![TeamMember {
                peer: TEAM_LEAD.into(),
                parent: None,
                agent: "lead-agent".into(),
                title: "Lead".into(),
                state,
                run: Some("r1".into()),
                workspace: TeamWorkspace::Scoped,
                branch: None,
                started_at_ms: Some(1),
                ended_at_ms: None,
                waiting_on: None,
            }],
            posts: 1,
            overlaps: Vec::new(),
            questions: Vec::new(),
        };
        let post = |seq: u64| BoardPost {
            tree: "tree-1".into(),
            session_id: "app:s1".into(),
            seq,
            from: TEAM_LEAD.into(),
            to: None,
            topic: "plan".into(),
            body: format!("post {seq}"),
            untrusted: false,
            at_ms: Some(seq),
            lead_run: Some("r1".into()),
        };
        let mut state = State::default();
        state.apply(event(
            Some(1),
            Event::TeamUpdated {
                team: team(TeamMemberState::Running),
            },
        ));
        state.apply(event(Some(2), Event::BoardPosted { post: post(2) }));
        state.apply_result(CommandResult::Board {
            session_id: "app:s1".into(),
            teams: vec![team(TeamMemberState::Completed)],
            posts: vec![post(1), post(2)],
            more: false,
        });
        assert_eq!(state.teams_for("app:s1").len(), 1);
        let seqs: Vec<u64> = state.posts_of("tree-1").iter().map(|p| p.seq).collect();
        assert_eq!(seqs, vec![1, 2]);
        state.apply(event(
            Some(3),
            Event::SessionDeleted {
                session_id: "app:s1".into(),
            },
        ));
        assert!(state.teams_for("app:s1").is_empty());
        assert!(state.posts_of("tree-1").is_empty());
    }

    /// A conversation's history brings back its runs; a snapshot keeps
    /// them, and a live record of the same run wins and updates it.
    #[test]
    fn a_history_brings_back_its_ended_runs() {
        use aidaemon_client_protocol::RunPhase;
        let mut state = State::default();
        state.apply_result(CommandResult::History {
            session_id: "app:s1".into(),
            messages: Vec::new(),
            more: false,
            runs: vec![run("kept", RunPhase::Succeeded, 5)],
            agent_names: Default::default(),
        });
        assert_eq!(state.runs_for("app:s1")[0].id, "kept");
        state.apply(event(
            Some(1),
            Event::RunUpdated {
                run: run("kept", RunPhase::Failed, 5),
            },
        ));
        let runs = state.runs_for("app:s1");
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].phase, RunPhase::Failed);
        // The history's copy follows the live record: once the live one
        // leaves, the run still reads as it last stood.
        state.runs.clear();
        assert_eq!(state.runs_for("app:s1")[0].phase, RunPhase::Failed);
    }

    /// A history read that lands after the daemon stored a turn's reply but
    /// before the turn's end arrives shows the reply once, not twice (live
    /// 2026-12-05: the launch line stood again under the agent's answer).
    #[test]
    fn a_reply_history_already_brought_is_not_added_again() {
        let mut state = State::default();
        let at = |at_ms: u64, event: Event| ServerFrame::Event {
            seq: None,
            at_ms,
            session_id: Some("app:s1".into()),
            event,
        };
        state.apply(at(
            1_000,
            Event::TurnStarted {
                turn_id: "t1".into(),
                session_id: "app:s1".into(),
                origin: "app".into(),
            },
        ));
        let launch = "Started in the background: synthetic agent.";
        let message = |id: &str, role: &str, text: &str, at_ms: u64| {
            serde_json::from_value::<aidaemon_client_protocol::HistoryMessage>(serde_json::json!({
                "id": id, "role": role, "text": text, "at_ms": at_ms,
                "tools": if role == "assistant" { vec!["cli_agent"] } else { vec![] },
                "handed_off": role == "assistant",
            }))
            .unwrap()
        };
        state.apply(ServerFrame::Ack {
            request_id: "h".into(),
            result: CommandResult::History {
                session_id: "app:s1".into(),
                messages: vec![
                    message("m1", "user", "HERON-90 do the thing", 900),
                    message("m2", "assistant", launch, 9_000),
                ],
                more: false,
                runs: Vec::new(),
                agent_names: Default::default(),
            },
        });
        state.apply(at(
            9_050,
            Event::TurnCompleted {
                turn_id: "t1".into(),
                text: launch.into(),
                attachments: Vec::new(),
                state: TurnState::HandedOff,
                error: None,
                outcome: None,
                served_by: None,
            },
        ));
        let view = &state.sessions["app:s1"];
        let replies = view
            .lines
            .iter()
            .filter(|line| matches!(line, Line::Assistant { text, .. } if text == launch))
            .count();
        let tool_lines = view
            .lines
            .iter()
            .filter(|line| matches!(line, Line::Activity { .. }))
            .count();
        assert_eq!((replies, tool_lines), (1, 1), "{:?}", view.lines);
        assert!(view.live.is_none());
        assert!(view.background);
    }

    #[test]
    fn identical_replies_show_the_recorded_outcome_live_and_on_reload() {
        use aidaemon_client_protocol::WorkOutcome::{Failed, Partial, Succeeded};
        for result in [Some(Partial), Some(Failed), Some(Succeeded), None] {
            let mut state = State::default();
            let frame = |at_ms, event| ServerFrame::Event {
                seq: None,
                at_ms,
                session_id: Some("app:s".into()),
                event,
            };
            let message = |outcome| {
                serde_json::from_value(serde_json::json!({
                "id":"m","role":"assistant","text":"Here is the report.","at_ms":2,"outcome":outcome,
            })).unwrap()
            };
            state.apply(frame(
                1,
                Event::TurnStarted {
                    session_id: "app:s".into(),
                    turn_id: "t".into(),
                    origin: "app".into(),
                },
            ));
            state.set_history("app:s", vec![message(None)]);
            state.apply(frame(
                3,
                Event::TurnCompleted {
                    turn_id: "t".into(),
                    text: "Here is the report.".into(),
                    attachments: Vec::new(),
                    state: TurnState::Completed,
                    error: None,
                    served_by: None,
                    outcome: result,
                },
            ));
            let mut reloaded = State::default();
            reloaded.set_history("app:s", vec![message(result)]);
            for s in [state, reloaded] {
                assert!(
                    matches!(&s.sessions["app:s"].lines[..],[Line::Assistant{outcome,..}] if *outcome==result)
                );
            }
        }
    }

    /// A handed-off turn whose runs all ended before it reported (a coding
    /// agent's team that finished first) leaves the conversation idle: no
    /// later update would clear its working mark (live 2026-12-03).
    #[test]
    fn a_handed_off_turn_whose_runs_ended_is_not_working() {
        use aidaemon_client_protocol::RunPhase;
        let mut state = State::default();
        state.apply(event(
            None,
            Event::TurnStarted {
                turn_id: "t1".into(),
                session_id: "app:s1".into(),
                origin: "app".into(),
            },
        ));
        let mut ended = run("lead", RunPhase::Succeeded, 5);
        ended.started_at_ms = u64::MAX / 2;
        state.apply(event(Some(1), Event::RunUpdated { run: ended }));
        state.apply(event(
            None,
            Event::TurnCompleted {
                turn_id: "t1".into(),
                text: String::new(),
                attachments: Vec::new(),
                state: TurnState::HandedOff,
                error: None,
                outcome: None,
                served_by: None,
            },
        ));
        assert!(!state.sessions["app:s1"].background);
    }

    /// A turn that hands its work to the background leaves the
    /// conversation working until the follow-up starts or the report comes.
    #[test]
    fn a_handed_off_turn_stays_working_until_its_report() {
        let mut state = State::default();
        let started = |turn: &str| {
            event(
                None,
                Event::TurnStarted {
                    turn_id: turn.into(),
                    session_id: "app:s1".into(),
                    origin: "app".into(),
                },
            )
        };
        let completed = |turn: &str, state: TurnState| {
            event(
                None,
                Event::TurnCompleted {
                    turn_id: turn.into(),
                    text: String::new(),
                    attachments: Vec::new(),
                    state,
                    error: None,
                    outcome: None,
                    served_by: None,
                },
            )
        };
        state.apply(started("t1"));
        state.apply(completed("t1", TurnState::HandedOff));
        assert!(state.sessions["app:s1"].background);
        // The follow-up is a live turn of its own.
        state.apply(started("t2"));
        assert!(!state.sessions["app:s1"].background);
        state.apply(completed("t2", TurnState::Completed));
        assert!(!state.sessions["app:s1"].background);
        // Or the report comes as a message.
        state.apply(started("t3"));
        state.apply(completed("t3", TurnState::HandedOff));
        state.apply(event(
            Some(9),
            Event::AssistantMessage {
                session_id: "app:s1".into(),
                text: "The synthetic build passed.".into(),
                attachments: Vec::new(),
                suggestions: Vec::new(),
            },
        ));
        assert!(!state.sessions["app:s1"].background);
    }

    /// The reply of a handed-off turn is marked as only a launch line; a
    /// finished turn's reply is not.
    #[test]
    fn a_handed_off_reply_is_marked() {
        let mut state = State::default();
        for (turn, end) in [("t1", TurnState::HandedOff), ("t2", TurnState::Completed)] {
            state.apply(event(
                None,
                Event::TurnStarted {
                    turn_id: turn.into(),
                    session_id: "app:s1".into(),
                    origin: "app".into(),
                },
            ));
            state.apply(event(
                None,
                Event::TurnCompleted {
                    turn_id: turn.into(),
                    text: format!("Reply of {turn}"),
                    attachments: Vec::new(),
                    state: end,
                    error: None,
                    outcome: None,
                    served_by: None,
                },
            ));
        }
        let marks: Vec<bool> = state.sessions["app:s1"]
            .lines
            .iter()
            .filter_map(|line| match line {
                Line::Assistant { handed_off, .. } => Some(*handed_off),
                _ => None,
            })
            .collect();
        assert_eq!(marks, [true, false]);
    }

    #[test]
    fn a_turn_streams_then_completes_once_even_when_replayed() {
        let mut state = State::default();
        let frames = vec![
            event(
                Some(1),
                Event::UserMessage {
                    session_id: "app:s1".into(),
                    text: "Draft the synthetic report".into(),
                    attachments: Vec::new(),
                    origin: "app".into(),
                    in_run: None,
                },
            ),
            event(
                Some(2),
                Event::TurnStarted {
                    turn_id: "t1".into(),
                    session_id: "app:s1".into(),
                    origin: "app".into(),
                },
            ),
            event(
                None,
                Event::TurnDelta {
                    turn_id: "t1".into(),
                    text: "Draft".into(),
                },
            ),
            event(
                None,
                Event::TurnStatus {
                    turn_id: "t1".into(),
                    status: TurnStatus::Thinking,
                },
            ),
        ];
        for frame in frames.clone() {
            state.apply(frame);
        }
        let live = state.sessions["app:s1"].live.clone().unwrap();
        assert_eq!(live.streamed, "Draft");
        assert_eq!(live.status.as_deref(), Some("Thinking..."));
        let done = event(
            Some(3),
            Event::TurnCompleted {
                turn_id: "t1".into(),
                text: "Drafted.".into(),
                attachments: Vec::new(),
                state: TurnState::Completed,
                error: None,
                outcome: None,
                served_by: None,
            },
        );
        state.apply(done.clone());
        // A replay of what was already applied changes nothing.
        for frame in frames {
            state.apply(frame);
        }
        state.apply(done);
        let view = &state.sessions["app:s1"];
        assert_eq!(view.lines.len(), 2, "{:?}", view.lines);
        assert!(view.live.is_none());
        assert_eq!(state.last_seq, Some(3));
    }

    /// A reply keeps the provider and model the daemon says wrote it.
    #[test]
    fn a_reply_keeps_who_wrote_it() {
        let mut state = State::default();
        let served = ServedBy {
            preset: "anthropic".into(),
            provider: "Anthropic".into(),
            model: "synthetic-model-1".into(),
        };
        state.apply(event(
            Some(1),
            Event::TurnStarted {
                turn_id: "t1".into(),
                session_id: "app:s1".into(),
                origin: "app".into(),
            },
        ));
        state.apply(event(
            Some(2),
            Event::TurnCompleted {
                turn_id: "t1".into(),
                text: "Done.".into(),
                attachments: Vec::new(),
                state: TurnState::Completed,
                error: None,
                outcome: None,
                served_by: Some(served.clone()),
            },
        ));
        let Some(Line::Assistant { served_by, .. }) = state.sessions["app:s1"].lines.last() else {
            panic!("{:?}", state.sessions["app:s1"].lines);
        };
        assert_eq!(served_by.as_ref(), Some(&served));
    }

    /// A turn seen running keeps what each tool was doing and how it ended,
    /// for its activity line to open to.
    #[test]
    fn a_finished_turn_keeps_each_tools_start_and_end() {
        let mut state = State::default();
        let status = |status: TurnStatus| {
            event(
                None,
                Event::TurnStatus {
                    turn_id: "t1".into(),
                    status,
                },
            )
        };
        state.apply(event(
            None,
            Event::TurnStarted {
                turn_id: "t1".into(),
                session_id: "app:s1".into(),
                origin: "app".into(),
            },
        ));
        state.apply(status(
            TurnStatus::tool_started(
                "running a command",
                "typechecking",
                Some(aidaemon_client_protocol::ToolKind::Run),
            )
            .with_detail("{\n  \"command\": \"npm run typecheck\"\n}"),
        ));
        state.apply(status(
            TurnStatus::tool_completed("running a command", "exit 0")
                .with_detail("Found 0 errors."),
        ));
        state.apply(status(TurnStatus::Thinking));
        // The step it last began, not its end or the thinking after it.
        let live = state.sessions["app:s1"].live.as_ref().unwrap();
        assert_eq!(
            live.step.as_deref(),
            Some("running a command: typechecking...")
        );
        // An older daemon sends no arguments: the summary stands in.
        state.apply(status(TurnStatus::tool_started(
            "reading a file",
            "src/synthetic.ts",
            None,
        )));
        state.apply(event(
            Some(1),
            Event::TurnCompleted {
                turn_id: "t1".into(),
                text: "Typechecked.".into(),
                attachments: Vec::new(),
                state: TurnState::Completed,
                error: None,
                outcome: None,
                served_by: None,
            },
        ));
        let Line::Activity { tools, calls, .. } = &state.sessions["app:s1"].lines[0] else {
            panic!("{:?}", state.sessions["app:s1"].lines);
        };
        assert_eq!(tools.len(), 2);
        // A live call shows what history would: its arguments and result.
        assert_eq!(calls[0].input, "{\n  \"command\": \"npm run typecheck\"\n}");
        assert_eq!(calls[0].kind, Some(aidaemon_client_protocol::ToolKind::Run));
        assert_eq!(calls[0].output, "Found 0 errors.");
        assert_eq!(calls[1].input, "src/synthetic.ts");
        assert!(calls[1].output.is_empty());
    }

    /// A call that started a background run shows its launch line as its
    /// result, and the turn's line says the work goes on, not that the call
    /// finished.
    #[test]
    fn a_handed_off_call_shows_its_launch_line() {
        let mut state = State::default();
        let status = |status: TurnStatus| {
            event(
                None,
                Event::TurnStatus {
                    turn_id: "t1".into(),
                    status,
                },
            )
        };
        state.apply(event(
            None,
            Event::TurnStarted {
                turn_id: "t1".into(),
                session_id: "app:s1".into(),
                origin: "app".into(),
            },
        ));
        state.apply(status(TurnStatus::tool_started(
            "Starting a coding agent",
            "",
            Some(aidaemon_client_protocol::ToolKind::Delegate),
        )));
        let launch = "Started in the background: synthetic coding agent.";
        state.apply(status(
            TurnStatus::tool_handed_off("Starting a coding agent", "Working on in the background")
                .with_detail(launch),
        ));
        let live = state.sessions["app:s1"].live.as_ref().unwrap();
        assert_eq!(live.calls[0].output, launch);
        assert_eq!(live.status.as_deref(), Some("Working on in the background"));
    }

    /// History's full record of each call reaches the reply's activity line.
    #[test]
    fn history_brings_each_calls_input_and_output() {
        let mut state = State::default();
        state.set_history(
            "app:s1",
            vec![HistoryMessage {
                id: "m1".into(),
                role: "assistant".into(),
                text: "Read it.".into(),
                at_ms: 1,
                tools: vec!["read_file".into()],
                calls: vec![ToolCallInfo {
                    name: "read_file".into(),
                    input: "{\"path\": \"notes.md\"}".into(),
                    output: "Synthetic notes".into(),
                    kind: None,
                }],
                attachments: Vec::new(),
                handed_off: false,
                outcome: None,
                served_by: None,
                in_run: None,
                from_conversation: None,
                to_conversation: None,
                lead_change: None,
            }],
        );
        let Line::Activity { calls, .. } = &state.sessions["app:s1"].lines[0] else {
            panic!("{:?}", state.sessions["app:s1"].lines);
        };
        assert_eq!(calls[0].output, "Synthetic notes");
    }

    #[test]
    fn a_snapshot_brings_back_what_a_running_turn_has_got_to() {
        let mut state = State::default();
        state.apply(ServerFrame::Snapshot {
            seq: 4,
            state: Snapshot {
                live_turns: vec![aidaemon_client_protocol::LiveTurnState {
                    session_id: "app:synthetic-1".into(),
                    turn_id: "t1".into(),
                    started_at_ms: 10,
                    streamed: "Half a reply".into(),
                    status: Some(TurnStatus::Thinking),
                    tools: vec!["terminal".into()],
                    // An older daemon's snapshot: names only.
                    calls: Vec::new(),
                }],
                ..Snapshot::default()
            },
        });
        let live = state.sessions["app:synthetic-1"]
            .live
            .clone()
            .expect("live");
        assert_eq!(live.streamed, "Half a reply");
        assert_eq!(live.tools, vec!["terminal".to_string()]);
        assert!(live.status.is_some());
        // A later status event finds its turn.
        state.apply(event(
            None,
            Event::TurnStatus {
                turn_id: "t1".into(),
                status: TurnStatus::tool_started("read_file", "notes.md", None),
            },
        ));
        let live = state.sessions["app:synthetic-1"]
            .live
            .clone()
            .expect("live");
        assert_eq!(live.tools.len(), 2);
        // The new step's call sits at its own index, after the snapshot's.
        assert_eq!(live.calls.len(), 2);
        assert_eq!(live.calls[1].name, "read_file");
        assert_eq!(live.calls[1].input, "notes.md");
    }

    /// A client that joins mid-turn shows each step as one that watched it.
    #[test]
    fn a_snapshot_brings_back_what_each_step_worked_on() {
        let mut state = State::default();
        state.apply(ServerFrame::Snapshot {
            seq: 4,
            state: Snapshot {
                live_turns: vec![aidaemon_client_protocol::LiveTurnState {
                    session_id: "app:synthetic-1".into(),
                    turn_id: "t1".into(),
                    started_at_ms: 10,
                    tools: vec!["reading a file".into()],
                    calls: vec![ToolCallInfo {
                        name: "reading a file".into(),
                        input: "src/synthetic.rs".into(),
                        output: "120 lines".into(),
                        kind: None,
                    }],
                    ..Default::default()
                }],
                ..Snapshot::default()
            },
        });
        let live = state.sessions["app:synthetic-1"]
            .live
            .clone()
            .expect("live");
        assert_eq!(live.calls[0].input, "src/synthetic.rs");
        assert_eq!(live.calls[0].output, "120 lines");
    }

    #[test]
    fn a_refused_sign_in_leaves_no_note_but_a_refused_message_does() {
        let mut state = State::default();
        state.apply(ServerFrame::Error {
            request_id: None,
            error: ProtocolError::new(ErrorCode::Unauthorized, "A valid client token is required"),
        });
        assert_eq!(state.notice, None);
        state.apply(ServerFrame::Error {
            request_id: Some("r-1".into()),
            error: ProtocolError::new(ErrorCode::Invalid, "That conversation is gone"),
        });
        assert_eq!(state.notice.as_deref(), Some("That conversation is gone"));
    }

    #[test]
    fn a_snapshot_replaces_approvals_and_tasks() {
        let mut state = State::default();
        state.apply(event(
            Some(5),
            Event::ApprovalResolved {
                approval_id: "a0".into(),
                outcome: aidaemon_client_protocol::ApprovalOutcome::Expired,
                resolved_by: None,
            },
        ));
        state.apply(ServerFrame::Snapshot {
            seq: 9,
            state: Snapshot::default(),
        });
        assert_eq!(state.last_seq, Some(9));
        assert!(state.approvals.is_empty() && state.tasks.is_empty());
    }

    fn user(text: &str, at_ms: u64) -> Line {
        Line::User {
            text: text.into(),
            origin: String::new(),
            at_ms,
            attachments: Vec::new(),
            thread: None,
        }
    }

    fn reply(text: &str, at_ms: u64) -> Line {
        Line::Assistant {
            text: text.into(),
            at_ms,
            attachments: Vec::new(),
            handed_off: false,
            outcome: None,
            served_by: None,
        }
    }

    fn note(text: &str) -> Line {
        Line::Note {
            text: text.into(),
            ended: None,
        }
    }

    fn words(lines: &[Line]) -> Vec<String> {
        lines
            .iter()
            .map(|l| match l {
                Line::User { text, .. } => format!("u:{text}"),
                Line::Assistant { text, .. } => format!("a:{text}"),
                Line::Note { text, .. } => format!("n:{text}"),
                Line::Activity { .. } => "tools".into(),
                Line::FromConversation { text, from, .. } => format!("c:{}:{text}", from.label),
                Line::ToConversation { text, to, .. } => format!("s:{}:{text}", to.label),
                Line::LeadChange { change, .. } => format!("l:{}>{}", change.from, change.to),
            })
            .collect()
    }

    /// A mark that arrives live shows at once, and a history read that
    /// brings it again does not double it.
    #[test]
    fn a_mark_shown_live_is_not_doubled_by_history() {
        let mut state = State::default();
        let message = HistoryMessage {
            id: "m9".into(),
            role: "assistant".into(),
            text: "The owner made Claude Code this conversation's lead; Codex led it before and stays in its group.".into(),
            at_ms: 5,
            tools: Vec::new(),
            calls: Vec::new(),
            attachments: Vec::new(),
            handed_off: false,
            outcome: None,
            served_by: None,
            from_conversation: None,
            to_conversation: None,
            lead_change: Some(aidaemon_client_protocol::LeadChange {
                from: "Codex".into(),
                to: "Claude Code".into(),
            }),
            in_run: None,
        };
        state.set_history("app:s1", Vec::new());
        state.apply(event(
            Some(3),
            Event::HistoryMarked {
                session_id: "app:s1".into(),
                message: message.clone(),
            },
        ));
        assert_eq!(
            words(&state.sessions["app:s1"].lines),
            ["l:Codex>Claude Code"]
        );
        state.set_history("app:s1", vec![message]);
        assert_eq!(
            words(&state.sessions["app:s1"].lines),
            ["l:Codex>Claude Code"]
        );
    }

    /// A message from another conversation and a change of lead come from
    /// history as lines of their own, never as replies of this one.
    #[test]
    fn another_conversations_message_and_a_new_lead_are_lines_of_their_own() {
        let mut state = State::default();
        let message = |id: &str, text: &str, at_ms: u64| HistoryMessage {
            id: id.into(),
            role: "assistant".into(),
            text: text.into(),
            at_ms,
            tools: Vec::new(),
            calls: Vec::new(),
            attachments: Vec::new(),
            handed_off: false,
            outcome: None,
            served_by: None,
            from_conversation: None,
            to_conversation: None,
            lead_change: None,
            in_run: None,
        };
        let mut from = message("m1", "Please take branch heron-fix.", 1);
        from.from_conversation = Some(aidaemon_client_protocol::ConversationFrom {
            conversation: "app:synthetic-build".into(),
            label: "Fix the parser".into(),
            message: "cmsg-1".into(),
            in_reply_to: None,
        });
        let mut lead = message(
            "m2",
            "The owner made Claude Code this conversation's lead.",
            2,
        );
        lead.lead_change = Some(aidaemon_client_protocol::LeadChange {
            from: "Codex".into(),
            to: "Claude Code".into(),
        });
        let mut sent = message("m4", "Merged; it is in 1.2.", 4);
        sent.to_conversation = Some(aidaemon_client_protocol::ConversationFrom {
            conversation: "app:synthetic-build".into(),
            label: "Fix the parser".into(),
            message: "cmsg-2".into(),
            in_reply_to: Some("cmsg-1".into()),
        });
        state.set_history(
            "app:synthetic-release",
            vec![from, lead, message("m3", "Done.", 3), sent],
        );
        assert_eq!(
            words(&state.sessions["app:synthetic-release"].lines),
            [
                "c:Fix the parser:Please take branch heron-fix.",
                "l:Codex>Claude Code",
                "a:Done.",
                "s:Fix the parser:Merged; it is in 1.2."
            ]
        );
    }

    /// The first read of a conversation goes before what arrived live.
    #[test]
    fn a_first_history_read_goes_before_live_lines() {
        let merged = merge_history(vec![user("hi", 1), reply("hello", 2)], vec![note("x")]);
        assert_eq!(words(&merged), ["u:hi", "a:hello", "n:x"]);
    }

    /// Reading again after a frozen page brings what was missed, after what
    /// is shown, without doubling it or losing the client's own notes.
    #[test]
    fn a_history_read_again_adds_only_what_was_missed() {
        let shown = vec![user("hi", 1), reply("hello", 2), note("Stopped.")];
        let history = vec![
            user("hi", 1),
            reply("hello", 2),
            user("and now?", 3),
            reply("done", 4),
        ];
        let merged = merge_history(history, shown);
        assert_eq!(
            words(&merged),
            ["u:hi", "a:hello", "n:Stopped.", "u:and now?", "a:done"]
        );
    }

    /// A line that arrived live after the read stays; one the read also has
    /// is not doubled, nor is its tool line.
    #[test]
    fn a_history_read_keeps_newer_live_lines_once() {
        let tools = Line::Activity {
            tools: vec!["search".into()],
            secs: 2,
            calls: Vec::new(),
        };
        let shown = vec![
            user("hi", 1),
            reply("hello", 2),
            user("again", 3),
            tools.clone(),
            reply("found it", 4),
            user("thanks", 5),
        ];
        let history = vec![
            user("hi", 1),
            reply("hello", 2),
            user("again", 3),
            tools,
            reply("found it", 4),
        ];
        let merged = merge_history(history, shown);
        assert_eq!(
            words(&merged),
            [
                "u:hi",
                "a:hello",
                "u:again",
                "tools",
                "a:found it",
                "u:thanks"
            ]
        );
    }

    /// Away longer than history's window: history replaces the stale page.
    #[test]
    fn a_page_older_than_the_whole_read_is_replaced() {
        let shown = vec![user("old", 1), reply("older", 2)];
        let history = vec![user("new", 10), reply("newer", 11)];
        assert_eq!(words(&merge_history(history, shown)), ["u:new", "a:newer"]);
    }
}

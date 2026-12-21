//! A session's turns, the same on every chat platform.
//!
//! A platform hands the runner an authorized [`Turn`] and a [`TurnSurface`]
//! (where the turn's output goes). The runner owns everything that follows:
//! session registration, cancel words, queueing and deduplication, task
//! tracking, the inactivity watchdog, the working
//! indicator and status updates, reply delivery and its receipts, and
//! draining the session's queue in order. Platforms differ only in how the
//! surface shows things.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, warn};

use aidaemon_core::ChannelVisibility;
use aidaemon_events::ResponseDeliveryState;
use aidaemon_events::conversation::MessageAttachment;
use aidaemon_tools::semantics::UserRole;
use aidaemon_tools::status::StatusUpdate;

use crate::context::ChannelContext;
use crate::hub::{SessionChannelStore, SessionMap};
use crate::owner_wait::OwnerWaitClock;
use crate::ports::{
    AgentResponseEnvelope, ChannelAgentRuntime, InboundMessageRequest, InboundMessageTiming,
    MidRunIntent, MidRunReading, RunningWork,
};
use crate::stop::StopRequest;
use crate::tasks::{QueueOutcome, QueuedMessage, TaskRegistry};

/// Least time between two ordinary status messages.
const STATUS_INTERVAL: Duration = Duration::from_secs(3);
/// Most time a finished turn waits for its status display to catch up
/// before the reply is sent.
const STATUS_DRAIN: Duration = Duration::from_secs(3);
const CANCELLED: &str = "Task cancelled";

/// How a turn that produced no reply ended, as the runner itself observed
/// it: never read back from an error's text.
enum TurnStop {
    /// The owner (or a new message) cancelled the turn.
    Cancelled,
    /// The stale watchdog stopped a turn that made no progress.
    Inactive { minutes: u64 },
    /// The agent returned an error.
    Agent(anyhow::Error),
}

impl std::fmt::Display for TurnStop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cancelled => f.write_str(CANCELLED),
            Self::Inactive { minutes } => write!(
                f,
                "Task auto-cancelled due to inactivity ({minutes} minute{} without progress).",
                if *minutes == 1 { "" } else { "s" }
            ),
            Self::Agent(error) => write!(f, "{error}"),
        }
    }
}

/// One authorized message, ready to run.
pub struct Turn {
    pub session_id: String,
    pub text: String,
    pub attachments: Vec<MessageAttachment>,
    pub user_role: UserRole,
    pub channel_ctx: ChannelContext,
    /// The platform's message id. A redelivery of the same message is
    /// dropped; the same text typed again is not.
    pub dedup_key: Option<String>,
    pub ingress_timing: Option<InboundMessageTiming>,
}

/// Where the owner put a message sent while its session works.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MidRunPlacement {
    /// Into the running work.
    Steer,
    /// After it, as a turn of its own.
    Queue,
}

/// What delivering a reply achieved.
pub struct Delivered {
    pub state: ResponseDeliveryState,
    pub message_ids: Vec<String>,
    pub error: Option<String>,
}

impl Delivered {
    fn from_send(result: anyhow::Result<Vec<String>>, platform: &str) -> Self {
        match result {
            Ok(message_ids) => Self {
                state: ResponseDeliveryState::PlatformAcknowledged,
                message_ids,
                error: None,
            },
            Err(error) => {
                warn!(platform, %error, "Failed to send a reply");
                Self {
                    state: ResponseDeliveryState::Failed,
                    message_ids: Vec::new(),
                    error: Some(format!("{platform}_send_failed")),
                }
            }
        }
    }
}

/// How a turn ended, for [`TurnSurface::turn_ended`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurnEnd {
    Delivered,
    /// The agent had nothing to say.
    Empty,
    Failed,
    Cancelled,
}

/// Where one conversation's turns are shown.
#[async_trait]
pub trait TurnSurface: Send + Sync + 'static {
    /// The platform recorded on delivery receipts (`telegram`, `slack`...).
    fn platform(&self) -> &'static str;

    /// Send Markdown `text`, split to fit. Returns the ids of the messages
    /// sent, or an error if any part failed.
    async fn say(&self, text: &str) -> anyhow::Result<Vec<String>>;

    /// Replace the text of message `message_id` that [`Self::say`] sent.
    /// `Ok(false)` when the platform cannot edit it; the default suits
    /// surfaces that never can.
    async fn edit(&self, _message_id: &str, _text: &str) -> anyhow::Result<bool> {
        Ok(false)
    }

    /// Show that work is in progress until `stop` is cancelled. When the
    /// heartbeat has been quiet for `stale_secs` (0 = never), stop showing it.
    fn show_working(&self, stop: CancellationToken, heartbeat: Arc<AtomicU64>, stale_secs: u64);

    /// Where this surface keeps a turn's one status card, when it keeps
    /// one (a message it can create, edit and delete). The runner then owns
    /// the card: what it shows and how it ends with the turn, by the one
    /// rule ([`aidaemon_core::card::CardEnd`]). `None` (the default): the
    /// turn's status goes to [`Self::show_status`].
    fn card_sink(&self) -> Option<Arc<dyn crate::live_status::SurfaceSink>> {
        None
    }

    /// The turn kept its card: message `message_id` stays as the record of
    /// the work, for what outlives the turn (a helper ending) to settle.
    async fn card_kept(&self, _message_id: &str) {}

    /// Show one turn's status updates. Handing them back (the default)
    /// uses throttled status messages, sent only in private conversations.
    /// Not called for a surface with a [`Self::card_sink`].
    fn show_status(
        &self,
        updates: mpsc::Receiver<StatusUpdate>,
        _private: bool,
    ) -> Result<JoinHandle<()>, mpsc::Receiver<StatusUpdate>> {
        Err(updates)
    }

    /// Whether this surface's status is one card that the reply settles
    /// (its closing state decides whether the card stays). Such a surface
    /// gets a finished turn's last updates before the reply; plain status
    /// messages do not, since a late one would only repeat the reply.
    fn status_settles_before_reply(&self) -> bool {
        false
    }

    /// Deliver the agent's reply (already prepared for chat).
    async fn deliver(&self, _envelope: &AgentResponseEnvelope, reply: &str) -> Delivered {
        Delivered::from_send(self.say(reply).await, self.platform())
    }

    /// A turn is over: its reply was delivered, or it had none, or it
    /// failed or was cancelled (after any error message was shown).
    async fn turn_ended(&self, _ended: TurnEnd) {}

    /// Re-check a queued message just before it runs; its authority may
    /// have narrowed while it waited.
    async fn before_queued(&self, queued: QueuedMessage) -> QueuedMessage {
        queued
    }
}

tokio::task_local! {
    static TURN_OVER: TurnOver;
}

/// Marks the end of the turn running this task: everything it shows is out
/// (its reply and the card it kept). Work the turn started that outlives it
/// (a background helper) waits on this before it touches the chat, so the
/// turn's reply always comes before the work's own end.
#[derive(Clone)]
pub struct TurnOver {
    over: CancellationToken,
    /// When the owner's request reached the runner: what a time "since your
    /// request" is measured from.
    requested_at: chrono::DateTime<chrono::Utc>,
}

impl Default for TurnOver {
    fn default() -> Self {
        Self {
            over: CancellationToken::new(),
            requested_at: chrono::Utc::now(),
        }
    }
}

impl TurnOver {
    /// When the owner's request that started this turn reached the runner.
    pub fn requested_at(&self) -> chrono::DateTime<chrono::Utc> {
        self.requested_at
    }

    /// The turn is over: everything it shows is out.
    pub fn end(&self) {
        self.over.cancel();
    }

    /// The turn running this task, if any (scheduled work has none).
    pub fn current() -> Option<Self> {
        TURN_OVER.try_with(Clone::clone).ok()
    }

    /// Wait until that turn is over.
    pub async fn wait(&self) {
        self.over.cancelled().await;
    }

    /// Whether that turn is over.
    pub fn is_over(&self) -> bool {
        self.over.is_cancelled()
    }

    /// Run `future` as part of the turn this marks.
    pub async fn within<F: std::future::Future>(&self, future: F) -> F::Output {
        TURN_OVER.scope(self.clone(), future).await
    }
}

/// A turn's card on a surface that keeps one: its state and where it is
/// drawn. The runner owns it for the turn.
#[derive(Clone)]
struct TurnCard {
    live: Arc<tokio::sync::Mutex<crate::live_status::LiveStatus>>,
    sink: Arc<dyn crate::live_status::SurfaceSink>,
}

impl TurnCard {
    fn new(sink: Arc<dyn crate::live_status::SurfaceSink>) -> Self {
        Self {
            live: Arc::default(),
            sink,
        }
    }

    /// Deliver the reply, always on its own: the card is the state, and it
    /// ends after the reply ([`Self::close`]).
    async fn deliver(
        &self,
        surface: &dyn TurnSurface,
        envelope: &AgentResponseEnvelope,
        reply: &str,
    ) -> Delivered {
        surface.deliver(envelope, reply).await
    }

    /// End the card with the turn, once, by the one rule: kept and
    /// settled (handed to the surface for what outlives the turn), or
    /// removed.
    async fn close(&self, surface: &dyn TurnSurface) {
        let mut live = self.live.lock().await;
        live.close(self.sink.as_ref()).await;
        if let Some(id) = live.kept_card_message_id() {
            surface.card_kept(&id).await;
        }
    }
}

/// A turn as it starts, for a [`TurnObserver`].
pub struct TurnStart<'a> {
    pub session_id: &'a str,
    /// The task registry's id for the turn.
    pub turn: u64,
    /// The surface's platform (`telegram`, `app`...).
    pub platform: &'static str,
    /// What the sender said.
    pub text: &'a str,
    pub attachments: &'a [MessageAttachment],
    pub user_role: UserRole,
    /// How the running-work list names it.
    pub description: &'a str,
    /// The conversation as its channel saw it on this turn (visibility,
    /// sender, workspace grant): what a later turn into the same
    /// conversation from another surface must run under.
    pub channel_ctx: &'a crate::context::ChannelContext,
}

/// A turn as it ends, for a [`TurnObserver`].
pub struct TurnFinish<'a> {
    pub session_id: &'a str,
    pub turn: u64,
    pub platform: &'static str,
    pub end: TurnEnd,
    /// The reply as delivered (Markdown); empty when there was none.
    pub reply: &'a str,
    /// The work goes on in the background; its report comes later.
    pub handed_off: bool,
    /// Why it failed or was cancelled.
    pub error: Option<&'a str>,
    /// The model that wrote the reply, when the runtime recorded one.
    pub model: Option<&'a str>,
}

/// Sees every turn a runner runs, whatever its platform, so one place can
/// show all the work (the Client Gateway). Called inline: return quickly.
pub trait TurnObserver: Send + Sync {
    fn turn_started(&self, turn: &TurnStart<'_>);
    /// A turn the daemon starts on its own in a conversation (the
    /// follow-up to background work it handed off): nobody sent anything,
    /// so there is no message to show, only the work. Its updates and end
    /// come as any turn's.
    fn followup_started(&self, _session_id: &str, _turn: u64, _description: &str) {}
    /// One of the turn's status updates, as the surface gets it.
    fn turn_status(&self, session_id: &str, turn: u64, update: &StatusUpdate);
    fn turn_finished(&self, turn: &TurnFinish<'_>);
    /// Delivery and task success are independent.
    fn turn_finished_with_outcome(
        &self,
        turn: &TurnFinish<'_>,
        _outcome: Option<aidaemon_events::TaskOutcome>,
    ) {
        self.turn_finished(turn);
    }
    /// A helper run (sub-agent, launched coding agent, background command)
    /// started, took a step or ended, from the runtime's record of it. Its
    /// updates go on after the turn that started it is over.
    fn run_changed(&self, _change: &RunChange) {}
    /// A team of coding agents (a lead and the peers it delegated to)
    /// changed: a member joined, started, ended or was stopped. The whole
    /// roster as it stands.
    fn team_changed(&self, _team: &TeamChange) {}
    /// A post reached a team's board.
    fn board_posted(&self, _post: &BoardPostChange) {}
    /// The daemon kept a message in a conversation's history outside a
    /// turn's reply: another conversation's message, or a change of lead.
    fn history_marked(&self, _mark: &HistoryMark) {}
    /// Conversation `session_id` was erased (`/wipe`, or deleted from a
    /// client): whoever keeps a copy of what it said drops it.
    fn session_erased(&self, _session_id: &str) {}
}

/// A message kept in a conversation's history outside a turn's reply
/// ([`TurnObserver::history_marked`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HistoryMark {
    pub session_id: String,
    pub id: String,
    /// What a client shows: the other conversation's words, or the change
    /// of lead in words.
    pub text: String,
    pub at_ms: u64,
    pub kind: HistoryMarkKind,
}

/// What a [`HistoryMark`] is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HistoryMarkKind {
    /// Another conversation's lead sent it.
    FromConversation {
        conversation: String,
        label: String,
        message: String,
        in_reply_to: Option<String>,
    },
    /// This conversation's lead sent it to another conversation.
    ToConversation {
        conversation: String,
        label: String,
        message: String,
        in_reply_to: Option<String>,
    },
    /// The owner made `to` the lead in place of `from` (names).
    LeadChange { from: String, to: String },
}

/// A helper run as its record stands after a change, for a
/// [`TurnObserver`].
#[derive(Debug, Clone)]
pub struct RunChange {
    /// The conversation it reports to.
    pub session_id: String,
    /// The run's id: the key every surface finds it by.
    pub id: String,
    pub view: aidaemon_core::card::HelperView,
    /// What a coding agent it launched last said it was doing, in plain
    /// words ("Editing state.rs"); `None` for any other run.
    pub activity: Option<String>,
    /// What kind of step [`Self::activity`] is (a wait while it waits):
    /// what a client draws the run's mark by.
    pub activity_kind: Option<aidaemon_core::card::AgentStepKind>,
    /// The coding agent it is ("Claude Code"), when it launched one.
    pub agent: Option<String>,
    /// That agent's mark (its maker's provider id, or its own), when it
    /// has one: what a client draws its logo by.
    pub agent_mark: Option<String>,
    /// The chat turn (its task id) that started it: runs one request
    /// started share it.
    pub group: Option<String>,
    /// The files the coding agent it launched changed.
    pub edited: Vec<String>,
    /// The earlier run it continues: the same coding agent's session,
    /// resumed with the owner's follow-up.
    pub continues: Option<String>,
    /// The first run of its thread: the agent session it is part of (one
    /// participant of the conversation). `None`: it starts its own.
    pub thread: Option<String>,
    /// Its coding agent keeps its session where a follow-up can continue it.
    pub keeps_session: bool,
    /// While running, its live host accepts mid-run notes directly.
    pub accepts_mid_run: bool,
    /// Running but not started yet: it waits its turn behind another run,
    /// for its folder or for a free slot.
    pub queued: bool,
    /// What its coding agent ended with, once it ended ([`crate::turns::RunResult`]).
    pub result: Option<crate::turns::RunResult>,
    /// What it was asked, and by whom.
    pub asked: Option<crate::turns::RunAsk>,
    pub started_at: chrono::DateTime<chrono::Utc>,
    pub ended_at: Option<chrono::DateTime<chrono::Utc>>,
    /// Only its current step changed: it started or ended earlier.
    pub step_only: bool,
    /// The team of coding agents it is a member of: its tree and its id
    /// there.
    pub team: Option<RunTeam>,
    /// The builds and tests it ran, as seen.
    pub seen_checks: Vec<SeenCheck>,
    /// Tokens its coding agent used so far, as the agent counted them.
    pub tokens: Option<u64>,
    /// The files it wrote: its own edits, and the changed files its
    /// repository tracks.
    pub wrote: Vec<String>,
    /// How its coding agent's work stands beyond its latest step.
    pub pulse: RunPulse,
}

/// How a running coding agent's work stands beyond its latest step, from
/// its typed events and its output, the same for every agent: whether
/// that step is still open and since when, what the agent last told the
/// owner, the work it left running, and when it last printed anything.
/// What an agent cannot report stays empty; a client still tells a quiet
/// agent apart by [`Self::output_at`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct RunPulse {
    /// When its latest step began.
    pub step_since: Option<chrono::DateTime<chrono::Utc>>,
    /// Its latest step is still running (no end seen yet).
    pub step_open: bool,
    /// What it last told the owner as it works (its progress line), as it
    /// wrote it.
    pub said: Option<String>,
    /// When it said [`Self::said`].
    pub said_at: Option<chrono::DateTime<chrono::Utc>>,
    /// The work it left running while it waits for it, as it last listed
    /// it.
    pub background: Vec<RunBackground>,
    /// When it last printed anything (any output line, typed or not).
    pub output_at: Option<chrono::DateTime<chrono::Utc>>,
    /// When it last took a message written to its input (its task, the
    /// owner's note), for an agent that says so; `None`: it never said.
    pub input_taken_at: Option<chrono::DateTime<chrono::Utc>>,
}

impl RunPulse {
    /// What it said in answer to a message written to its input at
    /// `delivered`: words said after it took that message, for an agent
    /// that says when it takes one ([`Self::input_taken_at`]), else after
    /// the message reached it. `None` until it said something then.
    pub fn answer_after(&self, delivered: chrono::DateTime<chrono::Utc>) -> Option<&str> {
        let from = match self.input_taken_at {
            Some(taken) if taken > delivered => taken,
            // It says when it takes a message, and has not taken this one.
            Some(_) => return None,
            None => delivered,
        };
        self.said
            .as_deref()
            .filter(|_| self.said_at.is_some_and(|at| at >= from))
    }

    /// It waits for the work it left running: its latest step ended and
    /// some of that work is open.
    pub fn waiting_on_background(&self) -> bool {
        !self.step_open && !self.background.is_empty()
    }

    /// Since when the run's shown step (of kind `kind`) holds: its oldest
    /// open background work's start while it waits for that work, else its
    /// latest step's start; `None` for any other wait (the daemon's own,
    /// which keeps its own clock).
    pub fn shown_since(
        &self,
        kind: Option<aidaemon_core::card::AgentStepKind>,
    ) -> Option<chrono::DateTime<chrono::Utc>> {
        if self.waiting_on_background() {
            return self.background.iter().filter_map(|work| work.since).min();
        }
        match kind {
            None | Some(aidaemon_core::card::AgentStepKind::Wait) => None,
            Some(_) => self.step_since,
        }
    }

    /// Its latest step (of kind `kind`) ended and nothing else is open: it
    /// is thinking, or quiet.
    pub fn between_steps(&self, kind: Option<aidaemon_core::card::AgentStepKind>) -> bool {
        !self.step_open
            && self.background.is_empty()
            && !matches!(kind, None | Some(aidaemon_core::card::AgentStepKind::Wait))
    }
}

/// One piece of work a coding agent left running while it waits for it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct RunBackground {
    /// What it is, as the agent described it.
    pub what: Option<String>,
    /// When it started, when the agent says.
    pub since: Option<chrono::DateTime<chrono::Utc>>,
}

impl RunBackground {
    pub fn new(what: Option<String>, since: Option<chrono::DateTime<chrono::Utc>>) -> Self {
        Self { what, since }
    }
}

/// A build or test a run ran (a command that runs the project's own code),
/// as the daemon saw it: its latest outcome and how often it failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeenCheck {
    /// The program it ran ("cargo", "pytest", "python3").
    pub program: String,
    /// Its subcommand or module ("test" for `cargo test`, "pytest" for
    /// `python3 -m pytest`), when it named one.
    pub subcommand: Option<String>,
    /// Its latest run passed; `None` while that run goes on.
    pub passed: Option<bool>,
    /// How many of its runs failed.
    pub failures: u32,
}

/// A run's place in a team of coding agents ([`TeamChange`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunTeam {
    pub tree: String,
    pub peer: String,
    /// The lead's run when this run joined: the exchange it belongs to
    /// (for the lead, itself).
    pub lead_run: Option<String>,
}

/// A team of coding agents as it stands after a change, for a
/// [`TurnObserver`]: the lead run of a conversation and every peer it (or
/// one of its peers) delegated to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TeamChange {
    pub session_id: String,
    /// The team's coordination tree: stable across the conversation's
    /// exchanges with the same lead.
    pub tree: String,
    /// The lead's coding agent (its tool name).
    pub lead_agent: String,
    /// The lead first, then each peer in the order it joined.
    pub members: Vec<TeamMember>,
    /// How many posts its board holds.
    pub posts: u64,
    /// Members writing the same files, as the daemon saw it.
    pub overlaps: Vec<TeamOverlap>,
    /// Questions members asked the owner.
    pub questions: Vec<TeamQuestion>,
}

/// A question a member asked the owner ([`TeamChange`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TeamQuestion {
    /// Its post on the board.
    pub seq: u64,
    /// The member that asked, by id.
    pub from: String,
    pub question: String,
    /// The answers it offered.
    pub options: Vec<String>,
    /// The lead's run it was asked during.
    pub lead_run: Option<String>,
    /// The owner wrote to the team since.
    pub answered: bool,
}

/// Members of one exchange writing the same files ([`TeamChange`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TeamOverlap {
    /// The files, each relative to its writer's folder.
    pub files: Vec<String>,
    /// The members that wrote them, by id.
    pub peers: Vec<String>,
    /// The lead's run of the exchange.
    pub lead_run: Option<String>,
}

/// What a [`TeamMember`] waits on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TeamWait {
    /// Another member, by id.
    Member(String),
    /// New posts on the board.
    Board,
    /// Another conversation's lead to answer, by its name.
    Conversation(String),
}

/// How a [`TeamMember`] works on the files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TeamWorkspace {
    ReadOnly,
    /// A copy of its own.
    Isolated,
    /// Only the paths it was given.
    Scoped,
}

/// One member of a [`TeamChange`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TeamMember {
    /// Its id in the team (`peer-root` for the lead).
    pub peer: String,
    /// The member that delegated to it; `None` for the lead.
    pub parent: Option<String>,
    /// Its coding agent (tool name).
    pub agent: String,
    /// What it was given to do, in its delegator's words.
    pub title: String,
    pub state: TeamMemberState,
    /// Its current run, once one began.
    pub run: Option<String>,
    pub workspace: TeamWorkspace,
    pub branch: Option<String>,
    pub started_at_ms: Option<u64>,
    pub ended_at_ms: Option<u64>,
    /// What it is blocked waiting on.
    pub waiting_on: Option<TeamWait>,
}

/// Where a [`TeamMember`] stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TeamMemberState {
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled,
}

/// One post on a team's board, for a [`TurnObserver`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoardPostChange {
    pub session_id: String,
    pub tree: String,
    /// Its place on the board, from 1.
    pub seq: u64,
    /// The member that posted it, or `owner`.
    pub from: String,
    /// The member it was addressed to; `None`: to everyone.
    pub to: Option<String>,
    pub topic: String,
    pub body: String,
    /// Written by an agent whose words are untrusted (any but the lead).
    pub untrusted: bool,
    pub at_ms: Option<u64>,
    /// The lead's run it was posted during: which exchange it belongs to.
    pub lead_run: Option<String>,
}

/// What a run was asked: the task as given (without the daemon's rules),
/// and whether the owner sent it to the agent directly.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RunAsk {
    pub text: String,
    pub by_owner: bool,
}

/// What a run's coding agent ended with: its reply, its typed claims, and
/// where those claims disagree with what it was seen doing.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RunResult {
    /// Its final message, whole (bounded only against a runaway agent); its
    /// report's summary when it reported in fields.
    pub text: String,
    /// Its report, when its protocol held it to the report schema.
    pub claims: Option<RunClaims>,
    /// Where its claims disagree with its recorded actions.
    pub mismatches: Vec<RunMismatch>,
}

/// A coding agent's typed report: its claims.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RunClaims {
    pub summary: String,
    pub changed_files: Vec<String>,
    /// Each check it says it ran, and whether it says it passed.
    pub checks: Vec<(String, bool)>,
    pub open_questions: Vec<String>,
    pub needs_owner: bool,
}

/// A claim its recorded actions don't bear out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RunMismatch {
    /// It says it changed the file; no change to it was recorded.
    ChangeNotSeen { path: String },
    /// A change to the file was recorded; it doesn't say so.
    ChangeNotClaimed { path: String },
    /// It says it ran the check; no run of that program was recorded.
    CheckNotRun { command: String },
    /// It says the check passed; the recorded run failed.
    CheckFailed { command: String },
}

/// Where a runner reports its turns: empty until an observer is set, which
/// may happen after the runners are built. Clones share the slot.
#[derive(Clone, Default)]
pub struct TurnWatch(Arc<std::sync::RwLock<Option<Arc<dyn TurnObserver>>>>);

impl TurnWatch {
    /// Report turns to `observer` from now on.
    pub fn set(&self, observer: Arc<dyn TurnObserver>) {
        *self.0.write().unwrap_or_else(|p| p.into_inner()) = Some(observer);
    }

    /// The observer, if one is set.
    pub fn observer(&self) -> Option<Arc<dyn TurnObserver>> {
        self.0.read().unwrap_or_else(|p| p.into_inner()).clone()
    }
}

/// What a [`TurnRunner`] runs turns with.
#[derive(Clone)]
pub struct TurnDeps {
    pub agent: Arc<dyn ChannelAgentRuntime>,
    /// Which bot each session belongs to, for outbound routing.
    pub session_map: SessionMap,
    /// Where that mapping is persisted.
    pub sessions: Arc<dyn SessionChannelStore>,
    pub task_registry: Arc<TaskRegistry>,
    /// Heartbeat silence (seconds) after which a turn is cancelled as hung;
    /// 0 never cancels. The engine stamps the heartbeat on a timer while the
    /// turn loop runs, so silence means the loop is wedged, not slow work.
    pub watchdog_stale_threshold_secs: u64,
    /// Who sees every turn (empty by default).
    pub watch: TurnWatch,
}

/// Per session: each queued message's text and its notice's message id.
type QueuedNotices = std::collections::HashMap<String, Vec<(String, String)>>;

/// Runs turns for one channel (bot).
#[derive(Clone)]
pub struct TurnRunner {
    pub(crate) deps: TurnDeps,
    /// Per session, the "got it" notice sent for each queued message (its
    /// text and the notice's message id), so the notice can be edited when
    /// that message's turn starts instead of a second bubble being sent.
    queued_notices: Arc<std::sync::Mutex<QueuedNotices>>,
    /// Each session's running work as its status updates show it, for
    /// answering a question about it mid-run.
    live: crate::mid_run::LiveWork,
}

/// Longest the owner waits for a mid-run message to be read before it
/// joins the running work unread, as before.
const MID_RUN_READ_LIMIT: Duration = Duration::from_secs(15);

impl TurnRunner {
    pub fn new(deps: TurnDeps) -> Self {
        Self {
            deps,
            queued_notices: Arc::default(),
            live: crate::mid_run::LiveWork::default(),
        }
    }

    fn remember_queued_notice(&self, session_id: &str, text: &str, message_id: String) {
        if let Ok(mut notices) = self.queued_notices.lock() {
            notices
                .entry(session_id.to_string())
                .or_default()
                .push((text.to_string(), message_id));
        }
    }

    /// The notice sent for the queued `text`, taken out of the map.
    fn take_queued_notice(&self, session_id: &str, text: &str) -> Option<String> {
        let mut notices = self.queued_notices.lock().ok()?;
        let session = notices.get_mut(session_id)?;
        let at = session.iter().position(|(queued, _)| queued == text)?;
        let (_, message_id) = session.remove(at);
        if session.is_empty() {
            notices.remove(session_id);
        }
        Some(message_id)
    }

    fn forget_queued_notices(&self, session_id: &str) {
        if let Ok(mut notices) = self.queued_notices.lock() {
            notices.remove(session_id);
        }
    }

    /// Remember that `session_id` belongs to `channel_name`, so outbound
    /// messages (approvals, media, notifications) route back to it.
    /// [`Self::register_session`] for a message that arrived in a chat:
    /// also records whether other people are in it, which places a
    /// direct-message chat in its bot's project the first time.
    pub async fn register_chat(
        &self,
        session_id: &str,
        channel_name: &str,
        context: &crate::context::ChannelContext,
    ) {
        self.register_session(session_id, channel_name).await;
        let shared = !matches!(
            context.visibility,
            aidaemon_core::ChannelVisibility::Private | aidaemon_core::ChannelVisibility::Internal
        );
        let _ = self
            .deps
            .sessions
            .chat_seen(session_id, channel_name, shared)
            .await;
    }

    pub async fn register_session(&self, session_id: &str, channel_name: &str) {
        self.deps
            .session_map
            .write()
            .await
            .insert(session_id.to_string(), channel_name.to_string());
        let _ = self
            .deps
            .sessions
            .save_session_channel(session_id, channel_name)
            .await;
    }

    /// Handle an authorized message: a cancel word, a message queued behind
    /// a running turn, or a new turn (and then every turn queued behind it).
    pub async fn submit(&self, surface: Arc<dyn TurnSurface>, turn: Turn) {
        self.submit_placed(surface, turn, None).await;
    }

    /// [`Self::submit`], with the owner's own choice of where a message
    /// sent while the session works goes. With a choice the agent does not
    /// read the message first: it joins the running work (`Steer`) or waits
    /// for its own turn (`Queue`).
    pub async fn submit_placed(
        &self,
        surface: Arc<dyn TurnSurface>,
        turn: Turn,
        placement: Option<MidRunPlacement>,
    ) {
        if is_cancel_word(&turn.text) {
            let reply = self
                .cancel(&turn.session_id, turn.user_role, StopRequest::Bare)
                .await;
            let _ = surface.say(&reply).await;
            self.record_exchange(&turn, &reply).await;
            return;
        }

        let registry = &self.deps.task_registry;
        let session_id = turn.session_id.clone();
        let dedup_key = turn.dedup_key.as_deref();
        // A sign-in's callback address the owner pasted (its page would not
        // load on their phone): finished here, before any model reads it,
        // and even while the turn that started the sign-in waits for it.
        if turn.user_role == UserRole::Owner
            && turn.attachments.is_empty()
            && let Some(reply) = self.deps.agent.complete_pasted_sign_in(&turn.text).await
        {
            if registry.mark_seen(&session_id, &turn.text, dedup_key).await {
                let _ = surface.say(&reply).await;
            }
            return;
        }
        // No model connected and the conversation needs one: one fixed line,
        // no turn and no model call.
        if self.deps.agent.needs_missing_model(&session_id).await {
            if registry.mark_seen(&session_id, &turn.text, dedup_key).await {
                let _ = surface.say(crate::ports::NO_MODEL_LINE).await;
                self.record_exchange(&turn, crate::ports::NO_MODEL_LINE)
                    .await;
            }
            return;
        }
        if !registry.has_running_task(&session_id).await
            && turn.channel_ctx.in_run.is_none()
            && !turn.channel_ctx.fresh_agent_session
        {
            match self.read_between_runs(&turn).await {
                Some(BetweenRuns::Stop { request, also_asks }) => {
                    if !registry.mark_seen(&session_id, &turn.text, dedup_key).await {
                        return;
                    }
                    let reply = self.cancel(&session_id, turn.user_role, request).await;
                    if !also_asks {
                        let _ = surface.say(&reply).await;
                        self.record_exchange(&turn, &reply).await;
                        return;
                    }
                    // The turn below answers the whole message, the stop
                    // included: a stop line said now would land above the
                    // owner's message, which the turn shows (live
                    // 2026-11-21), and be gone after a reload.
                    // "Stop it and delete it": the work is stopped, and the
                    // rest of the message runs as a turn of its own (which
                    // records it), never dropped with the stop.
                    registry
                        .unmark_seen(&session_id, &turn.text, dedup_key)
                        .await;
                }
                // A question about the helpers and commands running for
                // the chat: answered from their typed state, the same reply
                // as mid-run, never a turn of its own that would time
                // itself (live 2026-11-13: "Still working on \"how's it
                // going?\" (1s so far)").
                Some(BetweenRuns::Status) => {
                    if registry.mark_seen(&session_id, &turn.text, dedup_key).await {
                        let answer = crate::mid_run::running_work_reply(
                            &self.running_work(&session_id).await,
                        );
                        let reply = crate::presentation::prepare_chat_message(&answer);
                        let _ = surface.say(&reply).await;
                        self.record_exchange(&turn, &reply).await;
                    }
                    return;
                }
                None => {}
            }
        }
        if registry.has_running_task(&session_id).await {
            // A message explicitly addressed to a coding-agent session or
            // starting a fresh agent session must never be steered into
            // AIDaemon's own running turn: queue it for its own turn instead.
            let directed_to_agent =
                turn.channel_ctx.in_run.is_some() || turn.channel_ctx.fresh_agent_session;
            let mut steerable = !directed_to_agent;
            // The agent was asked to read it but gave no reading (its model
            // call failed): the owner still sees where the work stands.
            let mut unread = false;
            let reading = if directed_to_agent {
                None
            } else {
                match placement {
                    Some(MidRunPlacement::Steer) => None,
                    Some(MidRunPlacement::Queue) => {
                        steerable = false;
                        None
                    }
                    None => {
                        let reading = self.read_mid_run(&turn).await;
                        if reading.is_none() {
                            unread = Self::mid_run_readable(&turn);
                        }
                        reading
                    }
                }
            };
            match reading {
                Some(
                    reading @ MidRunReading {
                        intent: MidRunIntent::StopsWork,
                        ..
                    },
                ) => {
                    if !registry.mark_seen(&session_id, &turn.text, dedup_key).await {
                        return;
                    }
                    let reply = self
                        .cancel(&session_id, turn.user_role, stop_request(&reading))
                        .await;
                    if !reading.also_asks {
                        let _ = surface.say(&reply).await;
                        self.record_exchange(&turn, &reply).await;
                        return;
                    }
                    registry
                        .unmark_seen(&session_id, &turn.text, dedup_key)
                        .await;
                    // The rest of the message waits for the stopped run to
                    // end, then runs as its own turn.
                    steerable = false;
                }
                Some(MidRunReading {
                    intent: MidRunIntent::AboutRunningWork,
                    ..
                }) => {
                    // Answered now from the typed state, read afresh with
                    // the clock `/tasks` uses; the run goes on undisturbed.
                    // With nothing running left to report (the turn ended
                    // as it came in) it is a turn of its own, queued below:
                    // an empty status would drop the owner's request (live
                    // 2026-12-10, "I want to see a list" answered "Working
                    // in the background" and never done).
                    let work = self.running_work(&session_id).await;
                    if crate::mid_run::has_running_work(&work) {
                        if registry.mark_seen(&session_id, &turn.text, dedup_key).await {
                            let answer = crate::mid_run::running_work_reply(&work);
                            let reply = crate::presentation::prepare_chat_message(&answer);
                            let _ = surface.say(&reply).await;
                            self.record_exchange(&turn, &reply).await;
                        }
                        return;
                    }
                }
                Some(MidRunReading {
                    intent: MidRunIntent::Unrelated,
                    ..
                }) => steerable = false,
                Some(MidRunReading {
                    intent: MidRunIntent::ChangesWork,
                    ..
                })
                | None => {}
            }
            let mut queued = QueuedMessage::new(
                &turn.text,
                turn.user_role,
                turn.channel_ctx.clone(),
                turn.attachments.clone(),
            );
            if matches!(placement, Some(MidRunPlacement::Queue)) {
                queued = queued.placed_for_later();
            } else if !steerable {
                queued = queued.not_steerable();
            }
            if placement.is_some() {
                queued = queued.listed_by_client();
            }
            if let Some(timing) = turn.ingress_timing.clone() {
                queued = queued.with_ingress_timing(timing);
            }
            // Atomic check-and-queue: if the running turn finished since the
            // check above, run this one directly instead of stranding it.
            match registry
                .queue_message_if_running(&session_id, queued, dedup_key)
                .await
            {
                QueueOutcome::Queued(position) => {
                    // Notify for the first few only: a long message pasted
                    // in parts can arrive as many.
                    if position <= 3 {
                        let notice = if steerable && crate::owner_wait::approval_open(&session_id) {
                            Some(crate::presentation::after_approval_notice())
                        } else if unread {
                            Some(crate::mid_run::unread_message_notice(
                                &self.running_work(&session_id).await,
                            ))
                        } else if placement.is_some() {
                            // The owner placed it themselves (an app's Now or
                            // After), and the app lists it under "Waiting to
                            // send": a "Got it" line would only sit in the
                            // chat above the message it answers (live
                            // 2026-11-21).
                            None
                        } else {
                            Some(crate::presentation::queued_message_notice(
                                !turn.attachments.is_empty() || !steerable,
                            ))
                        };
                        if let Some(notice) = notice
                            && let Ok(ids) = surface.say(&notice).await
                            && let [message_id] = ids.as_slice()
                        {
                            self.remember_queued_notice(
                                &session_id,
                                &turn.text,
                                message_id.clone(),
                            );
                        }
                    }
                    return;
                }
                QueueOutcome::Duplicate => {
                    debug!(session_id, "Dropped duplicate queued message");
                    return;
                }
                QueueOutcome::NoRunningTask => {
                    info!(
                        session_id,
                        "Task finished during queue attempt — processing message directly"
                    );
                }
            }
        }

        // Mark the message seen so concurrent deliveries of it don't all run.
        if !registry.mark_seen(&session_id, &turn.text, dedup_key).await {
            debug!(
                session_id,
                "Dropped duplicate message (direct processing race)"
            );
            return;
        }

        let runner = self.clone();
        tokio::spawn(async move { runner.run(surface, turn).await });
    }

    /// The session's running work as its typed state shows it: the running
    /// list `/tasks` reads and the turn's live progress, timed at one
    /// instant.
    async fn running_work(&self, session_id: &str) -> RunningWork {
        let listed = crate::stop::running_work(
            &self.deps.task_registry,
            self.deps.agent.as_ref(),
            session_id,
        )
        .await;
        let now = chrono::Utc::now();
        let mut work = self.running_turn(session_id, now).await;
        work.running = listed.items(now);
        work
    }

    /// The session's running turn as its live state shows it at `now`.
    async fn running_turn(
        &self,
        session_id: &str,
        now: chrono::DateTime<chrono::Utc>,
    ) -> RunningWork {
        let running = self
            .deps
            .task_registry
            .list_for_session(session_id)
            .await
            .into_iter()
            .find(|entry| matches!(entry.status, crate::tasks::TaskStatus::Running));
        let (request, elapsed) = running.map_or_else(
            || (String::new(), Duration::ZERO),
            |entry| {
                let elapsed = (now - entry.started_at).to_std().unwrap_or_default();
                (entry.description, elapsed)
            },
        );
        let runs = self.deps.agent.chat_runs(session_id).await;
        self.live.snapshot(session_id, &request, elapsed, runs)
    }

    /// Whether the agent reads `turn` sent mid-run: the owner's own text,
    /// without files.
    fn mid_run_readable(turn: &Turn) -> bool {
        turn.user_role == UserRole::Owner
            && turn.attachments.is_empty()
            && !turn.text.trim().is_empty()
    }

    /// Have the agent read a message the owner sent while a turn runs:
    /// only the owner's own text is read (another sender's message or one
    /// with files joins the queue as before), within a time limit.
    async fn read_mid_run(&self, turn: &Turn) -> Option<MidRunReading> {
        if !Self::mid_run_readable(turn) {
            return None;
        }
        let work = self.running_work(&turn.session_id).await;
        let reading = tokio::time::timeout(
            MID_RUN_READ_LIMIT,
            self.deps
                .agent
                .read_mid_run_message(&turn.session_id, &turn.text, &work),
        )
        .await
        .ok()
        .flatten();
        info!(
            session_id = %turn.session_id,
            intent = ?reading.as_ref().map(|r| r.intent),
            "Read a message sent mid-run"
        );
        reading
    }

    /// The reply to a cancel word, or to a message read as a stop request:
    /// the same stop as `/cancel`, read back before it is reported.
    async fn cancel(&self, session_id: &str, role: UserRole, request: StopRequest) -> String {
        if role != UserRole::Owner {
            return "Only the owner can cancel running work in this session.".to_string();
        }
        crate::stop::stop(
            &self.deps.task_registry,
            self.deps.agent.as_ref(),
            session_id,
            request,
        )
        .await
    }

    /// Keep a message the channel answered itself, and its reply, in the
    /// conversation.
    async fn record_exchange(&self, turn: &Turn, reply: &str) {
        self.deps
            .agent
            .record_control_exchange(
                &turn.session_id,
                &turn.text,
                turn.user_role,
                &turn.channel_ctx,
                reply,
            )
            .await;
    }

    /// Read a message sent while the chat has sub-agents or background
    /// commands running but no turn: a stop request stops them (the same
    /// stop as `/cancel`), a question about them is answered from their
    /// typed state; anything else runs as a turn. `None` when it is neither
    /// or nothing runs.
    async fn read_between_runs(&self, turn: &Turn) -> Option<BetweenRuns> {
        if turn.user_role != UserRole::Owner
            || !turn.attachments.is_empty()
            || turn.text.trim().is_empty()
        {
            return None;
        }
        let list = crate::stop::running_work(
            &self.deps.task_registry,
            self.deps.agent.as_ref(),
            &turn.session_id,
        )
        .await;
        if list.entries.is_empty() {
            return None;
        }
        let work = RunningWork {
            running: list.items(chrono::Utc::now()),
            ..RunningWork::default()
        };
        let reading = tokio::time::timeout(
            MID_RUN_READ_LIMIT,
            self.deps
                .agent
                .read_mid_run_message(&turn.session_id, &turn.text, &work),
        )
        .await
        .ok()
        .flatten()?;
        info!(
            session_id = %turn.session_id,
            intent = ?reading.intent,
            "Read a message sent while background work runs"
        );
        match reading.intent {
            MidRunIntent::StopsWork => Some(BetweenRuns::Stop {
                request: stop_request(&reading),
                also_asks: reading.also_asks,
            }),
            MidRunIntent::AboutRunningWork => Some(BetweenRuns::Status),
            MidRunIntent::ChangesWork | MidRunIntent::Unrelated => None,
        }
    }

    /// Run `first`, then every turn queued behind it, in order.
    pub async fn run(self, surface: Arc<dyn TurnSurface>, first: Turn) {
        self.run_claimed(surface, first, None).await;
    }

    /// Run `first` on `claim`, the session's turn already taken for it
    /// (`None`: take it now, or queue `first` behind a turn that started
    /// since the caller looked, which then runs it), then every turn
    /// queued behind it, in order.
    pub async fn run_claimed(
        self,
        surface: Arc<dyn TurnSurface>,
        first: Turn,
        claim: Option<crate::tasks::TurnClaim>,
    ) {
        let registry = Arc::clone(&self.deps.task_registry);
        let agent = Arc::clone(&self.deps.agent);
        let stale_secs = self.deps.watchdog_stale_threshold_secs;
        let session_id = first.session_id;
        let mut text = first.text;
        let mut attachments = first.attachments;
        let mut role = first.user_role;
        let mut channel_ctx = first.channel_ctx;
        let mut timing = first.ingress_timing;
        let mut claim = match claim {
            Some(claim) => claim,
            None => {
                let mut waiting = QueuedMessage::new(
                    text.clone(),
                    role,
                    channel_ctx.clone(),
                    attachments.clone(),
                );
                if let Some(timing) = timing.clone() {
                    waiting = waiting.with_ingress_timing(timing);
                }
                match registry.claim_or_queue(&session_id, waiting).await {
                    Some(claim) => claim,
                    None => {
                        info!(
                            session_id,
                            "Another turn started first; the message waits behind it"
                        );
                        return;
                    }
                }
            }
        };
        // Stops the working indicator even if this task panics.
        let indicator = Arc::new(std::sync::Mutex::new(CancellationToken::new()));
        let _indicator_guard = CancelOnDrop(indicator.clone());

        loop {
            // Each turn gets the whole limit; a message queued behind a long
            // turn does not inherit what that turn used.
            let owner_wait = OwnerWaitClock::default();
            // Shown in "current task (…)" notices and cancel replies.
            let description = crate::presentation::word_preview(&text, 80);
            let crate::tasks::TurnClaim { task_id, cancel } = claim;
            let observer = self.deps.watch.observer();
            if let Some(observer) = observer.as_ref() {
                observer.turn_started(&TurnStart {
                    session_id: &session_id,
                    turn: task_id,
                    platform: surface.platform(),
                    text: &text,
                    attachments: &attachments,
                    user_role: role,
                    description: &description,
                    channel_ctx: &channel_ctx,
                });
            }
            self.live.begin(&session_id, task_id);
            let heartbeat = Arc::new(AtomicU64::new(now_secs()));
            registry.set_heartbeat(task_id, heartbeat.clone()).await;
            let working = CancellationToken::new();
            if let Ok(mut slot) = indicator.lock() {
                *slot = working.clone();
            }
            surface.show_working(working.clone(), heartbeat.clone(), stale_secs);
            registry.set_typing_cancel(task_id, working.clone()).await;
            let (status_tx, mut run_updates) = mpsc::channel::<StatusUpdate>(16);
            let (shown_tx, status_rx) = mpsc::channel::<StatusUpdate>(16);
            // Each update is noted as the work's live state, then shown.
            {
                let live = self.live.clone();
                let session_id = session_id.clone();
                let observer = observer.clone();
                tokio::spawn(async move {
                    while let Some(update) = run_updates.recv().await {
                        // Reply text and messages taken mid-run are for app
                        // clients: no chat surface, card or live state shows
                        // them.
                        if matches!(
                            update,
                            StatusUpdate::ReplyText(_) | StatusUpdate::MessageTaken { .. }
                        ) {
                            if let Some(observer) = observer.as_ref() {
                                observer.turn_status(&session_id, task_id, &update);
                            }
                            continue;
                        }
                        live.record(&session_id, task_id, &update);
                        if let Some(observer) = observer.as_ref() {
                            observer.turn_status(&session_id, task_id, &update);
                        }
                        let _ = shown_tx.send(update).await;
                    }
                });
            }
            let private = channel_ctx.visibility == ChannelVisibility::Private;
            // A surface that keeps a card gets it from the runner, which
            // owns how it ends; any other shows the updates its own way.
            let card = surface.card_sink().map(TurnCard::new);
            let settle = CancellationToken::new();
            let status_task = match &card {
                Some(card) => tokio::spawn(show_on_card(
                    surface.clone(),
                    card.clone(),
                    status_rx,
                    private,
                    settle.clone(),
                )),
                None => surface
                    .show_status(status_rx, private)
                    .unwrap_or_else(|updates| throttled_status(surface.clone(), updates, private)),
            };
            // Marked once everything the turn shows is out, however this
            // iteration ends.
            let turn_over = TurnOver::default();
            let over_when_dropped = turn_over.over.clone().drop_guard();
            if let Some(timing) = timing.as_mut() {
                timing.mark_dispatched_now();
            }

            let result = tokio::select! {
                result = turn_over.within(OwnerWaitClock::within(
                    Some(owner_wait.clone()),
                    agent.handle_inbound_message(InboundMessageRequest {
                        session_id: session_id.clone(),
                        user_text: text.clone(),
                        attachments: attachments.clone(),
                        status_tx: Some(status_tx),
                        user_role: role,
                        channel_ctx: channel_ctx.clone(),
                        heartbeat: Some(heartbeat.clone()),
                        ingress_timing: timing.clone(),
                    }),
                )) => result.map_err(TurnStop::Agent),
                _ = cancel.cancelled() => Err(TurnStop::Cancelled),
                stale_mins = wait_for_stale_heartbeat(heartbeat.clone(), stale_secs, 4), if stale_secs > 0 => {
                    Err(TurnStop::Inactive { minutes: stale_mins })
                },
            };
            working.cancel();
            self.live.end(&session_id, task_id);
            // The run is over: what it sent must reach the card before the
            // reply, or the card stays on "Working" above a reply (and a
            // helper it started is missing when the card's end is decided).
            // The card shows what is queued and stops, whatever still holds
            // a sender. Another surface finishes showing what it sent; a
            // background job may still hold a sender, so that wait is
            // bounded and a handoff, whose job keeps running, skips it.
            let mut status_task = status_task;
            let run_finished = matches!(
                &result,
                Ok(envelope) if envelope.disposition
                    != aidaemon_events::AssistantResponseDisposition::BackgroundHandoff
            );
            if card.is_some() {
                settle.cancel();
                let _ = tokio::time::timeout(STATUS_DRAIN, &mut status_task).await;
            } else if run_finished && surface.status_settles_before_reply() {
                let _ = tokio::time::timeout(STATUS_DRAIN, &mut status_task).await;
            }
            status_task.abort();

            // The task stays running while the reply is sent, so a message
            // arriving meanwhile queues instead of starting a second turn.
            let error = match result {
                Ok(envelope) => {
                    let platform = surface.platform();
                    let _ = agent
                        .record_response_delivery(
                            &session_id,
                            envelope.delivery(
                                platform,
                                ResponseDeliveryState::Queued,
                                Vec::new(),
                                None,
                            ),
                        )
                        .await;
                    let reply = crate::presentation::prepare_chat_message(&envelope.text);
                    let tasks: Vec<(u64, String)> = registry
                        .list_for_session(&session_id)
                        .await
                        .into_iter()
                        .map(|entry| (entry.id, entry.description))
                        .collect();
                    let reply = crate::presentation::render_task_numbers(&reply, &tasks);
                    let empty = reply.trim().is_empty();
                    let delivered = if empty {
                        Delivered {
                            state: ResponseDeliveryState::PlatformAcknowledged,
                            message_ids: Vec::new(),
                            error: None,
                        }
                    } else {
                        match &card {
                            Some(card) => card.deliver(surface.as_ref(), &envelope, &reply).await,
                            None => surface.deliver(&envelope, &reply).await,
                        }
                    };
                    let outcome = agent
                        .record_delivery_with_outcome(
                            &session_id,
                            envelope.delivery(
                                platform,
                                delivered.state,
                                delivered.message_ids,
                                delivered.error,
                            ),
                        )
                        .await
                        .ok()
                        .flatten();
                    let end = if empty {
                        TurnEnd::Empty
                    } else {
                        TurnEnd::Delivered
                    };
                    if let Some(observer) = observer.as_ref() {
                        observer.turn_finished_with_outcome(&TurnFinish {
                            session_id: &session_id,
                            turn: task_id,
                            platform,
                            end,
                            reply: if empty { "" } else { &reply },
                            handed_off: envelope.disposition
                                == aidaemon_events::AssistantResponseDisposition::BackgroundHandoff,
                            error: None,
                            model: envelope.model.as_deref(),
                        }, outcome);
                    }
                    if let Some(card) = &card {
                        card.close(surface.as_ref()).await;
                    }
                    surface.turn_ended(end).await;
                    None
                }
                Err(stop) => {
                    let message = stop.to_string();
                    let cancelled = matches!(stop, TurnStop::Cancelled);
                    match &stop {
                        TurnStop::Cancelled => info!("Task #{} cancelled", task_id),
                        TurnStop::Inactive { .. } => {
                            info!("Task #{} auto-cancelled by stale watchdog", task_id);
                            let _ = surface.say(&format!("⚠️ {message}")).await;
                        }
                        TurnStop::Agent(error) => {
                            warn!("Agent error: {}", error);
                            let _ = surface.say(&format!("Error: {message}")).await;
                        }
                    }
                    if let Some(card) = &card {
                        card.close(surface.as_ref()).await;
                    }
                    surface
                        .turn_ended(if cancelled {
                            TurnEnd::Cancelled
                        } else {
                            TurnEnd::Failed
                        })
                        .await;
                    if let Some(observer) = observer.as_ref() {
                        observer.turn_finished(&TurnFinish {
                            session_id: &session_id,
                            turn: task_id,
                            platform: surface.platform(),
                            end: if cancelled {
                                TurnEnd::Cancelled
                            } else {
                                TurnEnd::Failed
                            },
                            reply: "",
                            handed_off: false,
                            error: Some(&message),
                            model: None,
                        });
                    }
                    Some((message, cancelled))
                }
            };

            drop(over_when_dropped);

            if let Some((error, cancelled)) = error.as_ref() {
                let status = if *cancelled {
                    aidaemon_events::TaskStatus::Cancelled
                } else {
                    aidaemon_events::TaskStatus::Failed
                };
                if let Err(terminalize_error) = agent
                    .terminalize_supervised_task(&session_id, status, error.clone())
                    .await
                {
                    warn!(%terminalize_error, "Failed to persist supervised task termination");
                }
            }

            // Finalize and hand the turn on together, so a message arriving
            // meanwhile is either drained here or runs directly, never
            // stranded, and nothing else starts a turn in between.
            let Some((queued, next)) = registry
                .finalize_and_hand_off(
                    task_id,
                    &session_id,
                    error.as_ref().map(|(message, _)| message.as_str()),
                )
                .await
            else {
                self.forget_queued_notices(&session_id);
                break;
            };
            claim = next;
            // Let the finished turn's messages commit first.
            tokio::time::sleep(Duration::from_millis(100)).await;
            let notice = self.take_queued_notice(&session_id, &queued.text);
            let queued = surface.before_queued(queued).await;
            let preview = crate::presentation::word_preview(&queued.text, 50);
            info!(session_id, "Processing queued message: {}", preview);
            let starting = crate::presentation::queued_message_starting(&queued.text);
            let edited = match notice {
                Some(message_id) => matches!(surface.edit(&message_id, &starting).await, Ok(true)),
                None => false,
            };
            // An app shows the message itself as its turn starts: a "Now
            // on" line would sit just above it (live 2026-11-21).
            if !edited && !queued.listed_by_client {
                let _ = surface.say(&starting).await;
            }
            text = queued.text;
            role = queued.user_role;
            channel_ctx = queued.channel_ctx;
            attachments = queued.attachments;
            timing = queued.ingress_timing;
        }
    }
}

/// Cancels the current token when dropped.
struct CancelOnDrop(Arc<std::sync::Mutex<CancellationToken>>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if let Ok(token) = self.0.lock() {
            token.cancel();
        }
    }
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

/// `cancel`, `stop` or `abort`, said on its own.
pub fn is_cancel_word(text: &str) -> bool {
    matches!(
        text.trim().to_lowercase().as_str(),
        "cancel" | "stop" | "abort"
    )
}

/// What a message sent while only background work runs asks for.
enum BetweenRuns {
    /// Stop that work; `also_asks` when the message asks for more than
    /// the stop, which then runs as a turn.
    Stop {
        request: StopRequest,
        also_asks: bool,
    },
    /// Where that work stands.
    Status,
}

/// The stop a reading names: its items, or what bare `/cancel` stops.
fn stop_request(reading: &MidRunReading) -> StopRequest {
    if reading.stop.is_empty() {
        StopRequest::Bare
    } else {
        StopRequest::Numbers(reading.stop.clone())
    }
}

/// Status messages, at most one per [`STATUS_INTERVAL`] unless the update
/// must be seen at once. Outside private conversations only updates that
/// must be seen are sent; the working indicator says the rest.
fn throttled_status(
    surface: Arc<dyn TurnSurface>,
    mut updates: mpsc::Receiver<StatusUpdate>,
    private: bool,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut last_sent: Option<tokio::time::Instant> = None;
        while let Some(update) = updates.recv().await {
            let immediate = update.requires_immediate_delivery();
            if !private && !immediate {
                continue;
            }
            let now = tokio::time::Instant::now();
            if !immediate && last_sent.is_some_and(|at| now.duration_since(at) < STATUS_INTERVAL) {
                continue;
            }
            let Some(line) = status_line(&update) else {
                continue;
            };
            let _ = surface.say(&line).await;
            last_sent = Some(tokio::time::Instant::now());
        }
    })
}

/// A turn's status updates on its card. Every update notes the card's
/// state ([`crate::live_status::LiveStatus::note`]); the card is sent at
/// most once per [`STATUS_INTERVAL`], and an update that arrives inside the
/// interval is shown when it ends instead of being dropped (live
/// 2026-11-12: a throttled step left the card stale through six minutes of
/// helpers working). A long step's line says how long it has run, refreshed
/// on a tick. Updates that must be seen at once are their own messages.
/// Outside private conversations only those are shown. When `settle` fires
/// (the turn's run is over), whatever is queued is noted and shown, then
/// this ends: the card is settled before the reply, without waiting on
/// work (a background helper) that still holds a sender.
async fn show_on_card(
    surface: Arc<dyn TurnSurface>,
    card: TurnCard,
    mut updates: mpsc::Receiver<StatusUpdate>,
    private: bool,
    settle: CancellationToken,
) {
    let mut last_sent: Option<tokio::time::Instant> = None;
    let mut tick = tokio::time::interval(Duration::from_secs(5));
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    loop {
        let mut last = false;
        let backlog = tokio::select! {
            biased;
            _ = settle.cancelled() => {
                last = true;
                let mut backlog = Vec::new();
                while let Ok(next) = updates.try_recv() {
                    backlog.push(next);
                }
                backlog
            }
            first = updates.recv() => {
                let Some(first) = first else { break };
                // Whatever piled up while the last edit was on its way is
                // applied in order and shown in one edit.
                let mut backlog = vec![first];
                while let Ok(next) = updates.try_recv() {
                    backlog.push(next);
                }
                backlog
            }
            // Nothing new: show what an interval held back, or a long
            // step's new elapsed time.
            _ = tick.tick() => Vec::new(),
        };
        let mut show_now = last;
        for update in backlog {
            if update.requires_immediate_delivery() {
                if let Some(line) = status_line(&update) {
                    let _ = surface.say(&line).await;
                }
                continue;
            }
            if private {
                show_now |= card.live.lock().await.note(&update);
            }
        }
        let due = last_sent.is_none_or(|at| at.elapsed() >= STATUS_INTERVAL);
        if private && (show_now || due) {
            let sent = card
                .live
                .lock()
                .await
                .flush_if_changed(card.sink.as_ref())
                .await;
            if sent {
                last_sent = Some(tokio::time::Instant::now());
            }
        }
        if last {
            break;
        }
    }
}

/// The status line for one update, as Markdown, when it has one: progress
/// in italics, a plan card or a needed action as they are.
pub fn status_line(update: &StatusUpdate) -> Option<String> {
    let text = status_text(update)?;
    Some(match update {
        StatusUpdate::UserActionRequired { .. } | StatusUpdate::Checklist(_) => text,
        _ => format!("_{text}_"),
    })
}

/// The plain status text for one update, when it has one. A step reads as
/// its typed kind in plain words; a tool ending is not a step.
pub fn status_text(update: &StatusUpdate) -> Option<String> {
    use aidaemon_core::card::Step;
    let progress = |text: String| text;
    Some(match update {
        // The working indicator says it; no line of its own.
        StatusUpdate::Thinking(_)
        | StatusUpdate::ReplyText(_)
        | StatusUpdate::MessageTaken { .. } => return None,
        // A generic kind of work ("Checking things") says nothing.
        StatusUpdate::ToolStart { kind, .. } if !kind.says_what() => return None,
        StatusUpdate::ToolStart { kind, .. } => progress(format!("{}…", kind.words())),
        StatusUpdate::ToolProgress { chunk, .. } => {
            let preview: String = chunk.chars().take(100).collect();
            let more = if chunk.chars().count() > 100 {
                "…"
            } else {
                ""
            };
            progress(format!("📤 {preview}{more}"))
        }
        StatusUpdate::UserActionRequired { message } => message.clone(),
        StatusUpdate::ToolComplete { .. } => return None,
        // Bookkeeping for `/stop`: no line of its own.
        StatusUpdate::ToolCancellable { .. } => return None,
        StatusUpdate::ProgressSummary {
            elapsed_mins,
            summary,
        } => progress(format!("📊 Progress ({elapsed_mins} min): {summary}")),
        StatusUpdate::IterationWarning { current, threshold } => progress(format!(
            "⚠️ Approaching soft limit: {current} of {threshold} iterations"
        )),
        StatusUpdate::PlanCreated {
            description,
            total_steps,
            ..
        } => progress(format!(
            "📋 Plan created: {description} ({total_steps} steps)"
        )),
        StatusUpdate::PlanStepStart {
            step_index,
            total_steps,
            description,
            ..
        } => progress(format!(
            "▶️ Step {}/{total_steps}: {description}",
            step_index + 1
        )),
        StatusUpdate::PlanStepComplete {
            step_index,
            total_steps,
            description,
            summary,
            ..
        } => {
            let base = format!(
                "✅ Step {}/{total_steps} done: {description}",
                step_index + 1
            );
            match summary {
                Some(summary) => progress(format!("{base} - {summary}")),
                None => progress(base),
            }
        }
        StatusUpdate::PlanStepFailed {
            step_index,
            description,
            error,
            ..
        } => progress(format!(
            "❌ Step {} failed: {description} - {error}",
            step_index + 1
        )),
        StatusUpdate::PlanComplete {
            description,
            total_steps,
            duration_secs,
            ..
        } => progress(format!(
            "🎉 Plan complete: {description} ({total_steps} steps in {}m {}s)",
            duration_secs / 60,
            duration_secs % 60
        )),
        StatusUpdate::PlanAbandoned { description, .. } => {
            progress(format!("🚫 Plan abandoned: {description}"))
        }
        StatusUpdate::PlanRevised {
            description,
            reason,
            new_total_steps,
            ..
        } => progress(format!(
            "🔄 Plan revised: {description} ({new_total_steps} steps) - {reason}"
        )),
        StatusUpdate::Checklist(plan) => plan.text.clone(),
        StatusUpdate::Helper(helper) => progress(crate::live_status::render_card(
            &crate::live_status::CardView {
                helpers: vec![(helper.clone(), None)],
                ..Default::default()
            },
        )?),
        StatusUpdate::StepHandedOff { kind, .. } => progress(Step::HandedOff(*kind).words()),
        StatusUpdate::CommandOutput { lines, .. } => {
            progress(Step::Output { lines: *lines }.words())
        }
        StatusUpdate::Finished { by_me, total } => progress(crate::live_status::finished_block(
            by_me.as_deref(),
            total.as_deref(),
        )?),
    })
}

/// Repeat `send` every `every` until `stop` is cancelled, the heartbeat has
/// been quiet for `stale_secs` (0 = never), or 30 minutes pass.
pub fn repeat_while_working<F, Fut>(
    every: Duration,
    stop: CancellationToken,
    heartbeat: Arc<AtomicU64>,
    stale_secs: u64,
    mut send: F,
) where
    F: FnMut() -> Fut + Send + 'static,
    Fut: std::future::Future<Output = ()> + Send,
{
    tokio::spawn(async move {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(30 * 60);
        loop {
            send().await;
            tokio::select! {
                _ = tokio::time::sleep(every) => {
                    if stale_secs > 0
                        && now_secs().saturating_sub(heartbeat.load(Ordering::Relaxed)) > stale_secs
                    {
                        break;
                    }
                    if tokio::time::Instant::now() >= deadline {
                        warn!("Working indicator reached its 30-minute limit");
                        break;
                    }
                }
                _ = stop.cancelled() => break,
            }
        }
    });
}

/// Wait until the heartbeat becomes stale and return stale minutes.
///
/// `stale_threshold_secs` must be > 0.
pub async fn wait_for_stale_heartbeat(
    heartbeat: Arc<AtomicU64>,
    stale_threshold_secs: u64,
    check_interval_secs: u64,
) -> u64 {
    debug_assert!(stale_threshold_secs > 0);

    loop {
        tokio::time::sleep(Duration::from_secs(check_interval_secs.max(1))).await;
        let last_hb = heartbeat.load(Ordering::Relaxed);
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        if now.saturating_sub(last_hb) > stale_threshold_secs {
            return now.saturating_sub(last_hb) / 60;
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn how_a_turn_stopped_is_typed_not_read_from_its_text() {
        // An agent error that reads like a cancel is still an agent error.
        let stop = super::TurnStop::Agent(anyhow::anyhow!(super::CANCELLED));
        assert!(!matches!(stop, super::TurnStop::Cancelled));
        assert_eq!(
            super::TurnStop::Inactive { minutes: 1 }.to_string(),
            "Task auto-cancelled due to inactivity (1 minute without progress)."
        );
    }

    use super::*;

    #[tokio::test]
    async fn stale_heartbeat_returns_minutes() {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let heartbeat = Arc::new(AtomicU64::new(now.saturating_sub(125)));

        let mins = tokio::time::timeout(
            Duration::from_secs(3),
            wait_for_stale_heartbeat(heartbeat, 60, 1),
        )
        .await
        .expect("stale heartbeat should resolve quickly");

        assert!(mins >= 2);
    }

    /// An agent whose turn runs until released and whose reading of a
    /// mid-run message is scripted.
    struct ScriptedAgent {
        release: tokio::sync::Notify,
        reading: std::sync::Mutex<Option<MidRunReading>>,
        /// The chat's sub-agents and background commands; a stop removes one.
        work: std::sync::Mutex<Vec<crate::ports::ChatWork>>,
        /// Exchanges kept in history without a turn: (owner text, reply).
        recorded: std::sync::Mutex<Vec<(String, String)>>,
        /// The text of each turn started.
        turns: std::sync::Mutex<Vec<String>>,
    }

    #[async_trait]
    impl crate::ports::AgentIngress for ScriptedAgent {
        async fn handle_inbound_message(
            &self,
            request: InboundMessageRequest,
        ) -> anyhow::Result<AgentResponseEnvelope> {
            self.turns.lock().unwrap().push(request.user_text.clone());
            if let Some(status) = request.status_tx.as_ref() {
                let _ = status
                    .send(StatusUpdate::tool_start(
                        "terminal",
                        "installing the blog",
                        aidaemon_core::card::ActivityKind::Run,
                    ))
                    .await;
            }
            self.release.notified().await;
            Ok(AgentResponseEnvelope {
                response_id: "r".into(),
                task_id: "t".into(),
                turn_id: None,
                text: "Done.".into(),
                referenced_receipts: Vec::new(),
                disposition: Default::default(),
                model: None,
            })
        }
    }

    /// A sign-in callback address the scripted agent finishes.
    const PASTED_SIGN_IN: &str = "http://localhost:8080/oauth/callback?state=s1&code=c1";

    #[async_trait]
    impl ChannelAgentRuntime for ScriptedAgent {
        async fn complete_pasted_sign_in(&self, text: &str) -> Option<String> {
            (text == PASTED_SIGN_IN).then(|| "Connected.".to_string())
        }
        async fn read_mid_run_message(
            &self,
            _session_id: &str,
            _text: &str,
            _work: &RunningWork,
        ) -> Option<MidRunReading> {
            self.reading.lock().unwrap().clone()
        }
        async fn record_control_exchange(
            &self,
            _session_id: &str,
            owner_text: &str,
            _user_role: UserRole,
            _channel_ctx: &crate::context::ChannelContext,
            reply: &str,
        ) {
            self.recorded
                .lock()
                .unwrap()
                .push((owner_text.to_string(), reply.to_string()));
        }
        async fn chat_work(&self, _session_id: &str) -> crate::ports::ChatWorkView {
            crate::ports::ChatWorkView {
                current_request: None,
                items: self.work.lock().unwrap().clone(),
            }
        }
        /// Each sub-agent with a run record, running a command.
        async fn chat_runs(&self, _session_id: &str) -> crate::ports::ChatRuns {
            let runs = self
                .work
                .lock()
                .unwrap()
                .iter()
                .filter_map(|item| {
                    Some(crate::ports::ChatRun {
                        id: item.run.clone()?,
                        view: aidaemon_core::card::HelperView::running(
                            item.title.trim_start_matches("Sub-agent: "),
                            true,
                            Some(aidaemon_core::card::Step::Doing(
                                aidaemon_core::card::ActivityKind::Run,
                            )),
                        ),
                        running_for: Duration::from_secs(60),
                        started_at: chrono::Utc::now(),
                        ended_at: None,
                        activity: None,
                        activity_kind: None,
                        agent: None,
                        agent_mark: None,
                        group: None,
                        edited: Vec::new(),
                        continues: None,
                        thread: None,
                        keeps_session: false,
                        accepts_mid_run: false,
                        queued: false,
                        result: None,
                        asked: None,
                        this_request: false,
                        team: None,
                        seen_checks: Vec::new(),
                        tokens: None,
                        wrote: Vec::new(),
                        pulse: Default::default(),
                    })
                })
                .collect();
            crate::ports::ChatRuns { runs, plan: None }
        }
        async fn stop_chat_work(&self, _session_id: &str, key: &str) -> bool {
            let mut work = self.work.lock().unwrap();
            work.retain(|item| item.key != key);
            true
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
            String::new()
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

    #[derive(Default)]
    struct Said(std::sync::Mutex<Vec<String>>);

    #[async_trait]
    impl TurnSurface for Said {
        fn platform(&self) -> &'static str {
            "test"
        }
        async fn say(&self, text: &str) -> anyhow::Result<Vec<String>> {
            self.0.lock().unwrap().push(text.to_string());
            Ok(Vec::new())
        }
        fn show_working(&self, _: CancellationToken, _: Arc<AtomicU64>, _: u64) {}
    }

    fn owner_turn(text: &str, key: &str) -> Turn {
        Turn {
            session_id: "test:mid-run".into(),
            text: text.into(),
            attachments: Vec::new(),
            user_role: UserRole::Owner,
            channel_ctx: ChannelContext::private("test"),
            dedup_key: Some(key.into()),
            ingress_timing: None,
        }
    }

    /// Messages a restart left waiting come back on the queue with nothing
    /// running to drain them: each runs as its own turn, in order, with
    /// the role it was sent with.
    #[tokio::test]
    async fn messages_a_restart_left_waiting_run_in_order() {
        let agent = Arc::new(ScriptedAgent {
            release: tokio::sync::Notify::new(),
            reading: std::sync::Mutex::new(None),
            work: std::sync::Mutex::new(Vec::new()),
            recorded: Default::default(),
            turns: Default::default(),
        });
        let registry = Arc::new(TaskRegistry::new(10));
        let runner = TurnRunner::new(TurnDeps {
            agent: agent.clone(),
            session_map: Arc::default(),
            sessions: Arc::new(NoSessions),
            task_registry: registry.clone(),
            watchdog_stale_threshold_secs: 0,
            watch: TurnWatch::default(),
        });
        let session = "test:restored";
        let waiting = |text: &str| {
            crate::tasks::QueuedMessage::new(
                text,
                UserRole::Owner,
                ChannelContext::private("test"),
                Vec::new(),
            )
            .placed_for_later()
        };
        let snapshot: crate::tasks::QueueSnapshot = [(
            session.to_string(),
            vec![waiting("first"), waiting("second")],
        )]
        .into();
        assert_eq!(registry.restore_queues(snapshot).await, vec![session]);

        let surface = Arc::new(Said::default());
        let run = tokio::spawn(runner.clone().run_restored(surface, session));
        for expected in 1..=2 {
            for _ in 0..400 {
                if agent.turns.lock().unwrap().len() == expected {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            agent.release.notify_one();
        }
        run.await.unwrap();
        assert_eq!(agent.turns.lock().unwrap().as_slice(), ["first", "second"]);
        assert_eq!(registry.queue_len(session).await, 0);
    }

    /// A question about the running work is answered at once from its live
    /// state and never reaches the run; a change joins the run; anything
    /// else waits for its own turn.
    #[tokio::test]
    async fn a_mid_run_message_is_answered_joined_or_kept_by_its_reading() {
        let agent = Arc::new(ScriptedAgent {
            release: tokio::sync::Notify::new(),
            reading: std::sync::Mutex::new(None),
            work: std::sync::Mutex::new(Vec::new()),
            recorded: Default::default(),
            turns: Default::default(),
        });
        let registry = Arc::new(TaskRegistry::new(10));
        let runner = TurnRunner::new(TurnDeps {
            agent: agent.clone(),
            session_map: Arc::default(),
            sessions: Arc::new(NoSessions),
            task_registry: registry.clone(),
            watchdog_stale_threshold_secs: 0,
            watch: TurnWatch::default(),
        });
        let surface = Arc::new(Said::default());
        let session = "test:mid-run";
        runner
            .submit(surface.clone(), owner_turn("Set up two demo sites", "m1"))
            .await;
        for _ in 0..200 {
            if registry.has_running_task(session).await
                && runner.running_work(session).await.last_step.is_some()
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let set = |reading: Option<MidRunReading>| *agent.reading.lock().unwrap() = reading;
        let last = |surface: &Said| {
            surface
                .0
                .lock()
                .unwrap()
                .last()
                .cloned()
                .unwrap_or_default()
        };

        // A question: the typed state itself is the reply.
        set(Some(MidRunReading {
            intent: MidRunIntent::AboutRunningWork,
            stop: Vec::new(),
            also_asks: false,
        }));
        runner
            .submit(surface.clone(), owner_turn("How is it going so far?", "m2"))
            .await;
        let reply = last(&surface);
        assert!(
            reply.starts_with("Still working on \"Set up two demo sites\""),
            "{reply}"
        );
        assert!(reply.contains("Latest step: Running a command"), "{reply}");
        // Worded differently, it gets the same typed state.
        runner
            .submit(
                surface.clone(),
                owner_turn("Send me the screenshots now.", "m3"),
            )
            .await;
        let reply = last(&surface);
        assert!(
            reply.starts_with("Still working on \"Set up two demo sites\""),
            "{reply}"
        );
        assert_eq!(registry.queue_len(session).await, 0);

        // Something else: queued for its own turn, not taken into the run.
        set(Some(MidRunReading {
            intent: MidRunIntent::Unrelated,
            stop: Vec::new(),
            also_asks: false,
        }));
        runner
            .submit(
                surface.clone(),
                owner_turn("What is the capital of Peru?", "m4"),
            )
            .await;
        assert_eq!(
            last(&surface),
            crate::presentation::queued_message_notice(true)
        );
        let ctx = ChannelContext::private("test");
        assert!(
            registry
                .take_steering_messages(session, UserRole::Owner, &ctx)
                .await
                .is_empty()
        );
        registry.clear_queue(session).await;

        // A change to the work (or no reading at all): it joins the run.
        // With no reading (the model call failed) the owner also sees where
        // the work stands, so a question is answered either way.
        for (reading, key) in [
            (
                Some(MidRunReading {
                    intent: MidRunIntent::ChangesWork,
                    stop: Vec::new(),
                    also_asks: false,
                }),
                "m5",
            ),
            (None, "m6"),
        ] {
            let unread = reading.is_none();
            set(reading);
            runner
                .submit(surface.clone(), owner_turn("how's it going?", key))
                .await;
            let notice = last(&surface);
            assert!(
                notice.starts_with(&crate::presentation::queued_message_notice(false)),
                "{notice}"
            );
            assert_eq!(
                notice.contains("Still working on \"Set up two demo sites\""),
                unread,
                "{notice}"
            );
            assert_eq!(
                notice.contains("Latest step: Running a command"),
                unread,
                "{notice}"
            );
            let taken = registry
                .take_steering_messages(session, UserRole::Owner, &ctx)
                .await;
            assert_eq!(taken.len(), 1);
        }

        // The owner's own placement wins over any reading: even a message
        // read as a question goes where the owner put it.
        // The app lists a placed message under "Waiting to send": no "Got
        // it" line is said for it.
        set(Some(MidRunReading {
            intent: MidRunIntent::AboutRunningWork,
            stop: Vec::new(),
            also_asks: false,
        }));
        let said_before = surface.0.lock().unwrap().len();
        runner
            .submit_placed(
                surface.clone(),
                owner_turn("How is it going so far?", "m7"),
                Some(MidRunPlacement::Queue),
            )
            .await;
        assert_eq!(surface.0.lock().unwrap().len(), said_before);
        assert!(
            registry
                .take_steering_messages(session, UserRole::Owner, &ctx)
                .await
                .is_empty()
        );
        assert_eq!(registry.queue_len(session).await, 1);
        registry.clear_queue(session).await;
        runner
            .submit_placed(
                surface.clone(),
                owner_turn("Use the staging server instead", "m8"),
                Some(MidRunPlacement::Steer),
            )
            .await;
        assert_eq!(surface.0.lock().unwrap().len(), said_before);
        let taken = registry
            .take_steering_messages(session, UserRole::Owner, &ctx)
            .await;
        assert_eq!(taken.len(), 1);

        // A placed message runs as its own turn once the work ends with no
        // "Now on" line: the app shows the message itself.
        runner
            .submit_placed(
                surface.clone(),
                owner_turn("Then list the files", "m9"),
                Some(MidRunPlacement::Queue),
            )
            .await;
        agent.release.notify_one();
        for _ in 0..200 {
            if agent
                .turns
                .lock()
                .unwrap()
                .iter()
                .any(|t| t == "Then list the files")
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert!(
            agent
                .turns
                .lock()
                .unwrap()
                .iter()
                .any(|t| t == "Then list the files"),
            "the placed message ran as a turn"
        );
        assert!(
            !surface
                .0
                .lock()
                .unwrap()
                .iter()
                .any(|said| said.starts_with("▶️ Now on")),
            "{:?}",
            surface.0.lock().unwrap()
        );
        agent.release.notify_one();
    }

    /// A turn that reports `updates`, starts work that outlives it (it
    /// waits on [`TurnOver`], then notes its end in the chat's log) and
    /// replies `reply`.
    struct CardAgent {
        updates: Vec<StatusUpdate>,
        reply: &'static str,
        disposition: aidaemon_events::AssistantResponseDisposition,
        log: Arc<std::sync::Mutex<Vec<String>>>,
    }

    #[async_trait]
    impl crate::ports::AgentIngress for CardAgent {
        async fn handle_inbound_message(
            &self,
            request: InboundMessageRequest,
        ) -> anyhow::Result<AgentResponseEnvelope> {
            if let Some(turn) = TurnOver::current() {
                let log = self.log.clone();
                tokio::spawn(async move {
                    turn.wait().await;
                    log.lock().unwrap().push("background work ended".into());
                });
            }
            if let Some(status) = request.status_tx.as_ref() {
                for update in &self.updates {
                    let _ = status.send(update.clone()).await;
                }
            }
            Ok(AgentResponseEnvelope {
                response_id: "r".into(),
                task_id: "t".into(),
                turn_id: None,
                text: self.reply.into(),
                referenced_receipts: Vec::new(),
                disposition: self.disposition,
                model: None,
            })
        }
    }

    #[async_trait]
    impl ChannelAgentRuntime for CardAgent {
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
            String::new()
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

    /// A chat that keeps a card (as Telegram does): every message, card
    /// change and hand-off lands in one log, in order.
    struct CardChat {
        log: Arc<std::sync::Mutex<Vec<String>>>,
    }

    #[async_trait]
    impl crate::live_status::SurfaceSink for CardChat {
        async fn create(&self, text: &str) -> anyhow::Result<Option<String>> {
            self.log.lock().unwrap().push(format!("card:{text}"));
            Ok(Some("card-1".into()))
        }
        async fn edit(&self, _: &str, text: &str) -> anyhow::Result<bool> {
            self.log.lock().unwrap().push(format!("card:{text}"));
            Ok(true)
        }
        async fn delete(&self, _: &str) -> anyhow::Result<bool> {
            self.log.lock().unwrap().push("card deleted".into());
            Ok(true)
        }
    }

    struct CardSurface(Arc<CardChat>);

    #[async_trait]
    impl TurnSurface for CardSurface {
        fn platform(&self) -> &'static str {
            "test"
        }
        async fn say(&self, text: &str) -> anyhow::Result<Vec<String>> {
            self.0.log.lock().unwrap().push(format!("say:{text}"));
            Ok(vec!["reply-1".into()])
        }
        fn show_working(&self, _: CancellationToken, _: Arc<AtomicU64>, _: u64) {}
        fn card_sink(&self) -> Option<Arc<dyn crate::live_status::SurfaceSink>> {
            Some(self.0.clone())
        }
        async fn card_kept(&self, id: &str) {
            self.0.log.lock().unwrap().push(format!("card kept {id}"));
        }
    }

    /// Run one turn of `agent` on a chat that keeps a card; the chat's log.
    async fn run_card_turn(
        updates: Vec<StatusUpdate>,
        reply: &'static str,
        disposition: aidaemon_events::AssistantResponseDisposition,
    ) -> Vec<String> {
        let log = Arc::new(std::sync::Mutex::new(Vec::new()));
        let agent = Arc::new(CardAgent {
            updates,
            reply,
            disposition,
            log: log.clone(),
        });
        let runner = TurnRunner::new(TurnDeps {
            agent,
            session_map: Arc::default(),
            sessions: Arc::new(NoSessions),
            task_registry: Arc::new(TaskRegistry::new(10)),
            watchdog_stale_threshold_secs: 0,
            watch: TurnWatch::default(),
        });
        let surface = Arc::new(CardSurface(Arc::new(CardChat { log: log.clone() })));
        runner
            .run(surface, owner_turn("Count both files", "m1"))
            .await;
        for _ in 0..200 {
            if log
                .lock()
                .unwrap()
                .iter()
                .any(|e| e == "background work ended")
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        log.lock().unwrap().clone()
    }

    fn helper(label: &str, phase: aidaemon_core::card::RunPhase) -> StatusUpdate {
        StatusUpdate::Helper(aidaemon_core::card::HelperView {
            run: None,
            phase,
            ..aidaemon_core::card::HelperView::running(label, false, None)
        })
    }

    /// The runner's path: the same card state ends the same way as the
    /// card's own rule says. Two helpers ran side by side, so the card is
    /// kept and settled after the reply (live 2026-11-13: deleted at turn
    /// end with no final header); a single step collapses.
    #[tokio::test]
    async fn the_runner_ends_each_card_by_its_typed_state() {
        use aidaemon_core::card::{ActivityKind, RunPhase};
        let log = run_card_turn(
            vec![
                StatusUpdate::tool_start("spawn", "", ActivityKind::Delegate),
                helper("Count lines", RunPhase::Running),
                helper("Count words", RunPhase::Running),
                helper("Count lines", RunPhase::Succeeded),
                helper("Count words", RunPhase::Succeeded),
            ],
            "Lines: 12. Words: 80.",
            Default::default(),
        )
        .await;
        // The card already reads settled once both helpers ended (the turn
        // waiting on them is no step of its own), and it is kept after the
        // reply, never deleted.
        let reply = log.iter().position(|e| e == "say:Lines: 12. Words: 80.");
        let settled = log.iter().rposition(|e| {
            e == "card:✅ A helper finished: Count lines\n\n✅ A helper finished: Count words"
        });
        let kept = log.iter().position(|e| e == "card kept card-1");
        assert!(
            settled.is_some() && reply.is_some() && kept > reply,
            "{log:#?}"
        );
        assert!(!log.contains(&"card deleted".to_string()), "{log:#?}");

        let log = run_card_turn(
            vec![StatusUpdate::tool_start("read", "", ActivityKind::Read)],
            "It says hello.",
            Default::default(),
        )
        .await;
        let reply = log.iter().position(|e| e == "say:It says hello.");
        let deleted = log.iter().position(|e| e == "card deleted");
        assert!(reply.is_some() && deleted > reply, "{log:#?}");
        assert!(!log.iter().any(|e| e.starts_with("card kept")), "{log:#?}");
    }

    /// A background handoff with a run on its card keeps the card: the ack
    /// goes out as its own message, before anything the background work does
    /// when it ends. One with nothing kept is removed after the ack: the
    /// card never becomes a message of its own.
    #[tokio::test]
    async fn a_handoffs_ack_comes_before_the_work_ends() {
        use aidaemon_core::card::HelperView;
        use aidaemon_events::AssistantResponseDisposition::BackgroundHandoff;
        let log = run_card_turn(
            vec![StatusUpdate::Helper(HelperView::running(
                "Slow count",
                true,
                None,
            ))],
            "Started in the background: Slow count.",
            BackgroundHandoff,
        )
        .await;
        let ack = log
            .iter()
            .position(|e| e == "say:Started in the background: Slow count.");
        let kept = log.iter().position(|e| e == "card kept card-1");
        let ended = log.iter().position(|e| e == "background work ended");
        assert!(ack.is_some() && kept > ack && ended > kept, "{log:#?}");
        assert!(
            !log.iter().any(|e| e.starts_with("card became")),
            "{log:#?}"
        );

        let log = run_card_turn(
            vec![StatusUpdate::step_handed_off(
                "running the installer",
                aidaemon_core::card::ActivityKind::Run,
            )],
            "Started the install in the background.",
            BackgroundHandoff,
        )
        .await;
        let ack = log
            .iter()
            .position(|e| e == "say:Started the install in the background.");
        let deleted = log.iter().position(|e| e == "card deleted");
        let ended = log.iter().position(|e| e == "background work ended");
        assert!(
            ack.is_some() && deleted > ack && ended > deleted,
            "{log:#?}"
        );
        assert!(
            !log.contains(&"card:Started the install in the background.".to_string()),
            "{log:#?}"
        );
    }

    #[test]
    fn cancel_words_are_whole_messages() {
        assert!(is_cancel_word("Stop"));
        assert!(is_cancel_word(" cancel "));
        assert!(!is_cancel_word("stop the server"));
        assert!(!is_cancel_word("don't stop"));
    }

    /// Two background commands started by one request: a bare stop word
    /// stops both and names each, read back as gone; with nothing left it
    /// says so. A stop request read in plain words between runs takes the
    /// same path.
    #[tokio::test]
    async fn a_bare_stop_stops_every_job_of_one_request_and_names_them() {
        let agent = Arc::new(ScriptedAgent {
            release: tokio::sync::Notify::new(),
            reading: std::sync::Mutex::new(None),
            work: std::sync::Mutex::new(two_counting_jobs()),
            recorded: Default::default(),
            turns: Default::default(),
        });
        let registry = Arc::new(TaskRegistry::new(10));
        let runner = TurnRunner::new(TurnDeps {
            agent: agent.clone(),
            session_map: Arc::default(),
            sessions: Arc::new(NoSessions),
            task_registry: registry.clone(),
            watchdog_stale_threshold_secs: 0,
            watch: TurnWatch::default(),
        });
        let surface = Arc::new(Said::default());
        runner
            .submit(surface.clone(), owner_turn("stop", "s1"))
            .await;
        let reply = surface.0.lock().unwrap().last().cloned().unwrap();
        assert_eq!(
            reply,
            "⏹️ Stopped:\n• Sub-agent: Counting agent A\n• Background command: count to 300"
        );
        assert!(agent.work.lock().unwrap().is_empty());
        runner
            .submit(surface.clone(), owner_turn("stop", "s2"))
            .await;
        assert_eq!(
            surface.0.lock().unwrap().last().cloned().unwrap(),
            "Nothing is running in this chat right now."
        );

        // "Stop both counting agents now", read as a stop request: no turn
        // starts, and the same read-back stop runs.
        *agent.work.lock().unwrap() = two_counting_jobs();
        *agent.reading.lock().unwrap() = Some(MidRunReading {
            intent: MidRunIntent::StopsWork,
            stop: Vec::new(),
            also_asks: false,
        });
        runner
            .submit(
                surface.clone(),
                owner_turn("Stop both counting agents now.", "s3"),
            )
            .await;
        assert!(!registry.has_running_task("test:mid-run").await);
        let reply = surface.0.lock().unwrap().last().cloned().unwrap();
        assert!(reply.contains("• Sub-agent: Counting agent A"), "{reply}");
        assert!(
            reply.contains("• Background command: count to 300"),
            "{reply}"
        );
        assert!(agent.work.lock().unwrap().is_empty());
    }

    /// Live 2026-11-21: "stop it and delete it, I don't need it" sent while
    /// a background job ran stopped the job, but the message never reached
    /// the chat's history and the delete was dropped. A plain stop is kept
    /// as an exchange; a stop that asks for more stops the work and runs
    /// the message as a turn.
    #[tokio::test]
    async fn a_stop_is_kept_in_history_and_what_else_it_asks_runs_as_a_turn() {
        let agent = Arc::new(ScriptedAgent {
            release: tokio::sync::Notify::new(),
            reading: std::sync::Mutex::new(Some(MidRunReading {
                intent: MidRunIntent::StopsWork,
                stop: Vec::new(),
                also_asks: false,
            })),
            work: std::sync::Mutex::new(two_counting_jobs()),
            recorded: Default::default(),
            turns: Default::default(),
        });
        let runner = TurnRunner::new(TurnDeps {
            agent: agent.clone(),
            session_map: Arc::default(),
            sessions: Arc::new(NoSessions),
            task_registry: Arc::new(TaskRegistry::new(10)),
            watchdog_stale_threshold_secs: 0,
            watch: TurnWatch::default(),
        });
        let surface = Arc::new(Said::default());
        runner
            .submit(surface.clone(), owner_turn("Stop the counting jobs.", "k1"))
            .await;
        let recorded = agent.recorded.lock().unwrap().clone();
        assert_eq!(recorded.len(), 1, "{recorded:?}");
        assert_eq!(recorded[0].0, "Stop the counting jobs.");
        assert!(recorded[0].1.starts_with("⏹️ Stopped:"), "{recorded:?}");
        assert!(agent.turns.lock().unwrap().is_empty());

        *agent.work.lock().unwrap() = two_counting_jobs();
        *agent.reading.lock().unwrap() = Some(MidRunReading {
            intent: MidRunIntent::StopsWork,
            stop: Vec::new(),
            also_asks: true,
        });
        agent.release.notify_one();
        runner
            .submit(
                surface.clone(),
                owner_turn("Stop it and delete what it made.", "k2"),
            )
            .await;
        assert!(agent.work.lock().unwrap().is_empty());
        assert_eq!(agent.recorded.lock().unwrap().len(), 1);
        // The turn runs on its own task.
        for _ in 0..200 {
            if !agent.turns.lock().unwrap().is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(
            agent.turns.lock().unwrap().as_slice(),
            ["Stop it and delete what it made."]
        );
    }

    /// Only helpers and background commands run, no turn (live 2026-11-13:
    /// "how's it going?" became a turn that said "Still working on
    /// \"how's it going?\" (1s so far)"). A question about them is answered
    /// from their typed state, each helper with the step it last reported
    /// (a step from after the turn that started it ended) and the time
    /// `/tasks` shows; no turn starts. Anything else still runs as a turn.
    #[tokio::test]
    async fn a_status_question_between_runs_gets_the_typed_status() {
        let agent = Arc::new(ScriptedAgent {
            release: tokio::sync::Notify::new(),
            reading: std::sync::Mutex::new(Some(MidRunReading {
                intent: MidRunIntent::AboutRunningWork,
                stop: Vec::new(),
                also_asks: false,
            })),
            work: std::sync::Mutex::new(two_counting_jobs()),
            recorded: Default::default(),
            turns: Default::default(),
        });
        let registry = Arc::new(TaskRegistry::new(10));
        let runner = TurnRunner::new(TurnDeps {
            agent: agent.clone(),
            session_map: Arc::default(),
            sessions: Arc::new(NoSessions),
            task_registry: registry.clone(),
            watchdog_stale_threshold_secs: 0,
            watch: TurnWatch::default(),
        });
        let session = "test:mid-run";
        // The turn that started the helper has ended; the helper runs on,
        // its record says how.
        let surface = Arc::new(Said::default());
        runner
            .submit(surface.clone(), owner_turn("how's it going?", "b1"))
            .await;
        assert!(!registry.has_running_task(session).await);
        let reply = surface.0.lock().unwrap().last().cloned().unwrap();
        assert!(reply.starts_with("Working in the background:"), "{reply}");
        assert!(
            reply.contains("\n• Counting agent A: Running a command (1m so far)"),
            "{reply}"
        );
        assert!(
            reply.contains("\n• Background command: count to 300 (50s so far)"),
            "{reply}"
        );
        assert!(!reply.contains("how's it going"), "{reply}");

        // A new request is not a status question: it runs as a turn.
        *agent.reading.lock().unwrap() = Some(MidRunReading {
            intent: MidRunIntent::Unrelated,
            stop: Vec::new(),
            also_asks: false,
        });
        runner
            .submit(
                surface.clone(),
                owner_turn("What is the capital of Peru?", "b2"),
            )
            .await;
        for _ in 0..200 {
            if registry.has_running_task(session).await {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert!(registry.has_running_task(session).await);
        agent.release.notify_one();
    }

    /// A pasted sign-in address is answered by the sign-in alone: no turn
    /// reads it and history does not keep it (it carries a one-time code).
    #[tokio::test]
    async fn a_pasted_sign_in_address_finishes_without_a_turn() {
        let agent = Arc::new(ScriptedAgent {
            release: tokio::sync::Notify::new(),
            reading: std::sync::Mutex::new(None),
            work: Default::default(),
            recorded: Default::default(),
            turns: Default::default(),
        });
        let registry = Arc::new(TaskRegistry::new(10));
        let runner = TurnRunner::new(TurnDeps {
            agent: agent.clone(),
            session_map: Arc::default(),
            sessions: Arc::new(NoSessions),
            task_registry: registry.clone(),
            watchdog_stale_threshold_secs: 0,
            watch: TurnWatch::default(),
        });
        let surface = Arc::new(Said::default());
        runner
            .submit(surface.clone(), owner_turn(PASTED_SIGN_IN, "p1"))
            .await;

        assert_eq!(*surface.0.lock().unwrap(), vec!["Connected.".to_string()]);
        assert!(agent.turns.lock().unwrap().is_empty());
        assert!(agent.recorded.lock().unwrap().is_empty());
        assert!(
            !registry
                .has_running_task(&owner_turn("", "").session_id)
                .await
        );
    }

    /// Work from two requests: a bare stop lists it to pick from and stops
    /// nothing; a number stops just that one.
    #[tokio::test]
    async fn a_bare_stop_over_two_requests_asks_which() {
        let mut work = two_counting_jobs();
        work[1].request = Some("req-2".into());
        let agent = Arc::new(ScriptedAgent {
            release: tokio::sync::Notify::new(),
            reading: std::sync::Mutex::new(None),
            work: std::sync::Mutex::new(work),
            recorded: Default::default(),
            turns: Default::default(),
        });
        let registry = TaskRegistry::new(10);
        let reply =
            crate::stop::stop(&registry, agent.as_ref(), "test:mid-run", StopRequest::Bare).await;
        assert!(
            reply.starts_with("Work from more than one request is running:"),
            "{reply}"
        );
        assert!(reply.contains("/cancel all"), "{reply}");
        assert_eq!(agent.work.lock().unwrap().len(), 2);
        let list = crate::stop::running_work(&registry, agent.as_ref(), "test:mid-run").await;
        let job = list.entries[1].number;
        let reply = crate::stop::stop(
            &registry,
            agent.as_ref(),
            "test:mid-run",
            StopRequest::Numbers(vec![job]),
        )
        .await;
        assert_eq!(reply, "⏹️ Stopped:\n• Background command: count to 300");
        assert_eq!(agent.work.lock().unwrap().len(), 1);
    }

    /// `/clear` and `/wipe` stop the chat's sub-agents and background
    /// commands through the same read-back stop.
    #[tokio::test]
    async fn clearing_stops_every_sub_agent_and_command() {
        let agent = Arc::new(ScriptedAgent {
            release: tokio::sync::Notify::new(),
            reading: std::sync::Mutex::new(None),
            work: std::sync::Mutex::new(two_counting_jobs()),
            recorded: Default::default(),
            turns: Default::default(),
        });
        let registry = TaskRegistry::new(10);
        let stopped =
            crate::stop::stop_background_work(&registry, agent.as_ref(), "test:mid-run").await;
        assert_eq!(stopped.len(), 2);
        // `/clear` names what stopped, as `/cancel` does.
        let named = crate::stop::stopped_list(&stopped);
        assert!(named.starts_with("⏹️ Stopped:\n• "), "{named}");
        for title in &stopped {
            assert!(named.contains(title.as_str()), "{named}");
        }
        assert!(agent.work.lock().unwrap().is_empty());
    }

    /// `/tasks` gives each helper's latest step beside its title, as the
    /// status reply does (live 2026-11-13: "#2 Sub-agent: WordPress Install
    /// (29s so far)" with nothing about what it was doing).
    #[tokio::test]
    async fn tasks_lists_a_helpers_latest_step() {
        let mut work = two_counting_jobs();
        work[0].step = Some(aidaemon_core::card::Step::Output { lines: 14 });
        let agent = ScriptedAgent {
            release: tokio::sync::Notify::new(),
            reading: std::sync::Mutex::new(None),
            work: std::sync::Mutex::new(work),
            recorded: Default::default(),
            turns: Default::default(),
        };
        let registry = TaskRegistry::new(10);
        let running = crate::stop::running_work(&registry, &agent, "s1").await;
        let tasks = crate::slash::render_tasks(&running, &[], chrono::Utc::now(), None);
        assert!(
            tasks.contains(
                "Sub-agent: Counting agent A – Running a command · 14 lines of output so far ("
            ),
            "{tasks}"
        );
        assert!(
            tasks.contains("Background command: count to 300 ("),
            "{tasks}"
        );
    }

    fn two_counting_jobs() -> Vec<crate::ports::ChatWork> {
        let now = chrono::Utc::now();
        vec![
            crate::ports::ChatWork {
                key: "agent:1".into(),
                kind: crate::ports::ChatWorkKind::SubAgent,
                title: "Sub-agent: Counting agent A".into(),
                started_at: now - chrono::Duration::seconds(60),
                request: Some("req-1".into()),
                step: None,
                run: Some("helper:a".into()),
            },
            crate::ports::ChatWork {
                key: "job:0:4242".into(),
                kind: crate::ports::ChatWorkKind::BackgroundJob,
                title: "Background command: count to 300".into(),
                started_at: now - chrono::Duration::seconds(50),
                request: Some("req-1".into()),
                step: None,
                run: None,
            },
        ]
    }
}

#[cfg(test)]
mod command_output_card_tests {
    use super::status_text;
    use aidaemon_tools::status::StatusUpdate;

    /// A chat's card never carries what a command printed: only the owner's
    /// own app reads the tail (it can hold a credential the redaction
    /// missed, and a card can be in a group).
    #[test]
    fn a_card_never_shows_a_commands_output() {
        let update = StatusUpdate::CommandOutput {
            name: "terminal".into(),
            lines: 3,
            tail: Some("SYNTHETIC-OUTPUT-LINE".into()),
        };
        let shown = status_text(&update).unwrap_or_default();
        assert!(!shown.contains("SYNTHETIC-OUTPUT-LINE"), "{shown}");
    }
}

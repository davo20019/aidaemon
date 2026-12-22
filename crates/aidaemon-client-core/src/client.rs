//! The whole client, with no rendering: the reducer's [`State`], the
//! connection as the owner should see it, the commands waiting for the
//! link, and everything the client keeps between frames that is not a
//! screen's own business: the reads it asked the daemon for and their
//! answers (matched by request id), each turn's activity, which
//! conversations wrote code, what is unread, what is stopping, files
//! uploading with a draft, settings changes in flight.
//!
//! A UI holds one [`Client`], calls its methods for what the owner does,
//! hands it the link's [`Update`]s with a [`Context`] (the few facts only
//! the screen knows: what is selected, whether the owner is looking), sends
//! what [`Client::take_outgoing`] returns, and acts on the [`Effect`]s it
//! gets back. Nothing here knows how anything is drawn.

use std::collections::{BTreeMap, BTreeSet};

use aidaemon_client_protocol::{
    AgentMode, AgentModelOption, AgentSignIn, Approval, ApprovalDecision, AttachmentRef,
    AutomationChange, AutomationNotify, AutomationSummary, CodingAgent, Command, CommandResult,
    Effort, ErrorCode, Event, FolderListing, LiveTurnState, MemoryItem, MidRun, ModelChoice,
    ModelOptions, PermissionLevel, ProjectDir, ProjectFile, ProjectSummary, QueuedMessage,
    SearchHit, SecretText, ServerFrame, SessionChanges, SessionModel, Settings, SettingsChange,
    SettingsOutcome, SetupAction, SetupStep, SlashCommand, StreamAccept, SurfaceController,
    SurfaceInfo, SurfaceMode, SurfaceTransport, SystemStatus, TaskSummary, TurnState, TurnStatus,
};

use crate::surfaces::LiveView;

use crate::machine::{DropKind, Update, request_id};
use crate::state::{Line, State, ViewRequest};

/// The connection to the daemon, as the owner should see it.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum Connection {
    #[default]
    Connecting,
    Online,
    /// This device has no key the daemon knows: pair it first.
    NeedsPairing,
    /// No daemon to sign in to yet (no local token, no paired one): run one
    /// here, or connect to one elsewhere.
    NoDaemon,
    Offline {
        kind: DropKind,
        reason: String,
        /// When the link tries again, in ms since the epoch.
        retry_at_ms: u64,
        /// When a working connection was lost, through every failed try
        /// since; `None` when it never came up.
        since_ms: Option<u64>,
    },
}

/// A drop this short is not news: a daemon restart or a phone waking a
/// page is back by then.
pub const QUIET_DROP_MS: u64 = 5_000;
/// After this long, a drop is an outage worth alarm.
pub const LONG_DROP_MS: u64 = 30_000;
/// After this long unreachable, a paired app offers to pair again: the
/// daemon may have moved where its saved address no longer finds it.
pub const STRANDED_MS: u64 = 120_000;

/// The connection as the owner should feel it at a moment: a short drop
/// reads as still connected, a longer one as reconnecting, and only a
/// long one (or a refusal) as down.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Felt {
    Online,
    Connecting,
    NeedsPairing,
    NoDaemon,
    Reconnecting,
    Down { kind: DropKind, reason: String },
}

impl Connection {
    /// How this reads at `now_ms`.
    pub fn felt(&self, now_ms: u64) -> Felt {
        match self {
            Connection::Online => Felt::Online,
            Connection::Connecting => Felt::Connecting,
            Connection::NeedsPairing => Felt::NeedsPairing,
            Connection::NoDaemon => Felt::NoDaemon,
            Connection::Offline {
                kind,
                reason,
                since_ms,
                ..
            } => {
                let down_for = since_ms.map_or(u64::MAX, |since| now_ms.saturating_sub(since));
                let refused = matches!(kind, DropKind::Unauthorized | DropKind::VersionUnsupported);
                if refused || down_for >= LONG_DROP_MS {
                    Felt::Down {
                        kind: *kind,
                        reason: reason.clone(),
                    }
                } else if down_for >= QUIET_DROP_MS {
                    Felt::Reconnecting
                } else {
                    Felt::Online
                }
            }
        }
    }

    /// Whether a paired app should offer to pair again: the daemon
    /// refused this app's key, or has not been reached for
    /// [`STRANDED_MS`] (or since the app started), so it may have moved
    /// where the saved address no longer finds it (another relay, another
    /// computer) and only a new pairing link from it brings the app back.
    /// A daemon that needs a newer app is not helped by pairing.
    pub fn may_pair_again(&self, now_ms: u64) -> bool {
        match self {
            Connection::Offline { kind, since_ms, .. } => match kind {
                DropKind::Unauthorized => true,
                DropKind::VersionUnsupported => false,
                DropKind::DaemonNotRunning | DropKind::Dropped => {
                    since_ms.map_or(u64::MAX, |since| now_ms.saturating_sub(since)) >= STRANDED_MS
                }
            },
            _ => false,
        }
    }

    /// Whether the connection is down, however briefly.
    pub fn is_offline(&self) -> bool {
        matches!(self, Connection::Offline { .. })
    }
}

/// The protocol minor that added `get_settings`.
const GET_SETTINGS_MINOR: u16 = 4;

/// The protocol minor that added `edit_queued`'s `now`. An older daemon
/// ignores the field and would take the message out, so it is never sent
/// to one.
const SEND_QUEUED_NOW_MINOR: u16 = 41;
/// The protocol minor that deletes conversations.
const DELETE_SESSION_MINOR: u16 = 59;
/// The protocol minor that lists and makes the daemon's folders.
const FOLDERS_MINOR: u16 = 93;
/// The protocol minor from which a sign-in step's answer goes only to the
/// device that took it (no `settings_updated` to every client).
const OWN_SIGN_IN_ANSWER_MINOR: u16 = 60;
/// The protocol minor that adds inline memory editing, archiving, and restore.
const MEMORY_LIFECYCLE_MINOR: u16 = 61;
/// Memory triage (merge duplicates, dismiss overlap, confirm inferred) arrived in protocol 1.74.
const MEMORY_TRIAGE_MINOR: u16 = 74;
/// The protocol minor that adds teams of coding agents and `get_board`.
const TEAMS_MINOR: u16 = 73;
/// The protocol minor that adds in-app Google Workspace connect/cancel/disconnect
/// from Settings without CLI keychain commands or chat prompts.
const GOOGLE_WORKSPACE_CONNECT_MINOR: u16 = 86;
/// Protocol minor from which a waiting Google Workspace sign-in finishes
/// from its pasted callback address.
const GOOGLE_SIGN_IN_PASTE_MINOR: u16 = 88;

/// Something read from the daemon, as last asked.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum Read<T> {
    #[default]
    NotYet,
    Loading,
    Ready(T),
    Failed(String),
}

impl<T> Read<T> {
    pub fn is_ready(&self) -> bool {
        matches!(self, Read::Ready(_))
    }

    pub fn ready(&self) -> Option<&T> {
        match self {
            Read::Ready(value) => Some(value),
            _ => None,
        }
    }
}

/// The System page's data, as last read, and when.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum SystemRead {
    #[default]
    NotYet,
    Loading,
    Ready {
        status: Box<SystemStatus>,
        at_ms: u64,
    },
    Failed(String),
}

/// A search of every conversation, as last asked.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum SearchRead {
    #[default]
    Idle,
    Loading(String),
    Ready {
        query: String,
        hits: Vec<SearchHit>,
    },
    Failed(String),
}

/// One thing a turn did, in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Activity {
    pub id: u64,
    pub kind: ActivityKind,
    pub title: String,
    pub detail: String,
    pub at_ms: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActivityKind {
    Thinking,
    Tool,
    ToolDone,
    Output,
    Plan,
    Note,
}

/// A turn's activity, kept after it ends so it can still be read.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TurnLog {
    pub session_id: String,
    /// When this client saw it start.
    pub started_ms: u64,
    pub items: Vec<Activity>,
    pub done: bool,
}

/// Where a conversation came from: the app or a chat platform, and
/// whether others are in it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Source {
    All,
    App,
    Telegram,
    Slack,
    Discord,
    Chat,
    /// Conversations with other people in them, on any platform.
    Groups,
}

impl Source {
    pub fn label(self) -> &'static str {
        match self {
            Source::All => "All",
            Source::App => "App",
            Source::Telegram => "Telegram",
            Source::Slack => "Slack",
            Source::Discord => "Discord",
            Source::Chat => "Other chats",
            Source::Groups => "Groups",
        }
    }
}

/// A chat bot the daemon has conversations through.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bot {
    /// Its sessions' `channel`: `telegram:coding_bot`.
    pub channel: String,
    /// "Telegram · coding_bot".
    pub name: String,
    /// How many conversations it has.
    pub chats: usize,
    /// The project its direct-message chats go to.
    pub project: Option<String>,
}

/// Captured when the owner opens a picker, before any asynchronous work.
/// The main composer and each agent thread have independent drafts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DraftKey {
    Conversation(Option<String>),
    Thread { session: String, thread: String },
}

impl DraftKey {
    pub fn thread(run: &aidaemon_client_protocol::RunSummary) -> Self {
        Self::Thread {
            session: run.session_id.clone(),
            thread: run.thread.clone().unwrap_or_else(|| run.id.clone()),
        }
    }

    fn session(&self) -> Option<&str> {
        match self {
            Self::Conversation(session) => session.as_deref(),
            Self::Thread { session, .. } => Some(session),
        }
    }
}

/// A file attached to the message being written.
#[derive(Debug, Clone, PartialEq)]
pub struct DraftFile {
    pub draft: DraftKey,
    pub number: u64,
    pub name: String,
    pub state: DraftFileState,
    /// A copy of a sent picture the owner drew marks over: that picture's
    /// attachment id.
    pub marked_from: Option<String>,
}

/// A message refused because no model is connected, to put back in the
/// composer it was sent from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RefusedDraft {
    /// Where it was sent; `None`: a new conversation.
    pub session: Option<String>,
    pub text: String,
}

/// Where the ids of messages listed as sending to the waiting list start
/// ([`Client::queued_for`]): far above the daemon's own, which count up
/// from 1, so the two never meet.
const SENDING_QUEUED_IDS: u64 = 1 << 62;

/// Whether waiting message `id` is one this client is still sending: the
/// daemon has not listed it yet, so it cannot be edited, removed or sent
/// now.
pub fn is_sending_queued(id: u64) -> bool {
    id >= SENDING_QUEUED_IDS
}

/// A message sent while the work runs (to be read now or after), listed
/// under the waiting messages from the moment it is sent until the daemon's
/// own list, read once it accepted the message, takes its place.
#[derive(Debug, Clone)]
struct QueueSend {
    session: String,
    message: QueuedMessage,
    /// The daemon accepted it: the next list it gives for the session has
    /// it, or it was already read by the running work.
    accepted: bool,
}

/// A message the owner sent that the daemon has not shown back yet (its
/// turn's `UserMessage`): the conversation shows it at once, as sending,
/// so a send that takes seconds to start a turn never looks lost.
#[derive(Debug, Clone, PartialEq)]
pub struct Sending {
    /// The send's request id.
    pub request_id: String,
    pub text: String,
    pub attachments: Vec<AttachmentRef>,
    /// The agent thread (run) it was addressed to, if any: a conversation
    /// that folds its agents' threads away shows it there, not inline.
    pub thread: Option<String>,
    /// The daemon accepted it (`MessageAccepted`): it is on its way to a
    /// turn, no longer only in this client.
    pub accepted: bool,
}

impl Sending {
    /// Whether the daemon's user message `text` with `files` is this one,
    /// shown back: the same text and files, or (text the daemon rewrote
    /// around files) the same files.
    fn shown_as(&self, text: &str, files: &[AttachmentRef]) -> bool {
        Self::matches(&self.text, &self.attachments, text, files)
    }

    /// Whether a message sent as `sent` with `sent_files` is the daemon's
    /// `text` with `files` (see [`Sending::shown_as`]).
    fn matches(
        sent: &str,
        sent_files: &[AttachmentRef],
        text: &str,
        files: &[AttachmentRef],
    ) -> bool {
        let same_files = sent_files
            .iter()
            .map(|a| &a.id)
            .eq(files.iter().map(|a| &a.id));
        same_files && (sent.trim() == text.trim() || !sent_files.is_empty())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum DraftFileState {
    Uploading,
    Ready(AttachmentRef),
    Failed(String),
}

/// The largest file the gateway takes.
pub const MAX_FILE_BYTES: usize = 10 * 1024 * 1024;

/// Tools whose work can change files: the changes read again after one.
const CHANGING_TOOLS: [&str; 4] = ["edit_file", "write_file", "terminal", "cli_agent"];
/// Tools that write files themselves: the first in a turn shows the changes.
const WRITING_TOOLS: [&str; 2] = ["edit_file", "write_file"];

/// What only the screen knows, handed in with each update.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Context {
    /// The wall clock, ms since the epoch.
    pub now_ms: u64,
    /// The conversation on screen.
    pub selected: Option<String>,
    /// The owner is looking at the selected conversation now (its page is
    /// up and the app is in front): its replies are not unread.
    pub looking: bool,
    /// The changes of the selected conversation are on screen: a tool
    /// that can change files reads them again at once, else on next
    /// showing.
    pub changes_visible: bool,
    /// The Settings page is up: a settings change reads them again.
    pub settings_open: bool,
}

/// One who works in a Code conversation ([`Client::workers`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Worker {
    /// Its name as the owner reads it ("Claude Code", "AIDaemon").
    pub name: String,
    /// A coding agent's maker's mark (a provider id), when the daemon names
    /// one.
    pub mark: Option<String>,
    /// AIDaemon itself, working in the folder.
    pub aidaemon: bool,
}

/// What the UI should do after an update or a command.
#[derive(Debug, Clone, PartialEq)]
pub enum Effect {
    /// Tell the owner, briefly.
    Say(String),
    /// A message sent from a new conversation started it: show it (the
    /// new conversation's draft is spent).
    Started(String),
    /// The open conversation was erased: leave it.
    Gone(String),
    /// The greeting's conversation the setup asked to open.
    OpenGreeting(String),
    /// Show the changes of `session` (if it is on screen).
    OpenChanges(String),
    /// A project was made or saved.
    ProjectSaved(ProjectSummary),
    /// The agent asked for a view move.
    View(ViewRequest),
    /// A live view opened: connect to its frame socket (protocol 1.30).
    OpenLive {
        live_id: String,
        transport: SurfaceTransport,
    },
    /// The live view ended (closed here, or its surface went away): close
    /// its frame socket.
    CloseLive,
    /// A conversation's shell or a terminal opened (protocol 1.42): connect
    /// its terminal to the shell's socket. `session_id` is what it was
    /// opened as: the conversation, a terminal's id, or [`NEW_TERMINAL`].
    OpenShell {
        session_id: String,
        shell_id: String,
        transport: aidaemon_client_protocol::ShellTransport,
    },
}

/// What a terminal being started is opened as until the daemon names it
/// (protocol 1.64): its [`Effect::OpenShell`] and any refusal use it.
pub const NEW_TERMINAL: &str = "terminal:new";

/// The client, as [`crate::client`] describes it.
/// Who the composer addresses when the owner sends a message in a conversation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ComposerTarget {
    /// AIDaemon itself (using the conversation's model and effort).
    Aidaemon,
    /// One existing coding-agent session in this conversation, by its stable
    /// thread id (`Participant::thread`).
    Session { thread: String },
    /// Start a brand-new coding-agent session of this kind (its registry id,
    /// e.g. `"claude"`, `"codex"`, `"agy"`).
    NewAgent { agent: String },
    /// Hand this conversation to another coding agent (its registry id): the
    /// conversation, its project and where it works stay, and the next
    /// message goes to that agent, which goes on in its own earlier session
    /// here or starts one, handed the conversation so far (protocol 1.78).
    SwitchAgent { agent: String },
}

/// How the composer displays its current target and what sending will do.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComposerTargetView {
    pub target: ComposerTarget,
    /// Short chip label ("To: Antigravity CLI 3 · working", "To: Codex · idle",
    /// "To: New Codex", "To: AIDaemon", or model name in plain chat).
    pub chip: String,
    /// Placeholder override describing what sending will do:
    /// - `"Added to <name>'s work"` when the targeted session is working and
    ///   accepts mid-run notes;
    /// - `"Sent when <name> finishes"` when the targeted session is working
    ///   and queues follow-ups;
    /// - `"Reply"` when the targeted session is idle;
    /// - `None` otherwise (use the default composer placeholder).
    pub hint: Option<String>,
    /// True when the targeted session is currently working.
    pub working: bool,
    /// True when the targeted session accepts mid-run notes right now.
    pub accepts_mid_run: bool,
    /// True when the chip is showing an explicit `"To: ..."` participant target.
    pub shows_recipient: bool,
}

/// What the Memory page reads from the daemon: active items, the true active
/// total before any wire cap, and archived items available for restore.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MemoriesState {
    pub items: Vec<MemoryItem>,
    pub total: Option<u64>,
    pub archived: Vec<MemoryItem>,
}

/// What an update changes ([`Client::touches`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Touched {
    /// Only the streamed text of the turn running in this conversation.
    Streamed(String),
    /// Only the status and activity of the turn running in this
    /// conversation (a tool's output so far): not its text, nor anything
    /// else.
    Turn(String),
    /// Anything else (or nothing).
    Any,
}

#[derive(Debug, Clone, Default)]
pub struct Client {
    pub state: State,
    pub connection: Connection,
    /// Commands waiting to go to the link, in order.
    outgoing: Vec<(String, Command)>,
    /// Sessions whose history was asked for.
    fetched: BTreeSet<String>,
    /// Sessions read again because a file link failed, and when (see
    /// [`Client::resign_files`]).
    resigned: BTreeMap<String, u64>,
    /// The request of a message that starts a new session.
    starting: Option<String>,
    turns: BTreeMap<String, TurnLog>,
    next_activity: u64,

    pub system: SystemRead,
    system_request: Option<String>,
    /// The System and Automations reads wait for their page instead of
    /// going out on each connect and refresh: for a client with no sidebar
    /// to fill (the VR room reads them when its panel opens the tab). The
    /// System read counts a day of model calls, seconds on a large daemon.
    pub pages_read_on_open: bool,
    pub settings: Read<Box<Settings>>,
    settings_request: Option<String>,
    /// The settings were asked for again while a read was out: read once
    /// more when it lands, so a change made meanwhile is shown.
    settings_again: bool,
    /// Settings changes sent and not yet answered.
    settings_changes: BTreeSet<String>,
    /// The settings changes in flight that are steps of a sign-in: their
    /// answer is said here, as only this device gets it.
    sign_in_steps: BTreeSet<String>,
    /// Why the last settings change was refused, until dismissed or the
    /// next change.
    pub settings_error: Option<String>,
    /// The protocol version the daemon said it speaks when this socket
    /// opened.
    pub daemon_version: Option<aidaemon_client_protocol::ProtocolVersion>,
    /// The providers and models a conversation can answer with.
    pub models: Read<ModelOptions>,
    models_request: Option<String>,
    /// What each app conversation answers with, as last read or set.
    pub session_models: BTreeMap<String, Read<SessionModel>>,
    /// Reads and changes of a conversation's model: request id to session.
    session_model_requests: BTreeMap<String, String>,
    /// `/model` and `/auto` sent in a conversation: request id to session,
    /// so its model is read again once the command has run.
    model_commands: BTreeMap<String, String>,
    /// The model and effort the next new conversation starts with.
    pub new_model: (ModelChoice, Effort),
    /// The model a new conversation's first message carried, until the
    /// daemon names the conversation.
    starting_model: Option<(ModelChoice, Effort)>,
    /// What the message that starts a new session says: shown as sending
    /// in that session as soon as the daemon names it, until its turn
    /// shows it back (the session's history is still on its way then).
    starting_echo: Option<(String, Vec<AttachmentRef>)>,
    /// The composer's sticky recipient per conversation: the session the
    /// owner last addressed (or explicitly chose), kept until changed.
    composer_targets: BTreeMap<String, ComposerTarget>,
    /// When the owner starts a fresh coding-agent session (`"New <Agent>"`) in
    /// a conversation, track its agent id and the threads that already
    /// existed so the newly created session automatically becomes the sticky
    /// target once its first `RunUpdated` arrives.
    pending_new_sessions: BTreeMap<String, (String, BTreeSet<String>)>,
    /// A message the owner sent to an agent's session (by conversation):
    /// that thread, its agent's name and the conversation's agent runs
    /// then. When the daemon could not continue it (its session was tied to
    /// a worktree since released) the work goes to a new session of that
    /// agent, which the composer then follows; a new run on the thread
    /// itself means it continued, and the watch ends. Runs that were there
    /// before (re-published, as a merge does) are not an answer.
    pending_continuations: BTreeMap<String, (String, String, BTreeSet<String>)>,
    /// A message that hands a conversation to another coding agent
    /// ([`ComposerTarget::SwitchAgent`]), by conversation: that agent's id
    /// and the conversation's runs then. The agent's first run after it
    /// (a new session, or its earlier one going on) becomes the sticky
    /// target.
    pending_switches: BTreeMap<String, (String, BTreeSet<String>)>,
    /// Sends that set an existing conversation to a coding agent, by
    /// request: the conversation and what it answered with before, shown
    /// again if the daemon refuses the send.
    agent_sends: BTreeMap<String, (String, Option<Read<SessionModel>>)>,
    /// Settings changes waiting for an approval, and whether another
    /// device must give it.
    pub settings_waiting: BTreeMap<String, bool>,
    pub memories: Read<MemoriesState>,
    memories_request: Option<String>,
    /// A memory changed while a read was in flight: read again once it answers.
    memories_again: bool,
    /// In-flight memory mutations (forget/edit/archive/restore), so errors
    /// surface as a toast on any page instead of polluting `state.notice`.
    memory_mutations: BTreeSet<String>,
    pub automations: Read<Vec<AutomationSummary>>,
    automations_request: Option<String>,
    /// The run the owner opened, and what its record says
    /// ([`Self::open_run`]).
    pub run_view: Read<aidaemon_client_protocol::RunDetail>,
    run_view_of: Option<String>,
    run_view_request: Option<String>,
    /// The automation a change was sent for and not answered yet.
    pub automation_busy: Option<String>,
    pub search: SearchRead,
    search_request: Option<String>,
    /// The selected session's changes, and the session they are of.
    pub changes: Read<SessionChanges>,
    changes_of: Option<String>,
    changes_request: Option<String>,
    /// Something changed while a read was in flight: read again after it.
    changes_again: bool,
    /// A project's Files view (protocol 1.32): the folder open, and the
    /// file open in it. Only the latest read of each is kept.
    pub files_dir: Read<ProjectDir>,
    files_dir_request: Option<String>,
    /// What the unanswered folder read asked: the same read again is not
    /// sent (a view drawn again while offline asked once per draw).
    files_dir_asked: Option<Command>,
    pub files_file: Read<ProjectFile>,
    files_file_request: Option<String>,
    /// The folder chooser's folder (protocol 1.93), the latest read only.
    pub folders: Read<FolderListing>,
    folders_request: Option<String>,
    folders_asked: Option<Command>,
    files_file_asked: Option<Command>,
    /// The open file read again because its link failed, and when (see
    /// [`Client::resign_project_file`]).
    files_file_resigned: Option<(Command, u64)>,
    /// The daemon's slash commands.
    pub commands: Vec<SlashCommand>,
    project_request: Option<String>,
    pub project_error: Option<String>,
    /// The folder the last save named, as typed.
    project_path: Option<String>,
    /// The daemon refused the last save only because this folder (as
    /// typed) is missing: saving again with `create_folder` makes it.
    pub project_missing_folder: Option<String>,
    setup_request: Option<String>,
    pub setup_error: Option<String>,
    /// The model step in flight on the running daemon (`model_setup`).
    model_setup_request: Option<String>,
    /// Why the last model step was refused.
    pub model_setup_error: Option<String>,
    /// This device may not connect a model for its standing (only a device
    /// that may answer every approval does): from the welcome, or from a
    /// refused model step.
    model_setup_forbidden: bool,
    /// A message the daemon refused because no model is connected: the
    /// composer takes it back ([`Client::take_refused_draft`]).
    refused_draft: Option<RefusedDraft>,
    /// Open the next conversation the daemon starts (the greeting).
    open_greeting: bool,
    /// Files across all drafts. Upload numbers are unique across composers.
    pub draft_files: Vec<DraftFile>,
    /// Uploads not yet answered: request id to the draft file's number.
    uploads: BTreeMap<String, u64>,
    // Where a refused file send goes back, including queued sends.
    sent_files: BTreeMap<String, (DraftKey, Vec<AttachmentRef>)>,
    next_upload: u64,
    /// Conversations that got a reply the owner has not looked at.
    pub unread: BTreeSet<String>,
    /// Questions agents asked the owner while the app was connected (a
    /// live `team_updated`, not a snapshot), by `tree:seq`: what is news.
    asked_live: BTreeSet<String>,
    /// Conversations asked to stop, until their turn ends.
    stopping: BTreeSet<String>,
    /// The latest turn whose end is worth a notification (a long turn, or
    /// one that reported background work): its session and when.
    pub finished: Option<(String, u64)>,
    /// Each conversation's messages waiting for its running work, as last
    /// read.
    pub queued: BTreeMap<String, Vec<QueuedMessage>>,
    /// Messages sent while the work runs (to be read now or after), by
    /// request id: listed as waiting until the daemon's list, read once it
    /// accepted them, shows them ([`QueueSend`]).
    queue_sends: BTreeMap<String, QueueSend>,
    /// The last id given a message listed as sending.
    last_sending_id: u64,
    /// Each conversation's messages sent and not yet shown back, oldest
    /// first ([`Sending`]).
    sending: BTreeMap<String, Vec<Sending>>,
    /// Stop requests in flight, by request id: the conversation each was
    /// for, so its report lands there and not on every page.
    stop_sends: BTreeMap<String, (String, bool)>,
    /// Run stops in flight, by request id: their report is shown by the
    /// run's own row ("Stopped by you"), so it is not said again.
    run_stops: BTreeSet<String>,
    /// The file undo in flight: its request and the file.
    revert_request: Option<(String, String)>,
    /// A worktree merge or check-out in flight (protocol 1.69): its
    /// request, and what it reports when done.
    worktree_request: Option<(String, String)>,
    /// The branch the next new coding-agent conversation starts from
    /// (protocol 1.69), chosen before its first message.
    start_from: Option<String>,
    /// Whether the next new coding-agent conversation works in a worktree
    /// of its own (protocol 1.69); `None`: the daemon's default.
    new_worktree: Option<bool>,
    /// Each project's branches, as `list_branches` last gave them.
    branches: BTreeMap<String, Vec<aidaemon_client_protocol::BranchInfo>>,
    /// A project delete in flight, and the project's name.
    delete_project_request: Option<(String, String)>,
    /// Turns that already showed the changes, so the owner's own choice
    /// sticks for the rest of a turn.
    changes_shown: BTreeSet<String>,
    /// The live view open on this client (protocol 1.30), and the request
    /// that opens it.
    pub live: Option<LiveView>,
    live_request: Option<String>,
    /// Why the last take or release of control was refused.
    pub control_error: Option<String>,
    control_requests: BTreeSet<String>,
    /// Closing a live view: the view going away says it, so the daemon's
    /// answer ("Closed", "Already closed") is no notice.
    close_requests: BTreeSet<String>,
    /// This device asked for control and has not given it back: the
    /// surface's owner controller is this device.
    live_controller_is_mine: bool,
    /// Shells asked for (protocol 1.42): request id to conversation (or a
    /// terminal's id, or [`NEW_TERMINAL`]).
    shell_requests: BTreeMap<String, String>,
    /// Why a conversation's shell or a terminal could not open, by what it
    /// was opened as.
    pub shell_errors: BTreeMap<String, String>,
    /// What a new terminal can run and where (protocol 1.64).
    pub terminal_options: Read<aidaemon_client_protocol::TerminalOptions>,
    terminal_options_request: Option<String>,
    /// The paired devices (protocol 1.31), and whether this client may
    /// change what they may do.
    pub devices: Read<(Vec<aidaemon_client_protocol::DeviceInfo>, bool)>,
    devices_request: Option<String>,
    /// Why the last device change was refused.
    pub devices_error: Option<String>,
    /// This client's own paired device id, as the device list says
    /// (protocol 1.63); `None` on the daemon's own computer.
    pub this_device: Option<String>,
    /// Pairing an e-ink reader (protocol 1.62; [`crate::eink`]).
    pub eink_pairing: crate::eink::EinkPairing,
    pub(crate) eink_pair_request: Option<String>,
    /// Pairing a VR headset by its code (protocol 1.92; [`crate::headset`]).
    pub headset_pairing: crate::headset::HeadsetPairing,
    pub(crate) headset_pair_request: Option<String>,
    /// An e-ink reader's level change (protocol 1.63) under way, and why
    /// the last one was refused.
    pub(crate) eink_access_request: Option<String>,
    pub eink_access_note: Option<String>,
    /// The reads of a refresh the owner asked for (or the app's return),
    /// until each is answered: the refresh indicator spins meanwhile.
    refreshing: BTreeSet<String>,
    /// When the app went out of sight (ms since the epoch), until it is
    /// back.
    away_since: Option<u64>,
}

/// Away at least this long, the app reads everything again on its return:
/// a phone may have frozen the page, its socket's stream with it.
pub const AWAY_REFRESH_MS: u64 = 30_000;

impl Client {
    pub fn new() -> Self {
        Self::default()
    }

    // ----- The link ---------------------------------------------------------

    /// Queue `command` for the link; its request id.
    pub fn send(&mut self, command: Command) -> String {
        let id = request_id();
        self.outgoing.push((id.clone(), command));
        id
    }

    /// The commands to send now, in order.
    pub fn take_outgoing(&mut self) -> Vec<(String, Command)> {
        std::mem::take(&mut self.outgoing)
    }

    /// Commands waiting for the link, oldest first.
    pub fn outgoing(&self) -> &[(String, Command)] {
        &self.outgoing
    }

    pub fn needs_pairing(&mut self) {
        self.connection = Connection::NeedsPairing;
    }

    pub fn needs_daemon(&mut self) {
        self.connection = Connection::NoDaemon;
    }

    pub fn is_online(&self) -> bool {
        self.connection == Connection::Online
    }

    /// What `update` will change, for a screen deciding what to read again
    /// (asked before it is applied): a streamed word only grows its turn's
    /// text, and a screen that shows anything else need not look again.
    pub fn touches(&self, update: &Update) -> Touched {
        let Update::Frame(ServerFrame::Event {
            seq: None, event, ..
        }) = update
        else {
            return Touched::Any;
        };
        let running = |turn_id: &str| {
            self.state.sessions.iter().find_map(|(id, view)| {
                view.live
                    .as_ref()
                    .is_some_and(|live| live.turn_id == turn_id)
                    .then(|| id.clone())
            })
        };
        match event {
            Event::TurnDelta { turn_id, .. } => {
                running(turn_id).map_or(Touched::Any, Touched::Streamed)
            }
            Event::TurnStatus {
                turn_id,
                status: TurnStatus::ToolProgress { .. },
            } => running(turn_id).map_or(Touched::Any, Touched::Turn),
            _ => Touched::Any,
        }
    }

    /// What the link reported.
    pub fn update(&mut self, update: Update, cx: &Context) -> Vec<Effect> {
        match update {
            Update::Connecting => {
                if !matches!(self.connection, Connection::Offline { .. }) {
                    self.connection = Connection::Connecting;
                }
                Vec::new()
            }
            Update::Connected => {
                self.connection = Connection::Online;
                self.send(Command::ListSessions {
                    cursor: None,
                    limit: 200,
                });
                self.send(Command::ListCommands);
                self.send(Command::ListProjects);
                // A read or change sent before a daemon restart may never be
                // answered: free its slot, or its page reads "Reading…" for
                // good (a page read when it opens is read afresh then).
                self.system_request = None;
                self.automations_request = None;
                self.automation_busy = None;
                // Today's token use, for the sidebar; what automations did,
                // for their news.
                if !self.pages_read_on_open {
                    self.refresh_system();
                    self.refresh_automations();
                }
                // A reconnect may have missed history: ask again on view.
                self.fetched.clear();
                // A read sent before a daemon restart may never be answered:
                // read the settings afresh, or the page keeps what it showed
                // before every change since.
                self.settings_request = None;
                self.settings_again = false;
                self.memories_request = None;
                self.memories_again = false;
                self.memory_mutations.clear();
                // So are a project's files: shown as last read until asked
                // again.
                if self.files_dir_request.take().is_some() && !self.files_dir.is_ready() {
                    self.files_dir = Read::NotYet;
                }
                if self.files_file_request.take().is_some() {
                    self.files_file = Read::NotYet;
                }
                // And the folder chooser's: it asks again when drawn.
                if self.folders_request.take().is_some() && !self.folders.is_ready() {
                    self.folders = Read::NotYet;
                }
                if self.settings.is_ready() || cx.settings_open {
                    self.refresh_settings();
                }
                if matches!(self.memories, Read::Loading) || self.memories.is_ready() {
                    self.refresh_memories();
                }
                if let Some(id) = &cx.selected {
                    // Held lines may have missed what was said meanwhile:
                    // read it again (history merges, never doubles).
                    self.read_history(id);
                    // Its changes too: whether it works on code, and what.
                    self.changes_of = None;
                    self.refresh_changes(cx.selected.as_deref());
                }
                Vec::new()
            }
            Update::Disconnected(disconnect) => {
                // Changes in flight get no answer now.
                self.settings_changes.clear();
                self.sign_in_steps.clear();
                self.memory_mutations.clear();
                self.memories_request = None;
                self.memories_again = false;
                self.refreshing.clear();
                let retry = u64::try_from(disconnect.retry_in.as_millis()).unwrap_or(0);
                // Only a connection that worked drops quietly: one that
                // never came up is news at once.
                let since_ms = match self.connection {
                    Connection::Offline { since_ms, .. } => since_ms,
                    Connection::Online => Some(cx.now_ms),
                    _ => None,
                };
                self.connection = Connection::Offline {
                    kind: disconnect.kind,
                    reason: disconnect.reason,
                    retry_at_ms: cx.now_ms.saturating_add(retry),
                    since_ms,
                };
                Vec::new()
            }
            Update::Frame(frame) => self.frame(frame, cx),
        }
    }

    fn frame(&mut self, frame: ServerFrame, cx: &Context) -> Vec<Effect> {
        let mut effects = Vec::new();
        if let ServerFrame::Ack { request_id, .. }
        | ServerFrame::Error {
            request_id: Some(request_id),
            ..
        } = &frame
        {
            self.refreshing.remove(request_id);
        }
        if let ServerFrame::Welcome {
            version,
            may_connect_model,
            ..
        } = &frame
        {
            self.daemon_version = Some(*version);
            // The daemon says up front whether this device may connect a
            // model; an older one does not, and a refused step tells.
            self.model_setup_forbidden = *may_connect_model == Some(false);
            // A history read before the daemon said what it speaks (the
            // conversation open at start) went without its board: read
            // each one now (live 2026-12-03: an open conversation's cards
            // had no posts after a reload).
            if self.has_teams() {
                let mut read: Vec<String> = self.fetched.iter().cloned().collect();
                read.sort();
                for session_id in read {
                    self.send(Command::GetBoard { session_id });
                }
            }
        }
        if self.live_answer(&frame, &mut effects) {
            return effects;
        }
        if self.answer(&frame, cx, &mut effects) {
            return effects;
        }
        if let ServerFrame::Event {
            event: Event::SurfaceClosed { surface_id },
            ..
        } = &frame
            && self
                .live
                .as_ref()
                .is_some_and(|l| &l.surface_id == surface_id)
        {
            self.live = None;
            self.live_request = None;
            effects.push(Effect::CloseLive);
        }
        // The open conversation is gone from the daemon: erased while this
        // client was away (it was reopened from where it was left). Every
        // conversation holds the message that started it and the daemon
        // lists it; an empty history of one never listed is none.
        // (An older page that came back empty comes after lines the client
        // holds, so it never counts.)
        if let ServerFrame::Ack {
            result:
                CommandResult::History {
                    session_id,
                    messages,
                    ..
                },
            ..
        } = &frame
            && messages.is_empty()
            && cx.selected.as_deref() == Some(session_id.as_str())
            && self
                .state
                .sessions
                .get(session_id)
                .is_none_or(|view| view.summary.is_none() && view.lines.is_empty())
        {
            effects.push(Effect::Gone(session_id.clone()));
        }
        // The open conversation was erased (deleted, or wiped): the screen
        // leaves it.
        if let ServerFrame::Event {
            event: Event::SessionDeleted { session_id },
            ..
        } = &frame
        {
            self.draft_files
                .retain(|f| f.draft.session() != Some(session_id));
            self.sent_files
                .retain(|_, (key, _)| key.session() != Some(session_id));
            if cx.selected.as_deref() == Some(session_id.as_str()) {
                effects.push(Effect::Gone(session_id.clone()));
            }
        }
        // An open run's record is read again as it moves.
        if let ServerFrame::Event {
            event:
                Event::RunUpdated {
                    run: aidaemon_client_protocol::RunSummary { id, .. },
                }
                | Event::RunStep { run_id: id, .. },
            ..
        } = &frame
            && self.run_view_of.as_deref() == Some(id.as_str())
            && self.run_view_request.is_none()
        {
            let run_id = id.clone();
            self.run_view_request = Some(self.send(Command::GetRun { run_id }));
        }
        // A conversation set to a coding agent, or one agents worked in, is
        // listed by the agents' names and marks, which the model list holds:
        // read it once one is listed.
        let names_agent = match &frame {
            ServerFrame::Ack {
                result: CommandResult::Sessions { sessions, .. },
                ..
            } => sessions
                .iter()
                .any(|s| s.agent.is_some() || !s.run_agents.is_empty()),
            ServerFrame::Event {
                event: Event::SessionCreated { session } | Event::SessionUpdated { session },
                ..
            } => session.agent.is_some() || !session.run_agents.is_empty(),
            _ => false,
        };
        // Capture events we inspect for sticky composer target adoption before
        // handing `frame` to the reducer.
        let created_agent_session = match &frame {
            ServerFrame::Event {
                event: Event::SessionCreated { session },
                ..
            } => session
                .agent
                .as_ref()
                .map(|agent| (session.id.clone(), agent.clone())),
            _ => None,
        };
        let updated_run_info = match &frame {
            ServerFrame::Event {
                event: Event::RunUpdated { run },
                ..
            } if run.agent.is_some() => Some((
                run.session_id.clone(),
                run.thread.clone().unwrap_or_else(|| run.id.clone()),
                run.agent.clone().unwrap_or_default(),
            )),
            _ => None,
        };
        let updated_run_id = match &frame {
            ServerFrame::Event {
                event: Event::RunUpdated { run },
                ..
            } => Some(run.id.clone()),
            _ => None,
        };
        // A coding agent's run that has just failed may have taken it out
        // of use (a sign-in that expired, a plan out of usage): read again
        // which agents a conversation can be set to, so the picker stops
        // offering one the daemon no longer hands work to.
        // The same for one whose plan ran out of usage (typed:
        // `RunSummary::out_of_usage`): the picker then says so.
        let agent_run_failed = match &frame {
            ServerFrame::Event {
                event: Event::RunUpdated { run },
                ..
            } if run.agent.is_some() => {
                let before = self.state.runs.get(&run.id);
                let failed = run.phase == aidaemon_client_protocol::RunPhase::Failed
                    && before.map(|before| before.phase)
                        != Some(aidaemon_client_protocol::RunPhase::Failed);
                let ran_out = run.out_of_usage.is_some()
                    && before.is_none_or(|before| before.out_of_usage.is_none());
                failed || ran_out
            }
            _ => false,
        };
        // A send that set the conversation to a coding agent was refused
        // (the agent is out of usage, or gone): the conversation answers as
        // it did, and the composer no longer addresses that agent.
        match &frame {
            ServerFrame::Error {
                request_id: Some(request_id),
                ..
            } => {
                if let Some((session, before)) = self.agent_sends.remove(request_id) {
                    match before {
                        Some(before) => {
                            self.session_models.insert(session.clone(), before);
                        }
                        None => {
                            self.session_models.remove(&session);
                        }
                    }
                    self.pending_switches.remove(&session);
                    self.pending_new_sessions.remove(&session);
                    if matches!(
                        self.composer_targets.get(&session),
                        Some(ComposerTarget::SwitchAgent { .. } | ComposerTarget::NewAgent { .. })
                    ) {
                        self.composer_targets.remove(&session);
                    }
                    // What the picker offers may have changed with it.
                    if self.models.is_ready() {
                        self.refresh_models();
                    }
                }
            }
            ServerFrame::Ack { request_id, .. } => {
                self.agent_sends.remove(request_id);
            }
            _ => {}
        }
        self.settle_sending(&frame);
        self.state.apply(frame);
        if agent_run_failed && self.models.is_ready() {
            self.refresh_models();
        }
        if let Some((session_id, agent)) = created_agent_session {
            self.composer_targets.insert(
                session_id.clone(),
                ComposerTarget::NewAgent {
                    agent: agent.clone(),
                },
            );
            self.pending_new_sessions
                .insert(session_id, (agent, BTreeSet::new()));
        }
        if let Some((session_id, thread, run_agent_name)) = updated_run_info.clone()
            && let Some((wanted_agent, existing_threads)) =
                self.pending_new_sessions.get(&session_id)
            && !existing_threads.contains(&thread)
            && self.agent_matches(wanted_agent, &run_agent_name)
        {
            self.pending_new_sessions.remove(&session_id);
            self.composer_targets
                .insert(session_id, ComposerTarget::Session { thread });
        }
        // The agent a conversation was handed to runs: its session (new, or
        // its earlier one going on) is who the composer addresses now.
        if let Some((session_id, thread, run_agent_name)) = updated_run_info.clone()
            && let Some(run_id) = updated_run_id.as_ref()
            && let Some((wanted_agent, existing_runs)) = self.pending_switches.get(&session_id)
            && !existing_runs.contains(run_id)
            && self.agent_matches(wanted_agent, &run_agent_name)
        {
            self.pending_switches.remove(&session_id);
            self.composer_targets
                .insert(session_id, ComposerTarget::Session { thread });
        }
        if let Some((session_id, thread, run_agent_name)) = updated_run_info
            && let Some(run_id) = updated_run_id
            && let Some((addressed, agent_name, existing_runs)) =
                self.pending_continuations.get(&session_id).cloned()
            && !existing_runs.contains(&run_id)
        {
            if thread == addressed {
                self.pending_continuations.remove(&session_id);
            } else if run_agent_name == agent_name {
                self.pending_continuations.remove(&session_id);
                if matches!(
                    self.composer_targets.get(&session_id),
                    Some(ComposerTarget::Session { thread: current }) if *current == addressed
                ) {
                    self.composer_targets
                        .insert(session_id, ComposerTarget::Session { thread });
                }
            }
        }
        if names_agent && matches!(self.models, Read::NotYet) {
            self.refresh_models();
        }
        if let Some(request) = self.state.take_view_request() {
            effects.push(Effect::View(request));
        }
        effects
    }

    /// What the client does with `frame` besides the reducer: answers to
    /// its own requests, and the notes it keeps from events. `true` when
    /// the frame was the answer to a request and the reducer has nothing
    /// to learn from it.
    fn answer(&mut self, frame: &ServerFrame, cx: &Context, out: &mut Vec<Effect>) -> bool {
        let mine = |slot: &Option<String>, id: &str| slot.as_deref() == Some(id);
        match frame {
            ServerFrame::Ack { request_id, .. } => {
                self.sent_files.remove(request_id);
            }
            ServerFrame::Error {
                request_id: Some(id),
                ..
            } => {
                if let Some((session, _)) = self.stop_sends.remove(id) {
                    self.stopping.remove(&session);
                }
                if let Some((key, files)) = self.sent_files.remove(id) {
                    self.attach_sent(key, files);
                }
            }
            _ => {}
        }
        if let ServerFrame::Error {
            request_id: Some(request_id),
            error,
        } = frame
            && error.code == ErrorCode::NoModel
        {
            self.refused_for_no_model(request_id);
        }
        // Any other refusal of the message starting a new conversation ends
        // that start: its draft is still in the composer, to send again.
        if let ServerFrame::Error {
            request_id: Some(request_id),
            ..
        } = frame
            && mine(&self.starting, request_id)
        {
            self.starting = None;
            self.starting_echo = None;
            if let Some(pick) = self.starting_model.take() {
                self.new_model = pick;
            }
        }
        match frame {
            ServerFrame::Ack {
                request_id,
                result: CommandResult::ModelSetup { .. },
            } if mine(&self.model_setup_request, request_id) => {
                self.model_setup_request = None;
                self.model_setup_error = None;
            }
            ServerFrame::Error {
                request_id: Some(request_id),
                error,
            } if mine(&self.model_setup_request, request_id) => {
                self.model_setup_request = None;
                if error.code == ErrorCode::Forbidden {
                    self.model_setup_forbidden = true;
                } else {
                    self.model_setup_error = Some(error.message.clone());
                }
                return true;
            }
            // A stop's report belongs to the conversation stopped: a note
            // there, not the app-wide notice that followed the owner onto
            // every other page until dismissed (live 2026-11-18).
            ServerFrame::Ack {
                request_id,
                result: CommandResult::Stopped { report },
            } if self.stop_sends.contains_key(request_id) => {
                // The typed terminal event owns a live turn's note and retry
                // state, whether it arrives before or after the stop report.
                if let Some((session, false)) = self.stop_sends.remove(request_id) {
                    self.state.note(&session, report.clone());
                }
                return true;
            }
            ServerFrame::Ack {
                request_id,
                result: CommandResult::Stopped { .. },
            } if self.run_stops.remove(request_id) => {
                return true;
            }
            ServerFrame::Ack {
                request_id,
                result: CommandResult::Uploaded { attachment },
            } => {
                if let Some(number) = self.uploads.remove(request_id)
                    && let Some(file) = self.draft_file_mut(number)
                {
                    file.state = DraftFileState::Ready(attachment.clone());
                }
                return true;
            }
            ServerFrame::Error {
                request_id: Some(request_id),
                error,
            } if self.uploads.contains_key(request_id) => {
                let number = self.uploads.remove(request_id).unwrap_or(0);
                if let Some(file) = self.draft_file_mut(number) {
                    file.state = DraftFileState::Failed(error.message.clone());
                }
                out.push(Effect::Say(format!(
                    "Could not attach the file: {}",
                    error.message
                )));
                return true;
            }
            _ => {}
        }
        if let ServerFrame::Ack {
            request_id,
            result: CommandResult::MessageAccepted { session_id, .. },
        } = frame
            && mine(&self.starting, request_id)
        {
            self.starting = None;
            self.fetched.insert(session_id.clone());
            if let Some((model, effort)) = self.starting_model.take() {
                self.session_models.insert(
                    session_id.clone(),
                    Read::Ready(SessionModel {
                        session_id: session_id.clone(),
                        model,
                        effort,
                    }),
                );
            }
            // Its turn may have shown it back before this ack came (the
            // daemon starts the turn as it accepts it): then nothing to show.
            if let Some(sent) = self.starting_echo.take().filter(|(text, files)| {
                !self.lines(session_id).iter().any(|line| {
                    matches!(line, Line::User { text: shown, attachments, .. }
                        if Sending::matches(text, files, shown, attachments))
                })
            }) {
                self.echo(session_id, request_id, sent, None);
                // Accepted: this Ack is the daemon taking it.
                if let Some(last) = self
                    .sending
                    .get_mut(session_id.as_str())
                    .and_then(|list| list.last_mut())
                {
                    last.accepted = true;
                }
            }
            out.push(Effect::Started(session_id.clone()));
        }
        match frame {
            // `/model` or `/auto` changed the conversation's model: read it
            // again, and let the reply show as usual.
            ServerFrame::Ack { request_id, .. } if self.model_commands.contains_key(request_id) => {
                let session = self.model_commands.remove(request_id).unwrap_or_default();
                self.session_models.remove(&session);
                self.load_session_model(&session);
            }
            ServerFrame::Ack {
                request_id,
                result: CommandResult::Setup { .. },
            } if mine(&self.setup_request, request_id) => {
                self.setup_request = None;
                self.setup_error = None;
            }
            ServerFrame::Error {
                request_id: Some(request_id),
                error,
            } if mine(&self.setup_request, request_id) => {
                self.setup_request = None;
                self.setup_error = Some(error.message.clone());
                return true;
            }
            // In setup mode the usual reads on connecting are refused.
            ServerFrame::Error { error, .. }
                if error.code == ErrorCode::Forbidden && self.in_setup_mode() =>
            {
                return true;
            }
            ServerFrame::Event {
                event: Event::SessionCreated { session },
                ..
            } if self.open_greeting => {
                self.open_greeting = false;
                out.push(Effect::OpenGreeting(session.id.clone()));
            }
            // The chat step heard from the owner: read where it stands.
            ServerFrame::Event {
                event: Event::UserMessage { origin, .. },
                ..
            } if origin != "app"
                && self
                    .state
                    .setup
                    .as_ref()
                    .is_some_and(|s| s.step == SetupStep::Channel) =>
            {
                self.send(Command::GetSetup);
            }
            ServerFrame::Ack {
                request_id,
                result: CommandResult::System { system },
            } if mine(&self.system_request, request_id) => {
                self.system_request = None;
                self.system = SystemRead::Ready {
                    status: Box::new(system.clone()),
                    at_ms: cx.now_ms,
                };
                return true;
            }
            ServerFrame::Error {
                request_id: Some(request_id),
                error,
            } if mine(&self.system_request, request_id) => {
                self.system_request = None;
                self.system = SystemRead::Failed(error.message.clone());
                return true;
            }
            ServerFrame::Ack {
                request_id,
                result: CommandResult::Models { options },
            } if mine(&self.models_request, request_id) => {
                self.models_request = None;
                self.models = Read::Ready(options.clone());
                return true;
            }
            ServerFrame::Error {
                request_id: Some(request_id),
                error,
            } if mine(&self.models_request, request_id) => {
                self.models_request = None;
                self.models = Read::Failed(error.message.clone());
                return true;
            }
            ServerFrame::Ack {
                request_id,
                result: CommandResult::SessionModel { session_model },
            } if self.session_model_requests.contains_key(request_id) => {
                self.session_model_requests.remove(request_id);
                self.session_models.insert(
                    session_model.session_id.clone(),
                    Read::Ready(session_model.clone()),
                );
                return true;
            }
            ServerFrame::Error {
                request_id: Some(request_id),
                error,
            } if self.session_model_requests.contains_key(request_id) => {
                let session = self
                    .session_model_requests
                    .remove(request_id)
                    .unwrap_or_default();
                // A refused change leaves the conversation as the daemon
                // has it: read that again.
                out.push(Effect::Say(error.message.clone()));
                self.session_models.remove(&session);
                self.load_session_model(&session);
                return true;
            }
            // Only this client's own list or change is answered with it,
            // and only its latest: a read a change superseded is dropped.
            ServerFrame::Ack {
                request_id,
                result:
                    CommandResult::Automations {
                        automations, note, ..
                    },
            } if mine(&self.automations_request, request_id) => {
                self.automations_request = None;
                self.automation_busy = None;
                self.automations = Read::Ready(automations.clone());
                if let Some(note) = note {
                    out.push(Effect::Say(note.clone()));
                }
                return true;
            }
            ServerFrame::Error {
                request_id: Some(request_id),
                error,
            } if mine(&self.automations_request, request_id) => {
                self.automations_request = None;
                if self.automation_busy.take().is_some() {
                    out.push(Effect::Say(error.message.clone()));
                } else {
                    self.automations = Read::Failed(error.message.clone());
                }
                return true;
            }
            ServerFrame::Ack {
                request_id,
                result: CommandResult::Run { run },
            } if mine(&self.run_view_request, request_id) => {
                self.run_view_request = None;
                if self.run_view_of.as_deref() == Some(run.run_id.as_str()) {
                    self.run_view = Read::Ready(run.clone());
                }
                return true;
            }
            ServerFrame::Error {
                request_id: Some(request_id),
                error,
            } if mine(&self.run_view_request, request_id) => {
                self.run_view_request = None;
                if !self.run_view.is_ready() {
                    self.run_view = Read::Failed(error.message.clone());
                }
                return true;
            }
            ServerFrame::Ack {
                result: CommandResult::Commands { commands },
                ..
            } => {
                self.commands = commands.clone();
                return true;
            }
            ServerFrame::Ack {
                request_id,
                result: CommandResult::SearchResults { hits },
            } if mine(&self.search_request, request_id) => {
                self.search_request = None;
                if let SearchRead::Loading(query) = &self.search {
                    self.search = SearchRead::Ready {
                        query: query.clone(),
                        hits: hits.clone(),
                    };
                }
                return true;
            }
            ServerFrame::Error {
                request_id: Some(request_id),
                error,
            } if mine(&self.search_request, request_id) => {
                self.search_request = None;
                self.search = SearchRead::Failed(error.message.clone());
                return true;
            }
            ServerFrame::Ack {
                request_id,
                result: CommandResult::Project { project },
            } if mine(&self.project_request, request_id) => {
                self.project_request = None;
                self.clear_project_error();
                out.push(Effect::ProjectSaved(project.clone()));
                // The reducer keeps the project too.
            }
            ServerFrame::Error {
                request_id: Some(request_id),
                error,
            } if mine(&self.project_request, request_id) => {
                self.project_request = None;
                self.project_error = Some(error.message.clone());
                self.project_missing_folder = (error.code == ErrorCode::FolderMissing)
                    .then(|| self.project_path.clone())
                    .flatten();
                return true;
            }
            ServerFrame::Ack {
                request_id,
                result: CommandResult::Projects { .. },
            } if self
                .delete_project_request
                .as_ref()
                .is_some_and(|(id, _)| id == request_id) =>
            {
                let (_, name) = self.delete_project_request.take().unwrap_or_default();
                out.push(Effect::Say(format!("Deleted {name}")));
                // The reducer keeps the list as it is now.
            }
            ServerFrame::Error {
                request_id: Some(request_id),
                error,
            } if self
                .delete_project_request
                .as_ref()
                .is_some_and(|(id, _)| id == request_id) =>
            {
                self.delete_project_request = None;
                out.push(Effect::Say(error.message.clone()));
                return true;
            }
            ServerFrame::Ack {
                request_id,
                result: CommandResult::Changes { changes },
            } if self
                .revert_request
                .as_ref()
                .is_some_and(|(id, _)| id == request_id) =>
            {
                let (_, path) = self.revert_request.take().unwrap_or_default();
                self.changes = Read::Ready(changes.clone());
                out.push(Effect::Say(format!("Undid the changes to {path}")));
                return true;
            }
            ServerFrame::Error {
                request_id: Some(request_id),
                error,
            } if self
                .revert_request
                .as_ref()
                .is_some_and(|(id, _)| id == request_id) =>
            {
                self.revert_request = None;
                out.push(Effect::Say(error.message.clone()));
                return true;
            }
            ServerFrame::Ack {
                request_id,
                result: CommandResult::Changes { changes },
            } if self
                .worktree_request
                .as_ref()
                .is_some_and(|(id, _)| id == request_id) =>
            {
                let (_, done) = self.worktree_request.take().unwrap_or_default();
                self.changes = Read::Ready(changes.clone());
                out.push(Effect::Say(done));
                return true;
            }
            ServerFrame::Error {
                request_id: Some(request_id),
                error,
            } if self
                .worktree_request
                .as_ref()
                .is_some_and(|(id, _)| id == request_id) =>
            {
                self.worktree_request = None;
                out.push(Effect::Say(error.message.clone()));
                return true;
            }
            ServerFrame::Ack {
                result:
                    CommandResult::Branches {
                        project_id,
                        branches,
                    },
                ..
            } => {
                self.branches.insert(project_id.clone(), branches.clone());
                return true;
            }
            ServerFrame::Ack {
                result:
                    CommandResult::Queued {
                        session_id,
                        messages,
                    },
                ..
            } => {
                self.queued.insert(session_id.clone(), messages.clone());
                // The daemon's list now shows what it accepted (or the
                // running work already read it): it stops being listed here.
                self.queue_sends
                    .retain(|_, sent| !(sent.accepted && &sent.session == session_id));
                return true;
            }
            ServerFrame::Ack {
                request_id,
                result: CommandResult::MessageAccepted { session_id, .. },
            } if self.queue_sends.contains_key(request_id) => {
                if let Some(sent) = self.queue_sends.get_mut(request_id) {
                    sent.accepted = true;
                }
                self.refresh_queued(session_id);
            }
            // Refused: it never waited (the error says why).
            ServerFrame::Error {
                request_id: Some(request_id),
                ..
            } if self.queue_sends.contains_key(request_id) => {
                self.queue_sends.remove(request_id);
            }
            ServerFrame::Ack {
                request_id,
                result: CommandResult::ProjectDir { dir },
            } if mine(&self.files_dir_request, request_id) => {
                self.files_dir_request = None;
                self.files_dir = Read::Ready(dir.clone());
                return true;
            }
            ServerFrame::Ack {
                request_id,
                result: CommandResult::Folders { listing },
            } if mine(&self.folders_request, request_id) => {
                self.folders_request = None;
                self.folders = Read::Ready(listing.clone());
                return true;
            }
            ServerFrame::Error {
                request_id: Some(request_id),
                error,
            } if mine(&self.folders_request, request_id) => {
                self.folders_request = None;
                self.folders = Read::Failed(error.message.clone());
                return true;
            }
            ServerFrame::Ack {
                request_id,
                result: CommandResult::ProjectFile { file },
            } if mine(&self.files_file_request, request_id) => {
                self.files_file_request = None;
                self.files_file = Read::Ready(file.clone());
                return true;
            }
            ServerFrame::Error {
                request_id: Some(request_id),
                error,
            } if mine(&self.files_dir_request, request_id) => {
                self.files_dir_request = None;
                self.files_dir = Read::Failed(error.message.clone());
                return true;
            }
            ServerFrame::Error {
                request_id: Some(request_id),
                error,
            } if mine(&self.files_file_request, request_id) => {
                self.files_file_request = None;
                self.files_file = Read::Failed(error.message.clone());
                return true;
            }
            ServerFrame::Ack {
                request_id,
                result: CommandResult::Changes { changes },
            } if mine(&self.changes_request, request_id) => {
                self.changes_request = None;
                self.changes = Read::Ready(changes.clone());
                if std::mem::take(&mut self.changes_again) {
                    self.refresh_changes(cx.selected.as_deref());
                }
                return true;
            }
            ServerFrame::Error {
                request_id: Some(request_id),
                error,
            } if mine(&self.changes_request, request_id) => {
                self.changes_request = None;
                self.changes_again = false;
                self.changes = Read::Failed(error.message.clone());
                return true;
            }
            ServerFrame::Ack {
                request_id,
                result:
                    CommandResult::Memories {
                        memories,
                        total,
                        archived,
                    },
            } if mine(&self.memories_request, request_id) => {
                self.memories_request = None;
                self.memories = Read::Ready(MemoriesState {
                    items: memories.clone(),
                    total: *total,
                    archived: archived.clone(),
                });
                if std::mem::take(&mut self.memories_again) {
                    self.refresh_memories();
                }
                return true;
            }
            ServerFrame::Error {
                request_id: Some(request_id),
                error,
            } if mine(&self.memories_request, request_id) => {
                self.memories_request = None;
                self.memories_again = false;
                self.memories = Read::Failed(error.message.clone());
                return true;
            }
            ServerFrame::Error {
                request_id: Some(request_id),
                error,
            } if self.memory_mutations.remove(request_id) => {
                out.push(Effect::Say(error.message.clone()));
                if error.code == ErrorCode::NotFound && self.memories.is_ready() {
                    self.refresh_memories();
                }
                return true;
            }
            ServerFrame::Ack {
                request_id,
                result: CommandResult::Forgotten { memory_id },
            } => {
                self.memory_mutations.remove(request_id);
                if let Read::Ready(state) = &mut self.memories {
                    let before = state.items.len();
                    state.items.retain(|item| item.id != *memory_id);
                    if state.items.len() < before
                        && let Some(total) = &mut state.total
                    {
                        *total = total.saturating_sub(1);
                    }
                    state.archived.retain(|item| item.id != *memory_id);
                    for item in &mut state.items {
                        if item.overlaps_with.as_deref() == Some(memory_id.as_str()) {
                            item.overlaps_with = None;
                        }
                    }
                }
                // Forgetting can cascade to inverse relationships or copies;
                // refresh quietly so the list stays authoritative.
                self.refresh_memories();
                out.push(Effect::Say("Forgotten".into()));
                return true;
            }
            ServerFrame::Ack {
                request_id,
                result: CommandResult::MemoryUpdated { memory },
            } => {
                self.memory_mutations.remove(request_id);
                if let Read::Ready(state) = &mut self.memories {
                    if let Some(pos) = state.items.iter().position(|m| m.id == memory.id) {
                        state.items.remove(pos);
                        state.items.insert(0, memory.clone());
                    }
                    for other in &mut state.items {
                        if other.overlaps_with.as_deref() == Some(memory.id.as_str()) {
                            other.overlaps_with = None;
                        }
                    }
                }
                // Refresh quietly so recomputed overlap hints stay accurate.
                self.refresh_memories();
                out.push(Effect::Say("Memory updated".into()));
                return true;
            }
            ServerFrame::Ack {
                request_id,
                result: CommandResult::MemoryArchived { memory_id },
            } => {
                self.memory_mutations.remove(request_id);
                if let Read::Ready(state) = &mut self.memories
                    && let Some(pos) = state.items.iter().position(|m| m.id == *memory_id)
                {
                    let mut item = state.items.remove(pos);
                    item.archived = true;
                    item.editable = false;
                    item.overlaps_with = None;
                    state.archived.insert(0, item);
                    if let Some(total) = &mut state.total {
                        *total = total.saturating_sub(1);
                    }
                    for other in &mut state.items {
                        if other.overlaps_with.as_deref() == Some(memory_id.as_str()) {
                            other.overlaps_with = None;
                        }
                    }
                }
                if self.memories_request.is_some() {
                    self.memories_again = true;
                }
                out.push(Effect::Say("Archived".into()));
                return true;
            }
            ServerFrame::Ack {
                request_id,
                result: CommandResult::MemoryRestored { memory },
            } => {
                self.memory_mutations.remove(request_id);
                if let Read::Ready(state) = &mut self.memories {
                    state.archived.retain(|m| m.id != memory.id);
                    if !state.items.iter().any(|m| m.id == memory.id) {
                        state.items.insert(0, memory.clone());
                        if let Some(total) = &mut state.total {
                            *total = total.saturating_add(1);
                        }
                    }
                }
                // Refresh quietly so overlap hints reflect the restored fact.
                self.refresh_memories();
                out.push(Effect::Say("Restored".into()));
                return true;
            }
            ServerFrame::Ack {
                request_id,
                result: CommandResult::MemoryMerged { fold_id, keep_id },
            } => {
                self.memory_mutations.remove(request_id);
                if let Read::Ready(state) = &mut self.memories {
                    let before = state.items.len();
                    state.items.retain(|m| m.id != *fold_id);
                    if state.items.len() < before
                        && let Some(total) = &mut state.total
                    {
                        *total = total.saturating_sub(1);
                    }
                    for other in &mut state.items {
                        if other.overlaps_with.as_deref() == Some(fold_id.as_str()) {
                            other.overlaps_with = (other.id != *keep_id).then(|| keep_id.clone());
                        }
                    }
                }
                if self.memories_request.is_some() {
                    self.memories_again = true;
                }
                out.push(Effect::Say("Merged".into()));
                return true;
            }
            ServerFrame::Ack {
                request_id,
                result:
                    CommandResult::MemoryOverlapDismissed {
                        memory_id,
                        other_id,
                    },
            } => {
                self.memory_mutations.remove(request_id);
                if let Read::Ready(state) = &mut self.memories {
                    for item in &mut state.items {
                        if (item.id == *memory_id
                            && item.overlaps_with.as_deref() == Some(other_id.as_str()))
                            || (item.id == *other_id
                                && item.overlaps_with.as_deref() == Some(memory_id.as_str()))
                        {
                            item.overlaps_with = None;
                        }
                    }
                }
                if self.memories_request.is_some() {
                    self.memories_again = true;
                }
                out.push(Effect::Say("Kept both".into()));
                return true;
            }
            ServerFrame::Ack {
                request_id,
                result: CommandResult::MemoryConfirmed { memory },
            } => {
                self.memory_mutations.remove(request_id);
                if let Read::Ready(state) = &mut self.memories
                    && let Some(slot) = state.items.iter_mut().find(|m| m.id == memory.id)
                {
                    let preserved_overlap = slot.overlaps_with.clone();
                    *slot = memory.clone();
                    if slot.overlaps_with.is_none() {
                        slot.overlaps_with = preserved_overlap;
                    }
                }
                if self.memories_request.is_some() {
                    self.memories_again = true;
                }
                out.push(Effect::Say("Confirmed".into()));
                return true;
            }
            ServerFrame::Ack {
                request_id,
                result: CommandResult::Settings { settings },
            } if mine(&self.settings_request, request_id) => {
                self.settings_request = None;
                self.settings = Read::Ready(Box::new(settings.clone()));
                self.settings_read_again();
                return true;
            }
            ServerFrame::Error {
                request_id: Some(request_id),
                error,
            } if mine(&self.settings_request, request_id) => {
                self.settings_request = None;
                self.settings = Read::Failed(error.message.clone());
                self.settings_read_again();
                return true;
            }
            ServerFrame::Ack {
                request_id,
                result: CommandResult::SettingsChanged { outcome },
            } => {
                self.settings_changes.remove(request_id);
                // `Done`: the daemon announces what it did to every
                // client (`settings_updated`), which says it here too;
                // a sign-in step's answer is this device's alone.
                if self.sign_in_steps.remove(request_id)
                    && let SettingsOutcome::Done { message, .. } = outcome
                {
                    out.push(Effect::Say(message.clone()));
                }
                if let SettingsOutcome::AwaitingApproval {
                    approval_id,
                    other_device,
                } = outcome
                {
                    self.settings_waiting
                        .insert(approval_id.clone(), *other_device);
                    out.push(Effect::Say(
                        if *other_device {
                            "Approve it on another device, or on the daemon's computer"
                        } else {
                            "Waiting for your approval"
                        }
                        .into(),
                    ));
                }
                return true;
            }
            ServerFrame::Error {
                request_id: Some(request_id),
                error,
            } if self.settings_changes.contains(request_id) => {
                self.settings_changes.remove(request_id);
                self.sign_in_steps.remove(request_id);
                self.settings_error = Some(error.message.clone());
                // A refusal may be for a page out of date: read it again.
                if self.settings.is_ready() || cx.settings_open {
                    self.refresh_settings();
                }
                return true;
            }
            ServerFrame::Event {
                event: Event::SettingsUpdated { message, .. },
                ..
            } => {
                out.push(Effect::Say(message.clone()));
                if self.settings.is_ready() || cx.settings_open {
                    self.refresh_settings();
                }
                return true;
            }
            ServerFrame::Event {
                event: Event::ApprovalResolved { approval_id, .. },
                ..
            } if self.settings_waiting.contains_key(approval_id) => {
                self.settings_waiting.remove(approval_id);
            }
            ServerFrame::Event {
                event,
                session_id,
                at_ms,
                ..
            } => {
                // A turn starting or ending takes waiting messages in, and so
                // does a running turn that reads one (it arrives as the
                // owner's message, mid-turn).
                if let (
                    Some(session),
                    Event::TurnStarted { .. }
                    | Event::TurnCompleted { .. }
                    | Event::UserMessage { .. },
                ) = (session_id.as_deref(), event)
                    && self.queued.get(session).is_some_and(|q| !q.is_empty())
                {
                    self.refresh_queued(session);
                }
                self.note_activity(event, cx.now_ms);
                self.note_code(event, cx, out);
                self.note_reply(session_id.as_deref(), event, *at_ms, cx);
                // A question new to its team, as it is asked (read before the
                // reducer applies it).
                if let Event::TeamUpdated { team } = event {
                    let known: Vec<u64> = self
                        .state
                        .teams
                        .get(&team.tree)
                        .map(|before| before.questions.iter().map(|q| q.seq).collect())
                        .unwrap_or_default();
                    for q in team
                        .questions
                        .iter()
                        .filter(|q| !q.answered && !known.contains(&q.seq))
                    {
                        self.asked_live.insert(format!("{}:{}", team.tree, q.seq));
                    }
                }
            }
            // After a reload or a dropped connection: what running turns
            // have got to, so the turn's activity is not empty.
            ServerFrame::Snapshot { state, .. }
            | ServerFrame::Ack {
                result: CommandResult::Snapshot { state, .. },
                ..
            } => self.note_live_turns(&state.live_turns, cx.now_ms),
            _ => {}
        }
        false
    }

    /// A reply landed: unread unless the owner is looking at it; a stop
    /// asked for is over once its turn ends.
    fn note_reply(&mut self, session: Option<&str>, event: &Event, at_ms: u64, cx: &Context) {
        // In a conversation set to a coding agent, the agent's answer is its
        // run's card, not a message: its run ending (read before the
        // reducer applies it, so once) is the reply that landed.
        if let Event::RunUpdated { run } = event {
            let was_running = self
                .state
                .runs
                .get(&run.id)
                .is_some_and(|before| before.phase.is_running());
            let ended =
                !run.phase.is_running() && run.phase != aidaemon_client_protocol::RunPhase::Unknown;
            let set_to_agent = matches!(
                self.session_models.get(&run.session_id),
                Some(Read::Ready(model)) if matches!(model.model, ModelChoice::Agent { .. })
            );
            if was_running && ended && run.background && run.agent.is_some() && set_to_agent {
                let session = run.session_id.as_str();
                if !(cx.looking && cx.selected.as_deref() == Some(session)) {
                    self.unread.insert(session.to_owned());
                }
                self.finished = Some((session.to_owned(), cx.now_ms));
            }
            return;
        }
        let (session, done) = match event {
            Event::AssistantMessage { session_id, .. } => (session_id.as_str(), false),
            Event::TurnCompleted { .. } => match session {
                Some(session) => (session, true),
                None => return,
            },
            _ => return,
        };
        let looking = cx.looking && cx.selected.as_deref() == Some(session);
        if !looking {
            self.unread.insert(session.to_owned());
        }
        if done {
            self.stopping.remove(session);
            // Only an end worth a notification: a long turn, or one that
            // reported background work. A quick reply is read in the app.
            // Read before the reducer takes the turn off the conversation.
            let notable = self
                .state
                .sessions
                .get(session)
                .and_then(|view| view.live.as_ref())
                .is_some_and(|live| {
                    live.after_background
                        || (live.started_ms > 0
                            && at_ms.saturating_sub(live.started_ms)
                                >= crate::state::NOTABLE_TURN_MS)
                });
            if notable {
                self.finished = Some((session.to_owned(), cx.now_ms));
            }
        }
    }

    // ----- Setup ------------------------------------------------------------

    /// The daemon is in setup mode: only the model step is open.
    pub fn in_setup_mode(&self) -> bool {
        self.state
            .setup
            .as_ref()
            .is_some_and(|s| matches!(s.step, SetupStep::Model | SetupStep::Starting))
    }

    pub fn setup_step(&mut self, action: SetupAction) {
        // First run ends on the greeting.
        if matches!(action, SetupAction::SkipChannel | SetupAction::Finish) {
            self.open_greeting = true;
        }
        self.setup_step_later(action);
    }

    /// A setup step taken after first run (the chat step, from Settings):
    /// no greeting follows, so the next conversation is not opened.
    pub fn setup_step_later(&mut self, action: SetupAction) {
        self.setup_error = None;
        let id = self.send(Command::Setup { action });
        self.setup_request = Some(id);
    }

    pub fn setup_busy(&self) -> bool {
        self.setup_request.is_some()
    }

    // ----- Connecting a model on the running daemon (protocol 1.68) -------

    /// Whether a model of AIDaemon's own is connected (an older daemon
    /// always has one).
    pub fn model_connected(&self) -> bool {
        self.state.model_connected()
    }

    /// The connect panel's state, as the daemon last answered.
    pub fn model_setup(&self) -> Option<&aidaemon_client_protocol::SetupState> {
        self.state.model_setup.as_ref()
    }

    /// Take a model step on the running daemon (never the first-run setup
    /// page's).
    pub fn model_setup_step(&mut self, action: SetupAction) {
        self.model_setup_error = None;
        let id = self.send(Command::ModelSetup { action });
        self.model_setup_request = Some(id);
    }

    pub fn model_setup_busy(&self) -> bool {
        self.model_setup_request.is_some()
    }

    pub fn model_setup_error(&self) -> Option<&str> {
        self.model_setup_error.as_deref()
    }

    /// Whether this device was refused connecting a model for its standing:
    /// the owner connects one from their computer or a device that may
    /// answer every approval.
    pub fn model_setup_forbidden(&self) -> bool {
        self.model_setup_forbidden
    }

    /// Whether a message written in `session` (`None`: a new conversation)
    /// needs AIDaemon's model and none is connected: it is not set to a
    /// coding agent, and the composer does not address one.
    pub fn needs_model(&self, session: Option<&str>) -> bool {
        if self.model_connected() {
            return false;
        }
        if matches!(self.model_of(session).0, ModelChoice::Agent { .. }) {
            return false;
        }
        match session {
            None => true,
            Some(id) => {
                let summary_agent = self
                    .state
                    .sessions
                    .get(id)
                    .and_then(|view| view.summary.as_ref())
                    .is_some_and(|summary| summary.agent.is_some());
                !summary_agent && self.composer_target(id) == ComposerTarget::Aidaemon
            }
        }
    }

    /// With no model connected, a new code conversation that is still on
    /// automatic starts on the first coding agent ready (in the order the
    /// daemon lists them), so it needs no model. `true` when it moved.
    /// With a model, or no agent ready, nothing changes.
    pub fn default_new_code_to_agent(&mut self) -> bool {
        if self.model_connected() || self.new_model.0 != ModelChoice::Auto {
            return false;
        }
        let Some(first) = self
            .models
            .ready()
            .and_then(|options| options.agents.first())
            .map(|agent| agent.id.clone())
        else {
            return false;
        };
        self.new_model.0 = ModelChoice::Agent { agent: first };
        true
    }

    /// A message refused because no model is connected, once: the composer
    /// puts its text back (its files are back on the draft already).
    pub fn take_refused_draft(&mut self) -> Option<RefusedDraft> {
        self.refused_draft.take()
    }

    /// The send `request_id` was refused for want of a model: the daemon
    /// has none (whatever it said before), and the message goes back to its
    /// composer with its files and, for a new conversation, the model
    /// picked for it.
    fn refused_for_no_model(&mut self, request_id: &str) {
        self.state.model_missing = true;
        let (session, text, _) = if self.starting.as_deref() == Some(request_id) {
            self.starting = None;
            if let Some(pick) = self.starting_model.take() {
                self.new_model = pick;
            }
            let (text, attachments) = self.starting_echo.take().unwrap_or_default();
            (None, text, attachments)
        } else if let Some((session, sent)) = self.sending.iter().find_map(|(session, list)| {
            list.iter()
                .find(|s| s.request_id == request_id)
                .map(|sent| (session.clone(), sent.clone()))
        }) {
            (Some(session), sent.text, sent.attachments)
        } else {
            return;
        };
        self.refused_draft = Some(RefusedDraft { session, text });
    }

    // ----- Reads the pages ask for -----------------------------------------

    pub fn refresh_system(&mut self) {
        if self.system_request.is_some() {
            return;
        }
        if !matches!(self.system, SystemRead::Ready { .. }) {
            self.system = SystemRead::Loading;
        }
        self.system_request = Some(self.send(Command::GetSystem));
    }

    /// Tokens used on `today` (a UTC date, as usage days are), when the
    /// System read has them.
    pub fn tokens_on(&self, today: &str) -> Option<u64> {
        let SystemRead::Ready { status, .. } = &self.system else {
            return None;
        };
        Some(
            status
                .usage
                .iter()
                .filter(|d| d.day == today)
                .map(|d| d.input_tokens + d.output_tokens)
                .sum(),
        )
    }

    /// Open run `run_id`'s view: its record is read now and again each time
    /// the run moves, until [`Self::close_run`].
    pub fn open_run(&mut self, run_id: &str) {
        if self.run_view_of.as_deref() != Some(run_id) {
            self.run_view = Read::Loading;
            self.run_view_of = Some(run_id.to_string());
        }
        self.run_view_request = Some(self.send(Command::GetRun {
            run_id: run_id.to_string(),
        }));
    }

    pub fn close_run(&mut self) {
        self.run_view_of = None;
        self.run_view_request = None;
        self.run_view = Read::NotYet;
    }

    /// The run whose view is open.
    pub fn open_run_id(&self) -> Option<&str> {
        self.run_view_of.as_deref()
    }

    pub fn refresh_automations(&mut self) {
        if self.automations_request.is_some() {
            return;
        }
        if !self.automations.is_ready() {
            self.automations = Read::Loading;
        }
        self.automations_request = Some(self.send(Command::ListAutomations));
    }

    /// Pause, resume, cancel or run one automation now; the answer brings
    /// the list as it is after, and a note of what happened.
    /// A list read still out is superseded (the change's answer brings the
    /// list); only another change in flight holds it back.
    pub fn change_automation(&mut self, id: &str, change: AutomationChange) {
        if self.automation_busy.is_some() {
            return;
        }
        self.automation_busy = Some(id.to_owned());
        self.automations_request = Some(self.send(Command::ChangeAutomation {
            automation_id: id.to_owned(),
            change,
        }));
    }

    /// Rename, reschedule or re-instruct one automation; a `None` field
    /// stays as it is. `false` when another change is still in flight.
    pub fn edit_automation(
        &mut self,
        id: &str,
        name: Option<String>,
        when: Option<String>,
        instructions: Option<String>,
        notify: Option<AutomationNotify>,
    ) -> bool {
        if self.automation_busy.is_some() {
            return false;
        }
        self.automation_busy = Some(id.to_owned());
        self.automations_request = Some(self.send(Command::EditAutomation {
            automation_id: id.to_owned(),
            name,
            when,
            instructions,
            notify,
        }));
        true
    }

    /// Runs that finished after `seen_ms` (when the owner last looked at
    /// the automations) with something to read: a report, or a failure.
    /// A quiet run with nothing to say is not news.
    pub fn automation_news(&self, seen_ms: u64) -> usize {
        self.automations.ready().map_or(0, |all| {
            all.iter()
                .flat_map(|a| a.recent_runs.iter())
                .filter(|run| run_is_news(run, seen_ms))
                .count()
        })
    }

    /// Whether the connected daemon supports inline memory editing, archiving,
    /// and restore (protocol 1.61).
    pub fn can_manage_memories(&self) -> bool {
        self.daemon_version
            .is_some_and(|v| v.major == 1 && v.minor >= MEMORY_LIFECYCLE_MINOR)
    }

    /// Whether the connected daemon supports memory review triage: merging
    /// duplicates, dismissing overlaps, and confirming inferred facts (protocol 1.74).
    pub fn can_triage_memories(&self) -> bool {
        self.daemon_version
            .is_some_and(|v| v.major == 1 && v.minor >= MEMORY_TRIAGE_MINOR)
    }

    pub fn refresh_memories(&mut self) {
        if self.memories_request.is_some() {
            self.memories_again = true;
            return;
        }
        if !self.memories.is_ready() {
            self.memories = Read::Loading;
        }
        self.memories_request = Some(self.send(Command::ListMemories));
    }

    pub fn forget_memory(&mut self, id: &str) {
        let req = self.send(Command::ForgetMemory {
            memory_id: id.to_owned(),
        });
        self.memory_mutations.insert(req);
    }

    pub fn edit_memory(&mut self, id: &str, value: &str) {
        if !self.can_manage_memories() {
            return;
        }
        let req = self.send(Command::EditMemory {
            memory_id: id.to_owned(),
            value: value.to_owned(),
        });
        self.memory_mutations.insert(req);
    }

    pub fn archive_memory(&mut self, id: &str) {
        if !self.can_manage_memories() {
            return;
        }
        let req = self.send(Command::ArchiveMemory {
            memory_id: id.to_owned(),
        });
        self.memory_mutations.insert(req);
    }

    pub fn restore_memory(&mut self, id: &str) {
        if !self.can_manage_memories() {
            return;
        }
        let req = self.send(Command::RestoreMemory {
            memory_id: id.to_owned(),
        });
        self.memory_mutations.insert(req);
    }

    pub fn merge_memory(&mut self, fold_id: &str, keep_id: &str) {
        if !self.can_triage_memories() || fold_id == keep_id {
            return;
        }
        let req = self.send(Command::MergeMemory {
            fold_id: fold_id.to_owned(),
            keep_id: keep_id.to_owned(),
        });
        self.memory_mutations.insert(req);
    }

    pub fn dismiss_memory_overlap(&mut self, memory_id: &str, other_id: &str) {
        if !self.can_triage_memories() || memory_id == other_id {
            return;
        }
        let req = self.send(Command::DismissMemoryOverlap {
            memory_id: memory_id.to_owned(),
            other_id: other_id.to_owned(),
        });
        self.memory_mutations.insert(req);
    }

    pub fn confirm_memory(&mut self, id: &str) {
        if !self.can_triage_memories() {
            return;
        }
        let req = self.send(Command::ConfirmMemory {
            memory_id: id.to_owned(),
        });
        self.memory_mutations.insert(req);
    }

    pub fn refresh_settings(&mut self) {
        if self.settings_request.is_some() {
            self.settings_again = true;
            return;
        }
        if !self.settings.is_ready() {
            self.settings = Read::Loading;
        }
        self.settings_request = Some(self.send(Command::GetSettings));
    }

    fn settings_read_again(&mut self) {
        if std::mem::take(&mut self.settings_again) {
            self.refresh_settings();
        }
    }

    /// Ask the daemon to make `change`; the answer arrives as a note, and
    /// the settings read again when it lands.
    pub fn change_settings(&mut self, change: SettingsChange) {
        self.settings_error = None;
        let step = is_sign_in_step(&change)
            && self
                .daemon_version
                .is_some_and(|v| v.major == 1 && v.minor >= OWN_SIGN_IN_ANSWER_MINOR);
        let id = self.send(Command::ChangeSettings { change });
        if step {
            self.sign_in_steps.insert(id.clone());
        }
        self.settings_changes.insert(id);
    }

    /// Set coding agent `agent`'s permission mode. Picking the mode it
    /// already has, or one it does not offer, sends nothing; full access
    /// is asked first by the daemon (`SettingsOutcome::AwaitingApproval`).
    pub fn set_agent_mode(&mut self, agent: &str, mode: AgentMode) {
        if let Read::Ready(settings) = &self.settings
            && let Some(known) = settings.coding_agents.iter().find(|a| a.name == agent)
        {
            // A daemon with a permission level lists what may be picked
            // under it; the daemon refuses the rest anyway.
            let pickable = if settings.permission_level.is_some() {
                &known.within_level
            } else {
                &known.modes
            };
            if (known.mode == Some(mode) && !known.same_as_aidaemon) || !pickable.contains(&mode) {
                return;
            }
        }
        self.change_settings(SettingsChange::SetAgentMode {
            agent: agent.to_owned(),
            mode,
        });
    }

    /// Set AIDaemon's permission level. Nothing is sent when it is already
    /// that level or the daemon predates levels (its settings carry none);
    /// a wider level is asked first by the daemon.
    pub fn set_permission_level(&mut self, level: PermissionLevel) {
        match &self.settings {
            Read::Ready(settings) if settings.permission_level.is_some() => {
                if settings.permission_level == Some(level) {
                    return;
                }
            }
            _ => return,
        }
        self.change_settings(SettingsChange::SetPermissionLevel { level });
    }

    /// Have coding agent `agent` follow AIDaemon's level ("same as
    /// AIDaemon"). Nothing is sent to a daemon that predates levels.
    pub fn set_agent_same(&mut self, agent: &str) {
        let Read::Ready(settings) = &self.settings else {
            return;
        };
        if settings.permission_level.is_none()
            || settings
                .coding_agents
                .iter()
                .any(|a| a.name == agent && a.same_as_aidaemon)
        {
            return;
        }
        self.change_settings(SettingsChange::AgentSameAsAidaemon {
            agent: agent.to_owned(),
        });
    }

    /// Set the model coding agent `agent` works with (`None`: its own
    /// default). Nothing is sent for one that takes no model or already
    /// has it, or to a daemon that predates agent models.
    pub fn set_agent_model(&mut self, agent: &str, model: Option<String>) {
        let Read::Ready(settings) = &self.settings else {
            return;
        };
        let model = model
            .map(|model| model.trim().to_owned())
            .filter(|model| !model.is_empty());
        let Some(current) = settings.coding_agents.iter().find(|a| a.name == agent) else {
            return;
        };
        if !current.takes_model || current.model == model {
            return;
        }
        self.change_settings(SettingsChange::SetAgentModel {
            agent: agent.to_owned(),
            model,
        });
    }

    /// Set the thinking level coding agent `agent` works at (`None`: its
    /// model's own default). Nothing is sent for one that takes no model
    /// or already has that level, nor for a level the model it runs does
    /// not list (`agent_runs_model`); the daemon checks it again.
    pub fn set_agent_effort(&mut self, agent: &str, effort: Option<String>) {
        let Read::Ready(settings) = &self.settings else {
            return;
        };
        let effort = effort
            .map(|effort| effort.trim().to_owned())
            .filter(|effort| !effort.is_empty());
        let Some(current) = settings.coding_agents.iter().find(|a| a.name == agent) else {
            return;
        };
        if !current.takes_model || current.effort == effort {
            return;
        }
        if let Some(level) = &effort
            && !agent_runs_model(current)
                .is_some_and(|model| model.efforts.iter().any(|e| &e.id == level))
        {
            return;
        }
        self.change_settings(SettingsChange::SetAgentEffort {
            agent: agent.to_owned(),
            effort,
        });
    }

    /// Set how coding agent `agent` signs in. `key`: the key it signs in
    /// with, stored first (a key sign-in with none saved needs one; a
    /// blank key is no key). Nothing is sent for a way it doesn't offer,
    /// or for the sign-in it already has with no new key.
    pub fn set_agent_sign_in(&mut self, agent: &str, sign_in: AgentSignIn, key: Option<String>) {
        let Read::Ready(settings) = &self.settings else {
            return;
        };
        let Some(current) = settings.coding_agents.iter().find(|a| a.name == agent) else {
            return;
        };
        let key = key
            .map(|key| key.trim().to_owned())
            .filter(|key| !key.is_empty());
        let offered = sign_in == AgentSignIn::Own || current.sign_ins.contains(&sign_in);
        if !offered || (current.sign_in == sign_in && key.is_none()) {
            return;
        }
        self.change_settings(SettingsChange::SetAgentSignIn {
            agent: agent.to_owned(),
            sign_in,
            key: key.map(SecretText),
        });
    }

    /// Ask every coding agent again whether it can do work now. The
    /// daemon answers like any settings change, and the settings it
    /// announces carry each agent's new readiness.
    pub fn check_agents(&mut self) {
        self.change_settings(SettingsChange::CheckAgents);
    }

    /// Check for a newer version of the daemon now (protocol 1.89). The
    /// settings it announces carry what the check found (`updates`).
    pub fn check_for_update(&mut self) {
        self.change_settings(SettingsChange::CheckForUpdate);
    }

    /// Install the newer version the daemon's last check found, which
    /// restarts it (protocol 1.89). It asks the owner first.
    pub fn install_update(&mut self) {
        self.change_settings(SettingsChange::InstallUpdate);
    }

    /// Whether the connected daemon supports in-app Google Workspace connect,
    /// cancel and disconnect from Settings (protocol 1.86). Returns `true`
    /// before a `welcome` arrives so offline/test states are not mislabelled.
    pub fn can_connect_google_workspace(&self) -> bool {
        self.daemon_version
            .is_none_or(|v| v.major == 1 && v.minor >= GOOGLE_WORKSPACE_CONNECT_MINOR)
    }

    /// Save Google Workspace Personal Mode OAuth client credentials (when
    /// supplied), start browser sign-in for `profile` with `scopes`, and enable
    /// its 9 remote MCP servers once sign-in finishes (protocol 1.86).
    pub fn connect_google_workspace(
        &mut self,
        profile: &str,
        scopes: Vec<String>,
        client_id: Option<String>,
        client_secret: Option<String>,
    ) {
        if !self.can_connect_google_workspace() {
            return;
        }
        let client_id = client_id
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());
        let client_secret = client_secret
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .map(SecretText);
        self.change_settings(SettingsChange::ConnectGoogleWorkspace {
            profile: profile.trim().to_owned(),
            scopes,
            client_id,
            client_secret,
        });
    }

    /// Whether the daemon finishes a waiting Google Workspace sign-in from the
    /// address Google's last page opened, pasted here (protocol 1.88).
    pub fn can_finish_google_sign_in_from_address(&self) -> bool {
        self.daemon_version
            .is_none_or(|v| v.major == 1 && v.minor >= GOOGLE_SIGN_IN_PASTE_MINOR)
    }

    /// Finish the waiting Google Workspace sign-in with the address its
    /// browser ended on, from a device where that page could not load
    /// (protocol 1.88). Nothing is sent for an empty address.
    pub fn finish_google_workspace_sign_in(&mut self, address: &str) {
        let address = address.trim();
        if address.is_empty() || !self.can_finish_google_sign_in_from_address() {
            return;
        }
        self.change_settings(SettingsChange::FinishGoogleWorkspaceSignIn {
            address: SecretText(address.to_owned()),
        });
    }

    /// Cancel an in-progress Google Workspace sign-in (protocol 1.86).
    pub fn cancel_google_workspace_sign_in(&mut self) {
        if !self.can_connect_google_workspace() {
            return;
        }
        self.change_settings(SettingsChange::CancelGoogleWorkspaceSignIn);
    }

    /// Disconnect a Google Workspace profile, purge its derived memory and
    /// remove its Workspace MCP servers (protocol 1.86).
    pub fn disconnect_google_workspace(&mut self, profile: &str) {
        if !self.can_connect_google_workspace() {
            return;
        }
        self.change_settings(SettingsChange::DisconnectGoogleWorkspace {
            profile: profile.trim().to_owned(),
        });
    }

    /// A settings change was sent and has no answer yet.
    pub fn settings_busy(&self) -> bool {
        !self.settings_changes.is_empty()
    }

    /// Ask for messages matching `query`, in every conversation.
    pub fn search_messages(&mut self, query: &str) {
        let query = query.trim().to_owned();
        if query.chars().count() < 2 {
            self.search_request = None;
            self.search = SearchRead::Idle;
            return;
        }
        self.search = SearchRead::Loading(query.clone());
        self.search_request = Some(self.send(Command::SearchMessages { query, limit: 30 }));
    }

    // ----- A project's files ----------------------------------------------------

    /// Read folder `path` (relative, `""` for the folder itself) of project
    /// `project_id`, as conversation `session` sees it (its own worktree,
    /// when it works in one). What was shown stays until the answer,
    /// unless it was another project's.
    pub fn list_project_files(
        &mut self,
        project_id: &str,
        session: Option<&str>,
        path: &str,
        ignored: bool,
    ) {
        let command = Command::ListProjectFiles {
            project_id: project_id.to_owned(),
            path: (!path.is_empty()).then(|| path.to_owned()),
            ignored,
            session_id: session.map(str::to_owned),
        };
        if self.files_dir_request.is_some() && self.files_dir_asked.as_ref() == Some(&command) {
            return;
        }
        if self
            .files_dir
            .ready()
            .is_none_or(|dir| dir.project_id != project_id)
        {
            self.files_dir = Read::Loading;
        }
        self.files_dir_asked = Some(command.clone());
        self.files_dir_request = Some(self.send(command));
    }

    // ----- The daemon's folders -------------------------------------------------

    /// Whether the daemon lists its folders for the folder chooser
    /// (protocol 1.93).
    pub fn can_browse_folders(&self) -> bool {
        self.daemon_version
            .is_some_and(|v| v.major == 1 && v.minor >= FOLDERS_MINOR)
    }

    /// Read the daemon's folder `path` (absolute, `~` or `~/…`; `None`: the
    /// home folder) for the folder chooser. What shows stays until the
    /// answer; a failed read is cleared at once.
    pub fn list_folders(&mut self, path: Option<&str>, hidden: bool) {
        if !self.can_browse_folders() {
            return;
        }
        let command = Command::ListFolders {
            path: path.map(str::to_owned),
            hidden,
        };
        if self.folders_request.is_some() && self.folders_asked.as_ref() == Some(&command) {
            return;
        }
        if !self.folders.is_ready() {
            self.folders = Read::Loading;
        }
        self.folders_asked = Some(command.clone());
        self.folders_request = Some(self.send(command));
    }

    /// Make folder `name` in the daemon's folder `parent`; the chooser
    /// then shows the new folder.
    pub fn make_folder(&mut self, parent: &str, name: &str) {
        if !self.can_browse_folders() {
            return;
        }
        let command = Command::MakeFolder {
            parent: parent.to_owned(),
            name: name.trim().to_owned(),
        };
        self.folders_asked = Some(command.clone());
        self.folders_request = Some(self.send(command));
    }

    /// The folder chooser closed: forget what it showed.
    pub fn close_folders(&mut self) {
        self.folders = Read::NotYet;
        self.folders_request = None;
        self.folders_asked = None;
    }

    /// Read file `path` of project `project_id`, as conversation `session`
    /// sees it.
    pub fn read_project_file(&mut self, project_id: &str, session: Option<&str>, path: &str) {
        let command = Command::ReadProjectFile {
            project_id: project_id.to_owned(),
            path: path.to_owned(),
            session_id: session.map(str::to_owned),
        };
        if self.files_file_request.is_some() && self.files_file_asked.as_ref() == Some(&command) {
            return;
        }
        self.files_file = Read::Loading;
        self.files_file_asked = Some(command.clone());
        self.files_file_request = Some(self.send(command));
    }

    /// The open project file's link (a picture or PDF) failed to load at
    /// `now_ms`: links expire, and all stop when a device is revoked, so
    /// read the file again for a freshly signed one, keeping what shows
    /// until it comes. As [`Client::resign_files`]: once per batch of
    /// links, not again within [`RESIGN_AGAIN_MS`]; whether it asked.
    pub fn resign_project_file(&mut self, now_ms: u64) -> bool {
        let Some(command) = self.files_file_asked.clone() else {
            return false;
        };
        if !self.is_online() || self.files_file_request.is_some() {
            return false;
        }
        if let Some((asked, at)) = &self.files_file_resigned
            && *asked == command
            && now_ms.saturating_sub(*at) < RESIGN_AGAIN_MS
        {
            return false;
        }
        self.files_file_resigned = Some((command.clone(), now_ms));
        self.files_file_request = Some(self.send(command));
        true
    }

    /// Close the open file; an answer still on its way is dropped.
    pub fn close_project_file(&mut self) {
        self.files_file_request = None;
        self.files_file = Read::NotYet;
    }

    // ----- Changes ------------------------------------------------------------

    /// Read `selected`'s changes again; one read at a time, and one more
    /// after it when asked meanwhile.
    pub fn refresh_changes(&mut self, selected: Option<&str>) {
        let Some(session_id) = selected else {
            self.changes_of = None;
            self.changes = Read::NotYet;
            return;
        };
        if self.changes_request.is_some() {
            self.changes_again = true;
            return;
        }
        if self.changes_of.as_deref() != Some(session_id) || !self.changes.is_ready() {
            self.changes = Read::Loading;
        }
        self.changes_of = Some(session_id.to_owned());
        self.changes_request = Some(self.send(Command::GetChanges {
            session_id: session_id.to_owned(),
        }));
    }

    /// Read `selected`'s changes unless those held are its own and current.
    pub fn refresh_changes_if_stale(&mut self, selected: Option<&str>) {
        if self.changes_of.as_deref() != selected {
            self.refresh_changes(selected);
        }
    }

    /// How many files `selected` has changed, once read.
    pub fn changed_files(&self, selected: &str) -> Option<usize> {
        if self.changes_of.as_deref() != Some(selected) {
            return None;
        }
        self.changes
            .ready()
            .map(|changes| changes.repos.iter().map(|r| r.files.len()).sum())
    }

    /// Who works in Code conversation `id`, as a list shows them: first
    /// the one its messages go to by default (the coding agent it is set to,
    /// else AIDaemon), then every other coding agent whose sessions worked
    /// there (its kept runs, [`SessionSummary::run_agents`](aidaemon_client_protocol::SessionSummary::run_agents), and any run since),
    /// each once, in the order each first started. Empty for a chat.
    pub fn workers(&self, id: &str) -> Vec<Worker> {
        if !self.is_coding(id) {
            return Vec::new();
        }
        let summary = self
            .state
            .sessions
            .get(id)
            .and_then(|view| view.summary.as_ref());
        let pinned = summary.and_then(|s| s.agent.clone());
        // The pinned agent by its id (typed).
        let option = |id: &str| {
            self.models
                .ready()
                .and_then(|options| options.agents.iter().find(|a| a.id == id))
        };
        let mut workers = vec![match &pinned {
            Some(agent) => Worker {
                name: self.agent_display_name(agent),
                mark: option(agent).and_then(|a| a.mark.clone()),
                aidaemon: false,
            },
            None => Worker {
                name: "AIDaemon".to_owned(),
                mark: None,
                aidaemon: true,
            },
        }];
        // Each agent with its mark as its runs record them: kept ones, then
        // any run since.
        let kept = summary.map(|s| s.run_agents.clone()).unwrap_or_default();
        let live = self.state.runs_for(id).into_iter().filter_map(|run| {
            Some(aidaemon_client_protocol::RunAgent {
                name: run.agent.clone()?,
                mark: run.agent_mark.clone(),
            })
        });
        for agent in kept.into_iter().chain(live) {
            // One agent is one name: the daemon writes a run's agent name
            // from the agent itself (`CodingAgent::name`), the same name the
            // pinned agent's option carries.
            let same = |w: &Worker| !w.aidaemon && w.name == agent.name;
            if pinned
                .as_deref()
                .is_some_and(|pin| self.agent_matches(pin, &agent.name))
                || workers.iter().any(same)
            {
                continue;
            }
            workers.push(Worker {
                name: agent.name,
                mark: agent.mark,
                aidaemon: false,
            });
        }
        workers
    }

    /// Whether conversation `id` is a Code conversation: it works in a
    /// project's folder (typed, from its project), whoever does the work
    /// there, a coding agent or AIDaemon. Anything else is a chat, even one
    /// whose turns wrote files.
    pub fn is_coding(&self, id: &str) -> bool {
        self.session_project(id)
            .and_then(|p| self.state.projects.get(&p))
            .is_some_and(|p| p.path.is_some())
    }

    /// A tool that can change files finished in the selected session: the
    /// changes read again, and the turn's first file write shows them.
    fn note_code(&mut self, event: &Event, cx: &Context, out: &mut Vec<Effect>) {
        let (turn_id, name) = match event {
            Event::TurnStatus {
                turn_id,
                status: TurnStatus::ToolCompleted { name, .. },
            } => (turn_id, Some(name.as_str())),
            Event::TurnCompleted { turn_id, .. } => (turn_id, None),
            _ => return,
        };
        let session = self.turns.get(turn_id).map(|log| log.session_id.clone());
        if session.is_none() || session != cx.selected {
            return;
        }
        if let Some(name) = name {
            if !CHANGING_TOOLS.contains(&name) {
                return;
            }
            if WRITING_TOOLS.contains(&name) && self.changes_shown.insert(turn_id.clone()) {
                // Only a Code conversation has Changes to show.
                if let Some(session) = session.as_ref().filter(|s| self.is_coding(s)) {
                    out.push(Effect::OpenChanges(session.clone()));
                }
                // Showing them reads them.
                self.refresh_changes(cx.selected.as_deref());
                return;
            }
        }
        if cx.changes_visible {
            self.refresh_changes(cx.selected.as_deref());
        } else {
            // Read on next showing.
            self.changes_of = None;
        }
    }

    // ----- Turns' activity ----------------------------------------------------

    /// The latest turn of `session` this client saw.
    pub fn latest_turn(&self, session: &str) -> Option<&TurnLog> {
        self.turns
            .values()
            .filter(|log| log.session_id == session)
            .max_by_key(|log| log.started_ms)
    }

    /// Activity for running turns this client did not see start: their
    /// tools in order, then what they are doing now. Turns it already
    /// follows keep their own record.
    fn note_live_turns(&mut self, live: &[LiveTurnState], now: u64) {
        for turn in live {
            if self.turns.contains_key(&turn.turn_id) {
                continue;
            }
            self.note_activity(
                &Event::TurnStarted {
                    turn_id: turn.turn_id.clone(),
                    session_id: turn.session_id.clone(),
                    origin: String::new(),
                },
                now,
            );
            let last = turn.tools.len().saturating_sub(1);
            for (n, name) in turn.tools.iter().enumerate() {
                // The current status names the last tool with its summary.
                let status = match &turn.status {
                    Some(status @ TurnStatus::ToolStarted { name: now, .. })
                        if n == last && now == name =>
                    {
                        status.clone()
                    }
                    _ => TurnStatus::tool_started(name.clone(), "", None),
                };
                self.note_activity(
                    &Event::TurnStatus {
                        turn_id: turn.turn_id.clone(),
                        status,
                    },
                    now,
                );
            }
            if let Some(status) = &turn.status
                && !matches!(status, TurnStatus::ToolStarted { .. })
            {
                self.note_activity(
                    &Event::TurnStatus {
                        turn_id: turn.turn_id.clone(),
                        status: status.clone(),
                    },
                    now,
                );
            }
        }
    }

    fn note_activity(&mut self, event: &Event, now: u64) {
        let (turn_id, kind, title, detail) = match event {
            Event::TurnStarted {
                turn_id,
                session_id,
                ..
            } => {
                self.turns.insert(
                    turn_id.clone(),
                    TurnLog {
                        session_id: session_id.clone(),
                        started_ms: now,
                        ..TurnLog::default()
                    },
                );
                return;
            }
            Event::TurnCompleted { turn_id, .. } => {
                if let Some(log) = self.turns.get_mut(turn_id) {
                    log.done = true;
                }
                return;
            }
            Event::TurnStatus { turn_id, status } => {
                let (kind, title, detail) = match status {
                    TurnStatus::Thinking => {
                        (ActivityKind::Thinking, "Thinking".into(), String::new())
                    }
                    TurnStatus::ToolStarted { name, summary, .. } => {
                        (ActivityKind::Tool, name.clone(), summary.clone())
                    }
                    TurnStatus::ToolProgress { name, chunk } => {
                        (ActivityKind::Output, name.clone(), chunk.clone())
                    }
                    TurnStatus::ToolCompleted { name, summary, .. } => {
                        (ActivityKind::ToolDone, name.clone(), summary.clone())
                    }
                    TurnStatus::PlanStep {
                        step,
                        total,
                        description,
                        ..
                    } => (
                        ActivityKind::Plan,
                        format!("Step {} of {total}", step + 1),
                        description.clone(),
                    ),
                    TurnStatus::Checklist { text } => {
                        (ActivityKind::Plan, "Plan".into(), text.clone())
                    }
                    TurnStatus::Note { text } | TurnStatus::ToolHandedOff { text, .. } => {
                        (ActivityKind::Note, "Note".into(), text.clone())
                    }
                    TurnStatus::Unknown => return,
                };
                (turn_id, kind, title, detail)
            }
            _ => return,
        };
        self.next_activity += 1;
        let id = self.next_activity;
        let Some(log) = self.turns.get_mut(turn_id) else {
            return;
        };
        // Progress of one tool folds into its last output row.
        if kind == ActivityKind::Output
            && let Some(last) = log.items.last_mut()
            && last.kind == ActivityKind::Output
            && last.title == title
        {
            last.detail.push_str(&detail);
            return;
        }
        log.items.push(Activity {
            id,
            kind,
            title,
            detail,
            at_ms: now,
        });
    }

    // ----- Projects and bots ------------------------------------------------

    // ----- A conversation's model ------------------------------------------

    /// Read the providers and models a conversation can answer with.
    pub fn refresh_models(&mut self) {
        if self.models_request.is_some() {
            return;
        }
        if !self.models.is_ready() {
            self.models = Read::Loading;
        }
        self.models_request = Some(self.send(Command::ListModels));
    }

    /// Whether `session` (`None`: a new conversation) can be set to a
    /// model: only the app's own conversations can.
    pub fn can_pick_model(&self, session: Option<&str>) -> bool {
        session.is_none_or(|id| id.starts_with("app:"))
    }

    /// Read what `session` answers with, once.
    pub fn load_session_model(&mut self, session: &str) {
        if !self.can_pick_model(Some(session)) || self.session_models.contains_key(session) {
            return;
        }
        self.session_models
            .insert(session.to_owned(), Read::Loading);
        let id = self.send(Command::GetSessionModel {
            session_id: session.to_owned(),
        });
        self.session_model_requests.insert(id, session.to_owned());
    }

    /// The model and effort `session` (`None`: a new conversation) answers
    /// with, as far as this client knows.
    pub fn model_of(&self, session: Option<&str>) -> (ModelChoice, Effort) {
        match session {
            None => self.new_model.clone(),
            Some(id) => self
                .session_models
                .get(id)
                .and_then(Read::ready)
                .map(|m| (m.model.clone(), m.effort))
                .unwrap_or_default(),
        }
    }

    /// The efforts `model` takes besides automatic: a pinned model's own;
    /// automatic, those of the main provider's first model; a coding agent,
    /// none (it keeps its own).
    pub fn efforts_of(&self, model: &ModelChoice) -> Vec<Effort> {
        let Some(options) = self.models.ready() else {
            return Vec::new();
        };
        match model {
            ModelChoice::Agent { .. } => Vec::new(),
            ModelChoice::Pinned { provider, model } => options
                .providers
                .iter()
                .find(|p| p.id == *provider)
                .and_then(|p| p.models.iter().find(|m| m.id == *model))
                .map(|m| m.efforts.clone())
                .unwrap_or_default(),
            _ => options
                .providers
                .first()
                .and_then(|p| p.models.first())
                .map(|m| m.efforts.clone())
                .unwrap_or_default(),
        }
    }

    /// Set what `session` (`None`: the next new conversation) answers
    /// with; a `None` stays as it is. An effort the new model does not take
    /// goes back to automatic.
    pub fn set_session_model(
        &mut self,
        session: Option<&str>,
        model: Option<ModelChoice>,
        effort: Option<Effort>,
    ) {
        if !self.can_pick_model(session) {
            return;
        }
        let (mut next_model, mut next_effort) = self.model_of(session);
        if let Some(model) = model.clone() {
            next_model = model;
        }
        if let Some(effort) = effort {
            next_effort = effort;
        }
        if next_effort != Effort::Auto && !self.efforts_of(&next_model).contains(&next_effort) {
            next_effort = Effort::Auto;
        }
        let Some(session) = session else {
            self.new_model = (next_model, next_effort);
            return;
        };
        match &next_model {
            ModelChoice::Agent { agent } => {
                // Another agent than the conversation's takes it over (its
                // own earlier session here goes on); the same one again is
                // a new session of it.
                let same = matches!(
                    self.model_of(Some(session)).0,
                    ModelChoice::Agent { agent: now } if now == *agent
                );
                let agent = agent.clone();
                self.composer_targets.insert(
                    session.to_owned(),
                    if same {
                        ComposerTarget::NewAgent { agent }
                    } else {
                        ComposerTarget::SwitchAgent { agent }
                    },
                );
            }
            ModelChoice::Auto | ModelChoice::Pinned { .. } | ModelChoice::Unknown => {
                self.composer_targets
                    .insert(session.to_owned(), ComposerTarget::Aidaemon);
            }
        }
        self.pending_new_sessions.remove(session);
        self.pending_continuations.remove(session);
        self.pending_switches.remove(session);
        self.session_models.insert(
            session.to_owned(),
            Read::Ready(SessionModel {
                session_id: session.to_owned(),
                model: next_model,
                effort: next_effort,
            }),
        );
        let id = self.send(Command::SetSessionModel {
            session_id: session.to_owned(),
            model,
            effort: Some(next_effort),
        });
        self.session_model_requests.insert(id, session.to_owned());
    }

    /// The owner's projects, by name.
    pub fn projects(&self) -> Vec<ProjectSummary> {
        let mut projects: Vec<ProjectSummary> = self.state.projects.values().cloned().collect();
        projects.sort_by_key(|p| p.name.to_lowercase());
        projects
    }

    /// The project a conversation is in.
    pub fn session_project(&self, session: &str) -> Option<String> {
        self.state
            .sessions
            .get(session)
            .and_then(|v| v.summary.as_ref())
            .and_then(|summary| summary.project_id.clone())
    }

    /// The name of the coding agent `session` is set to (protocol 1.52):
    /// its name from the daemon's agents, else its id until they are read.
    /// `None`: AIDaemon answers it.
    pub fn session_agent(&self, session: &str) -> Option<String> {
        let id = self
            .state
            .sessions
            .get(session)
            .and_then(|v| v.summary.as_ref())
            .and_then(|summary| summary.agent.clone())?;
        Some(
            self.models
                .ready()
                .and_then(|options| options.agents.iter().find(|a| a.id == id))
                .map_or(id, |agent| agent.name.clone()),
        )
    }

    /// The project whose folder holds `folder` (the innermost).
    pub fn project_of_folder(&self, folder: &str) -> Option<String> {
        let here = folder.trim_end_matches('/');
        self.state
            .projects
            .values()
            .filter_map(|p| {
                let path = p.path.as_deref()?.trim_end_matches('/');
                (here == path || here.starts_with(&format!("{path}/")))
                    .then_some((path.len(), p.id.clone()))
            })
            .max_by_key(|(len, _)| *len)
            .map(|(_, id)| id)
    }

    /// Make a project (`project_id` `None`) or save one's name and folder
    /// (an empty folder removes it); with `create_folder`, the daemon makes
    /// a missing folder. `false` when it has no name.
    pub fn save_project(
        &mut self,
        project_id: Option<String>,
        name: &str,
        path: &str,
        create_folder: bool,
    ) -> bool {
        let name = name.trim();
        if name.is_empty() {
            self.clear_project_error();
            self.project_error = Some("Give the project a name".to_owned());
            return false;
        }
        let path = path.trim();
        self.project_path = Some(path.to_owned());
        let command = match project_id {
            Some(project_id) => Command::UpdateProject {
                project_id,
                name: Some(name.to_owned()),
                path: Some(path.to_owned()),
                create_folder,
            },
            None => Command::CreateProject {
                name: name.to_owned(),
                path: (!path.is_empty()).then(|| path.to_owned()),
                create_folder,
            },
        };
        self.project_request = Some(self.send(command));
        true
    }

    /// Forget the project form's refusal.
    pub fn clear_project_error(&mut self) {
        self.project_error = None;
        self.project_missing_folder = None;
    }

    /// Delete a project: its conversations go to no project and its folder
    /// stays. The daemon's answer says it, or why not.
    pub fn delete_project(&mut self, project_id: &str) {
        let name = self
            .state
            .projects
            .get(project_id)
            .map(|p| p.name.clone())
            .unwrap_or_else(|| "the project".to_owned());
        let id = self.send(Command::DeleteProject {
            project_id: project_id.to_owned(),
        });
        self.delete_project_request = Some((id, name));
    }

    /// Put a conversation in a project, or in none.
    pub fn move_to_project(&mut self, session: &str, project: Option<String>) {
        self.send(Command::SetSessionProject {
            session_id: session.to_owned(),
            project_id: project,
        });
    }

    /// The chat bots with conversations here, by channel.
    pub fn bots(&self) -> Vec<Bot> {
        let projects = self.projects();
        let mut bots: BTreeMap<String, usize> = BTreeMap::new();
        for view in self.state.sessions.values() {
            if let Some(summary) = &view.summary
                && !matches!(
                    platform_of(&summary.channel, &summary.id),
                    Source::App | Source::Chat
                )
            {
                *bots.entry(summary.channel.clone()).or_default() += 1;
            }
        }
        bots.into_iter()
            .map(|(channel, chats)| Bot {
                name: channel_name(&channel, ""),
                project: projects
                    .iter()
                    .find(|p| p.channels.contains(&channel))
                    .map(|p| p.id.clone()),
                channel,
                chats,
            })
            .collect()
    }

    /// Send a bot's direct-message chats to `project` (`None`: to none).
    pub fn set_bot_project(&mut self, channel: &str, project: Option<String>) {
        self.send(Command::SetChannelProject {
            channel: channel.to_owned(),
            project_id: project,
        });
    }

    // ----- Conversations ------------------------------------------------------

    /// Conversations, the most recently active first; ones never active
    /// keep the gateway's order after them.
    pub fn session_ids(&self) -> Vec<String> {
        let mut ids = self.state.order.clone();
        ids.sort_by_key(|id| std::cmp::Reverse(self.last_activity(id)));
        ids
    }

    /// When a conversation last had a message.
    pub fn last_activity(&self, id: &str) -> Option<u64> {
        let view = self.state.sessions.get(id)?;
        let line = view.lines.iter().rev().find_map(|line| match line {
            Line::User { at_ms, .. }
            | Line::Assistant { at_ms, .. }
            | Line::FromConversation { at_ms, .. }
                if *at_ms > 0 =>
            {
                Some(*at_ms)
            }
            _ => None,
        });
        let summary = view.summary.as_ref().and_then(|m| m.last_activity_ms);
        line.max(summary)
    }

    /// A conversation's name: the daemon's title, else its first message,
    /// else where it lives ("Slack conversation").
    pub fn title(&self, id: &str) -> String {
        let view = self.state.sessions.get(id);
        if let Some(title) = view
            .and_then(|v| v.summary.as_ref())
            .and_then(|m| m.title.clone())
        {
            return title;
        }
        let first = view.and_then(|v| {
            v.lines.iter().find_map(|line| match line {
                Line::User { text, .. } => {
                    Some(text.lines().next().unwrap_or_default().trim().to_owned())
                }
                _ => None,
            })
        });
        match first.filter(|t| !t.is_empty()) {
            Some(text) if text.chars().count() > 60 => {
                format!("{}…", text.chars().take(60).collect::<String>().trim_end())
            }
            Some(text) => text,
            None => format!("{} conversation", platform_name(id)),
        }
    }

    pub fn channel(&self, id: &str) -> Option<String> {
        self.state
            .sessions
            .get(id)
            .and_then(|v| v.summary.as_ref())
            .map(|summary| summary.channel.clone())
    }

    /// Other people are in conversation `id`.
    pub fn is_group(&self, id: &str) -> bool {
        self.state
            .sessions
            .get(id)
            .and_then(|v| v.summary.as_ref())
            .is_some_and(|summary| summary.group)
    }

    /// Where a conversation lives: platform, bot, and whether it is a group.
    pub fn place(&self, id: &str) -> String {
        let place = channel_name(&self.channel(id).unwrap_or_default(), id);
        if self.is_group(id) {
            format!("{place} · group")
        } else {
            place
        }
    }

    /// Where conversation `id` came from.
    pub fn source(&self, id: &str) -> Source {
        platform_of(&self.channel(id).unwrap_or_default(), id)
    }

    /// The source filters worth offering: every source with a
    /// conversation, and groups when there are any; none when all come
    /// from one place.
    pub fn sources(&self) -> Vec<Source> {
        let ids = &self.state.order;
        let mut found: BTreeSet<Source> = ids.iter().map(|id| self.source(id)).collect();
        if found.len() < 2 {
            return Vec::new();
        }
        if ids.iter().any(|id| self.is_group(id)) {
            found.insert(Source::Groups);
        }
        std::iter::once(Source::All).chain(found).collect()
    }

    /// Whether conversation `id` passes the source filter `source`.
    pub fn in_source(&self, id: &str, source: Source) -> bool {
        match source {
            Source::All => true,
            Source::Groups => self.is_group(id),
            source => self.source(id) == source,
        }
    }

    /// Whether conversation `id` matches every word of `query` (its title,
    /// place, coding agent, id or any loaded message).
    pub fn matches(&self, id: &str, query: &str) -> bool {
        let words: Vec<String> = query.split_whitespace().map(str::to_lowercase).collect();
        if words.is_empty() {
            return true;
        }
        let mut hay = format!("{} {} {id}", self.title(id), self.place(id)).to_lowercase();
        if let Some(agent) = self.session_agent(id) {
            hay.push(' ');
            hay.push_str(&agent.to_lowercase());
        }
        // The project it works in and who works there, as its row names
        // them.
        if let Some(project) = self
            .session_project(id)
            .and_then(|p| self.state.projects.get(&p))
        {
            hay.push(' ');
            hay.push_str(&project.name.to_lowercase());
        }
        for worker in self.workers(id) {
            hay.push(' ');
            hay.push_str(&worker.name.to_lowercase());
        }
        if let Some(agent_id) = self
            .state
            .sessions
            .get(id)
            .and_then(|v| v.summary.as_ref())
            .and_then(|s| s.agent.as_deref())
        {
            hay.push(' ');
            hay.push_str(&agent_id.to_lowercase());
        }
        if let Some(view) = self.state.sessions.get(id) {
            for line in &view.lines {
                if let Line::User { text, .. } | Line::Assistant { text, .. } = line {
                    hay.push(' ');
                    hay.push_str(&text.to_lowercase());
                }
            }
        }
        words.iter().all(|w| hay.contains(w.as_str()))
    }

    pub fn lines(&self, id: &str) -> &[Line] {
        self.state
            .sessions
            .get(id)
            .map(|v| v.lines.as_slice())
            .unwrap_or_default()
    }

    /// The last thing the owner said in `session`.
    pub fn last_user_text(&self, session: &str) -> Option<String> {
        self.lines(session)
            .iter()
            .rev()
            .find_map(|line| match line {
                Line::User { text, .. } => Some(text.clone()),
                _ => None,
            })
    }

    /// The last message in `session`, and whether the owner sent it.
    pub fn last_message(&self, session: &str) -> Option<(bool, String)> {
        self.lines(session)
            .iter()
            .rev()
            .find_map(|line| match line {
                Line::User { text, .. } => Some((true, text.clone())),
                Line::Assistant { text, .. } => Some((false, text.clone())),
                _ => None,
            })
    }

    /// The last reply in `session`.
    pub fn last_reply(&self, session: &str) -> Option<String> {
        self.lines(session)
            .iter()
            .rev()
            .find_map(|line| match line {
                Line::Assistant { text, .. } => Some(text.clone()),
                _ => None,
            })
    }

    pub fn is_running(&self, id: &str) -> bool {
        self.state
            .sessions
            .get(id)
            .is_some_and(|v| v.live.is_some())
            || self.state.tasks.values().any(|t| t.session_id == id)
    }

    /// Its last turn handed work to the background and the report is
    /// still to come.
    pub fn in_background(&self, id: &str) -> bool {
        self.state.sessions.get(id).is_some_and(|v| v.background)
    }

    pub fn is_stopping(&self, id: &str) -> bool {
        self.stopping.contains(id) && self.is_running(id)
    }

    /// Whether the settings read failed because the daemon predates
    /// `get_settings` (protocol 1.4): read from the version it speaks,
    /// never from the error's words.
    pub fn settings_unsupported(&self) -> bool {
        matches!(self.settings, Read::Failed(_))
            && self
                .daemon_version
                .is_some_and(|v| v.major == 1 && v.minor < GET_SETTINGS_MINOR)
    }

    /// Whether the last turn of `session` failed or was stopped.
    pub fn can_retry(&self, session: &str) -> bool {
        !self.is_running(session)
            && matches!(
                self.lines(session)
                    .iter()
                    .rev()
                    .find(|line| !matches!(line, Line::Note { ended: None, .. })),
                Some(Line::Note {
                    ended: Some(TurnState::Cancelled | TurnState::Failed),
                    ..
                })
            )
    }

    /// Conversations with an approval waiting.
    pub fn needs_you(&self, id: &str) -> bool {
        self.state.approvals.values().any(|a| a.session_id == id)
    }

    /// The approvals waiting, oldest first.
    pub fn approvals(&self) -> Vec<Approval> {
        let mut all: Vec<Approval> = self.state.approvals.values().cloned().collect();
        all.sort_by_key(|a| a.requested_at_ms);
        all
    }

    pub fn running(&self) -> Vec<TaskSummary> {
        self.state.running().into_iter().cloned().collect()
    }

    /// Conversation `session`'s participants: each coding agent session
    /// that worked in it, working ones first ([`crate::participants`]).
    pub fn participants(&self, session: &str) -> Vec<crate::participants::Participant> {
        let runs: Vec<_> = self.state.runs_for(session).into_iter().cloned().collect();
        crate::participants::participants(&runs, &self.state.agent_names, &self.asking_runs())
    }

    /// Exchange `lead_run` of team `tree` in conversation `session`
    /// ([`crate::teams`]).
    pub fn team_view(
        &self,
        session: &str,
        tree: &str,
        lead_run: &str,
    ) -> Option<crate::teams::TeamView> {
        let runs: Vec<_> = self.state.runs_for(session).into_iter().cloned().collect();
        let participants =
            crate::participants::participants(&runs, &self.state.agent_names, &self.asking_runs());
        crate::teams::team_view(
            tree,
            lead_run,
            self.state.teams.get(tree),
            &runs,
            &self.state.posts_of(tree),
            &participants,
            &self.asking_runs(),
            &|id: &str| self.agent_display_name(id),
        )
    }

    /// Conversation `session`'s board: each exchange of its teams that
    /// took a post, oldest first ([`crate::teams::board`]).
    pub fn board(&self, session: &str) -> Vec<crate::teams::BoardExchange> {
        let runs: Vec<_> = self.state.runs_for(session).into_iter().cloned().collect();
        let participants =
            crate::participants::participants(&runs, &self.state.agent_names, &self.asking_runs());
        let mut exchanges = crate::teams::board(
            &self.state.teams_for(session),
            &runs,
            |tree| self.state.posts_of(tree).into_iter().cloned().collect(),
            &participants,
            &|id: &str| self.agent_display_name(id),
        );
        // Each exchange's timeline, as its card tells it; one where the lead
        // worked alone and nobody posted is no team's.
        exchanges.retain_mut(|exchange| {
            let Some(view) = self.team_view(session, &exchange.tree, &exchange.lead_run) else {
                return !exchange.posts.is_empty();
            };
            exchange.moments = view.moments.clone();
            view.is_team()
        });
        exchanges
    }

    /// When run `id` last reported progress, as this client heard it.
    pub fn run_moved(&self, id: &str) -> Option<u64> {
        self.state.moved.get(id).copied()
    }

    /// Team `tree`'s roster, when known.
    /// The questions agents asked the owner that are still open, in every
    /// conversation, oldest first: (its conversation, a key that names it,
    /// `tree:seq`).
    /// The third: it was asked while the app was connected (news), not
    /// read with the rest at start.
    pub fn open_questions(&self) -> Vec<(String, String, bool)> {
        self.state
            .teams
            .values()
            .flat_map(|team| {
                team.questions.iter().filter(|q| !q.answered).map(move |q| {
                    let key = format!("{}:{}", team.tree, q.seq);
                    let live = self.asked_live.contains(&key);
                    (team.session_id.clone(), key, live)
                })
            })
            .collect()
    }

    pub fn team(&self, tree: &str) -> Option<aidaemon_client_protocol::TeamSummary> {
        self.state.teams.get(tree).cloned()
    }

    /// Display name for coding agent registry id `id` (falls back to `id`).
    pub fn agent_display_name(&self, id: &str) -> String {
        self.models
            .ready()
            .and_then(|options| {
                options
                    .agents
                    .iter()
                    .find(|agent| agent.id == id)
                    .map(|agent| agent.name.clone())
            })
            .unwrap_or_else(|| id.to_owned())
    }

    /// Whether coding agent registry id `agent_id` matches a run's agent
    /// display name `run_agent_name`.
    fn agent_matches(&self, agent_id: &str, run_agent_name: &str) -> bool {
        if agent_id.eq_ignore_ascii_case(run_agent_name) {
            return true;
        }
        self.models.ready().is_some_and(|options| {
            options
                .agents
                .iter()
                .find(|a| a.id == agent_id)
                .is_some_and(|a| a.name.eq_ignore_ascii_case(run_agent_name))
        })
    }

    /// Whether `session` currently has an active AIDaemon turn running (as
    /// distinct from background coding-agent runs).
    pub fn is_turn_running(&self, session: &str) -> bool {
        self.state
            .sessions
            .get(session)
            .is_some_and(|v| v.live.is_some())
    }

    /// Set the composer's sticky recipient for `session`.
    ///
    /// Addressing a specific session (`ComposerTarget::Session`), starting a
    /// fresh one (`ComposerTarget::NewAgent`) or handing the conversation to
    /// another agent (`ComposerTarget::SwitchAgent`) sticks on that
    /// conversation until the owner changes it. Switching to
    /// `ComposerTarget::Aidaemon` also clears any conversation-level
    /// coding-agent pin so AIDaemon answers the next turn.
    pub fn set_composer_target(&mut self, session: &str, target: ComposerTarget) {
        self.pending_new_sessions.remove(session);
        self.pending_continuations.remove(session);
        self.pending_switches.remove(session);
        match &target {
            ComposerTarget::Aidaemon => {
                if matches!(self.model_of(Some(session)).0, ModelChoice::Agent { .. }) {
                    self.set_session_model(Some(session), Some(ModelChoice::Auto), None);
                }
                self.composer_targets
                    .insert(session.to_owned(), ComposerTarget::Aidaemon);
            }
            ComposerTarget::Session { .. }
            | ComposerTarget::NewAgent { .. }
            | ComposerTarget::SwitchAgent { .. } => {
                self.composer_targets.insert(session.to_owned(), target);
            }
        }
    }

    /// Resolve the composer's current recipient for `session`.
    ///
    /// Sticks to the session the owner last addressed until they change it (or
    /// that session ends without keeping a resumable session). If the owner
    /// has not addressed one yet, a conversation pinned to a coding agent
    /// defaults to that agent's most recently active addressable session (or a
    /// new session of that kind if none exist yet), and any other conversation
    /// defaults to AIDaemon.
    pub fn composer_target(&self, session: &str) -> ComposerTarget {
        let participants = self.participants(session);
        if let Some(target) = self.composer_targets.get(session) {
            match target {
                ComposerTarget::Session { thread } => {
                    if participants
                        .iter()
                        .any(|p| p.thread == *thread && p.can_address())
                    {
                        return target.clone();
                    }
                }
                ComposerTarget::NewAgent { .. }
                | ComposerTarget::SwitchAgent { .. }
                | ComposerTarget::Aidaemon => {
                    return target.clone();
                }
            }
        }
        if let ModelChoice::Agent { agent } = self.model_of(Some(session)).0 {
            // The conversation's agent: a lead's session, never a member of
            // one of its teams of the same agent (the owner picks a member's
            // thread to reach it).
            let matching = participants
                .iter()
                .filter(|p| {
                    p.can_address() && !p.is_team_member() && self.agent_matches(&agent, &p.agent)
                })
                .max_by_key(|p| (p.working(), p.last_activity_ms));
            return match matching {
                Some(p) => ComposerTarget::Session {
                    thread: p.thread.clone(),
                },
                None => ComposerTarget::NewAgent { agent },
            };
        }
        ComposerTarget::Aidaemon
    }

    /// How the composer displays its current recipient and what sending will
    /// do, for `session` (`None`: a new conversation) in `is_code` mode.
    pub fn composer_target_view(&self, session: Option<&str>, is_code: bool) -> ComposerTargetView {
        let effort_suffix = |effort: Effort| match effort {
            Effort::Low => Some("Low"),
            Effort::Medium => Some("Medium"),
            Effort::High => Some("High"),
            _ => None,
        };
        let Some(session_id) = session else {
            let (model, effort) = self.model_of(None);
            return match model {
                ModelChoice::Agent { agent } => {
                    let name = self.agent_display_name(&agent);
                    ComposerTargetView {
                        target: ComposerTarget::NewAgent { agent },
                        chip: format!("To: New {name}"),
                        hint: None,
                        working: false,
                        accepts_mid_run: false,
                        shows_recipient: true,
                    }
                }
                ModelChoice::Pinned { model, .. } if is_code => {
                    let mut chip = format!("To: AIDaemon · {model}");
                    if let Some(word) = effort_suffix(effort) {
                        chip.push_str(&format!(" · {word}"));
                    }
                    ComposerTargetView {
                        target: ComposerTarget::Aidaemon,
                        chip,
                        hint: None,
                        working: false,
                        accepts_mid_run: false,
                        shows_recipient: true,
                    }
                }
                ModelChoice::Pinned { model, .. } => {
                    let mut chip = model;
                    if let Some(word) = effort_suffix(effort) {
                        chip.push_str(&format!(" · {word}"));
                    }
                    ComposerTargetView {
                        target: ComposerTarget::Aidaemon,
                        chip,
                        hint: None,
                        working: false,
                        accepts_mid_run: false,
                        shows_recipient: false,
                    }
                }
                _ if is_code => {
                    let mut chip = "To: AIDaemon".to_owned();
                    if let Some(word) = effort_suffix(effort) {
                        chip.push_str(&format!(" · {word}"));
                    }
                    ComposerTargetView {
                        target: ComposerTarget::Aidaemon,
                        chip,
                        hint: None,
                        working: false,
                        accepts_mid_run: false,
                        shows_recipient: true,
                    }
                }
                _ => {
                    let mut chip = "Auto".to_owned();
                    if let Some(word) = effort_suffix(effort) {
                        chip.push_str(&format!(" · {word}"));
                    }
                    ComposerTargetView {
                        target: ComposerTarget::Aidaemon,
                        chip,
                        hint: None,
                        working: false,
                        accepts_mid_run: false,
                        shows_recipient: false,
                    }
                }
            };
        };

        let participants = self.participants(session_id);
        let has_sessions = participants.iter().any(|p| p.can_address());
        let shows_recipient = is_code || has_sessions;
        let target = self.composer_target(session_id);
        match &target {
            ComposerTarget::Session { thread } => {
                if let Some(p) = participants.iter().find(|p| p.thread == *thread) {
                    let state = if p.waiting {
                        "needs approval"
                    } else if p.queued {
                        "waiting to start"
                    } else if p.working() {
                        "working"
                    } else {
                        "idle"
                    };
                    let hint = if p.accepts_mid_run() {
                        format!("Added to {}'s work", p.name)
                    } else if p.working() {
                        format!("Sent when {} finishes", p.name)
                    } else {
                        "Reply".to_owned()
                    };
                    return ComposerTargetView {
                        target,
                        chip: format!("To: {} · {state}", p.name),
                        hint: Some(hint),
                        working: p.working(),
                        accepts_mid_run: p.accepts_mid_run(),
                        shows_recipient: true,
                    };
                }
            }
            ComposerTarget::NewAgent { agent } => {
                let name = self.agent_display_name(agent);
                return ComposerTargetView {
                    target: target.clone(),
                    chip: format!("To: New {name}"),
                    hint: None,
                    working: false,
                    accepts_mid_run: false,
                    shows_recipient: true,
                };
            }
            ComposerTarget::SwitchAgent { agent } => {
                let name = self.agent_display_name(agent);
                // Sent already: the conversation is that agent's, and the
                // composer waits for its run to show.
                let sent = matches!(
                    self.model_of(Some(session_id)).0,
                    ModelChoice::Agent { agent: now } if now == *agent
                );
                // Agents still working here hold the folder: the new lead
                // starts once they end.
                let working: Vec<&crate::participants::Participant> =
                    participants.iter().filter(|p| p.working()).collect();
                let hint = match working.as_slice() {
                    _ if sent => None,
                    [] => Some(format!(
                        "{name} leads this conversation from your next message"
                    )),
                    [one] => Some(format!("{name} leads once {} finishes", one.name)),
                    _ => Some(format!("{name} leads once the agents working here finish")),
                };
                return ComposerTargetView {
                    target: target.clone(),
                    chip: format!("To: {name}"),
                    hint,
                    working: false,
                    accepts_mid_run: false,
                    shows_recipient: true,
                };
            }
            ComposerTarget::Aidaemon => {}
        }

        let (model, effort) = self.model_of(Some(session_id));
        let mut chip = match model {
            ModelChoice::Pinned { model, .. } if shows_recipient => {
                format!("To: AIDaemon · {model}")
            }
            ModelChoice::Pinned { model, .. } => model,
            _ if shows_recipient => "To: AIDaemon".to_owned(),
            _ => "Auto".to_owned(),
        };
        if let Some(word) = effort_suffix(effort) {
            chip.push_str(&format!(" · {word}"));
        }
        ComposerTargetView {
            target: ComposerTarget::Aidaemon,
            chip,
            hint: None,
            working: false,
            accepts_mid_run: false,
            shows_recipient,
        }
    }

    /// The runs an open approval card names: their agents wait on the owner.
    pub fn asking_runs(&self) -> std::collections::BTreeSet<String> {
        self.state
            .approvals
            .values()
            .filter_map(|approval| approval.card.as_ref()?.run.clone())
            .collect()
    }

    /// Name the agent of conversation `session` whose thread is `thread`
    /// ("Designer"; `None` or blank: back to what it was started for).
    pub fn rename_agent(&mut self, session: &str, thread: &str, name: Option<String>) {
        self.send(Command::RenameAgent {
            session_id: session.to_owned(),
            thread: thread.to_owned(),
            name: name.map(|n| n.trim().to_owned()).filter(|n| !n.is_empty()),
        });
    }

    /// The names the owner gave agents, by thread.
    pub fn agent_names(&self) -> &std::collections::BTreeMap<String, String> {
        &self.state.agent_names
    }

    /// Whether a message starting a new conversation waits for the daemon
    /// to accept it: the new conversation's Send waits too.
    pub fn is_starting(&self) -> bool {
        self.starting.is_some()
    }

    /// Conversation `session`'s work only waits to start: no turn runs,
    /// and every run of its that runs is lined up behind another run, its
    /// folder or a free slot ([`crate::participants::lined_up`]). Its
    /// running tasks are not asked: a lined-up coding agent is listed as
    /// one, and a task names no run to tell them apart by.
    pub fn waits_to_start(&self, session: &str) -> bool {
        let turn = self
            .state
            .sessions
            .get(session)
            .is_some_and(|v| v.live.is_some());
        !turn && crate::participants::lined_up(self.state.runs_for(session))
    }

    /// Every helper run on record (protocol 1.46), oldest first.
    pub fn runs(&self) -> Vec<aidaemon_client_protocol::RunSummary> {
        let mut runs: Vec<_> = self.state.all_runs().cloned().collect();
        runs.sort_by_key(|run| run.started_at_ms);
        runs
    }

    /// Slash commands completing `draft`: it starts with `/` and has no
    /// space yet. At most eight, in the daemon's order.
    pub fn slash_matches(&self, draft: &str) -> Vec<SlashCommand> {
        let Some(typed) = draft.strip_prefix('/') else {
            return Vec::new();
        };
        if typed.contains(char::is_whitespace) {
            return Vec::new();
        }
        let typed = typed.to_lowercase();
        self.commands
            .iter()
            .filter(|c| c.name.starts_with(&typed) && c.name != typed)
            .take(8)
            .cloned()
            .collect()
    }

    /// Ask for `id`'s history the first time it is shown (what arrived
    /// live before then merges with it).
    pub fn load_history(&mut self, id: &str) {
        if !self.fetched.contains(id) {
            self.read_history(id);
        }
    }

    /// A file or picture link of `id`'s failed to load at `now_ms`. The
    /// gateway's links expire, and all of them stop at once when a device
    /// is revoked (its link key rotates), so read the conversation's
    /// history again: it brings each file a freshly signed link. Once per
    /// batch of links: not again within [`RESIGN_AGAIN_MS`] of the last
    /// read, so a link that fails for another reason, right after the
    /// fresh ones came, never loops; whether it asked.
    pub fn resign_files(&mut self, id: &str, now_ms: u64) -> bool {
        if !self.is_online() {
            return false;
        }
        if let Some(at) = self.resigned.get(id)
            && now_ms.saturating_sub(*at) < RESIGN_AGAIN_MS
        {
            return false;
        }
        self.resigned.insert(id.to_owned(), now_ms);
        self.read_history(id);
        true
    }

    /// Read `id`'s latest history now; it merges with what is shown. Its
    /// teams' boards come with it, from a daemon that keeps them.
    fn read_history(&mut self, id: &str) -> String {
        self.fetched.insert(id.to_owned());
        // What waits for its running work, with it: a message accepted while
        // the page was away (or reloaded) is listed, not only one this
        // client sent since.
        self.refresh_queued(id);
        if self.has_teams() {
            self.send(Command::GetBoard {
                session_id: id.to_owned(),
            });
        }
        self.send(Command::GetHistory {
            session_id: id.to_owned(),
            before: None,
            limit: 50,
        })
    }

    /// Whether the daemon reports teams of coding agents (protocol 1.73).
    pub fn has_teams(&self) -> bool {
        self.daemon_version
            .is_some_and(|v| v.major == 1 && v.minor >= TEAMS_MINOR)
    }

    // ----- Refresh ----------------------------------------------------------

    /// Read everything on screen again: the conversations, what is running
    /// and waiting for approval, the open conversation, and each page read
    /// before. For a pull to refresh, and the app's return after a while
    /// away. `false` when offline (nothing to read from).
    pub fn refresh_all(&mut self, cx: &Context) -> bool {
        if !self.is_online() {
            return false;
        }
        let mut reads = vec![
            self.send(Command::GetSnapshot),
            self.send(Command::ListSessions {
                cursor: None,
                limit: 200,
            }),
            self.send(Command::ListProjects),
        ];
        if let Some(id) = &cx.selected {
            reads.push(self.read_history(id));
            self.refresh_changes(cx.selected.as_deref());
        }
        self.refreshing.extend(reads);
        if !self.pages_read_on_open {
            self.refresh_system();
            self.refresh_automations();
        }
        if self.memories.is_ready() {
            self.refresh_memories();
        }
        if self.models.is_ready() {
            self.refresh_models();
        }
        if self.devices.is_ready() {
            self.refresh_devices();
        }
        if self.settings.is_ready() || cx.settings_open {
            self.refresh_settings();
        }
        true
    }

    /// A refresh's reads are still out.
    pub fn is_refreshing(&self) -> bool {
        !self.refreshing.is_empty()
    }

    /// The app went out of sight (backgrounded, hidden, minimized).
    pub fn went_away(&mut self, now_ms: u64) {
        self.away_since.get_or_insert(now_ms);
    }

    /// The app is in sight again: after [`AWAY_REFRESH_MS`] or more away,
    /// read everything again. `true` when it did.
    pub fn came_back(&mut self, cx: &Context) -> bool {
        let Some(since) = self.away_since.take() else {
            return false;
        };
        // A drop while out of sight (a phone suspends a backgrounded app's
        // sockets) is not news: it gets the quiet grace from now, while the
        // link reconnects, instead of reading as a long outage at once.
        if let Connection::Offline {
            since_ms: Some(lost),
            ..
        } = &mut self.connection
        {
            *lost = (*lost).max(cx.now_ms);
        }
        cx.now_ms.saturating_sub(since) >= AWAY_REFRESH_MS && self.refresh_all(cx)
    }

    /// The owner opened `id`: its replies are read.
    pub fn seen(&mut self, id: &str) {
        self.unread.remove(id);
    }

    // ----- Sending --------------------------------------------------------

    /// The conversation's lead could not go on (its run failed or was
    /// stopped, its plan ran out, its provider is down): coding agent
    /// `agent` leads `session` from now on and is sent `text`, the owner's
    /// last request (the daemon tells it first how the earlier lead's run
    /// ended; the earlier lead stays in the conversation's group). What
    /// [`Self::submit`] says.
    pub fn continue_with(
        &mut self,
        session: &str,
        agent: &str,
        text: &str,
    ) -> Result<bool, String> {
        self.set_composer_target(
            session,
            ComposerTarget::SwitchAgent {
                agent: agent.to_owned(),
            },
        );
        self.submit(Some(session), text, None, None)
    }

    fn ready_files(&self, key: &DraftKey) -> Result<Vec<AttachmentRef>, String> {
        self.draft_files
            .iter()
            .filter(|f| &f.draft == key)
            .filter_map(|f| match &f.state {
                DraftFileState::Uploading => {
                    Some(Err("Wait for the files to finish attaching".into()))
                }
                DraftFileState::Ready(file) => Some(Ok(file.clone())),
                DraftFileState::Failed(_) => None,
            })
            .collect()
    }

    fn spend_files(&mut self, id: &str, key: DraftKey, files: Vec<AttachmentRef>) {
        if !files.is_empty() {
            self.draft_files
                .retain(|f| f.draft != key || !matches!(f.state, DraftFileState::Ready(_)));
            self.sent_files.insert(id.to_owned(), (key, files));
        }
    }

    /// Send `text` (with the draft's ready files) to `session`, or start a
    /// conversation in `project`. A leading `/` runs a slash command in an
    /// existing session. `Ok(true)` when it went (the draft is spent),
    /// `Ok(false)` when there was nothing to send, and `Err` with what to
    /// tell the owner when it cannot go yet.
    pub fn submit(
        &mut self,
        session: Option<&str>,
        text: &str,
        mid_run: Option<MidRun>,
        project: Option<String>,
    ) -> Result<bool, String> {
        // One new conversation at a time: until the daemon names the one
        // being started, another send would start a second (a slow link
        // left the draft and Send in place, and each tap made one more).
        if session.is_none() && self.starting.is_some() {
            return Ok(false);
        }
        let text = text.trim().to_owned();
        let key = DraftKey::Conversation(session.map(str::to_owned));
        let attachments = self.ready_files(&key)?;
        if text.is_empty() && attachments.is_empty() {
            return Ok(false);
        }
        // A command runs in an open conversation. In a new one, sending it
        // would hand the agent a request to act on instead.
        if session.is_none()
            && attachments.is_empty()
            && let Some(name) = text
                .strip_prefix('/')
                .and_then(|rest| rest.split_whitespace().next())
            && self.commands.iter().any(|c| c.name == name.to_lowercase())
        {
            return Err(format!(
                "/{name} runs inside a conversation: open one, or start this one with a message first"
            ));
        }
        match (
            session,
            text.strip_prefix('/').filter(|_| attachments.is_empty()),
        ) {
            (Some(session), Some(slash)) => self.run_slash(session, slash),
            _ => {
                // A new conversation starts on the model picked for it; an
                // existing one routes according to its sticky composer target
                // (a specific agent session, a fresh agent session, or AIDaemon).
                // The agent this send sets an existing conversation to.
                let mut sets_agent: Option<String> = None;
                let (model, effort, in_run, fresh_agent_session, effective_mid_run) = match session
                {
                    None => {
                        let pick = std::mem::take(&mut self.new_model);
                        self.starting_model = Some(pick.clone());
                        (
                            Some(pick.0).filter(|m| *m != ModelChoice::Auto),
                            Some(pick.1).filter(|e| *e != Effort::Auto),
                            None,
                            false,
                            mid_run,
                        )
                    }
                    Some(session_id) => match self.composer_target(session_id) {
                        ComposerTarget::Session { thread } => {
                            // Keep the target stuck on the session the owner
                            // just addressed. `TurnRunner` always queues
                            // `in_run` turns behind any active AIDaemon turn
                            // on its own, so `mid_run` here carries only the
                            // owner's explicit choice (steer vs queue after).
                            self.composer_targets.insert(
                                session_id.to_owned(),
                                ComposerTarget::Session {
                                    thread: thread.clone(),
                                },
                            );
                            let runs = self.state.runs_for(session_id);
                            let agent_name = runs
                                .iter()
                                .filter(|run| {
                                    run.thread.as_deref().unwrap_or(run.id.as_str()) == thread
                                })
                                .find_map(|run| run.agent.clone());
                            if let Some(agent_name) = agent_name {
                                let existing_runs: BTreeSet<String> =
                                    runs.iter().map(|run| run.id.clone()).collect();
                                self.pending_continuations.insert(
                                    session_id.to_owned(),
                                    (thread.clone(), agent_name, existing_runs),
                                );
                            }
                            (None, None, Some(thread), false, mid_run)
                        }
                        // A new session of the agent already asked for, its
                        // run not seen yet: this message goes to the
                        // conversation's agent, which goes on after that run
                        // in its session, not in another new one.
                        ComposerTarget::NewAgent { agent }
                            if self
                                .pending_new_sessions
                                .get(session_id)
                                .is_some_and(|(wanted, _)| *wanted == agent) =>
                        {
                            (None, None, None, false, mid_run)
                        }
                        ComposerTarget::NewAgent { agent } => {
                            let existing_threads: BTreeSet<String> = self
                                .state
                                .runs_for(session_id)
                                .into_iter()
                                .filter(|run| run.agent.is_some())
                                .map(|run| run.thread.clone().unwrap_or_else(|| run.id.clone()))
                                .collect();
                            self.pending_new_sessions
                                .insert(session_id.to_owned(), (agent.clone(), existing_threads));
                            sets_agent = Some(agent.clone());
                            (
                                Some(ModelChoice::Agent { agent }),
                                None,
                                None,
                                true,
                                mid_run,
                            )
                        }
                        ComposerTarget::SwitchAgent { agent } => {
                            // The conversation is that agent's from this
                            // message on; whether it goes on in an earlier
                            // session of its own here or starts one is the
                            // daemon's to say, so its next run is followed.
                            let existing_runs: BTreeSet<String> = self
                                .state
                                .runs_for(session_id)
                                .into_iter()
                                .map(|run| run.id.clone())
                                .collect();
                            self.pending_switches
                                .insert(session_id.to_owned(), (agent.clone(), existing_runs));
                            sets_agent = Some(agent.clone());
                            (
                                Some(ModelChoice::Agent { agent }),
                                None,
                                None,
                                false,
                                mid_run,
                            )
                        }
                        ComposerTarget::Aidaemon => (None, None, None, false, mid_run),
                    },
                };
                // Sent while the work runs, either way: it waits (to be read
                // or for its own turn) and the list shows it.
                let queueing = effective_mid_run.is_some() && in_run.is_none();
                // One that waits shows in the waiting list instead.
                let echo = (!queueing).then(|| (text.clone(), attachments.clone(), in_run.clone()));
                let text_sent = if queueing {
                    text.clone()
                } else {
                    String::new()
                };
                let (start_from, worktree) = if session.is_none() {
                    (self.start_from.take(), self.new_worktree.take())
                } else {
                    (None, None)
                };
                let id = self.send(Command::SendMessage {
                    session_id: session.map(str::to_owned),
                    text,
                    attachments: attachments.clone(),
                    mid_run: effective_mid_run,
                    project_id: session.is_none().then_some(project).flatten(),
                    model,
                    effort,
                    in_run,
                    fresh_agent_session,
                    // Where a new coding-agent conversation works, and the
                    // branch it starts from, chosen before its first message.
                    start_from,
                    worktree,
                });
                self.spend_files(&id, key, attachments);
                if queueing && let Some(session) = session {
                    let after = effective_mid_run == Some(MidRun::Queue);
                    self.list_sending(session, &id, &text_sent, after);
                }
                // The conversation answers with that agent from this
                // message on: shown at once, and put back if it is refused.
                if let (Some(session), Some(agent)) = (session, sets_agent) {
                    let before = self.session_models.insert(
                        session.to_owned(),
                        Read::Ready(SessionModel {
                            session_id: session.to_owned(),
                            model: ModelChoice::Agent { agent },
                            effort: Effort::Auto,
                        }),
                    );
                    self.agent_sends
                        .insert(id.clone(), (session.to_owned(), before));
                }
                match (session, echo) {
                    (Some(session), Some((text, attachments, thread))) => {
                        self.echo(session, &id, (text, attachments), thread);
                    }
                    // No session to show it in yet: it shows once the
                    // daemon names the new one.
                    (None, echo) => {
                        self.starting_echo = echo.map(|(text, attachments, _)| (text, attachments));
                    }
                    _ => {}
                }
                if session.is_none() {
                    // The draft is spent once the conversation exists.
                    self.starting = Some(id);
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    /// Follow up on run or thread `run_id` of `session`: `text` (and any
    /// attached draft files) goes to its coding agent, which goes on in its
    /// own session (protocol 1.48, `in_run`). While an AIDaemon turn works in
    /// the conversation it waits for a turn of its own; while the coding agent
    /// itself works, the daemon delivers a mid-run note when supported or
    /// queues after that run.
    pub fn follow_up(&mut self, session: &str, run_id: &str, text: &str) -> Result<bool, String> {
        let key = match self.state.runs.get(run_id) {
            Some(run) if run.session_id != session => {
                return Err("This agent belongs to another conversation".into());
            }
            Some(run) => DraftKey::thread(run),
            None => DraftKey::Thread {
                session: session.to_owned(),
                thread: run_id.to_owned(),
            },
        };
        let attachments = self.ready_files(&key)?;
        self.send_to_thread(session, run_id, text, Some(key), attachments)
    }

    /// A quick answer or a continuation button must leave the composer's
    /// unsent attachments alone, even in the same thread.
    pub fn thread_shortcut(
        &mut self,
        session: &str,
        run_id: &str,
        text: &str,
    ) -> Result<bool, String> {
        self.send_to_thread(session, run_id, text, None, Vec::new())
    }

    fn send_to_thread(
        &mut self,
        session: &str,
        run_id: &str,
        text: &str,
        draft: Option<DraftKey>,
        attachments: Vec<AttachmentRef>,
    ) -> Result<bool, String> {
        let text = text.trim();
        if text.is_empty() && attachments.is_empty() {
            return Ok(false);
        }
        // Addressing this agent also updates the conversation's sticky target.
        let thread = self
            .state
            .runs
            .get(run_id)
            .and_then(|run| run.thread.clone())
            .unwrap_or_else(|| run_id.to_owned());
        self.composer_targets
            .insert(session.to_owned(), ComposerTarget::Session { thread });
        let echo = attachments.clone();
        let id = self.send(Command::SendMessage {
            session_id: Some(session.to_owned()),
            text: text.to_owned(),
            attachments,
            mid_run: None,
            project_id: None,
            model: None,
            effort: None,
            in_run: Some(run_id.to_owned()),
            fresh_agent_session: false,
            start_from: None,
            worktree: None,
        });
        if let Some(key) = draft {
            self.spend_files(&id, key, echo.clone());
        }
        if self.is_turn_running(session) {
            self.list_sending(session, &id, text, false);
        } else {
            self.echo(
                session,
                &id,
                (text.to_owned(), echo),
                Some(run_id.to_owned()),
            );
        }
        Ok(true)
    }

    /// Say `text` in `session`, as if typed (a suggested prompt, Retry).
    pub fn ask(&mut self, session: &str, text: String) {
        self.ask_with(session, text, Vec::new());
    }

    /// As [`Self::ask`], with files already sent to the daemon (a drawing).
    pub fn ask_with(&mut self, session: &str, text: String, attachments: Vec<AttachmentRef>) {
        let id = self.send(Command::SendMessage {
            session_id: Some(session.to_owned()),
            text: text.clone(),
            attachments: attachments.clone(),
            mid_run: None,
            project_id: None,
            model: None,
            effort: None,
            in_run: None,
            fresh_agent_session: false,
            start_from: None,
            worktree: None,
        });
        self.echo(session, &id, (text, attachments), None);
    }

    /// The messages sent in `session` that the daemon has not shown back
    /// yet, oldest first: shown after its lines, as sending.
    pub fn sending(&self, session: &str) -> &[Sending] {
        self.sending
            .get(session)
            .map(Vec::as_slice)
            .unwrap_or_default()
    }

    /// Show the message sent as `request_id` in `session` until the
    /// daemon shows it back.
    fn echo(
        &mut self,
        session: &str,
        request_id: &str,
        (text, attachments): (String, Vec<AttachmentRef>),
        thread: Option<String>,
    ) {
        self.sending
            .entry(session.to_owned())
            .or_default()
            .push(Sending {
                request_id: request_id.to_owned(),
                text,
                attachments,
                thread,
                accepted: false,
            });
    }

    /// What `frame` settles of the messages shown as sending: the daemon
    /// accepted one, refused one, showed one back, answered one without a
    /// turn of its own (a stop word, a status question: no `UserMessage`
    /// comes), or the conversation is gone.
    fn settle_sending(&mut self, frame: &ServerFrame) {
        if self.sending.is_empty() {
            return;
        }
        match frame {
            ServerFrame::Ack {
                request_id,
                result: CommandResult::MessageAccepted { .. },
            } => {
                if let Some(sent) = self
                    .sending
                    .values_mut()
                    .flatten()
                    .find(|s| &s.request_id == request_id)
                {
                    sent.accepted = true;
                }
            }
            // Refused: it never reached a turn (the error says why).
            ServerFrame::Error {
                request_id: Some(request_id),
                ..
            } => {
                for list in self.sending.values_mut() {
                    list.retain(|s| &s.request_id != request_id);
                }
            }
            ServerFrame::Event {
                event:
                    Event::UserMessage {
                        session_id,
                        text,
                        attachments,
                        ..
                    },
                ..
            } => {
                if let Some(list) = self.sending.get_mut(session_id)
                    && let Some(at) = list.iter().position(|s| s.shown_as(text, attachments))
                {
                    list.remove(at);
                }
            }
            // Read again (a reconnect may have missed the event): what the
            // daemon already holds is shown by its history.
            ServerFrame::Ack {
                result:
                    CommandResult::History {
                        session_id,
                        messages,
                        ..
                    },
                ..
            } => {
                if let Some(list) = self.sending.get_mut(session_id) {
                    list.retain(|s| {
                        !s.accepted
                            || !messages
                                // The protocol's role value.
                                .iter()
                                .any(|m| m.role == "user" && s.shown_as(&m.text, &m.attachments))
                    });
                }
            }
            // The daemon answered in the conversation without a turn of its
            // own for what was accepted: nothing more is coming for it.
            ServerFrame::Event {
                event: Event::AssistantMessage { session_id, .. },
                ..
            } if !self.is_turn_running(session_id) => {
                if let Some(list) = self.sending.get_mut(session_id) {
                    list.retain(|s| !s.accepted);
                }
            }
            ServerFrame::Event {
                event: Event::SessionDeleted { session_id },
                ..
            } => {
                self.sending.remove(session_id);
            }
            _ => {}
        }
        self.sending.retain(|_, list| !list.is_empty());
    }

    /// Run the slash command `slash` ("model fast", no leading `/`) in
    /// `session`.
    fn run_slash(&mut self, session: &str, slash: &str) {
        let (command, args) = slash.split_once(' ').unwrap_or((slash, ""));
        let id = self.send(Command::RunSlash {
            session_id: session.to_owned(),
            command: command.to_owned(),
            args: args.trim().to_owned(),
        });
        if matches!(command.to_lowercase().as_str(), "model" | "auto") {
            self.model_commands.insert(id, session.to_owned());
        }
        // Exact command word: `/clear` starts the conversation fresh, so its
        // next message goes to a new session of its agent, not to the
        // thread of one that holds what was cleared.
        if command.eq_ignore_ascii_case("clear") {
            match self.model_of(Some(session)).0 {
                ModelChoice::Agent { agent } => {
                    self.composer_targets
                        .insert(session.to_owned(), ComposerTarget::NewAgent { agent });
                }
                _ => {
                    self.composer_targets.remove(session);
                }
            }
        }
    }

    /// Send the last message of `session` again, with its files.
    pub fn retry(&mut self, session: &str) {
        let last = self
            .lines(session)
            .iter()
            .rev()
            .find_map(|line| match line {
                Line::User {
                    text,
                    attachments,
                    thread,
                    ..
                } => Some((text.clone(), attachments.clone(), thread.clone())),
                _ => None,
            });
        if let Some((text, attachments, thread)) = last {
            // A turn that failed or was stopped is not running.
            let _ = self.resend(session, &text, attachments, thread.as_deref());
        }
    }

    /// Say a message of `session` again, with the files it had, to the
    /// agent's thread it was sent to (`thread`, protocol 1.87): a new
    /// message at the end, so nothing said or done since is lost (the
    /// agent's work after the first one already happened). A slash
    /// command runs again. `Err` with what to tell the owner while the
    /// conversation works: the composer places a message then.
    pub fn resend(
        &mut self,
        session: &str,
        text: &str,
        attachments: Vec<AttachmentRef>,
        thread: Option<&str>,
    ) -> Result<(), String> {
        let text = text.trim();
        if text.is_empty() && attachments.is_empty() {
            return Ok(());
        }
        if self.is_running(session) {
            return Err("Wait for this to finish, or stop it, then send it again".into());
        }
        match text.strip_prefix('/').filter(|_| attachments.is_empty()) {
            Some(slash) => self.run_slash(session, slash),
            None => {
                self.send(Command::SendMessage {
                    session_id: Some(session.to_owned()),
                    text: text.to_owned(),
                    attachments,
                    mid_run: None,
                    project_id: None,
                    model: None,
                    effort: None,
                    // The thread it was sent to: it goes there again.
                    in_run: thread.map(str::to_owned),
                    fresh_agent_session: false,
                    start_from: None,
                    worktree: None,
                });
            }
        }
        Ok(())
    }

    /// Put the files of a sent message back on the message being written
    /// (the owner edits it before sending it again). They are already
    /// uploaded; one already on the draft is not added twice.
    pub fn attach_sent(&mut self, draft: DraftKey, attachments: Vec<AttachmentRef>) {
        for attachment in attachments {
            let there = self.draft_files.iter().any(|f| {
                f.draft == draft
                    && matches!(&f.state, DraftFileState::Ready(a) if a.id == attachment.id)
            });
            if there {
                continue;
            }
            self.next_upload += 1;
            self.draft_files.push(DraftFile {
                draft: draft.clone(),
                number: self.next_upload,
                name: attachment.name.clone(),
                state: DraftFileState::Ready(attachment),
                marked_from: None,
            });
        }
    }

    /// Attach a file to the message being written: it uploads now. `Err`
    /// with what to tell the owner when it is too large.
    pub fn attach_file(
        &mut self,
        draft: DraftKey,
        name: String,
        mime: String,
        bytes: &[u8],
    ) -> Result<(), String> {
        self.attach(draft, name, mime, bytes, None)
    }

    /// Attach a picture the owner drew marks over: a copy of sent
    /// attachment `marked_from`. The daemon tells the agent the marks are
    /// the owner's.
    pub fn attach_marked_up(
        &mut self,
        draft: DraftKey,
        name: String,
        mime: String,
        bytes: &[u8],
        marked_from: String,
    ) -> Result<(), String> {
        self.attach(draft, name, mime, bytes, Some(marked_from))
    }

    fn attach(
        &mut self,
        draft: DraftKey,
        name: String,
        mime: String,
        bytes: &[u8],
        marked_from: Option<String>,
    ) -> Result<(), String> {
        use base64::Engine as _;
        if bytes.len() > MAX_FILE_BYTES {
            return Err(format!(
                "{name} is too large to attach (up to {} MB)",
                MAX_FILE_BYTES / (1024 * 1024)
            ));
        }
        self.next_upload += 1;
        let number = self.next_upload;
        self.draft_files.push(DraftFile {
            draft,
            number,
            name: name.clone(),
            state: DraftFileState::Uploading,
            marked_from: marked_from.clone(),
        });
        let id = self.send(Command::UploadFile {
            name,
            mime: (!mime.is_empty()).then_some(mime),
            data: base64::engine::general_purpose::STANDARD.encode(bytes),
            marked_from,
        });
        self.uploads.insert(id, number);
        Ok(())
    }

    /// Draft file `number`, in the open conversation's draft or one set
    /// aside (an upload answered after the owner switched conversations).
    fn draft_file_mut(&mut self, number: u64) -> Option<&mut DraftFile> {
        self.draft_files.iter_mut().find(|f| f.number == number)
    }

    pub fn remove_draft_file(&mut self, number: u64) {
        self.uploads.retain(|_, n| *n != number);
        self.draft_files.retain(|f| f.number != number);
    }

    pub fn stop(&mut self, session: &str) {
        self.stopping.insert(session.to_owned());
        let id = self.send(Command::StopTurn {
            session_id: session.to_owned(),
        });
        let live = self.is_turn_running(session);
        self.stop_sends.insert(id, (session.to_owned(), live));
    }

    pub fn cancel(&mut self, task: &str) {
        self.send(Command::CancelTask {
            task_id: task.to_owned(),
        });
    }

    /// Stop helper run `run` (protocol 1.46): its row says how it ended, so
    /// the stop's report is not shown again.
    pub fn stop_run(&mut self, run: &str) {
        let id = self.send(Command::CancelTask {
            task_id: run.to_owned(),
        });
        self.run_stops.insert(id);
    }

    /// Name conversation `id` (`None` or blank: back to the name taken
    /// from what was said).
    pub fn rename_session(&mut self, id: &str, title: Option<String>) {
        self.send(Command::RenameSession {
            session_id: id.to_owned(),
            title: title.map(|t| t.trim().to_owned()).filter(|t| !t.is_empty()),
        });
    }

    /// Archive conversation `id`, or bring it back.
    pub fn archive_session(&mut self, id: &str, archived: bool) {
        self.send(Command::ArchiveSession {
            session_id: id.to_owned(),
            archived,
        });
    }

    /// Whether the daemon deletes conversations (protocol 1.59).
    pub fn can_delete_sessions(&self) -> bool {
        self.daemon_version
            .is_some_and(|v| v.major == 1 && v.minor >= DELETE_SESSION_MINOR)
    }

    /// Delete conversation `id` for good (protocol 1.59); the client drops
    /// it when `session_deleted` comes back. Nothing is sent to a daemon
    /// that predates it.
    pub fn delete_session(&mut self, id: &str) {
        if !self.can_delete_sessions() {
            return;
        }
        self.send(Command::DeleteSession {
            session_id: id.to_owned(),
        });
    }

    /// Whether the owner archived conversation `id`.
    pub fn is_archived(&self, id: &str) -> bool {
        self.state
            .sessions
            .get(id)
            .and_then(|v| v.summary.as_ref())
            .is_some_and(|s| s.archived)
    }

    /// Undo the uncommitted changes to `path` in repository `root` of
    /// `session`'s changes; the changes read back after.
    pub fn revert_file(&mut self, session: &str, root: &str, path: &str) {
        let id = self.send(Command::RevertFile {
            session_id: session.to_owned(),
            root: root.to_owned(),
            path: path.to_owned(),
        });
        self.revert_request = Some((id, path.to_owned()));
    }

    /// A file undo is in flight.
    pub fn reverting(&self) -> bool {
        self.revert_request.is_some()
    }

    /// Merge the branch of `session`'s own worktree `root` into its
    /// checkout (protocol 1.69); the changes read back after.
    pub fn merge_worktree(&mut self, session: &str, root: &str, into: &str) {
        let id = self.send(Command::MergeWorktree {
            session_id: session.to_owned(),
            root: root.to_owned(),
        });
        self.worktree_request = Some((id, format!("Merged into {into}")));
    }

    /// Take `session`'s worktree branch into its checkout (protocol 1.69).
    pub fn check_out_worktree(&mut self, session: &str, root: &str, branch: &str) {
        let id = self.send(Command::CheckOutWorktree {
            session_id: session.to_owned(),
            root: root.to_owned(),
        });
        self.worktree_request = Some((id, format!("Checked out {branch}")));
    }

    /// A worktree merge or check-out is in flight.
    pub fn worktree_busy(&self) -> bool {
        self.worktree_request.is_some()
    }

    /// Read `project`'s branches again (protocol 1.69).
    pub fn refresh_branches(&mut self, project: &str) {
        self.send(Command::ListBranches {
            project_id: project.to_owned(),
        });
    }

    /// `project`'s branches as last read, the checked-out one first.
    pub fn branches(&self, project: &str) -> &[aidaemon_client_protocol::BranchInfo] {
        self.branches.get(project).map_or(&[], Vec::as_slice)
    }

    /// The branch the next new coding-agent conversation starts from;
    /// `None`: the checkout's `HEAD`.
    pub fn set_start_from(&mut self, branch: Option<String>) {
        self.start_from = branch;
    }

    pub fn start_from(&self) -> Option<&str> {
        self.start_from.as_deref()
    }

    /// Whether the next new coding-agent conversation works in a worktree
    /// of its own; `None`: the daemon's default (its project's folder).
    pub fn set_new_worktree(&mut self, worktree: Option<bool>) {
        self.new_worktree = worktree;
    }

    pub fn new_worktree(&self) -> Option<bool> {
        self.new_worktree
    }

    /// Read `session`'s waiting messages again.
    pub fn refresh_queued(&mut self, session: &str) {
        self.send(Command::ListQueued {
            session_id: session.to_owned(),
        });
    }

    /// Change a waiting message's text (`Some`), or take it out (`None`).
    pub fn edit_queued(&mut self, session: &str, message_id: u64, text: Option<String>) {
        // Not waiting at the daemon yet: nothing there to change.
        if is_sending_queued(message_id) {
            return;
        }
        self.send(Command::EditQueued {
            session_id: session.to_owned(),
            message_id,
            text,
            now: false,
        });
    }

    /// Whether the daemon can give a waiting message to the running work
    /// ([`Self::send_queued_now`]).
    pub fn can_send_queued_now(&self) -> bool {
        self.daemon_version
            .is_some_and(|v| v.major == 1 && v.minor >= SEND_QUEUED_NOW_MINOR)
    }

    /// Give a message waiting for its own turn to the running work, read at
    /// its next step. Nothing is sent to a daemon that predates it.
    pub fn send_queued_now(&mut self, session: &str, message_id: u64) {
        if !self.can_send_queued_now() || is_sending_queued(message_id) {
            return;
        }
        self.send(Command::EditQueued {
            session_id: session.to_owned(),
            message_id,
            text: None,
            now: true,
        });
    }

    /// `session`'s waiting messages, oldest first: the daemon's list as
    /// last read, then what this client is still sending there
    /// ([`is_sending_queued`]).
    pub fn queued_for(&self, session: &str) -> Vec<QueuedMessage> {
        let mut sending: Vec<QueuedMessage> = self
            .queue_sends
            .values()
            .filter(|sent| sent.session == session)
            .map(|sent| sent.message.clone())
            .collect();
        // In the order sent: their ids count up.
        sending.sort_by_key(|m| m.id);
        let mut list = self.queued.get(session).cloned().unwrap_or_default();
        list.extend(sending);
        list
    }

    /// List the message sent as `request_id` to wait in `session` until the
    /// daemon's list shows it: a send is never invisible while it travels.
    fn list_sending(&mut self, session: &str, request_id: &str, text: &str, after: bool) {
        self.last_sending_id += 1;
        let id = SENDING_QUEUED_IDS + self.last_sending_id;
        self.queue_sends.insert(
            request_id.to_owned(),
            QueueSend {
                session: session.to_owned(),
                message: QueuedMessage {
                    id,
                    text: text.to_owned(),
                    queued_at_ms: 0,
                    after,
                },
                accepted: false,
            },
        );
    }

    // ----- Live surfaces (protocol 1.30) -------------------------------------

    /// The screens the owner can watch from `session`: its own (the one the
    /// agent waits on first), then the computer's displays, which belong to
    /// no conversation.
    pub fn surfaces_of(&self, session: &str) -> Vec<SurfaceInfo> {
        let mut found: Vec<SurfaceInfo> = self
            .state
            .surfaces
            .values()
            .filter(|s| s.session_id.is_none() || s.session_id.as_deref() == Some(session))
            .cloned()
            .collect();
        found.sort_by_key(|s| (s.session_id.is_none(), !s.handoff_pending, s.id.clone()));
        found
    }

    /// The tab of `session` where a run waits for the owner (a handoff).
    pub fn waiting_surface(&self, session: &str) -> Option<SurfaceInfo> {
        self.state
            .surfaces
            .values()
            .find(|s| s.handoff_pending && s.session_id.as_deref() == Some(session))
            .cloned()
    }

    pub fn surface(&self, id: &str) -> Option<&SurfaceInfo> {
        self.state.surfaces.get(id)
    }

    /// The waiting take-over card for `surface_id`, if any.
    pub fn handoff_for(&self, surface_id: &str) -> Option<Approval> {
        self.approvals().into_iter().find(|a| {
            matches!(
                a.card.as_ref().map(|c| &c.action),
                Some(aidaemon_client_protocol::CardAction::TakeOver { surface_id: s, .. }) if s == surface_id
            )
        })
    }

    /// Whether this device controls `surface_id` now.
    pub fn controls(&self, surface_id: &str) -> bool {
        self.live
            .as_ref()
            .is_some_and(|l| l.surface_id == surface_id)
            && matches!(
                self.surface(surface_id).map(|s| &s.controller),
                Some(SurfaceController::Owner { .. })
            )
            && self.live_controller_is_mine
    }

    /// Open a live view of `surface_id` (closing any other first); with
    /// `control`, take control too.
    pub fn open_surface(&mut self, surface_id: &str, control: bool) -> Vec<Effect> {
        self.open_surface_at(surface_id, control, None, None)
    }

    /// [`Self::open_surface`] asking for up to `max_fps` frames a second
    /// (a mouse wants a quicker picture than a finger; the daemon caps it),
    /// and with `fit`, the room this screen has for the picture: while it
    /// holds control, a page lays itself out for that room.
    pub fn open_surface_at(
        &mut self,
        surface_id: &str,
        control: bool,
        max_fps: Option<u32>,
        fit: Option<(u32, u32)>,
    ) -> Vec<Effect> {
        let mut effects = self.close_surface();
        self.control_error = None;
        self.live = Some(LiveView {
            surface_id: surface_id.to_owned(),
            control,
            live_id: None,
            transport: None,
            error: None,
        });
        self.live_request = Some(self.send(Command::OpenSurface {
            surface_id: surface_id.to_owned(),
            mode: if control {
                SurfaceMode::Control
            } else {
                SurfaceMode::View
            },
            accept: StreamAccept {
                codecs: vec!["jpeg".into()],
                max_fps,
                fit_w: fit.map(|(w, _)| w),
                fit_h: fit.map(|(_, h)| h),
                ..StreamAccept::default()
            },
        }));
        self.live_controller_is_mine = control;
        effects.retain(|e| *e == Effect::CloseLive);
        effects
    }

    /// Open conversation `session_id`'s shell (started in its folder when
    /// none runs) with a terminal of `cols` by `rows` cells; the answer
    /// brings [`Effect::OpenShell`].
    pub fn open_shell(&mut self, session_id: &str, cols: u16, rows: u16) {
        self.shell_errors.remove(session_id);
        let request = self.send(Command::OpenShell {
            session_id: session_id.to_owned(),
            cols,
            rows,
        });
        self.shell_requests.insert(request, session_id.to_owned());
    }

    /// End conversation `session_id`'s shell, if it has one.
    pub fn close_shell(&mut self, session_id: &str) {
        if let Some(shell) = self.state.shells.get(session_id) {
            let shell_id = shell.id.clone();
            self.send(Command::CloseShell { shell_id });
        }
    }

    // ----- The owner's own terminals (protocol 1.64) ----------------------

    /// Start a terminal in `folder` (`None`: home) running `program` (an id
    /// from [`Self::terminal_options`]; `None`: the shell alone). The answer
    /// brings [`Effect::OpenShell`] as [`NEW_TERMINAL`], naming the new id.
    pub fn open_terminal(
        &mut self,
        program: Option<&str>,
        folder: Option<&str>,
        cols: u16,
        rows: u16,
    ) {
        self.shell_errors.remove(NEW_TERMINAL);
        let request = self.send(Command::OpenTerminal {
            program: program.map(str::to_owned),
            folder: folder.map(str::to_owned),
            cols,
            rows,
        });
        self.shell_requests.insert(request, NEW_TERMINAL.to_owned());
    }

    /// Attach to terminal `shell_id` at this size; the answer brings
    /// [`Effect::OpenShell`] as `shell_id`.
    pub fn attach_terminal(&mut self, shell_id: &str, cols: u16, rows: u16) {
        self.shell_errors.remove(shell_id);
        let request = self.send(Command::AttachShell {
            shell_id: shell_id.to_owned(),
            cols,
            rows,
        });
        self.shell_requests.insert(request, shell_id.to_owned());
    }

    /// End terminal `shell_id`; `shell_closed` takes it off the list.
    pub fn close_terminal(&mut self, shell_id: &str) {
        self.send(Command::CloseShell {
            shell_id: shell_id.to_owned(),
        });
    }

    /// Ask what a new terminal can run and where.
    pub fn refresh_terminal_options(&mut self) {
        if !self.terminal_options.is_ready() {
            self.terminal_options = Read::Loading;
        }
        self.terminal_options_request = Some(self.send(Command::GetTerminalOptions));
    }

    /// Close the live view, if one is open.
    pub fn close_surface(&mut self) -> Vec<Effect> {
        let Some(live) = self.live.take() else {
            return Vec::new();
        };
        self.live_request = None;
        self.live_controller_is_mine = false;
        if let Some(live_id) = live.live_id {
            let id = self.send(Command::CloseSurface { live_id });
            self.close_requests.insert(id);
        }
        vec![Effect::CloseLive]
    }

    pub fn take_control(&mut self, surface_id: &str) {
        self.control_error = None;
        let id = self.send(Command::TakeControl {
            surface_id: surface_id.to_owned(),
        });
        self.control_requests.insert(id);
        self.live_controller_is_mine = true;
    }

    pub fn release_control(&mut self, surface_id: &str) {
        let id = self.send(Command::ReleaseControl {
            surface_id: surface_id.to_owned(),
        });
        self.control_requests.insert(id);
        self.live_controller_is_mine = false;
    }

    /// Answer the take-over card of `surface_id`: done (the step is made)
    /// or not now. Control goes back to the agent either way.
    pub fn finish_handoff(&mut self, surface_id: &str, done: bool) {
        if let Some(approval) = self.handoff_for(surface_id) {
            self.resolve(
                &approval.id,
                if done {
                    ApprovalDecision::ApproveOnce
                } else {
                    ApprovalDecision::Deny
                },
            );
        }
        if self.controls(surface_id) {
            self.release_control(surface_id);
        }
    }

    /// Point the agent at `(x, y)` (fractions of the frame) on `surface_id`,
    /// with an optional note: it arrives as the owner's message.
    pub fn point_at(&mut self, surface_id: &str, x: f32, y: f32, note: Option<String>) {
        self.send(Command::PointAt {
            surface_id: surface_id.to_owned(),
            x: f64::from(x.clamp(0.0, 1.0)),
            y: f64::from(y.clamp(0.0, 1.0)),
            note,
        });
    }

    // ----- Paired devices (protocol 1.31) ----------------------------------

    pub fn refresh_devices(&mut self) {
        if !self.devices.is_ready() {
            self.devices = Read::Loading;
        }
        self.devices_request = Some(self.send(Command::ListDevices));
    }

    /// Unpair `device_id` (protocol 1.63): it loses access at once. The
    /// list as it is after answers.
    pub fn revoke_device(&mut self, device_id: &str) {
        self.devices_error = None;
        self.devices_request = Some(self.send(Command::RevokeDevice {
            device_id: device_id.to_owned(),
        }));
    }

    /// Let e-ink reader `device_id` read and type into the owner's
    /// terminals, or stop it (protocol 1.65; only at Full access). The
    /// devices as they are after answer; a refusal is in `devices_error`.
    pub fn set_eink_terminal(&mut self, device_id: &str, allowed: bool) {
        self.devices_error = None;
        self.devices_request = Some(self.send(Command::SetEinkTerminal {
            device_id: device_id.to_owned(),
            allowed,
        }));
    }

    /// Let `device_id` watch and control screens, or not.
    pub fn set_device_control(&mut self, device_id: &str, on: bool) {
        let Some((devices, _)) = self.devices.ready() else {
            return;
        };
        let Some(device) = devices.iter().find(|d| d.device_id == device_id) else {
            return;
        };
        let mut scopes: Vec<aidaemon_client_protocol::Scope> = device
            .scopes
            .iter()
            .copied()
            .filter(|s| *s != aidaemon_client_protocol::Scope::Control)
            .collect();
        if on {
            scopes.push(aidaemon_client_protocol::Scope::Control);
        }
        self.devices_error = None;
        self.devices_request = Some(self.send(Command::SetDeviceScopes {
            device_id: device_id.to_owned(),
            scopes,
        }));
    }

    /// Answers to the live view's own commands.
    fn live_answer(&mut self, frame: &ServerFrame, out: &mut Vec<Effect>) -> bool {
        if self.eink_answer(frame) {
            return true;
        }
        if self.headset_answer(frame) {
            return true;
        }
        match frame {
            ServerFrame::Ack {
                request_id,
                result: CommandResult::TerminalOptions { options },
            } if self.terminal_options_request.as_deref() == Some(request_id) => {
                self.terminal_options_request = None;
                self.terminal_options = Read::Ready(options.clone());
                true
            }
            ServerFrame::Error {
                request_id: Some(request_id),
                error,
            } if self.terminal_options_request.as_deref() == Some(request_id) => {
                self.terminal_options_request = None;
                if !self.terminal_options.is_ready() {
                    self.terminal_options = Read::Failed(error.message.clone());
                }
                true
            }
            ServerFrame::Ack {
                request_id,
                result:
                    CommandResult::Devices {
                        devices,
                        can_change,
                        this_device,
                    },
            } if self.devices_request.as_deref() == Some(request_id) => {
                self.devices_request = None;
                self.this_device = this_device.clone();
                self.devices = Read::Ready((devices.clone(), *can_change));
                true
            }
            ServerFrame::Error {
                request_id: Some(request_id),
                error,
            } if self.devices_request.as_deref() == Some(request_id) => {
                self.devices_request = None;
                self.devices_error = Some(error.message.clone());
                if !self.devices.is_ready() {
                    self.devices = Read::Failed(error.message.clone());
                }
                true
            }
            ServerFrame::Ack {
                request_id,
                result: CommandResult::ShellOpened { shell, transport },
            } if self.shell_requests.contains_key(request_id) => {
                let session_id = self.shell_requests.remove(request_id).unwrap_or_default();
                let shell_id = shell.id.clone();
                if shell.session_id.is_empty() {
                    self.state.terminals.insert(shell_id.clone(), shell.clone());
                } else {
                    self.state
                        .shells
                        .insert(shell.session_id.clone(), shell.clone());
                }
                out.push(Effect::OpenShell {
                    session_id,
                    shell_id,
                    transport: transport.clone(),
                });
                true
            }
            ServerFrame::Error {
                request_id: Some(request_id),
                error,
            } if self.shell_requests.contains_key(request_id) => {
                let session_id = self.shell_requests.remove(request_id).unwrap_or_default();
                self.shell_errors.insert(session_id, error.message.clone());
                true
            }
            ServerFrame::Ack {
                request_id,
                result:
                    CommandResult::SurfaceOpened {
                        live_id,
                        surface,
                        transports,
                    },
            } if self.live_request.as_deref() == Some(request_id) => {
                self.live_request = None;
                self.state
                    .surfaces
                    .insert(surface.id.clone(), surface.clone());
                let Some(live) = self.live.as_mut() else {
                    // Closed meanwhile: close it on the daemon too.
                    self.send(Command::CloseSurface {
                        live_id: live_id.clone(),
                    });
                    return true;
                };
                let transport = transports
                    .iter()
                    .find(|t| t.kind == aidaemon_client_protocol::TransportKind::WsFrames)
                    .cloned();
                match transport {
                    Some(transport) => {
                        live.live_id = Some(live_id.clone());
                        live.transport = Some(transport.clone());
                        out.push(Effect::OpenLive {
                            live_id: live_id.clone(),
                            transport,
                        });
                    }
                    None => {
                        live.error =
                            Some("This daemon offers no way to show the screen here.".into());
                    }
                }
                true
            }
            ServerFrame::Error {
                request_id: Some(request_id),
                error,
            } if self.live_request.as_deref() == Some(request_id) => {
                self.live_request = None;
                self.live_controller_is_mine = false;
                if let Some(live) = self.live.as_mut() {
                    // An old link, or one answered elsewhere: the view is gone.
                    live.error = Some(
                        if error.code == aidaemon_client_protocol::ErrorCode::NotFound {
                            "This live view has ended: the request was answered or the page \
                             closed. Nothing is waiting here."
                                .to_owned()
                        } else {
                            error.message.clone()
                        },
                    );
                }
                true
            }
            ServerFrame::Ack {
                request_id,
                result: CommandResult::SurfaceControl { surface },
            } if self.control_requests.contains(request_id) => {
                self.control_requests.remove(request_id);
                self.state
                    .surfaces
                    .insert(surface.id.clone(), surface.clone());
                true
            }
            ServerFrame::Ack { request_id, .. }
            | ServerFrame::Error {
                request_id: Some(request_id),
                ..
            } if self.close_requests.contains(request_id) => {
                self.close_requests.remove(request_id);
                true
            }
            ServerFrame::Error {
                request_id: Some(request_id),
                error,
            } if self.control_requests.contains(request_id) => {
                self.control_requests.remove(request_id);
                self.live_controller_is_mine = false;
                self.control_error = Some(error.message.clone());
                true
            }
            _ => false,
        }
    }

    pub fn resolve(&mut self, approval: &str, decision: ApprovalDecision) {
        self.send(Command::ResolveApproval {
            approval_id: approval.to_owned(),
            decision,
        });
    }

    /// Answer a dynamic multi-choice elicitation card with one of its offered
    /// `choice_id` values (protocol 1.85).
    pub fn resolve_elicitation(&mut self, approval: &str, choice_id: &str) {
        self.send(Command::ResolveElicitation {
            approval_id: approval.to_owned(),
            choice_id: choice_id.to_owned(),
        });
    }

    /// Answer a card about unlocking the Mac with what this phone's key made.
    pub fn answer_unlock(
        &mut self,
        approval: &str,
        answer: aidaemon_client_protocol::unlock::UnlockAnswer,
    ) {
        self.send(Command::AnswerUnlock {
            approval_id: approval.to_owned(),
            answer,
        });
    }

    /// The approval of `session` a single key answers: the oldest waiting
    /// one, while the composer's `draft` is empty. A key it does not offer
    /// answers nothing.
    pub fn key_answer(
        &self,
        session: &str,
        draft: &str,
        key: &str,
    ) -> Option<(String, ApprovalDecision)> {
        let decision = approval_for_key(key)?;
        self.key_approval(session, draft)
            .filter(|a| a.options.contains(&decision))
            .map(|a| (a.id, decision))
    }

    /// The approval single keys answer in `session` now: its oldest
    /// waiting legacy 4-button one, while the composer's `draft` is empty.
    /// Dynamic multi-choice elicitation cards are excluded so single keys
    /// never pick among arbitrary server-defined choices by accident.
    pub fn key_approval(&self, session: &str, draft: &str) -> Option<Approval> {
        if !draft.is_empty() {
            return None;
        }
        self.approvals()
            .into_iter()
            .find(|a| a.session_id == session && a.choices.is_empty())
    }

    /// Answer `session`'s waiting approval with `key` (see
    /// [`Self::key_answer`]); whether it did.
    pub fn answer_by_key(&mut self, session: &str, draft: &str, key: &str) -> bool {
        match self.key_answer(session, draft, key) {
            Some((id, decision)) => {
                self.resolve(&id, decision);
                true
            }
            None => false,
        }
    }

    /// Whether single keys answer an approval in `session` now: one waits
    /// and the composer's `draft` is empty.
    pub fn answers_by_key(&self, session: &str, draft: &str) -> bool {
        self.key_approval(session, draft).is_some()
    }
}

/// The keys that answer a waiting approval while the composer is empty,
/// with what each answers. Digits, as other agents' approval prompts use,
/// not letters: a message the owner starts typing ("no wait…", "add…")
/// would otherwise answer the card with its first letter. "Always allow"
/// has no key: it reaches too far for one stray keystroke.
pub const APPROVAL_KEYS: [(&str, ApprovalDecision); 3] = [
    ("1", ApprovalDecision::ApproveOnce),
    ("2", ApprovalDecision::ApproveSession),
    ("3", ApprovalDecision::Deny),
];

/// The answer `key` gives a waiting approval.
/// The model coding agent `agent` runs, among those it lists: the one the
/// owner chose, else its own default. `None`: it lists neither (it lists
/// no models, or it runs one it did not list), so no thinking level can
/// be chosen for it.
pub fn agent_runs_model(agent: &CodingAgent) -> Option<&AgentModelOption> {
    let id = agent.model.as_ref().or(agent.default_model.as_ref())?;
    agent.models.iter().find(|model| &model.id == id)
}

/// The thinking level coding agent `agent` runs at as the owner chose it:
/// the saved level when the model it runs lists it; `None`: the model's
/// own default (none saved, or one the model does not take).
pub fn agent_effort_in_effect(agent: &CodingAgent) -> Option<&str> {
    let level = agent.effort.as_deref()?;
    agent_runs_model(agent)?
        .efforts
        .iter()
        .any(|effort| effort.id == level)
        .then_some(level)
}

pub fn approval_for_key(key: &str) -> Option<ApprovalDecision> {
    APPROVAL_KEYS
        .iter()
        .find(|(k, _)| *k == key)
        .map(|(_, d)| *d)
}

/// The key that gives `decision`, if one does.
pub fn key_for_approval(decision: ApprovalDecision) -> Option<&'static str> {
    APPROVAL_KEYS
        .iter()
        .find(|(_, d)| *d == decision)
        .map(|(k, _)| *k)
}

/// Whether `run` finished after `seen_ms` with something to read.
pub fn run_is_news(run: &aidaemon_client_protocol::AutomationRun, seen_ms: u64) -> bool {
    use aidaemon_client_protocol::RunOutcome;
    let ended = run.finished_ms.unwrap_or(run.started_ms);
    ended > seen_ms
        && match run.outcome {
            RunOutcome::Failed | RunOutcome::Blocked | RunOutcome::Missed => true,
            RunOutcome::Done => run.summary.as_deref().is_some_and(|s| !s.trim().is_empty()),
            // An interrupted run tries again by itself: nothing to read.
            RunOutcome::Running
            | RunOutcome::Cancelled
            | RunOutcome::Interrupted
            | RunOutcome::Unknown => false,
        }
}

/// Where a session came from: its `channel` (`telegram:coding_bot`,
/// `app`), else what its id names.
pub fn platform_of(channel: &str, id: &str) -> Source {
    let platform = channel.split(':').next().unwrap_or_default();
    match platform {
        "app" => Source::App,
        "telegram" => Source::Telegram,
        "slack" => Source::Slack,
        "discord" => Source::Discord,
        _ => match platform_name(id) {
            "App" => Source::App,
            "Telegram" => Source::Telegram,
            "Slack" => Source::Slack,
            "Discord" => Source::Discord,
            _ => Source::Chat,
        },
    }
}

/// A channel as people name it: "Telegram · coding_bot", "App".
pub fn channel_name(channel: &str, id: &str) -> String {
    let platform = match platform_of(channel, id) {
        Source::App => "App",
        Source::Telegram => "Telegram",
        Source::Slack => "Slack",
        Source::Discord => "Discord",
        _ => platform_name(id),
    };
    match channel.split_once(':') {
        Some((_, bot)) if !bot.is_empty() => format!("{platform} · {bot}"),
        _ => platform.to_owned(),
    }
}

/// The platform a session id names (`aidaemon:slack:…`, `app:…`).
pub fn platform_name(id: &str) -> &'static str {
    let lower = id.to_ascii_lowercase();
    let has = |word: &str| {
        lower
            .split(|c: char| !c.is_ascii_alphanumeric())
            .any(|part| part == word)
    };
    if lower.starts_with("app:") {
        "App"
    } else if has("slack") {
        "Slack"
    } else if has("discord") {
        "Discord"
    } else if has("telegram") || lower.contains("_bot:") {
        "Telegram"
    } else {
        "Chat"
    }
}

/// How soon a conversation whose file links failed may be read again for
/// new ones ([`Client::resign_files`]): long enough that links failing for
/// another reason, right after fresh ones came, do not loop.
pub const RESIGN_AGAIN_MS: u64 = 60_000;

/// Whether `change` starts a ChatGPT sign-in, whose answer ("finish
/// signing in in the browser") is for the device that took it.
fn is_sign_in_step(change: &SettingsChange) -> bool {
    matches!(change, SettingsChange::SignIn { .. })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(json: &str) -> Update {
        Update::Frame(serde_json::from_str::<ServerFrame>(json).expect("a frame"))
    }

    fn cx(selected: Option<&str>) -> Context {
        Context {
            now_ms: 1_000,
            selected: selected.map(str::to_owned),
            ..Context::default()
        }
    }

    fn surface_json(id: &str, waiting: bool) -> String {
        format!(
            r#"{{"id":"{id}","kind":"browser_tab","session_id":"app:s1","title":"Sign in","site":"login.acme.example","width":1280,"height":720,"controller":{{"kind":"agent"}},"handoff_pending":{waiting},"interactive":true}}"#
        )
    }

    fn surface_command(client: &mut Client) -> (String, Command) {
        client
            .take_outgoing()
            .into_iter()
            .rfind(|(_, c)| {
                matches!(
                    c,
                    Command::OpenSurface { .. }
                        | Command::CloseSurface { .. }
                        | Command::TakeControl { .. }
                        | Command::ReleaseControl { .. }
                        | Command::ResolveApproval { .. }
                )
            })
            .expect("a surface command")
    }

    /// The app reads System and Automations on connect (its sidebar shows
    /// them); a client that reads them when their page opens does not.
    #[test]
    fn pages_read_on_open_skip_the_connect_reads() {
        let reads = |client: &mut Client| -> Vec<Command> {
            client.update(Update::Connected, &cx(None));
            client.take_outgoing().into_iter().map(|(_, c)| c).collect()
        };
        let mut app = Client::new();
        let sent = reads(&mut app);
        assert!(sent.iter().any(|c| matches!(c, Command::GetSystem)));
        let mut headset = Client::new();
        headset.pages_read_on_open = true;
        let sent = reads(&mut headset);
        assert!(!sent.iter().any(|c| matches!(c, Command::GetSystem)));
        assert!(
            sent.iter()
                .any(|c| matches!(c, Command::ListSessions { .. }))
        );
    }

    /// A question an agent asks while the app is connected is news; one
    /// read with the rest at start is not (it is in sight on its card), and
    /// an answered one is not open.
    #[test]
    fn only_a_question_asked_while_connected_is_news() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        let team = |questions: &str| {
            format!(
                r#"{{"tree":"t1","session_id":"app:s1","lead_agent":"claude","posts":1,"members":[],"questions":[{questions}]}}"#
            )
        };
        let old = r#"{"seq":1,"from":"peer-root","question":"Keep it?","lead_run":"r1"}"#;
        client.update(
            frame(&format!(
                r#"{{"type":"snapshot","seq":1,"state":{{"sessions":[],"running_tasks":[],"pending_approvals":[],"teams":[{}]}}}}"#,
                team(old)
            )),
            &cx(None),
        );
        assert_eq!(
            client.open_questions(),
            vec![("app:s1".to_string(), "t1:1".to_string(), false)]
        );
        let new = r#"{"seq":2,"from":"peer-1","question":"Drop it?","lead_run":"r1"}"#;
        client.update(
            frame(&format!(
                r#"{{"type":"event","seq":2,"at_ms":5,"session_id":"app:s1","event":{{"type":"team_updated","team":{}}}}}"#,
                team(&format!("{old},{new}"))
            )),
            &cx(None),
        );
        assert_eq!(
            client.open_questions(),
            vec![
                ("app:s1".to_string(), "t1:1".to_string(), false),
                ("app:s1".to_string(), "t1:2".to_string(), true),
            ]
        );
    }

    /// Only an end worth telling an owner who left the app is a "finished":
    /// a quick reply is not, a turn that ran a minute is, and so is the
    /// turn that reports work handed to the background, however short.
    #[test]
    fn only_long_or_background_work_counts_as_finished() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        let turn = |client: &mut Client, seq: u64, id: &str, start: u64, end: u64, state: &str| {
            client.update(
                frame(&format!(
                    r#"{{"type":"event","seq":{seq},"at_ms":{start},"session_id":"app:s1","event":{{"type":"turn_started","turn_id":"{id}","session_id":"app:s1","origin":"app"}}}}"#
                )),
                &cx(None),
            );
            client.update(
                frame(&format!(
                    r#"{{"type":"event","seq":{},"at_ms":{end},"session_id":"app:s1","event":{{"type":"turn_completed","turn_id":"{id}","text":"ok","state":"{state}"}}}}"#,
                    seq + 1
                )),
                &cx(None),
            );
        };
        turn(&mut client, 1, "quick", 1_000, 5_000, "completed");
        assert_eq!(client.finished, None);
        turn(&mut client, 3, "long", 10_000, 75_000, "completed");
        assert_eq!(
            client.finished.as_ref().map(|(s, _)| s.as_str()),
            Some("app:s1")
        );
        client.finished = None;
        // A short turn hands its work off; its report comes in a short turn.
        turn(&mut client, 5, "handoff", 80_000, 82_000, "handed_off");
        assert_eq!(client.finished, None);
        turn(&mut client, 7, "report", 200_000, 203_000, "completed");
        assert_eq!(
            client.finished.as_ref().map(|(s, _)| s.as_str()),
            Some("app:s1")
        );
    }

    /// An opened run's record is read, then read again as the run moves;
    /// once closed, its moves read nothing.
    #[test]
    fn an_open_run_is_read_and_read_again_as_it_moves() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.take_outgoing();
        client.open_run("cli-agent-1");
        let sent = client.take_outgoing();
        assert!(matches!(&sent[..], [(_, Command::GetRun { run_id })] if run_id == "cli-agent-1"));
        assert!(matches!(client.run_view, Read::Loading));
        let request = sent[0].0.clone();
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{request}","result":{{"type":"run","run":{{"run_id":"cli-agent-1","task":"Review it","steps":[{{"words":"Running pytest","state":"done"}}]}}}}}}"#
            )),
            &cx(None),
        );
        assert!(matches!(&client.run_view, Read::Ready(run) if run.steps.len() == 1));
        let step = r#"{"type":"event","seq":9,"at_ms":5,"session_id":"app:s1","event":{"type":"run_step","run_id":"cli-agent-1","session_id":"app:s1","step":"Editing a.py","at_ms":5}}"#;
        client.update(frame(step), &cx(None));
        assert!(matches!(
            &client.take_outgoing()[..],
            [(_, Command::GetRun { .. })]
        ));
        client.close_run();
        client.update(frame(&step.replace(r#""seq":9"#, r#""seq":10"#)), &cx(None));
        assert!(client.take_outgoing().is_empty());
    }

    /// A follow-up names the run it is for; while the conversation works
    /// it waits for a turn of its own.
    #[test]
    fn a_follow_up_names_its_run_and_waits_while_the_conversation_works() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.take_outgoing();
        assert_eq!(
            client.follow_up("app:s1", "cli-agent-1", "  also add tests "),
            Ok(true)
        );
        let sent = client.take_outgoing();
        assert!(matches!(
            &sent[..],
            [(_, Command::SendMessage { in_run: Some(run), text, attachments, mid_run: None, .. })]
                if run == "cli-agent-1" && text == "also add tests" && attachments.is_empty()
        ));
        assert_eq!(client.follow_up("app:s1", "cli-agent-1", "   "), Ok(false));
        assert!(
            client.take_outgoing().is_empty(),
            "nothing to say sends nothing"
        );

        // Attached files go with the follow-up too (even with no caption),
        // and sending waits while an upload is still in flight.
        client.draft_files.push(DraftFile {
            draft: DraftKey::Thread {
                session: "app:s1".into(),
                thread: "cli-agent-1".into(),
            },
            number: 1,
            name: "screen.png".into(),
            state: DraftFileState::Uploading,
            marked_from: None,
        });
        assert!(client.follow_up("app:s1", "cli-agent-1", "").is_err());
        client.draft_files[0].state = DraftFileState::Ready(AttachmentRef {
            id: "f1".into(),
            name: "screen.png".into(),
            mime: Some("image/png".into()),
            size_bytes: Some(128),
            url: Some("/client/v1/files/f1".into()),
            width: None,
            height: None,
            marked_from: None,
        });
        assert_eq!(
            client.thread_shortcut("app:s1", "cli-agent-1", "Continue"),
            Ok(true)
        );
        assert!(
            matches!(&client.take_outgoing()[..], [(_,Command::SendMessage{attachments,..})] if attachments.is_empty())
        );
        assert_eq!(client.draft_files.len(), 1);
        assert_eq!(client.follow_up("app:s1", "cli-agent-1", ""), Ok(true));
        let sent = client.take_outgoing();
        assert!(matches!(
            &sent[..],
            [(_, Command::SendMessage { in_run: Some(run), text, attachments, .. })]
                if run == "cli-agent-1" && text.is_empty() && attachments.len() == 1
        ));
        assert!(client.draft_files.is_empty());
    }

    /// The open conversation's erase says to leave it; another's does not.
    #[test]
    fn an_erased_open_conversation_is_left() {
        let mut client = Client::default();
        let erased = r#"{"type":"event","seq":1,"at_ms":1,"event":{"type":"session_deleted","session_id":"app:s1"}}"#;
        let effects = client.update(frame(erased), &cx(Some("app:s1")));
        assert!(
            effects.contains(&Effect::Gone("app:s1".into())),
            "{effects:?}"
        );
        let effects = client.update(frame(erased), &cx(Some("app:s2")));
        assert!(!effects.iter().any(|e| matches!(e, Effect::Gone(_))));
        // Reopened after it was erased elsewhere: its history is empty and
        // the daemon never listed it.
        let empty = r#"{"type":"ack","request_id":"h1","result":{"type":"history","session_id":"app:s3","messages":[]}}"#;
        let effects = client.update(frame(empty), &cx(Some("app:s3")));
        assert!(
            effects.contains(&Effect::Gone("app:s3".into())),
            "{effects:?}"
        );
        // A listed conversation with an empty page stays.
        let listed = r#"{"type":"ack","request_id":"r0","result":{"type":"sessions","sessions":[{"id":"app:s4","channel":"app","title":"Listed","writable":true}]}}"#;
        client.update(frame(listed), &cx(Some("app:s4")));
        let empty = r#"{"type":"ack","request_id":"h2","result":{"type":"history","session_id":"app:s4","messages":[]}}"#;
        let effects = client.update(frame(empty), &cx(Some("app:s4")));
        assert!(
            !effects.iter().any(|e| matches!(e, Effect::Gone(_))),
            "{effects:?}"
        );
    }

    /// A delete goes only to a daemon that deletes conversations.
    #[test]
    fn a_delete_is_sent_only_to_a_daemon_that_deletes() {
        for (minor, sent) in [(58, false), (59, true)] {
            let mut client = Client {
                daemon_version: Some(aidaemon_client_protocol::ProtocolVersion { major: 1, minor }),
                ..Client::default()
            };
            assert_eq!(client.can_delete_sessions(), sent, "1.{minor}");
            client.delete_session("app:s1");
            let deletes = client
                .take_outgoing()
                .into_iter()
                .filter(|(_, command)| {
                    matches!(command, Command::DeleteSession { session_id } if session_id == "app:s1")
                })
                .count();
            assert_eq!(deletes, usize::from(sent), "1.{minor}");
        }
    }

    /// "Send now" goes only to a daemon that knows it: an older one would
    /// read the command as taking the message out.
    #[test]
    fn send_now_is_never_sent_to_a_daemon_that_predates_it() {
        for (minor, supported) in [(40, false), (41, true)] {
            let client = Client {
                daemon_version: Some(aidaemon_client_protocol::ProtocolVersion { major: 1, minor }),
                ..Client::default()
            };
            assert_eq!(client.can_send_queued_now(), supported, "1.{minor}");
        }
    }

    /// A failed file link reads the conversation again once per batch of
    /// links: not right after a read, again once the links can have
    /// stopped anew (expiry, a revoked device rotating the key).
    /// A project file whose link failed is read again, once per batch.
    #[test]
    fn a_failed_project_file_link_reads_the_file_again_once_per_batch() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        assert!(!client.resign_project_file(1_000), "no file open");
        client.read_project_file("p1", None, "docs/plan.pdf");
        let first = client.take_outgoing();
        let (request, _) = first.last().expect("read sent").clone();
        // Still reading: the answer brings fresh links anyway.
        assert!(!client.resign_project_file(1_000));
        client.update(
            Update::Frame(ServerFrame::Ack {
                request_id: request,
                result: CommandResult::ProjectFile {
                    file: serde_json::from_value(serde_json::json!({
                        "project_id": "p1", "path": "docs/plan.pdf", "size_bytes": 10, "version": "sha256:00"
                    }))
                    .expect("file"),
                },
            }),
            &cx(None),
        );
        assert!(client.resign_project_file(2_000));
        let sent = client.take_outgoing();
        assert!(sent.iter().any(|(_, c)| matches!(
            c,
            Command::ReadProjectFile { path, .. } if path == "docs/plan.pdf"
        )));
        assert!(
            matches!(client.files_file, Read::Ready(_)),
            "keeps what shows"
        );
        let (request, _) = sent.last().expect("read sent").clone();
        client.update(
            Update::Frame(ServerFrame::Ack {
                request_id: request,
                result: CommandResult::ProjectFile {
                    file: serde_json::from_value(serde_json::json!({
                        "project_id": "p1", "path": "docs/plan.pdf", "size_bytes": 10, "version": "sha256:00"
                    }))
                    .expect("file"),
                },
            }),
            &cx(None),
        );
        // Right after the fresh link came: no loop.
        assert!(!client.resign_project_file(2_000 + RESIGN_AGAIN_MS - 1));
        assert!(client.resign_project_file(2_000 + RESIGN_AGAIN_MS));
    }

    #[test]
    fn a_failed_file_link_reads_the_history_again_once_per_batch() {
        let mut client = Client::new();
        assert!(
            !client.resign_files("app:s1", 1_000),
            "offline: nothing to read"
        );
        client.update(Update::Connected, &cx(None));
        client.take_outgoing();
        assert!(client.resign_files("app:s1", 1_000));
        let sent = client.take_outgoing();
        assert!(sent.iter().any(|(_, c)| matches!(
            c,
            Command::GetHistory { session_id, .. } if session_id == "app:s1"
        )));
        // A failure right after the fresh links came does not loop.
        assert!(!client.resign_files("app:s1", 1_000 + RESIGN_AGAIN_MS - 1));
        assert!(client.take_outgoing().is_empty());
        assert!(client.resign_files("app:s2", 1_500));
        // Later the links stop again (a device revoked): read again.
        assert!(client.resign_files("app:s1", 1_000 + RESIGN_AGAIN_MS));
        assert!(!client.take_outgoing().is_empty());
    }

    #[test]
    fn a_settings_read_is_unsupported_only_on_a_daemon_older_than_1_4() {
        for (minor, unsupported) in [(3, true), (34, false)] {
            let mut client = Client::new();
            client.update(Update::Connected, &cx(None));
            client.update(
                frame(&format!(
                    r#"{{"type":"welcome","version":{{"major":1,"minor":{minor}}},"owner":{{"name":"Alice Rivera"}},"latest_seq":0}}"#
                )),
                &cx(None),
            );
            client.refresh_settings();
            let (id, _) = client
                .take_outgoing()
                .into_iter()
                .rfind(|(_, c)| matches!(c, Command::GetSettings))
                .expect("a settings read");
            client.update(
                frame(&format!(
                    r#"{{"type":"error","request_id":"{id}","error":{{"code":"invalid","message":"Unknown command for this gateway version","retryable":false}}}}"#
                )),
                &cx(None),
            );
            assert_eq!(client.settings_unsupported(), unsupported, "1.{minor}");
        }
    }

    /// A message the owner sent to an agent's thread is sent there again
    /// (Retry, Send again), shown live or read back from history; one
    /// sent to the conversation goes to the conversation.
    #[test]
    fn retry_sends_again_to_the_thread_it_was_sent_to() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(Some("app:s1")));
        client.update(
            frame(
                r#"{"type":"event","seq":1,"at_ms":1,"session_id":"app:s1","event":{"type":"user_message","session_id":"app:s1","text":"Fix the parser","origin":"app","in_run":"cli-agent-codex1"}}"#,
            ),
            &cx(Some("app:s1")),
        );
        client.take_outgoing();
        client.retry("app:s1");
        assert!(matches!(
            &client.take_outgoing()[..],
            [(_, Command::SendMessage { in_run: Some(run), text, .. })]
                if run == "cli-agent-codex1" && text == "Fix the parser"
        ));
        client.update(
            frame(
                r#"{"type":"event","seq":2,"at_ms":2,"session_id":"app:s1","event":{"type":"user_message","session_id":"app:s1","text":"Summarize it","origin":"app"}}"#,
            ),
            &cx(Some("app:s1")),
        );
        client.retry("app:s1");
        assert!(matches!(
            &client.take_outgoing()[..],
            [(_, Command::SendMessage { in_run: None, .. })]
        ));
    }

    #[test]
    fn retry_follows_the_turn_end_not_the_note_text() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        // A daemon note that happens to read like a stop is not a stop.
        client.update(
            frame(
                r#"{"type":"event","seq":1,"at_ms":1,"session_id":"app:s1","event":{"type":"user_action_required","turn_id":"t0","message":"Stopped."}}"#,
            ),
            &cx(None),
        );
        assert!(!client.can_retry("app:s1"));
        for (seq, state) in [(2, "failed"), (3, "cancelled")] {
            client.update(
                frame(&format!(
                    r#"{{"type":"event","at_ms":2,"session_id":"app:s1","event":{{"type":"turn_started","turn_id":"t{seq}","session_id":"app:s1","origin":"app"}}}}"#
                )),
                &cx(None),
            );
            client.update(
                frame(&format!(
                    r#"{{"type":"event","seq":{seq},"at_ms":2,"session_id":"app:s1","event":{{"type":"turn_completed","turn_id":"t{seq}","text":"","state":"{state}","error":"synthetic outage"}}}}"#
                )),
                &cx(None),
            );
            assert!(client.can_retry("app:s1"), "{state}");
        }
        client.update(
            frame(
                r#"{"type":"event","at_ms":3,"session_id":"app:s1","event":{"type":"turn_started","turn_id":"t4","session_id":"app:s1","origin":"app"}}"#,
            ),
            &cx(None),
        );
        client.update(
            frame(
                r#"{"type":"event","seq":4,"at_ms":3,"session_id":"app:s1","event":{"type":"turn_completed","turn_id":"t4","text":"Done with the synthetic notes.","state":"completed"}}"#,
            ),
            &cx(None),
        );
        assert!(!client.can_retry("app:s1"));
    }

    #[test]
    fn the_folder_chooser_reads_the_daemons_folders() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.take_outgoing();
        // A daemon before 1.93 is never asked.
        client.list_folders(None, false);
        assert!(client.take_outgoing().is_empty());
        assert!(!client.can_browse_folders());

        client.daemon_version = Some(aidaemon_client_protocol::ProtocolVersion {
            major: 1,
            minor: FOLDERS_MINOR,
        });
        for _ in 0..4 {
            client.list_folders(None, false);
        }
        let sent = client.take_outgoing();
        assert_eq!(sent.len(), 1, "the same unanswered read is sent once");
        assert!(matches!(client.folders, Read::Loading));
        client.list_folders(Some("/home/synthetic/projects"), false);
        let (latest, _) = client.take_outgoing().pop().unwrap();
        // The first answer comes late: it is not the one asked for.
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{}","result":{{"type":"folders","listing":{{"path":"/home/synthetic"}}}}}}"#,
                sent[0].0
            )),
            &cx(None),
        );
        assert!(matches!(client.folders, Read::Loading));
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{latest}","result":{{"type":"folders","listing":{{"path":"/home/synthetic/projects","parent":"/home/synthetic","can_make":true,"folders":[{{"name":"acme-site","repository":true}}]}}}}}}"#
            )),
            &cx(None),
        );
        let shown = client.folders.ready().unwrap();
        assert_eq!(shown.folders[0].name, "acme-site");
        assert!(shown.can_make);

        // A refused new folder says why, and closing forgets it all.
        client.make_folder("/home/synthetic/projects", " garden ");
        let (made, command) = client.take_outgoing().pop().unwrap();
        assert!(matches!(command, Command::MakeFolder { ref name, .. } if name == "garden"));
        client.update(
            frame(&format!(
                r#"{{"type":"error","request_id":"{made}","error":{{"code":"invalid","message":"garden already exists","retryable":false}}}}"#
            )),
            &cx(None),
        );
        assert!(matches!(&client.folders, Read::Failed(why) if why == "garden already exists"));
        client.close_folders();
        assert!(matches!(client.folders, Read::NotYet));
    }

    #[test]
    fn the_same_files_read_unanswered_is_not_sent_again() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.take_outgoing();
        // A view drawn again and again while offline asks each time.
        for _ in 0..8 {
            client.list_project_files("p-acme", None, "", false);
            client.read_project_file("p-acme", None, "README.md");
        }
        assert_eq!(client.take_outgoing().len(), 2);
        // Another read is sent, and once answered the same one may be again.
        client.list_project_files("p-acme", None, "", true);
        let (id, _) = client.take_outgoing().pop().unwrap();
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{id}","result":{{"type":"project_dir","dir":{{"project_id":"p-acme"}}}}}}"#,
            )),
            &cx(None),
        );
        client.list_project_files("p-acme", None, "", true);
        assert_eq!(client.take_outgoing().len(), 1);
    }

    #[test]
    fn a_projects_files_read_keep_only_the_latest_answer() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.take_outgoing();
        client.list_project_files("p-acme", None, "", false);
        client.list_project_files("p-acme", None, "src", false);
        let sent = client.take_outgoing();
        assert!(matches!(
            &sent[1].1,
            Command::ListProjectFiles { path: Some(p), .. } if p == "src"
        ));
        assert!(matches!(client.files_dir, Read::Loading));
        // The first folder's answer comes late: it is not the one asked for.
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{}","result":{{"type":"project_dir","dir":{{"project_id":"p-acme"}}}}}}"#,
                sent[0].0
            )),
            &cx(None),
        );
        assert!(matches!(client.files_dir, Read::Loading));
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{}","result":{{"type":"project_dir","dir":{{"project_id":"p-acme","path":"src","entries":[{{"name":"contact.rs","kind":"file"}}]}}}}}}"#,
                sent[1].0
            )),
            &cx(None),
        );
        assert_eq!(client.files_dir.ready().unwrap().entries.len(), 1);

        client.read_project_file("p-acme", None, "src/contact.rs");
        let (request, _) = client.take_outgoing().pop().unwrap();
        client.close_project_file();
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{request}","result":{{"type":"project_file","file":{{"project_id":"p-acme","path":"src/contact.rs","size_bytes":3,"version":"sha256:00","text":"abc"}}}}}}"#
            )),
            &cx(None),
        );
        assert!(matches!(client.files_file, Read::NotYet));
        client.read_project_file("p-acme", None, "nope.rs");
        let (request, _) = client.take_outgoing().pop().unwrap();
        client.update(
            frame(&format!(
                r#"{{"type":"error","request_id":"{request}","error":{{"code":"not_found","message":"No such file in this project","retryable":false}}}}"#
            )),
            &cx(None),
        );
        assert!(matches!(&client.files_file, Read::Failed(m) if m.contains("No such file")));
    }

    #[test]
    fn a_conversation_shell_opens_with_its_socket_or_says_why_not() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.open_shell("app:s1", 100, 30);
        let (request, command) = client.take_outgoing().pop().unwrap();
        assert!(matches!(
            command,
            Command::OpenShell { ref session_id, cols: 100, rows: 30 } if session_id == "app:s1"
        ));
        let effects = client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{request}","result":{{"type":"shell_opened","shell":{{"id":"sh_1","session_id":"app:s1","folder":"/home/synthetic/acme","cols":100,"rows":30,"started_at_ms":1}},"transport":{{"url":"/client/v1/shells/sh_1/ws","ticket":"tkt_1"}}}}}}"#
            )),
            &cx(None),
        );
        assert!(effects.iter().any(|e| matches!(
            e,
            Effect::OpenShell { session_id, shell_id, transport }
                if session_id == "app:s1" && shell_id == "sh_1" && transport.ticket == "tkt_1"
        )));
        assert_eq!(client.state.shells["app:s1"].id, "sh_1");
        client.close_shell("app:s1");
        assert!(matches!(
            client.take_outgoing().pop().unwrap().1,
            Command::CloseShell { ref shell_id } if shell_id == "sh_1"
        ));

        client.open_shell("app:s2", 80, 24);
        let (request, _) = client.take_outgoing().pop().unwrap();
        client.update(
            frame(&format!(
                r#"{{"type":"error","request_id":"{request}","error":{{"code":"forbidden","message":"Only a device that may answer every approval may use a shell","retryable":false}}}}"#
            )),
            &cx(None),
        );
        assert!(client.shell_errors["app:s2"].contains("every approval"));
    }

    #[test]
    fn a_terminal_opens_as_new_and_is_listed_by_its_id_apart_from_conversations() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.open_terminal(Some("claude"), Some("/home/synthetic/acme"), 100, 30);
        let (request, command) = client.take_outgoing().pop().unwrap();
        assert!(matches!(
            command,
            Command::OpenTerminal { ref program, cols: 100, .. } if program.as_deref() == Some("claude")
        ));
        let opened = r#"{"id":"sh_9","session_id":"","program":"claude","folder":"/home/synthetic/acme","cols":100,"rows":30,"started_at_ms":1}"#;
        let effects = client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{request}","result":{{"type":"shell_opened","shell":{opened},"transport":{{"url":"/client/v1/shells/sh_9/ws","ticket":"tkt_9"}}}}}}"#
            )),
            &cx(None),
        );
        assert!(effects.iter().any(|e| matches!(
            e,
            Effect::OpenShell { session_id, shell_id, .. }
                if session_id == NEW_TERMINAL && shell_id == "sh_9"
        )));
        assert_eq!(
            client.state.terminals["sh_9"].program.as_deref(),
            Some("claude")
        );
        assert!(client.state.shells.is_empty());

        client.attach_terminal("sh_9", 80, 24);
        assert!(matches!(
            client.take_outgoing().pop().unwrap().1,
            Command::AttachShell { ref shell_id, cols: 80, rows: 24 } if shell_id == "sh_9"
        ));

        client.update(
            frame(r#"{"type":"event","at_ms":2,"event":{"type":"shell_closed","shell_id":"sh_9","session_id":""}}"#),
            &cx(None),
        );
        assert!(client.state.terminals.is_empty());

        client.refresh_terminal_options();
        let (request, _) = client.take_outgoing().pop().unwrap();
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{request}","result":{{"type":"terminal_options","options":{{"programs":[{{"id":"claude","name":"Claude Code"}}],"folders":["/home/synthetic"]}}}}}}"#
            )),
            &cx(None),
        );
        let options = client.terminal_options.ready().unwrap();
        assert_eq!(options.programs[0].id, "claude");
        assert_eq!(options.folders, vec!["/home/synthetic".to_string()]);
    }

    #[test]
    fn a_live_view_opens_with_its_transport_and_closes_with_its_surface() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.update(
            frame(&format!(
                r#"{{"type":"event","at_ms":1,"event":{{"type":"surface_updated","surface":{}}}}}"#,
                surface_json("srf_1", true)
            )),
            &cx(None),
        );
        assert_eq!(client.surfaces_of("app:s1").len(), 1);
        client.open_surface("srf_1", true);
        let (request, command) = surface_command(&mut client);
        assert!(matches!(
            command,
            Command::OpenSurface {
                mode: SurfaceMode::Control,
                ..
            }
        ));
        let effects = client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{request}","result":{{"type":"surface_opened","live_id":"live_1","surface":{},"transports":[{{"kind":"ws_frames","url":"/client/v1/surfaces/live_1/ws","ticket":"tkt_1","codecs":["jpeg"]}}]}}}}"#,
                surface_json("srf_1", true)
            )),
            &cx(None),
        );
        assert!(
            matches!(&effects[..], [Effect::OpenLive { live_id, transport }] if live_id == "live_1" && transport.ticket == "tkt_1")
        );
        assert_eq!(
            client.live.as_ref().unwrap().live_id.as_deref(),
            Some("live_1")
        );

        let effects = client.update(
            frame(r#"{"type":"event","at_ms":2,"event":{"type":"surface_closed","surface_id":"srf_1"}}"#),
            &cx(None),
        );
        assert_eq!(effects, vec![Effect::CloseLive]);
        assert!(client.live.is_none());
        assert!(client.surfaces_of("app:s1").is_empty());
    }

    /// Live 2026-11-17: Done ended the view, the app closed it too, and
    /// "Already closed" stayed on screen with a Dismiss button.
    #[test]
    fn closing_a_view_says_nothing() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.open_surface("srf_1", true);
        let (request, _) = surface_command(&mut client);
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{request}","result":{{"type":"surface_opened","live_id":"live_1","surface":{},"transports":[{{"kind":"ws_frames","url":"/client/v1/surfaces/live_1/ws","ticket":"tkt_1","codecs":["jpeg"]}}]}}}}"#,
                surface_json("srf_1", true)
            )),
            &cx(None),
        );
        client.close_surface();
        let close = client
            .take_outgoing()
            .into_iter()
            .find_map(|(request_id, command)| {
                matches!(command, Command::CloseSurface { .. }).then_some(request_id)
            })
            .expect("a close");
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{close}","result":{{"type":"reply","text":"Already closed"}}}}"#
            )),
            &cx(None),
        );
        assert_eq!(client.state.notice, None);
    }

    #[test]
    fn a_view_asks_for_the_frame_rate_and_room_its_device_has() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.open_surface_at("srf_1", true, Some(20), Some((390, 560)));
        let (_, command) = surface_command(&mut client);
        assert!(matches!(
            command,
            Command::OpenSurface { accept, .. }
                if accept.max_fps == Some(20)
                    && accept.fit_w == Some(390)
                    && accept.fit_h == Some(560)
        ));
        client.open_surface("srf_1", false);
        let (_, command) = surface_command(&mut client);
        assert!(matches!(
            command,
            Command::OpenSurface { accept, .. }
                if accept.max_fps.is_none() && accept.fit_w.is_none()
        ));
    }

    #[test]
    fn a_link_to_an_ended_view_says_it_ended() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.open_surface("srf_gone", true);
        let (request, _) = surface_command(&mut client);
        client.update(
            frame(&format!(
                r#"{{"type":"error","request_id":"{request}","error":{{"code":"not_found","message":"no such surface","retryable":false}}}}"#
            )),
            &cx(None),
        );
        let error = client.live.as_ref().unwrap().error.clone().unwrap();
        assert!(error.starts_with("This live view has ended"), "{error}");
    }

    #[test]
    fn a_refused_view_says_why_and_closing_tells_the_daemon() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.open_surface("srf_9", false);
        let (request, _) = surface_command(&mut client);
        client.update(
            frame(&format!(
                r#"{{"type":"error","request_id":"{request}","error":{{"code":"forbidden","message":"This device may not Control","retryable":false}}}}"#
            )),
            &cx(None),
        );
        assert_eq!(
            client.live.as_ref().unwrap().error.as_deref(),
            Some("This device may not Control")
        );
        assert_eq!(client.close_surface(), vec![Effect::CloseLive]);
        assert!(client.live.is_none());
    }

    #[test]
    fn allowing_a_reader_terminals_sends_its_grant_and_reads_the_answer() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.set_eink_terminal("dev_eink_1", true);
        let (request, command) = client.take_outgoing().pop().unwrap();
        assert!(matches!(
            command,
            Command::SetEinkTerminal { ref device_id, allowed: true } if device_id == "dev_eink_1"
        ));
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{request}","result":{{"type":"devices","devices":[{{"device_id":"dev_eink_1","name":"Synthetic Kindle","kind":"eink","scopes":["observe","chat","approve","terminal"],"risk_ceiling":"high","eink_access":"full","created_at_ms":1}}],"can_change":true}}}}"#
            )),
            &cx(None),
        );
        let (devices, _) = client.devices.ready().unwrap();
        assert!(
            devices[0]
                .scopes
                .contains(&aidaemon_client_protocol::Scope::Terminal)
        );
    }

    #[test]
    fn the_control_switch_keeps_a_devices_other_scopes() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.refresh_devices();
        let (request, _) = client
            .take_outgoing()
            .into_iter()
            .rfind(|(_, c)| matches!(c, Command::ListDevices))
            .unwrap();
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{request}","result":{{"type":"devices","devices":[{{"device_id":"d1","name":"Synthetic phone","kind":"mobile","scopes":["observe","chat","approve","control"],"created_at_ms":1}}],"can_change":true}}}}"#
            )),
            &cx(None),
        );
        assert!(matches!(&client.devices, Read::Ready((d, true)) if d.len() == 1));
        client.set_device_control("d1", false);
        let (_, command) = client.take_outgoing().pop().unwrap();
        assert_eq!(
            command,
            Command::SetDeviceScopes {
                device_id: "d1".into(),
                scopes: vec![
                    aidaemon_client_protocol::Scope::Observe,
                    aidaemon_client_protocol::Scope::Chat,
                    aidaemon_client_protocol::Scope::Approve
                ]
            }
        );
    }

    #[test]
    fn removing_a_device_reads_the_list_after_and_names_this_one() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.take_outgoing();
        client.revoke_device("d2");
        let (request, command) = client.take_outgoing().pop().unwrap();
        assert_eq!(
            command,
            Command::RevokeDevice {
                device_id: "d2".into()
            }
        );
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{request}","result":{{"type":"devices","devices":[{{"device_id":"d1","name":"Synthetic phone","kind":"mobile","scopes":["observe"],"created_at_ms":1}}],"can_change":false,"this_device":"d1"}}}}"#
            )),
            &cx(None),
        );
        assert!(matches!(&client.devices, Read::Ready((d, false)) if d.len() == 1));
        assert_eq!(client.this_device.as_deref(), Some("d1"));
    }

    #[test]
    fn done_answers_the_take_over_card() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.update(
            frame(r#"{"type":"event","seq":3,"at_ms":1,"session_id":"app:s1","event":{"type":"approval_requested","approval":{"id":"a-1","session_id":"app:s1","kind":"handoff","risk":"low","summary":"Sign in, then press Done.","card":{"action":{"kind":"take_over","surface_id":"srf_1","what":"Sign in"}},"options":["approve_once","deny"],"requested_at_ms":1}}}"#),
            &cx(None),
        );
        assert!(client.handoff_for("srf_1").is_some());
        client.finish_handoff("srf_1", true);
        let (_, command) = surface_command(&mut client);
        assert_eq!(
            command,
            Command::ResolveApproval {
                approval_id: "a-1".into(),
                decision: ApprovalDecision::ApproveOnce
            }
        );
    }

    #[test]
    fn dynamic_elicitation_card_resolves_by_choice_id_and_skips_legacy_single_keys() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.update(
            frame(
                r#"{"type":"event","seq":4,"at_ms":1,"session_id":"app:s1","event":{"type":"approval_requested","approval":{"id":"e-1","session_id":"app:s1","kind":"elicitation","risk":"medium","summary":"Send Gmail message","options":["deny"],"choices":[{"id":"ALLOW_ONCE","label":"Allow once"},{"id":"ALLOW_RESOURCE_ALWAYS","label":"Always allow resource"},{"id":"DENY_ONCE","label":"Deny"}],"body_markdown":"**To:** alice@example.com","requested_at_ms":1}}}"#,
            ),
            &cx(None),
        );
        let approvals = client.approvals();
        assert_eq!(approvals.len(), 1);
        assert_eq!(approvals[0].choices.len(), 3);
        assert_eq!(
            approvals[0].body_markdown.as_deref(),
            Some("**To:** alice@example.com")
        );
        // Single-key shortcuts do not trigger on dynamic multi-choice cards.
        assert!(client.key_approval("app:s1", "").is_none());
        assert!(client.key_answer("app:s1", "", "1").is_none());

        client.resolve_elicitation("e-1", "ALLOW_RESOURCE_ALWAYS");
        let sent = client
            .take_outgoing()
            .into_iter()
            .rfind(|(_, c)| matches!(c, Command::ResolveElicitation { .. }))
            .expect("resolve_elicitation command");
        assert_eq!(
            sent.1,
            Command::ResolveElicitation {
                approval_id: "e-1".into(),
                choice_id: "ALLOW_RESOURCE_ALWAYS".into(),
            }
        );
    }

    fn settings_reads(client: &mut Client) -> Vec<String> {
        client
            .take_outgoing()
            .into_iter()
            .filter(|(_, c)| matches!(c, Command::GetSettings))
            .map(|(id, _)| id)
            .collect()
    }

    fn settings_ack(id: &str) -> Update {
        frame(&format!(
            r#"{{"type":"ack","request_id":"{id}","result":{{"type":"settings","settings":{{"config_path":"/home/synthetic/config.toml","database_path":"","groups":[]}}}}}}"#
        ))
    }

    #[test]
    fn leaving_the_chat_step_opens_the_greeting_on_first_run_only() {
        let created = |id: &str| {
            frame(&format!(
                r#"{{"type":"event","seq":1,"at_ms":5,"session_id":"{id}","event":{{"type":"session_created","session":{{"id":"{id}","channel":"app","title":"Welcome","writable":true}}}}}}"#
            ))
        };
        // First run: the next conversation is the greeting.
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.setup_step(SetupAction::SkipChannel);
        let effects = client.update(created("app:welcome"), &cx(None));
        assert!(
            effects
                .iter()
                .any(|e| matches!(e, Effect::OpenGreeting(id) if id == "app:welcome"))
        );
        // Later, from Settings: none is opened.
        client.setup_step_later(SetupAction::SkipChannel);
        let effects = client.update(created("app:synthetic-9"), &cx(None));
        assert!(!effects.iter().any(|e| matches!(e, Effect::OpenGreeting(_))));
    }

    /// A sign-in's start answer is said by the device that started it: a
    /// daemon that speaks 1.60 sends it to no other device.
    #[test]
    fn a_sign_in_start_answer_is_said_by_the_device_that_started_it() {
        for (minor, said) in [(59, false), (60, true)] {
            let mut client = Client {
                daemon_version: Some(aidaemon_client_protocol::ProtocolVersion { major: 1, minor }),
                ..Client::default()
            };
            client.change_settings(SettingsChange::SignIn { paste: false });
            let (id, _) = client.take_outgoing().pop().unwrap();
            let effects = client.update(
                frame(&format!(
                    r#"{{"type":"ack","request_id":"{id}","result":{{"type":"settings_changed","outcome":{{"kind":"done","message":"Finish signing in in the browser."}}}}}}"#
                )),
                &cx(None),
            );
            assert_eq!(
                effects.iter().any(
                    |e| matches!(e, Effect::Say(m) if m == "Finish signing in in the browser.")
                ),
                said,
                "1.{minor}: {effects:?}"
            );
        }
    }

    #[test]
    fn checking_for_and_installing_an_update_are_settings_changes() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.take_outgoing();
        client.check_for_update();
        client.install_update();
        let sent: Vec<Command> = client
            .take_outgoing()
            .into_iter()
            .map(|(_, command)| command)
            .collect();
        assert_eq!(
            sent,
            vec![
                Command::ChangeSettings {
                    change: SettingsChange::CheckForUpdate
                },
                Command::ChangeSettings {
                    change: SettingsChange::InstallUpdate
                },
            ]
        );
    }

    #[test]
    fn checking_agents_again_is_one_settings_change() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.take_outgoing();
        client.check_agents();
        let mut sent = client.take_outgoing();
        assert_eq!(sent.len(), 1);
        let (id, command) = sent.pop().unwrap();
        assert_eq!(
            command,
            Command::ChangeSettings {
                change: SettingsChange::CheckAgents
            }
        );
        assert!(client.settings_busy());
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{id}","result":{{"type":"settings_changed","outcome":{{"kind":"done","message":"Checked the coding agents"}}}}}}"#
            )),
            &cx(None),
        );
        assert!(!client.settings_busy());
    }

    #[test]
    fn google_workspace_connect_sends_only_to_daemons_that_support_it() {
        let mut old = Client {
            daemon_version: Some(aidaemon_client_protocol::ProtocolVersion {
                major: 1,
                minor: 85,
            }),
            ..Client::default()
        };
        assert!(!old.can_connect_google_workspace());
        old.connect_google_workspace(
            "google:personal",
            vec!["readonly".into()],
            Some("synthetic-id".into()),
            Some("synthetic-secret".into()),
        );
        old.cancel_google_workspace_sign_in();
        old.disconnect_google_workspace("google:personal");
        assert!(old.take_outgoing().is_empty());

        let mut current = Client {
            daemon_version: Some(aidaemon_client_protocol::ProtocolVersion {
                major: 1,
                minor: 86,
            }),
            ..Client::default()
        };
        assert!(current.can_connect_google_workspace());
        current.connect_google_workspace(
            " google:personal ",
            vec!["readonly".into(), "gmail_write".into()],
            Some(" synthetic-id ".into()),
            Some(" synthetic-secret ".into()),
        );
        let (_, cmd) = current.take_outgoing().pop().unwrap();
        assert_eq!(
            cmd,
            Command::ChangeSettings {
                change: SettingsChange::ConnectGoogleWorkspace {
                    profile: "google:personal".into(),
                    scopes: vec!["readonly".into(), "gmail_write".into()],
                    client_id: Some("synthetic-id".into()),
                    client_secret: Some(SecretText("synthetic-secret".into())),
                }
            }
        );

        current.cancel_google_workspace_sign_in();
        let (_, cancel_cmd) = current.take_outgoing().pop().unwrap();
        assert_eq!(
            cancel_cmd,
            Command::ChangeSettings {
                change: SettingsChange::CancelGoogleWorkspaceSignIn,
            }
        );

        // 1.86 cannot finish from a pasted address; 1.88 can.
        assert!(!current.can_finish_google_sign_in_from_address());
        current.finish_google_workspace_sign_in("http://localhost:8080/oauth/callback?state=s1");
        assert!(current.take_outgoing().is_empty());
        let mut pasting = Client {
            daemon_version: Some(aidaemon_client_protocol::ProtocolVersion {
                major: 1,
                minor: 88,
            }),
            ..Client::default()
        };
        pasting.finish_google_workspace_sign_in("   ");
        assert!(pasting.take_outgoing().is_empty());
        pasting.finish_google_workspace_sign_in(
            " http://localhost:8080/oauth/callback?state=s1&code=c1 ",
        );
        let (_, finish_cmd) = pasting.take_outgoing().pop().unwrap();
        assert_eq!(
            finish_cmd,
            Command::ChangeSettings {
                change: SettingsChange::FinishGoogleWorkspaceSignIn {
                    address: SecretText(
                        "http://localhost:8080/oauth/callback?state=s1&code=c1".into()
                    ),
                },
            }
        );

        current.disconnect_google_workspace("google:personal");
        let (_, disconnect_cmd) = current.take_outgoing().pop().unwrap();
        assert_eq!(
            disconnect_cmd,
            Command::ChangeSettings {
                change: SettingsChange::DisconnectGoogleWorkspace {
                    profile: "google:personal".into(),
                },
            }
        );
    }

    #[test]
    fn an_agent_effort_is_sent_only_for_a_level_its_model_lists() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.take_outgoing();
        client.refresh_settings();
        let read = settings_reads(&mut client);
        let efforts =
            r#"[{"id":"low","name":"Low"},{"id":"high","name":"High"},{"id":"max","name":"Max"}]"#;
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{}","result":{{"type":"settings","settings":{{"config_path":"/home/synthetic/config.toml","database_path":"","groups":[],"coding_agents":[{{"name":"claude","program":"Claude Code","modes":["checked"],"takes_model":true,"default_model":"synthetic-large","effort":"high","models":[{{"id":"synthetic-large","name":"Large","efforts":{efforts},"default_effort":"high"}},{{"id":"synthetic-small","name":"Small"}}]}},{{"name":"plain","program":"Acme Coder","modes":["checked"]}}]}}}}}}"#,
                read[0]
            )),
            &cx(None),
        );
        // The level it has; one its model doesn't list; an unknown agent;
        // one that takes no model.
        client.set_agent_effort("claude", Some(" high ".into()));
        client.set_agent_effort("claude", Some("medium".into()));
        client.set_agent_effort("synthetic-missing", Some("low".into()));
        client.set_agent_effort("plain", Some("low".into()));
        assert!(client.take_outgoing().is_empty());
        client.set_agent_effort("claude", Some(" max ".into()));
        client.set_agent_effort("claude", Some("  ".into()));
        let sent = client.take_outgoing();
        assert_eq!(sent.len(), 2);
        assert_eq!(
            sent[0].1,
            Command::ChangeSettings {
                change: SettingsChange::SetAgentEffort {
                    agent: "claude".into(),
                    effort: Some("max".into()),
                }
            }
        );
        // Blank is its model's own default.
        assert_eq!(
            sent[1].1,
            Command::ChangeSettings {
                change: SettingsChange::SetAgentEffort {
                    agent: "claude".into(),
                    effort: None,
                }
            }
        );
    }

    #[test]
    fn an_agents_levels_follow_the_model_it_runs() {
        let effort = |id: &str| aidaemon_client_protocol::AgentEffortOption {
            id: id.into(),
            name: id.into(),
        };
        let mut agent: CodingAgent = serde_json::from_str(
            r#"{"name":"codex","program":"Codex","modes":["checked"],"takes_model":true}"#,
        )
        .unwrap();
        // It lists no models: none runs, no level.
        agent.effort = Some("high".into());
        assert!(agent_runs_model(&agent).is_none());
        assert_eq!(agent_effort_in_effect(&agent), None);
        agent.models = vec![
            AgentModelOption {
                id: "synthetic-large".into(),
                name: "Large".into(),
                efforts: vec![effort("low"), effort("high")],
                default_effort: Some("low".into()),
            },
            AgentModelOption {
                id: "synthetic-small".into(),
                name: "Small".into(),
                efforts: Vec::new(),
                default_effort: None,
            },
        ];
        // No model chosen: its default, when it said which.
        assert!(agent_runs_model(&agent).is_none());
        agent.default_model = Some("synthetic-large".into());
        assert_eq!(agent_runs_model(&agent).unwrap().id, "synthetic-large");
        assert_eq!(agent_effort_in_effect(&agent), Some("high"));
        // The chosen model wins; one that takes no level runs at its own.
        agent.model = Some("synthetic-small".into());
        assert_eq!(agent_runs_model(&agent).unwrap().id, "synthetic-small");
        assert_eq!(agent_effort_in_effect(&agent), None);
        // A model it no longer lists: none to look up.
        agent.model = Some("synthetic-gone".into());
        assert!(agent_runs_model(&agent).is_none());
    }

    #[test]
    fn an_agent_sign_in_is_sent_only_when_offered_and_changed() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.take_outgoing();
        client.refresh_settings();
        let read = settings_reads(&mut client);
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{}","result":{{"type":"settings","settings":{{"config_path":"/home/synthetic/config.toml","database_path":"","groups":[],"coding_agents":[{{"name":"agy","program":"Antigravity CLI","modes":["every_command"],"sign_ins":["gemini_api_key"],"sign_in_note":{{"text":"Use a key.","link":"https://example.com/faq"}}}},{{"name":"claude","program":"Claude Code","modes":["checked"]}}]}}}}}}"#,
                read[0]
            )),
            &cx(None),
        );
        // Its own sign-in it has; a way one doesn't offer; a blank key.
        client.set_agent_sign_in("agy", AgentSignIn::Own, None);
        client.set_agent_sign_in("agy", AgentSignIn::Own, Some("  ".into()));
        client.set_agent_sign_in("claude", AgentSignIn::GeminiApiKey, Some("k".into()));
        assert!(client.take_outgoing().is_empty());
        client.set_agent_sign_in(
            "agy",
            AgentSignIn::GeminiApiKey,
            Some(" synthetic-key ".into()),
        );
        let sent = client.take_outgoing();
        assert_eq!(sent.len(), 1);
        assert_eq!(
            sent[0].1,
            Command::ChangeSettings {
                change: SettingsChange::SetAgentSignIn {
                    agent: "agy".into(),
                    sign_in: AgentSignIn::GeminiApiKey,
                    key: Some(SecretText("synthetic-key".into())),
                }
            }
        );
    }

    #[test]
    fn an_agent_mode_change_is_sent_once_and_full_access_waits_for_approval() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.take_outgoing();
        client.refresh_settings();
        let read = settings_reads(&mut client);
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{}","result":{{"type":"settings","settings":{{"config_path":"/home/synthetic/config.toml","database_path":"","groups":[],"coding_agents":[{{"name":"claude","program":"Claude Code","mode":"checked","modes":["checked","every_command","full_access"]}},{{"name":"synthetic-agent","program":"Acme Coder","modes":["full_access"],"note":"Acme Coder cannot be checked."}}]}}}}}}"#,
                read[0]
            )),
            &cx(None),
        );
        let Read::Ready(settings) = &client.settings else {
            panic!("settings not ready");
        };
        assert_eq!(settings.coding_agents.len(), 2);
        assert_eq!(settings.coding_agents[1].mode, None);
        // The mode it has, or one it does not offer: nothing sent.
        client.set_agent_mode("claude", AgentMode::Checked);
        client.set_agent_mode("synthetic-agent", AgentMode::Checked);
        assert!(client.take_outgoing().is_empty());
        // Full access: sent, and the daemon asks for approval first.
        client.set_agent_mode("claude", AgentMode::FullAccess);
        let mut sent = client.take_outgoing();
        assert_eq!(sent.len(), 1);
        let (id, command) = sent.pop().unwrap();
        assert_eq!(
            command,
            Command::ChangeSettings {
                change: SettingsChange::SetAgentMode {
                    agent: "claude".into(),
                    mode: AgentMode::FullAccess
                }
            }
        );
        assert!(client.settings_busy());
        let effects = client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{id}","result":{{"type":"settings_changed","outcome":{{"kind":"awaiting_approval","approval_id":"ap-1"}}}}}}"#
            )),
            &cx(None),
        );
        assert!(!client.settings_busy());
        assert!(
            effects
                .iter()
                .any(|e| matches!(e, Effect::Say(s) if s == "Waiting for your approval"))
        );
    }

    #[test]
    fn settings_asked_for_meanwhile_or_lost_to_a_restart_are_read_again() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.take_outgoing();
        client.refresh_settings();
        let first = settings_reads(&mut client);
        assert_eq!(first.len(), 1);
        // A change lands while the read is out: one more read after it.
        client.refresh_settings();
        client.refresh_settings();
        assert!(settings_reads(&mut client).is_empty());
        client.update(settings_ack(&first[0]), &cx(None));
        assert!(client.settings.is_ready());
        let again = settings_reads(&mut client);
        assert_eq!(again.len(), 1);
        // The daemon restarts with that read unanswered: the reconnect reads
        // afresh, and later changes are not stuck behind the lost read.
        client.update(
            Update::Disconnected(crate::machine::Disconnect {
                kind: crate::machine::DropKind::DaemonNotRunning,
                reason: "restarting".into(),
                retry_in: std::time::Duration::from_millis(10),
            }),
            &cx(None),
        );
        client.update(Update::Connected, &cx(None));
        let fresh = settings_reads(&mut client);
        assert_eq!(fresh.len(), 1);
        assert_ne!(fresh[0], again[0]);
        client.update(settings_ack(&fresh[0]), &cx(None));
        client.refresh_settings();
        assert_eq!(settings_reads(&mut client).len(), 1);
    }

    #[test]
    fn a_marked_up_picture_names_the_picture_it_was_drawn_over() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.take_outgoing();
        client
            .attach_marked_up(
                DraftKey::Conversation(None),
                "shot-marked.jpg".into(),
                "image/jpeg".into(),
                b"jpeg",
                "0123456789abcdef01234567".into(),
            )
            .unwrap();
        let (_, sent) = client.take_outgoing().pop().unwrap();
        assert!(matches!(
            sent,
            Command::UploadFile { marked_from: Some(ref id), .. } if id == "0123456789abcdef01234567"
        ));
        assert_eq!(
            client.draft_files[0].marked_from.as_deref(),
            Some("0123456789abcdef01234567")
        );
        // A plain attachment names none.
        client
            .attach_file(
                DraftKey::Conversation(None),
                "notes.txt".into(),
                "text/plain".into(),
                b"hi",
            )
            .unwrap();
        let (_, sent) = client.take_outgoing().pop().unwrap();
        assert!(matches!(
            sent,
            Command::UploadFile {
                marked_from: None,
                ..
            }
        ));
    }

    #[test]
    fn a_deleted_project_leaves_its_conversations_in_none() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.take_outgoing();
        client.update(
            frame(r#"{"type":"event","seq":1,"at_ms":1,"event":{"type":"project_updated","project":{"id":"project-acme","name":"Acme site"}}}"#),
            &cx(None),
        );
        client.update(
            frame(r#"{"type":"event","seq":2,"at_ms":1,"session_id":"app:6c1f","event":{"type":"session_created","session":{"id":"app:6c1f","channel":"app","title":"Fix the footer","last_activity_ms":1,"writable":true,"project_id":"project-acme"}}}"#),
            &cx(None),
        );
        assert_eq!(
            client.session_project("app:6c1f").as_deref(),
            Some("project-acme")
        );
        client.delete_project("project-acme");
        let (id, sent) = client.take_outgoing().pop().unwrap();
        assert!(matches!(sent, Command::DeleteProject { .. }));
        client.update(
            frame(r#"{"type":"event","seq":3,"at_ms":1,"event":{"type":"project_deleted","project_id":"project-acme"}}"#),
            &cx(None),
        );
        let said = client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{id}","result":{{"type":"projects","projects":[]}}}}"#
            )),
            &cx(None),
        );
        assert!(client.projects().is_empty());
        assert_eq!(client.session_project("app:6c1f"), None);
        assert!(
            said.contains(&Effect::Say("Deleted Acme site".to_owned())),
            "{said:?}"
        );
    }

    #[test]
    fn a_missing_project_folder_is_offered_to_be_made() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.take_outgoing();
        assert!(client.save_project(None, "Acme site", "~/projects/acme-site", false));
        let (id, sent) = client.take_outgoing().pop().unwrap();
        assert!(matches!(
            sent,
            Command::CreateProject {
                create_folder: false,
                ..
            }
        ));
        client.update(
            frame(&format!(
                r#"{{"type":"error","request_id":"{id}","error":{{"code":"folder_missing","message":"There is no folder at /home/synthetic/projects/acme-site on this computer","retryable":false}}}}"#
            )),
            &cx(None),
        );
        assert_eq!(
            client.project_missing_folder.as_deref(),
            Some("~/projects/acme-site")
        );
        // Confirmed: the same save asks the daemon to make it.
        assert!(client.save_project(None, "Acme site", "~/projects/acme-site", true));
        let (id, sent) = client.take_outgoing().pop().unwrap();
        assert!(matches!(
            sent,
            Command::CreateProject {
                create_folder: true,
                ..
            }
        ));
        // Any other refusal offers nothing.
        client.update(
            frame(&format!(
                r#"{{"type":"error","request_id":"{id}","error":{{"code":"invalid","message":"There is already a project called Acme site","retryable":false}}}}"#
            )),
            &cx(None),
        );
        assert!(client.project_missing_folder.is_none());
        assert!(client.project_error.is_some());
    }

    #[test]
    fn connecting_asks_for_the_lists_and_reads_answer_by_request_id() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        let sent: Vec<String> = client
            .take_outgoing()
            .into_iter()
            .map(|(_, c)| {
                serde_json::to_value(c).unwrap()["type"]
                    .as_str()
                    .unwrap()
                    .to_owned()
            })
            .collect();
        assert_eq!(
            sent,
            [
                "list_sessions",
                "list_commands",
                "list_projects",
                "get_system",
                "list_automations"
            ]
        );
        client.refresh_memories();
        let (id, _) = client.take_outgoing().pop().unwrap();
        assert_eq!(client.memories, Read::Loading);
        // Someone else's answer is not this read's.
        client.update(
            frame(
                r#"{"type":"ack","request_id":"other","result":{"type":"memories","memories":[]}}"#,
            ),
            &cx(None),
        );
        assert_eq!(client.memories, Read::Loading);
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{id}","result":{{"type":"memories","memories":[]}}}}"#
            )),
            &cx(None),
        );
        assert_eq!(client.memories, Read::Ready(MemoriesState::default()));
    }

    #[test]
    fn a_streamed_word_touches_only_its_turns_text() {
        for selected in [Some("app:a"), Some("app:b"), None] {
            let here = cx(selected);
            let mut client = Client::new();
            for json in [
                r#"{"type":"event","seq":1,"at_ms":1,"session_id":"app:a","event":{"type":"user_message","session_id":"app:a","text":"hi","origin":"app"}}"#,
                r#"{"type":"event","seq":2,"at_ms":2,"session_id":"app:a","event":{"type":"turn_started","turn_id":"t1","session_id":"app:a","origin":"app"}}"#,
                r#"{"type":"event","at_ms":3,"session_id":"app:a","event":{"type":"turn_status","turn_id":"t1","status":{"kind":"tool_started","name":"read_file","summary":"a.rs"}}}"#,
            ] {
                client.update(frame(json), &here);
            }
            let word = frame(
                r#"{"type":"event","at_ms":4,"session_id":"app:a","event":{"type":"turn_delta","turn_id":"t1","text":"Hello"}}"#,
            );
            assert_eq!(client.touches(&word), Touched::Streamed("app:a".into()));
            let before = format!("{client:?}");
            assert!(client.update(word, &here).is_empty());
            let live = client
                .state
                .sessions
                .get_mut("app:a")
                .and_then(|v| v.live.as_mut())
                .unwrap();
            assert_eq!(live.streamed, "Hello");
            // Nothing else changed: with the word taken back, the client is
            // as it was.
            live.streamed.clear();
            assert_eq!(format!("{client:?}"), before, "selected: {selected:?}");
        }
        // Anything else may change more: a status, a word for a turn not
        // running here, a word with a seq.
        let client = Client::new();
        for json in [
            r#"{"type":"event","at_ms":3,"session_id":"app:a","event":{"type":"turn_status","turn_id":"t1","status":{"kind":"thinking"}}}"#,
            r#"{"type":"event","at_ms":4,"session_id":"app:a","event":{"type":"turn_delta","turn_id":"t9","text":"Hello"}}"#,
            r#"{"type":"event","seq":9,"at_ms":4,"session_id":"app:a","event":{"type":"turn_delta","turn_id":"t1","text":"Hello"}}"#,
        ] {
            assert_eq!(client.touches(&frame(json)), Touched::Any);
        }
    }

    #[test]
    fn a_tools_output_touches_only_its_turns_status_and_activity() {
        for selected in [Some("app:a"), Some("app:b"), None] {
            let here = cx(selected);
            let mut client = Client::new();
            for json in [
                r#"{"type":"event","seq":2,"at_ms":2,"session_id":"app:a","event":{"type":"turn_started","turn_id":"t1","session_id":"app:a","origin":"app"}}"#,
                r#"{"type":"event","at_ms":3,"session_id":"app:a","event":{"type":"turn_status","turn_id":"t1","status":{"kind":"tool_started","name":"terminal","summary":"cargo test"}}}"#,
                r#"{"type":"event","at_ms":4,"session_id":"app:a","event":{"type":"turn_delta","turn_id":"t1","text":"Running"}}"#,
            ] {
                client.update(frame(json), &here);
            }
            let output = frame(
                r#"{"type":"event","at_ms":5,"session_id":"app:a","event":{"type":"turn_status","turn_id":"t1","status":{"kind":"tool_progress","name":"terminal","chunk":"test a ... ok\n"}}}"#,
            );
            assert_eq!(client.touches(&output), Touched::Turn("app:a".into()));
            // The client with the turn's status and activity set aside.
            let rest = |c: &Client| {
                let mut c = c.clone();
                c.turns.clear();
                c.next_activity = 0;
                if let Some(live) = c
                    .state
                    .sessions
                    .get_mut("app:a")
                    .and_then(|v| v.live.as_mut())
                {
                    live.status = None;
                }
                format!("{c:?}")
            };
            let before = rest(&client);
            assert!(client.update(output, &here).is_empty());
            assert_eq!(rest(&client), before, "selected: {selected:?}");
            let status = client.state.sessions["app:a"]
                .live
                .as_ref()
                .unwrap()
                .status
                .clone();
            assert_eq!(status.as_deref(), Some("terminal: test a ... ok"));
        }
    }

    #[test]
    fn a_reply_elsewhere_is_unread_and_a_first_file_write_shows_the_changes() {
        let mut client = Client::new();
        let here = cx(Some("app:a"));
        client.update(
            frame(r#"{"type":"event","seq":1,"at_ms":1,"session_id":"app:b","event":{"type":"assistant_message","session_id":"app:b","text":"hi"}}"#),
            &here,
        );
        assert!(client.unread.contains("app:b"));
        client.update(
            frame(r#"{"type":"event","seq":2,"at_ms":2,"session_id":"app:a","event":{"type":"turn_started","turn_id":"t1","session_id":"app:a","origin":"app"}}"#),
            &here,
        );
        let effects = client.update(
            frame(r#"{"type":"event","at_ms":3,"session_id":"app:a","event":{"type":"turn_status","turn_id":"t1","status":{"kind":"tool_completed","name":"write_file","summary":"a.rs"}}}"#),
            &here,
        );
        // A chat that wrote a file stays a chat: no Changes to open, though
        // they are read.
        assert!(effects.is_empty(), "{effects:?}");
        assert!(!client.is_coding("app:a"));
        assert_eq!(client.changes, Read::Loading);
        let log = client.latest_turn("app:a").unwrap();
        assert_eq!(log.items.len(), 1);
        assert_eq!(log.items[0].kind, ActivityKind::ToolDone);
    }

    /// A Code conversation is one in a project's folder (typed, from its
    /// project), whoever works there; its first file write opens Changes.
    #[test]
    fn a_conversation_in_a_projects_folder_is_code_and_shows_its_changes() {
        let mut client = Client::new();
        let here = cx(Some("app:code"));
        client.update(Update::Connected, &here);
        client.update(
            frame(r#"{"type":"event","seq":1,"at_ms":1,"event":{"type":"project_updated","project":{"id":"project-acme","name":"Acme site","path":"/synthetic/acme"}}}"#),
            &here,
        );
        client.update(
            frame(r#"{"type":"event","seq":2,"at_ms":1,"event":{"type":"project_updated","project":{"id":"project-notes","name":"Notes"}}}"#),
            &here,
        );
        client.update(
            frame(r#"{"type":"event","seq":3,"at_ms":1,"session_id":"app:code","event":{"type":"session_created","session":{"id":"app:code","channel":"app","title":"Fix the footer","last_activity_ms":1,"writable":true,"project_id":"project-acme"}}}"#),
            &here,
        );
        client.update(
            frame(r#"{"type":"event","seq":4,"at_ms":1,"session_id":"app:notes","event":{"type":"session_created","session":{"id":"app:notes","channel":"app","title":"Plan the trip","last_activity_ms":1,"writable":true,"project_id":"project-notes"}}}"#),
            &here,
        );
        assert!(client.is_coding("app:code"));
        // A project with no folder holds chats.
        assert!(!client.is_coding("app:notes"));
        client.update(
            frame(r#"{"type":"event","seq":5,"at_ms":2,"session_id":"app:code","event":{"type":"turn_started","turn_id":"t1","session_id":"app:code","origin":"app"}}"#),
            &here,
        );
        let effects = client.update(
            frame(r#"{"type":"event","seq":6,"at_ms":3,"session_id":"app:code","event":{"type":"turn_status","turn_id":"t1","status":{"kind":"tool_completed","name":"write_file","summary":"a.rs"}}}"#),
            &here,
        );
        assert_eq!(effects, [Effect::OpenChanges("app:code".into())]);
    }

    #[test]
    fn only_runs_with_something_to_read_after_the_last_look_are_news() {
        use aidaemon_client_protocol::{AutomationRun, RunOutcome};
        let run = |finished: u64, outcome, summary: Option<&str>| AutomationRun {
            started_ms: finished - 10,
            finished_ms: Some(finished),
            outcome,
            summary: summary.map(str::to_owned),
        };
        assert!(run_is_news(
            &run(200, RunOutcome::Done, Some("2 open PRs.")),
            100
        ));
        assert!(run_is_news(&run(200, RunOutcome::Failed, None), 100));
        assert!(!run_is_news(&run(200, RunOutcome::Done, None), 100));
        assert!(!run_is_news(&run(90, RunOutcome::Failed, None), 100));
        // A run that was due and never ran is news, though not a failure.
        assert!(run_is_news(&run(200, RunOutcome::Missed, None), 100));
        assert!(!run_is_news(&run(90, RunOutcome::Missed, None), 100));
        assert!(!run_is_news(&run(200, RunOutcome::Interrupted, None), 100));
    }

    /// A missed run arrives in an automation's runs as its own outcome,
    /// newest first, and counts as news since the last look.
    #[test]
    fn a_missed_run_is_kept_in_the_automations_and_is_news() {
        use aidaemon_client_protocol::RunOutcome;
        let mut client = Client::new();
        client.refresh_automations();
        let (id, _) = client.take_outgoing().pop().unwrap();
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{id}","result":{{"type":"automations","automations":[{{"id":"goal-1","kind":"scheduled","name":"Inbox digest","what":"Summarize the synthetic inbox","how_often":"Every day at 9:00 AM ET","status":"active","recent_runs":[{{"started_ms":300,"finished_ms":400,"outcome":"missed","summary":"The daemon wasn't running when this was due."}},{{"started_ms":100,"finished_ms":120,"outcome":"done"}}]}}]}}}}"#
            )),
            &cx(None),
        );
        let all = client.automations.ready().unwrap();
        assert_eq!(all[0].recent_runs[0].outcome, RunOutcome::Missed);
        assert_eq!(all[0].recent_runs[1].outcome, RunOutcome::Done);
        assert_eq!(client.automation_news(200), 1);
    }

    /// A press is never dropped behind a list read: the change goes out,
    /// supersedes the read (whose late answer is dropped), and a second
    /// change waits for the first. A reconnect frees a slot a restart left.
    #[test]
    fn an_automation_change_supersedes_a_read_and_a_reconnect_frees_the_slot() {
        let list = |id: &str, status: &str| {
            frame(&format!(
                r#"{{"type":"ack","request_id":"{id}","result":{{"type":"automations","automations":[{{"id":"goal-1","kind":"scheduled","name":"Inbox digest","what":"Summarize the synthetic inbox","how_often":"Every day at 9:00 AM ET","status":"{status}","recent_runs":[]}}]}}}}"#
            ))
        };
        let mut client = Client::new();
        client.refresh_automations();
        let (first, _) = client.take_outgoing().pop().unwrap();
        client.update(list(&first, "active"), &cx(None));
        // A read again (the page reopened), and a press while it is out.
        client.refresh_automations();
        let (read, _) = client.take_outgoing().pop().unwrap();
        client.change_automation("goal-1", AutomationChange::Pause);
        let (change, sent) = client.take_outgoing().pop().unwrap();
        assert!(matches!(sent, Command::ChangeAutomation { .. }));
        // Another press waits for the first change.
        client.change_automation("goal-1", AutomationChange::Resume);
        assert!(client.take_outgoing().is_empty());
        // The superseded read's answer is dropped; the change's is kept.
        client.update(list(&read, "active"), &cx(None));
        assert_eq!(client.automation_busy.as_deref(), Some("goal-1"));
        client.update(list(&change, "paused"), &cx(None));
        assert!(client.automation_busy.is_none());
        assert_eq!(client.automations.ready().unwrap()[0].status, "paused");
        // A read a daemon restart never answers does not hold the page.
        client.refresh_automations();
        client.refresh_system();
        client.take_outgoing();
        client.pages_read_on_open = true;
        client.update(Update::Connected, &cx(None));
        client.take_outgoing();
        client.refresh_automations();
        client.refresh_system();
        let sent: Vec<Command> = client.take_outgoing().into_iter().map(|(_, c)| c).collect();
        assert!(sent.iter().any(|c| matches!(c, Command::ListAutomations)));
        assert!(sent.iter().any(|c| matches!(c, Command::GetSystem)));
    }

    #[test]
    fn a_mid_run_send_is_listed_until_the_daemons_list_shows_it() {
        let mut client = Client::new();
        let here = cx(Some("app:a"));
        client
            .submit(Some("app:a"), "also this", Some(MidRun::Steer), None)
            .unwrap();
        let (id, _) = client.take_outgoing().pop().unwrap();
        // Listed at once, as sending: nothing to edit at the daemon yet.
        let listed = client.queued_for("app:a");
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].text, "also this");
        assert!(!listed[0].after);
        assert!(is_sending_queued(listed[0].id));
        client.edit_queued("app:a", listed[0].id, None);
        client.send_queued_now("app:a", listed[0].id);
        assert!(client.take_outgoing().is_empty());

        // Accepted: still listed until the list read on the ack comes.
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{id}","result":{{"type":"message_accepted","session_id":"app:a"}}}}"#
            )),
            &here,
        );
        let (_, list) = client.take_outgoing().pop().unwrap();
        assert!(matches!(list, Command::ListQueued { .. }));
        assert_eq!(client.queued_for("app:a").len(), 1);
        client.update(
            frame(r#"{"type":"ack","request_id":"q","result":{"type":"queued","session_id":"app:a","messages":[{"id":7,"text":"also this","queued_at_ms":5}]}}"#),
            &here,
        );
        let listed = client.queued_for("app:a");
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].id, 7);
    }

    #[test]
    fn a_mid_run_send_read_already_or_refused_stops_being_listed() {
        let mut client = Client::new();
        let here = cx(Some("app:a"));
        client
            .submit(Some("app:a"), "read at once", Some(MidRun::Steer), None)
            .unwrap();
        let (read, _) = client.take_outgoing().pop().unwrap();
        client
            .submit(Some("app:a"), "refused", Some(MidRun::Queue), None)
            .unwrap();
        let (refused, _) = client.take_outgoing().pop().unwrap();
        assert_eq!(client.queued_for("app:a").len(), 2);
        assert!(client.queued_for("app:a")[1].after);

        client.update(
            frame(&format!(
                r#"{{"type":"error","request_id":"{refused}","error":{{"code":"invalid","message":"no","retryable":false}}}}"#
            )),
            &here,
        );
        assert_eq!(client.queued_for("app:a").len(), 1);

        // Accepted, and the running work read it before the list came: the
        // daemon's empty list is the truth.
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{read}","result":{{"type":"message_accepted","session_id":"app:a"}}}}"#
            )),
            &here,
        );
        client.update(
            frame(r#"{"type":"ack","request_id":"q","result":{"type":"queued","session_id":"app:a","messages":[]}}"#),
            &here,
        );
        assert!(client.queued_for("app:a").is_empty());
    }

    #[test]
    fn reading_a_conversation_reads_its_waiting_messages() {
        let mut client = Client::new();
        client.load_history("app:a");
        let sent = client.take_outgoing();
        assert!(sent.iter().any(|(_, c)| matches!(
            c,
            Command::ListQueued { session_id } if session_id == "app:a"
        )));
    }

    #[test]
    fn a_queued_message_reads_the_queue_and_a_revert_reads_the_changes() {
        let mut client = Client::new();
        let here = cx(Some("app:a"));
        client
            .submit(Some("app:a"), "after this", Some(MidRun::Queue), None)
            .unwrap();
        let (id, _) = client.take_outgoing().pop().unwrap();
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{id}","result":{{"type":"message_accepted","session_id":"app:a"}}}}"#
            )),
            &here,
        );
        let (_, list) = client.take_outgoing().pop().unwrap();
        assert!(matches!(list, Command::ListQueued { .. }));
        client.update(
            frame(r#"{"type":"ack","request_id":"q","result":{"type":"queued","session_id":"app:a","messages":[{"id":7,"text":"after this","queued_at_ms":5}]}}"#),
            &here,
        );
        assert_eq!(client.queued_for("app:a")[0].id, 7);

        client.revert_file("app:a", "/repo", "a.rs");
        let (id, _) = client.take_outgoing().pop().unwrap();
        let effects = client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{id}","result":{{"type":"changes","changes":{{"repos":[]}}}}}}"#
            )),
            &here,
        );
        assert_eq!(effects, [Effect::Say("Undid the changes to a.rs".into())]);
        assert!(client.changes.is_ready());
        assert!(!client.reverting());
    }

    #[test]
    fn a_message_for_the_running_work_reads_the_waiting_list_too() {
        let mut client = Client::new();
        let here = cx(Some("app:a"));
        client
            .submit(Some("app:a"), "read this now", Some(MidRun::Steer), None)
            .unwrap();
        let (id, _) = client.take_outgoing().pop().unwrap();
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{id}","result":{{"type":"message_accepted","session_id":"app:a"}}}}"#
            )),
            &here,
        );
        let (_, list) = client.take_outgoing().pop().unwrap();
        assert!(matches!(list, Command::ListQueued { .. }));
    }

    /// Live 2026-11-17: the running turn read "AID inspired." and showed it
    /// as the owner's message, while the waiting list kept it until the turn
    /// ended. The owner's message arriving reads the list afresh.
    #[test]
    fn a_message_the_running_turn_reads_leaves_the_waiting_list() {
        let mut client = Client::new();
        let here = cx(Some("app:a"));
        client.update(
            frame(r#"{"type":"ack","request_id":"q","result":{"type":"queued","session_id":"app:a","messages":[{"id":7,"text":"AID inspired.","queued_at_ms":5}]}}"#),
            &here,
        );
        client.take_outgoing();
        client.update(
            frame(r#"{"type":"event","seq":4,"at_ms":6,"session_id":"app:a","event":{"type":"user_message","session_id":"app:a","text":"AID inspired.","origin":"app"}}"#),
            &here,
        );
        let sent = client.take_outgoing();
        assert!(
            sent.iter().any(
                |(_, c)| matches!(c, Command::ListQueued { session_id } if session_id == "app:a")
            ),
            "{sent:?}"
        );
    }

    /// Live 2026-11-18: a stop's report became the app-wide notice and
    /// showed on every other conversation until dismissed. It is a note in
    /// the conversation that was stopped.
    #[test]
    fn stopping_a_live_turn_has_one_retryable_note_in_either_order() {
        for end_first in [true, false] {
            let mut c = Client::new();
            let here = cx(Some("app:a"));
            c.update(frame(r#"{"type":"event","seq":1,"at_ms":1,"session_id":"app:a","event":{"type":"turn_started","turn_id":"t","session_id":"app:a","origin":"app"}}"#), &here);
            c.stop("app:a");
            let (request_id, _) = c.take_outgoing().pop().unwrap();
            let ack = Update::Frame(ServerFrame::Ack {
                request_id,
                result: CommandResult::Stopped {
                    report: "Stopped work".into(),
                },
            });
            let end = frame(
                r#"{"type":"event","seq":2,"at_ms":2,"session_id":"app:a","event":{"type":"turn_completed","turn_id":"t","text":"","state":"cancelled"}}"#,
            );
            for f in if end_first { [end, ack] } else { [ack, end] } {
                c.update(f, &here);
            }
            assert!(c.can_retry("app:a"));
            assert_eq!(c.state.sessions["app:a"].lines.len(), 1);
        }
    }

    #[test]
    fn a_stop_report_is_a_note_in_the_stopped_conversation() {
        let mut client = Client::new();
        let here = cx(Some("app:a"));
        client.stop("app:a");
        let (id, _) = client.take_outgoing().pop().unwrap();
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{id}","result":{{"type":"stopped","report":"Stopped: working on your message"}}}}"#
            )),
            &here,
        );
        assert_eq!(client.state.notice, None);
        let lines = &client.state.sessions["app:a"].lines;
        assert!(
            matches!(lines.last(), Some(Line::Note { text, ended: None }) if text.contains("Stopped")),
            "{lines:?}"
        );
    }

    #[test]
    fn places_name_the_platform_and_bot() {
        assert_eq!(
            channel_name("telegram:coding_bot", ""),
            "Telegram · coding_bot"
        );
        assert_eq!(channel_name("", "app:x"), "App");
        assert_eq!(platform_of("", "aidaemon:slack:T1"), Source::Slack);
        assert_eq!(platform_name("synthetic_bot:7"), "Telegram");
    }

    /// A conversation open at start reads its history before the daemon
    /// says what it speaks: its board is read once it does (live
    /// 2026-12-03: after a reload a team's card had no posts).
    #[test]
    fn a_board_skipped_before_the_welcome_is_read_after_it() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.load_history("app:s1");
        let before: Vec<_> = client.take_outgoing();
        assert!(
            !before
                .iter()
                .any(|(_, c)| matches!(c, Command::GetBoard { .. })),
            "no board asked of a daemon not yet known"
        );
        client.update(welcome_may_connect(None), &cx(None));
        let after = client.take_outgoing();
        assert!(
            after.iter().any(
                |(_, c)| matches!(c, Command::GetBoard { session_id } if session_id == "app:s1")
            )
        );
    }

    fn no_model_welcome() -> Update {
        Update::Frame(ServerFrame::Welcome {
            version: aidaemon_client_protocol::ProtocolVersion::CURRENT,
            server_capabilities: Vec::new(),
            owner: Default::default(),
            latest_seq: 0,
            setup: None,
            model_connected: Some(false),
            may_connect_model: None,
        })
    }

    fn welcome_may_connect(may_connect_model: Option<bool>) -> Update {
        Update::Frame(ServerFrame::Welcome {
            version: aidaemon_client_protocol::ProtocolVersion::CURRENT,
            server_capabilities: Vec::new(),
            owner: Default::default(),
            latest_seq: 0,
            setup: None,
            model_connected: Some(false),
            may_connect_model,
        })
    }

    /// The welcome says whether this device may connect a model, before any
    /// press; an older daemon's says nothing and the device is let try.
    #[test]
    fn the_welcome_says_whether_this_device_may_connect_a_model() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.update(welcome_may_connect(Some(false)), &cx(None));
        assert!(client.model_setup_forbidden());

        // Its standing raised: the next socket's welcome says so.
        client.update(welcome_may_connect(Some(true)), &cx(None));
        assert!(!client.model_setup_forbidden());

        client.update(welcome_may_connect(Some(false)), &cx(None));
        client.update(welcome_may_connect(None), &cx(None));
        assert!(!client.model_setup_forbidden(), "an older daemon: unknown");
    }

    /// A device raised while connected is closed without a refusal: it
    /// reads as connected through the short drop, is never offered to pair
    /// again, and the next welcome lets it connect a model.
    #[test]
    fn a_raised_device_resumes_and_may_then_connect_a_model() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.update(welcome_may_connect(Some(false)), &cx(None));
        assert!(client.model_setup_forbidden());
        let mut machine = crate::machine::LinkMachine::new(
            crate::machine::ClientIdentity {
                kind: aidaemon_client_protocol::ClientKind::Desktop,
                name: "test".into(),
                version: None,
            },
            None,
            Vec::new(),
        );
        machine.opened(0);
        let dropped = machine.closed("the socket closed");
        client.update(Update::Disconnected(dropped), &cx(None));
        assert_eq!(client.connection.felt(1_000), Felt::Online);
        assert!(!client.connection.may_pair_again(1_000));
        client.update(Update::Connected, &cx(None));
        client.update(welcome_may_connect(Some(true)), &cx(None));
        assert!(!client.model_setup_forbidden());
    }

    /// A welcome that let the device try still gives way to a refused step.
    #[test]
    fn a_refused_step_still_forbids_after_a_welcome_that_allowed() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.update(welcome_may_connect(Some(true)), &cx(None));
        client.take_outgoing();
        client.model_setup_step(SetupAction::Detect);
        let (id, _) = client.take_outgoing().pop().unwrap();
        client.update(
            Update::Frame(ServerFrame::Error {
                request_id: Some(id),
                error: aidaemon_client_protocol::ProtocolError::new(
                    ErrorCode::Forbidden,
                    "Only a device that may answer every approval may connect a model",
                ),
            }),
            &cx(None),
        );
        assert!(client.model_setup_forbidden());
    }

    fn refused(id: &str) -> Update {
        Update::Frame(ServerFrame::Error {
            request_id: Some(id.into()),
            error: aidaemon_client_protocol::ProtocolError::new(
                ErrorCode::NoModel,
                "AIDaemon needs a model to answer here.",
            ),
        })
    }

    /// Files attached in one conversation's composer are sent only from
    /// it: another conversation opened meanwhile starts with its own (none
    /// here), and the first one's come back when it opens again.
    #[test]
    fn draft_files_stay_with_their_conversation() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(Some("app:synthetic-a")));
        client.draft_files.push(DraftFile {
            draft: DraftKey::Conversation(Some("app:synthetic-a".into())),
            number: 1,
            name: "plan.txt".into(),
            state: DraftFileState::Ready(
                serde_json::from_value(serde_json::json!({"id": "f1", "name": "plan.txt"}))
                    .unwrap(),
            ),
            marked_from: None,
        });
        assert!(
            client
                .ready_files(&DraftKey::Conversation(Some("app:synthetic-b".into())))
                .unwrap()
                .is_empty()
        );
        client.take_outgoing();
        assert_eq!(
            client.submit(Some("app:synthetic-b"), "hello", None, None),
            Ok(true)
        );
        let sent = format!("{:?}", client.take_outgoing());
        assert!(!sent.contains("plan.txt"), "{sent}");
        // Opening the first conversation again (an update with it on
        // screen) brings its files back.
        client.update(Update::Connected, &cx(Some("app:synthetic-a")));
        assert_eq!(client.draft_files.len(), 1);
        assert_eq!(client.draft_files[0].name, "plan.txt");
    }

    #[test]
    fn files_belong_to_the_composer_that_started_the_upload() {
        let mut c = Client::new();
        let a = DraftKey::Conversation(Some("app:a".into()));
        c.attach_file(a.clone(), "a.txt".into(), "text/plain".into(), b"a")
            .unwrap();
        let (upload, _) = c.take_outgoing().pop().unwrap();
        assert!(c.submit(Some("app:a"), "wait", None, None).is_err());
        assert_eq!(c.submit(Some("app:b"), "other", None, None), Ok(true));
        c.update(frame(&format!(r#"{{"type":"ack","request_id":"{upload}","result":{{"type":"uploaded","attachment":{{"id":"f","name":"a.txt"}}}}}}"#)),&cx(Some("app:b")));
        c.submit(Some("app:b"), "other again", None, None).unwrap();
        c.follow_up("app:a", "run", "another composer").unwrap();
        for (_, command) in c.take_outgoing() {
            assert!(
                matches!(command, Command::SendMessage {attachments,..} if attachments.is_empty())
            );
        }
        c.submit(Some("app:a"), "here", None, None).unwrap();
        let (id, cmd) = c.take_outgoing().pop().unwrap();
        assert!(matches!(cmd,Command::SendMessage{attachments,..} if attachments.len()==1));
        assert!(c.draft_files.is_empty());
        c.update(refused(&id), &cx(Some("app:b")));
        assert_eq!(c.draft_files[0].draft, a);
        assert_eq!(c.draft_files.len(), 1);
    }

    /// A send refused because no model is connected restores its draft.
    #[test]
    fn refused_send_keeps_the_draft() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.update(no_model_welcome(), &cx(None));
        client.take_outgoing();
        client.draft_files.push(DraftFile {
            draft: DraftKey::Conversation(None),
            number: 1,
            name: "plan.txt".into(),
            state: DraftFileState::Ready(
                serde_json::from_value(serde_json::json!({"id": "f1", "name": "plan.txt"}))
                    .unwrap(),
            ),
            marked_from: None,
        });
        client.new_model = (ModelChoice::Auto, Effort::High);
        assert_eq!(
            client.submit(None, "Draw a synthetic logo", None, None),
            Ok(false)
        );
        assert!(client.draft_files.is_empty());
        let (id, _) = client.take_outgoing().pop().unwrap();
        client.update(refused(&id), &cx(None));
        assert_eq!(
            client.take_refused_draft(),
            Some(RefusedDraft {
                session: None,
                text: "Draw a synthetic logo".into()
            })
        );
        assert_eq!(client.take_refused_draft(), None);
        assert_eq!(client.draft_files.len(), 1);
        assert_eq!(client.draft_files[0].name, "plan.txt");
        assert_eq!(client.new_model, (ModelChoice::Auto, Effort::High));
        assert!(!client.model_connected());

        // In an open conversation: back to its composer, not left sending.
        assert_eq!(
            client.submit(Some("app:s1"), "And a banner", None, None),
            Ok(true)
        );
        let (id, _) = client.take_outgoing().pop().unwrap();
        client.update(refused(&id), &cx(None));
        assert!(client.sending("app:s1").is_empty());
        assert_eq!(
            client.take_refused_draft().and_then(|d| d.session),
            Some("app:s1".to_string())
        );
    }

    #[test]
    fn needs_model_is_false_for_agent_sessions() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        assert!(!client.needs_model(None), "connected (older daemon)");
        client.update(no_model_welcome(), &cx(None));
        assert!(client.needs_model(None));
        assert!(client.needs_model(Some("app:auto")));
        client.session_models.insert(
            "app:coding".into(),
            Read::Ready(SessionModel {
                session_id: "app:coding".into(),
                model: ModelChoice::Agent {
                    agent: "claude".into(),
                },
                effort: Effort::Auto,
            }),
        );
        assert!(!client.needs_model(Some("app:coding")));
        // A new conversation set to a coding agent.
        client.new_model = (
            ModelChoice::Agent {
                agent: "codex".into(),
            },
            Effort::Auto,
        );
        assert!(!client.needs_model(None));
    }

    /// A Code conversation's workers: the one it is set to first, then each
    /// other agent that worked there once (kept runs, then runs since), by
    /// the name and mark the daemon lists; AIDaemon leads one set to none.
    /// A chat has none.
    #[test]
    fn a_code_conversations_workers_lead_with_its_default_then_each_agent_once() {
        let mut client = Client::new();
        let here = cx(None);
        client.update(Update::Connected, &here);
        client.models = Read::Ready(aidaemon_client_protocol::ModelOptions {
            providers: Vec::new(),
            agents: [
                ("claude", "Claude Code", "anthropic"),
                ("codex", "Codex", "openai_chatgpt"),
            ]
            .iter()
            .map(|(id, name, mark)| {
                serde_json::from_value(serde_json::json!({"id": id, "name": name, "mark": mark}))
                    .unwrap()
            })
            .collect(),
        });
        client.update(
            frame(r#"{"type":"event","seq":1,"at_ms":1,"event":{"type":"project_updated","project":{"id":"project-acme","name":"Acme site","path":"/synthetic/acme"}}}"#),
            &here,
        );
        client.update(
            frame(r#"{"type":"snapshot","seq":2,"state":{"sessions":[{"id":"app:pinned","channel":"app","writable":true,"project_id":"project-acme","agent":"claude","run_agents":[{"name":"Codex","mark":"openai_chatgpt"},{"name":"Claude Code","mark":"anthropic"}]},{"id":"app:own","channel":"app","writable":true,"project_id":"project-acme","run_agents":[{"name":"Codex","mark":"openai_chatgpt"}]},{"id":"app:chat","channel":"app","writable":true,"run_agents":[{"name":"Codex","mark":"openai_chatgpt"}]}],"running_tasks":[],"pending_approvals":[],"runs":[{"id":"run-agy","session_id":"app:pinned","label":"Review","agent":"Antigravity CLI","agent_mark":"gemini","phase":"running","background":true,"started_at_ms":100}]}}"#),
            &here,
        );
        let names = |id: &str| {
            client
                .workers(id)
                .into_iter()
                .map(|w| (w.name, w.mark, w.aidaemon))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            names("app:pinned"),
            [
                (
                    "Claude Code".to_owned(),
                    Some("anthropic".to_owned()),
                    false
                ),
                ("Codex".to_owned(), Some("openai_chatgpt".to_owned()), false),
                (
                    "Antigravity CLI".to_owned(),
                    Some("gemini".to_owned()),
                    false
                ),
            ]
        );
        assert_eq!(
            names("app:own"),
            [
                ("AIDaemon".to_owned(), None, true),
                ("Codex".to_owned(), Some("openai_chatgpt".to_owned()), false),
            ]
        );
        assert!(client.workers("app:chat").is_empty());
        // Search finds a conversation by its project and by who worked there.
        assert!(client.matches("app:own", "acme codex"));
        assert!(client.matches("app:pinned", "antigravity"));
        assert!(!client.matches("app:chat", "acme"));
    }

    #[test]
    fn a_new_code_conversation_starts_on_the_first_ready_agent_with_no_model() {
        let options = |agents: &[(&str, &str)]| aidaemon_client_protocol::ModelOptions {
            providers: Vec::new(),
            agents: agents
                .iter()
                .map(|(id, name)| {
                    serde_json::from_value(serde_json::json!({"id": id, "name": name})).unwrap()
                })
                .collect(),
        };
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.models = Read::Ready(options(&[("codex", "Codex"), ("claude", "Claude Code")]));
        // A model connected (an older daemon): automatic stays.
        assert!(!client.default_new_code_to_agent());
        assert_eq!(client.new_model.0, ModelChoice::Auto);
        client.update(no_model_welcome(), &cx(None));
        assert!(client.default_new_code_to_agent());
        assert_eq!(
            client.new_model.0,
            ModelChoice::Agent {
                agent: "codex".into()
            }
        );
        assert!(!client.needs_model(None));
        // A choice the owner made is kept.
        assert!(!client.default_new_code_to_agent());
        // No agent ready: automatic stays.
        let mut none = Client::new();
        none.update(Update::Connected, &cx(None));
        none.update(no_model_welcome(), &cx(None));
        none.models = Read::Ready(options(&[]));
        assert!(!none.default_new_code_to_agent());
    }

    /// Review Focus 4: a model connected from another device clears this
    /// one's connect panel and its need for a model, without a reload.
    #[test]
    fn panel_state_clears_when_another_device_connects() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.update(no_model_welcome(), &cx(None));
        client.model_setup_step(SetupAction::Detect);
        let (id, _) = client.take_outgoing().pop().unwrap();
        assert!(client.model_setup_busy());
        client.update(
            Update::Frame(ServerFrame::Ack {
                request_id: id,
                result: CommandResult::ModelSetup {
                    setup: aidaemon_client_protocol::SetupState::default(),
                },
            }),
            &cx(None),
        );
        assert!(!client.model_setup_busy());
        assert!(client.model_setup().is_some());
        assert!(client.needs_model(Some("app:auto")));
        client.update(
            Update::Frame(ServerFrame::Event {
                seq: None,
                at_ms: 2,
                session_id: None,
                event: Event::ModelConnectionChanged { connected: true },
            }),
            &cx(None),
        );
        assert!(client.model_setup().is_none());
        assert!(!client.needs_model(Some("app:auto")));
        assert!(!client.needs_model(None));
    }

    #[test]
    fn a_device_refused_connecting_a_model_is_told_who_may() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.model_setup_step(SetupAction::Detect);
        let (id, _) = client.take_outgoing().pop().unwrap();
        client.update(
            Update::Frame(ServerFrame::Error {
                request_id: Some(id),
                error: aidaemon_client_protocol::ProtocolError::new(
                    ErrorCode::Forbidden,
                    "Only a device that may answer every approval may connect a model",
                ),
            }),
            &cx(None),
        );
        assert!(client.model_setup_forbidden());
        assert_eq!(client.model_setup_error(), None);
    }

    #[test]
    fn a_refused_model_step_says_why() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.model_setup_step(SetupAction::Detect);
        let (id, _) = client.take_outgoing().pop().unwrap();
        client.update(
            Update::Frame(ServerFrame::Error {
                request_id: Some(id),
                error: aidaemon_client_protocol::ProtocolError::new(
                    ErrorCode::Invalid,
                    "The provider did not accept that key",
                ),
            }),
            &cx(None),
        );
        assert_eq!(
            client.model_setup_error(),
            Some("The provider did not accept that key")
        );
        assert!(!client.model_setup_busy());
    }

    #[test]
    fn a_new_conversation_is_started_once_its_message_is_accepted() {
        let mut client = Client::new();
        assert_eq!(client.submit(None, "hello", None, None), Ok(false));
        let (id, _) = client.take_outgoing().pop().unwrap();
        let effects = client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{id}","result":{{"type":"message_accepted","session_id":"app:new"}}}}"#
            )),
            &cx(None),
        );
        assert_eq!(effects, [Effect::Started("app:new".into())]);
        assert_eq!(client.submit(None, "  ", None, None), Ok(false));
    }

    /// Sending again before the daemon accepts a new conversation's first
    /// message starts nothing more (a slow link once made eight
    /// conversations of one message), and the accept still opens it.
    #[test]
    fn a_new_conversation_is_started_once_however_often_send_is_pressed() {
        let mut client = Client::new();
        assert_eq!(client.submit(None, "hello", None, None), Ok(false));
        assert!(client.is_starting());
        assert_eq!(client.submit(None, "hello", None, None), Ok(false));
        assert_eq!(client.submit(None, "hello", None, None), Ok(false));
        let mut sent = client.take_outgoing();
        assert_eq!(sent.len(), 1);
        let (id, _) = sent.pop().unwrap();
        let effects = client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{id}","result":{{"type":"message_accepted","session_id":"app:new"}}}}"#
            )),
            &cx(None),
        );
        assert_eq!(effects, [Effect::Started("app:new".into())]);
        assert!(!client.is_starting());
    }

    /// A refused first message ends the start: the draft, still in the
    /// composer, can be sent again.
    #[test]
    fn a_refused_new_conversation_can_be_sent_again() {
        let mut client = Client::new();
        assert_eq!(client.submit(None, "hello", None, None), Ok(false));
        let (id, _) = client.take_outgoing().pop().unwrap();
        client.update(
            frame(&format!(
                r#"{{"type":"error","request_id":"{id}","error":{{"code":"invalid","message":"No such project","retryable":false}}}}"#
            )),
            &cx(None),
        );
        assert!(!client.is_starting());
        assert_eq!(client.submit(None, "hello", None, None), Ok(false));
        assert_eq!(client.take_outgoing().len(), 1);
    }

    /// The new conversation's turn may show its first message back before
    /// the ack names the conversation: then no sending copy is left behind.
    #[test]
    fn a_first_message_shown_back_before_its_ack_leaves_no_sending_copy() {
        let mut client = Client::new();
        assert_eq!(client.submit(None, "hello there", None, None), Ok(false));
        let (id, _) = client.take_outgoing().pop().unwrap();
        client.update(
            frame(r#"{"type":"event","seq":1,"at_ms":1,"session_id":"app:new","event":{"type":"user_message","session_id":"app:new","text":"hello there","origin":"app"}}"#),
            &cx(None),
        );
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{id}","result":{{"type":"message_accepted","session_id":"app:new"}}}}"#
            )),
            &cx(None),
        );
        assert!(client.sending("app:new").is_empty());
    }

    /// A coding agent's run that fails reads the agents again (the daemon
    /// may no longer hand that agent work); one that succeeds does not.
    #[test]
    fn a_failed_agent_run_reads_the_agents_again() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.take_outgoing();
        client.refresh_models();
        let (id, command) = client.take_outgoing().pop().unwrap();
        assert_eq!(command, Command::ListModels);
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{id}","result":{{"type":"models","options":{{"providers":[],"agents":[{{"id":"synthetic-cli","name":"Synthetic CLI"}}]}}}}}}"#
            )),
            &cx(None),
        );
        let run = |seq: u64, id: &str, phase: &str| {
            frame(&format!(
                r#"{{"type":"event","seq":{seq},"at_ms":{seq},"session_id":"app:c","event":{{"type":"run_updated","run":{{"id":"{id}","session_id":"app:c","label":"Fix","agent":"Synthetic CLI","phase":"{phase}","background":true,"started_at_ms":1}}}}}}"#
            ))
        };
        client.update(run(1, "run-ok", "succeeded"), &cx(None));
        assert!(
            !client
                .take_outgoing()
                .iter()
                .any(|(_, c)| *c == Command::ListModels),
            "a run that succeeded changes nothing"
        );
        client.update(run(2, "run-bad", "failed"), &cx(None));
        let sent = client.take_outgoing();
        let again = sent
            .iter()
            .find_map(|(id, c)| (*c == Command::ListModels).then(|| id.clone()))
            .expect("a failed run reads the agents again");
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{again}","result":{{"type":"models","options":{{"providers":[],"agents":[{{"id":"synthetic-cli","name":"Synthetic CLI"}}]}}}}}}"#
            )),
            &cx(None),
        );
        // One stopped because its plan ran out of usage does too: the
        // picker then says which agent a conversation cannot be switched to.
        client.update(
            frame(
                r#"{"type":"event","seq":3,"at_ms":3,"session_id":"app:c","event":{"type":"run_updated","run":{"id":"run-out","session_id":"app:c","label":"Fix","agent":"Synthetic CLI","phase":"stopped","background":true,"started_at_ms":1,"ended_at_ms":3,"out_of_usage":{}}}}"#,
            ),
            &cx(None),
        );
        assert!(
            client
                .take_outgoing()
                .iter()
                .any(|(_, c)| *c == Command::ListModels),
            "a run out of usage reads the agents again"
        );
    }

    /// A new conversation's first message shows in it as soon as the
    /// daemon names it, before its history or its turn arrive, and once.
    #[test]
    fn a_new_conversations_first_message_shows_as_sending_once_it_starts() {
        let mut client = Client::new();
        assert_eq!(client.submit(None, "hello there", None, None), Ok(false));
        let (id, _) = client.take_outgoing().pop().unwrap();
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{id}","result":{{"type":"message_accepted","session_id":"app:new"}}}}"#
            )),
            &cx(None),
        );
        let sending = client.sending("app:new");
        assert_eq!(sending.len(), 1);
        assert_eq!(sending[0].text, "hello there");
        assert!(sending[0].accepted);
        client.update(
            frame(r#"{"type":"event","seq":1,"at_ms":1,"session_id":"app:new","event":{"type":"user_message","session_id":"app:new","text":"hello there","origin":"app"}}"#),
            &cx(Some("app:new")),
        );
        assert!(client.sending("app:new").is_empty(), "shown back once");
    }

    #[test]
    fn a_command_typed_in_a_new_conversation_is_not_sent_as_a_message() {
        let mut client = Client::new();
        client.commands = vec![SlashCommand {
            name: "model".into(),
            description: "Show or switch AI model".into(),
        }];
        let refused = client.submit(None, "/model synthetic-claude", None, None);
        assert!(
            refused
                .unwrap_err()
                .starts_with("/model runs inside a conversation")
        );
        assert!(
            client.take_outgoing().is_empty(),
            "nothing went to the agent"
        );
        // A path is not a command: it is sent as the message it is.
        assert_eq!(
            client.submit(None, "/etc/hosts looks wrong", None, None),
            Ok(false)
        );
        assert!(matches!(
            client.take_outgoing().pop(),
            Some((_, Command::SendMessage { .. }))
        ));
    }

    #[test]
    fn a_conversation_set_to_a_coding_agent_is_listed_by_the_agents_name() {
        let mut client = Client::new();
        client.update(
            frame(
                r#"{"type":"event","seq":1,"at_ms":1,"session_id":"app:a","event":{"type":"session_updated","session":{"id":"app:a","channel":"app","title":"Fix sidebar","writable":true,"agent":"synthetic-cli"}}}"#,
            ),
            &cx(None),
        );
        // State::title keeps the title even when pinned to a coding agent.
        assert_eq!(client.state.title("app:a"), "Fix sidebar");
        // The id until the agents are read, and they are asked for.
        assert_eq!(
            client.session_agent("app:a").as_deref(),
            Some("synthetic-cli")
        );
        assert!(client.matches("app:a", "synthetic-cli"));
        let (id, command) = client.take_outgoing().pop().unwrap();
        assert_eq!(command, Command::ListModels);
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{id}","result":{{"type":"models","options":{{"providers":[],"agents":[{{"id":"synthetic-cli","name":"Synthetic CLI"}}]}}}}}}"#
            )),
            &cx(None),
        );
        assert_eq!(
            client.session_agent("app:a").as_deref(),
            Some("Synthetic CLI")
        );
        // Sidebar search finds the conversation by display name or raw agent id.
        assert!(client.matches("app:a", "synthetic cli"));
        assert!(client.matches("app:a", "synthetic-cli"));
        // Back to AIDaemon: no agent, and the agents are not read again.
        client.update(
            frame(
                r#"{"type":"event","seq":2,"at_ms":2,"session_id":"app:a","event":{"type":"session_updated","session":{"id":"app:a","channel":"app","title":"Fix sidebar","archived":true,"writable":true}}}"#,
            ),
            &cx(None),
        );
        assert_eq!(client.state.title("app:a"), "Fix sidebar");
        assert_eq!(client.session_agent("app:a"), None);
        assert!(!client.matches("app:a", "synthetic cli"));
        assert!(client.take_outgoing().is_empty());
    }

    #[test]
    fn a_conversations_model_is_read_again_after_model_or_auto() {
        let mut client = Client::new();
        client
            .submit(Some("app:a"), "/model synthetic-gemini", None, None)
            .unwrap();
        let (id, command) = client.take_outgoing().pop().unwrap();
        assert!(matches!(command, Command::RunSlash { .. }), "{command:?}");
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{id}","result":{{"type":"reply","text":"This conversation now uses synthetic-gemini."}}}}"#
            )),
            &cx(None),
        );
        let (_, reread) = client.take_outgoing().pop().unwrap();
        assert_eq!(
            reread,
            Command::GetSessionModel {
                session_id: "app:a".into()
            }
        );
    }

    fn models_ready(client: &mut Client) {
        client.refresh_models();
        let (id, command) = client.take_outgoing().pop().unwrap();
        assert_eq!(command, Command::ListModels);
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{id}","result":{{"type":"models","options":{{"providers":[
                    {{"id":"main","name":"Anthropic","billing":"per_token","models":[{{"id":"synthetic-claude","efforts":["low","medium","high"]}}]}},
                    {{"id":"failover-0","name":"Google Gemini","billing":"per_token","models":[{{"id":"synthetic-gemini"}}]}}
                ]}}}}}}"#
            )),
            &cx(None),
        );
        assert!(client.models.is_ready());
    }

    fn gemini() -> ModelChoice {
        ModelChoice::Pinned {
            provider: "failover-0".into(),
            model: "synthetic-gemini".into(),
        }
    }

    #[test]
    fn a_new_conversation_starts_on_its_pick_and_keeps_it() {
        let mut client = Client::new();
        models_ready(&mut client);
        client.set_session_model(None, None, Some(Effort::High));
        assert_eq!(client.model_of(None), (ModelChoice::Auto, Effort::High));
        // Gemini takes no effort: picking it drops the effort.
        client.set_session_model(None, Some(gemini()), None);
        assert_eq!(client.model_of(None), (gemini(), Effort::Auto));
        assert!(client.take_outgoing().is_empty(), "nothing sent yet");

        client.submit(None, "hello", None, None).unwrap();
        let (id, command) = client.take_outgoing().pop().unwrap();
        let Command::SendMessage { model, effort, .. } = command else {
            panic!("{command:?}");
        };
        assert_eq!(model, Some(gemini()));
        assert_eq!(effort, None);
        assert_eq!(client.model_of(None), (ModelChoice::Auto, Effort::Auto));
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{id}","result":{{"type":"message_accepted","session_id":"app:new","new_session":true}}}}"#
            )),
            &cx(None),
        );
        assert_eq!(client.model_of(Some("app:new")), (gemini(), Effort::Auto));
    }

    #[test]
    fn a_conversations_pick_is_sent_and_a_refusal_reads_it_again() {
        let mut client = Client::new();
        models_ready(&mut client);
        assert!(!client.can_pick_model(Some("telegram:synthetic-user-1")));
        client.set_session_model(Some("telegram:synthetic-user-1"), Some(gemini()), None);
        assert!(client.take_outgoing().is_empty());

        client.set_session_model(Some("app:a"), Some(gemini()), None);
        assert_eq!(client.model_of(Some("app:a")).0, gemini());
        let (id, command) = client.take_outgoing().pop().unwrap();
        assert!(
            matches!(command, Command::SetSessionModel { .. }),
            "{command:?}"
        );
        let effects = client.update(
            frame(&format!(
                r#"{{"type":"error","request_id":"{id}","error":{{"code":"invalid","message":"synthetic-gemini is not a model this daemon is set up with","retryable":false}}}}"#
            )),
            &cx(None),
        );
        assert!(matches!(&effects[..], [Effect::Say(_)]), "{effects:?}");
        let (id, command) = client.take_outgoing().pop().unwrap();
        assert_eq!(
            command,
            Command::GetSessionModel {
                session_id: "app:a".into()
            }
        );
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{id}","result":{{"type":"session_model","session_model":{{"session_id":"app:a","model":{{"mode":"auto"}},"effort":"auto"}}}}}}"#
            )),
            &cx(None),
        );
        assert_eq!(
            client.model_of(Some("app:a")),
            (ModelChoice::Auto, Effort::Auto)
        );
    }

    #[test]
    fn an_app_offers_to_pair_again_when_refused_or_stranded() {
        let down = |kind, since_ms| Connection::Offline {
            kind,
            reason: String::new(),
            retry_at_ms: 0,
            since_ms,
        };
        let now = 1_000_000;
        assert!(down(DropKind::Unauthorized, Some(now)).may_pair_again(now));
        assert!(!down(DropKind::VersionUnsupported, None).may_pair_again(now));
        assert!(!down(DropKind::Dropped, Some(now - 60_000)).may_pair_again(now));
        assert!(down(DropKind::Dropped, Some(now - STRANDED_MS)).may_pair_again(now));
        // Never reached since the app started: its saved address may be stale.
        assert!(down(DropKind::DaemonNotRunning, None).may_pair_again(now));
        assert!(!Connection::Online.may_pair_again(now));
        assert!(!Connection::Connecting.may_pair_again(now));
    }

    #[test]
    fn a_short_drop_is_felt_as_connected_and_a_long_one_as_down() {
        let down = |since: u64| Connection::Offline {
            kind: DropKind::Dropped,
            reason: "lost".into(),
            retry_at_ms: 0,
            since_ms: Some(since),
        };
        assert_eq!(down(1_000).felt(1_000 + QUIET_DROP_MS - 1), Felt::Online);
        assert_eq!(down(1_000).felt(1_000 + QUIET_DROP_MS), Felt::Reconnecting);
        assert!(matches!(
            down(1_000).felt(1_000 + LONG_DROP_MS),
            Felt::Down { .. }
        ));
        let refused = Connection::Offline {
            kind: DropKind::Unauthorized,
            reason: "revoked".into(),
            retry_at_ms: 0,
            since_ms: None,
        };
        assert!(
            matches!(refused.felt(1), Felt::Down { .. }),
            "a refusal is news at once"
        );

        let lost = || {
            Update::Disconnected(crate::machine::Disconnect {
                kind: DropKind::DaemonNotRunning,
                reason: "refused".into(),
                retry_in: std::time::Duration::from_millis(10),
            })
        };
        let mut client = Client::new();
        client.update(lost(), &cx(None));
        assert!(
            matches!(client.connection.felt(1_000), Felt::Down { .. }),
            "a daemon that never answered is news at once"
        );
        client.update(Update::Connected, &cx(None));
        client.update(lost(), &cx(None));
        client.update(Update::Connecting, &cx(None));
        client.update(lost(), &cx(None));
        assert_eq!(
            client.connection.felt(1_000),
            Felt::Online,
            "a fresh drop is quiet"
        );
        assert_eq!(
            client.connection.felt(1_000 + QUIET_DROP_MS),
            Felt::Reconnecting,
            "counted from the first failure, through every retry"
        );
    }

    fn waiting(client: &mut Client, id: &str, session: &str, at: u64, options: &str) {
        client.update(
            frame(&format!(
                r#"{{"type":"event","at_ms":{at},"session_id":"{session}","event":{{"type":"approval_requested","approval":{{"id":"{id}","session_id":"{session}","kind":"command","risk":"medium","summary":"Run a command","options":[{options}],"requested_at_ms":{at}}}}}}}"#
            )),
            &cx(Some(session)),
        );
    }

    fn resolutions(client: &mut Client) -> Vec<(String, ApprovalDecision)> {
        client
            .take_outgoing()
            .into_iter()
            .filter_map(|(_, c)| match c {
                Command::ResolveApproval {
                    approval_id,
                    decision,
                } => Some((approval_id, decision)),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn single_keys_answer_the_oldest_waiting_approval_while_the_draft_is_empty() {
        let mut client = Client::new();
        let all = r#""approve_once","approve_session","approve_always","deny""#;
        waiting(&mut client, "ap2", "app:synthetic-1", 9, all);
        waiting(&mut client, "ap1", "app:synthetic-1", 5, all);
        waiting(&mut client, "other", "app:synthetic-2", 1, all);
        client.take_outgoing();

        assert!(client.answers_by_key("app:synthetic-1", ""));
        assert!(!client.answers_by_key("app:synthetic-1", "1"));
        assert!(!client.answers_by_key("app:synthetic-3", ""));
        assert_eq!(
            client.key_approval("app:synthetic-1", "").map(|a| a.id),
            Some("ap1".to_owned())
        );

        // Typing goes on as usual once something is typed.
        assert!(!client.answer_by_key("app:synthetic-1", "3", "1"));
        // A letter is typing, never an answer: "no wait…" stays a message.
        assert!(!client.answer_by_key("app:synthetic-1", "", "n"));
        // A key that answers nothing.
        assert!(!client.answer_by_key("app:synthetic-1", "", "x"));
        assert!(resolutions(&mut client).is_empty());

        for (key, decision) in [
            ("1", ApprovalDecision::ApproveOnce),
            ("2", ApprovalDecision::ApproveSession),
            ("3", ApprovalDecision::Deny),
        ] {
            assert!(client.answer_by_key("app:synthetic-1", "", key));
            assert_eq!(
                resolutions(&mut client),
                vec![("ap1".to_owned(), decision)],
                "{key} answers the oldest approval of this conversation"
            );
        }
    }

    #[test]
    fn a_key_answers_only_with_what_the_approval_offers() {
        let mut client = Client::new();
        waiting(
            &mut client,
            "ap1",
            "app:synthetic-1",
            5,
            r#""approve_once","deny""#,
        );
        client.take_outgoing();
        assert_eq!(client.key_answer("app:synthetic-1", "", "2"), None);
        assert_eq!(
            client.key_answer("app:synthetic-1", "", "3"),
            Some(("ap1".to_owned(), ApprovalDecision::Deny))
        );
    }

    #[test]
    fn the_keys_name_their_answers_both_ways() {
        for (key, decision) in APPROVAL_KEYS {
            assert_eq!(approval_for_key(key), Some(decision));
            assert_eq!(key_for_approval(decision), Some(key));
        }
        assert_eq!(key_for_approval(ApprovalDecision::ApproveAlways), None);
    }

    #[test]
    fn a_sent_message_goes_again_with_its_files_and_waits_while_the_work_runs() {
        let file: AttachmentRef =
            serde_json::from_str(r#"{"id":"f1","name":"plan.pdf"}"#).expect("a file");
        let mut client = Client::new();
        client
            .resend("app:a", " Read the plan ", vec![file.clone()], None)
            .expect("it goes");
        client
            .resend("app:a", "/model fast", Vec::new(), None)
            .expect("it runs");
        let sent = client.take_outgoing();
        assert!(matches!(
            &sent[0].1,
            Command::SendMessage { session_id: Some(s), text, attachments, mid_run: None, .. }
                if s == "app:a" && text == "Read the plan" && attachments.as_slice() == std::slice::from_ref(&file)
        ));
        assert!(matches!(
            &sent[1].1,
            Command::RunSlash { command, args, .. } if command == "model" && args == "fast"
        ));

        // Edited first: its files are on the draft once, already uploaded.
        client.attach_sent(
            DraftKey::Conversation(Some("app:a".into())),
            vec![file.clone()],
        );
        client.attach_sent(
            DraftKey::Conversation(Some("app:a".into())),
            vec![file.clone()],
        );
        assert_eq!(client.draft_files.len(), 1);
        assert_eq!(client.draft_files[0].state, DraftFileState::Ready(file));

        client.update(
            frame(r#"{"type":"event","seq":2,"at_ms":2,"session_id":"app:a","event":{"type":"turn_started","turn_id":"t1","session_id":"app:a","origin":"app"}}"#),
            &cx(Some("app:a")),
        );
        assert!(
            client
                .resend("app:a", "Read the plan", Vec::new(), None)
                .is_err()
        );
        assert!(
            client
                .take_outgoing()
                .iter()
                .all(|(_, c)| !matches!(c, Command::SendMessage { .. }))
        );
    }

    fn reads(client: &mut Client) -> Vec<(String, Command)> {
        client.take_outgoing()
    }

    /// A pull to refresh reads the conversations, what runs and waits, and
    /// the open conversation's history, and spins until those answer.
    #[test]
    fn a_refresh_reads_the_screen_again_and_spins_until_answered() {
        let mut client = Client::new();
        assert!(!client.refresh_all(&cx(Some("app:s1"))), "offline");
        client.update(Update::Connected, &cx(None));
        reads(&mut client);
        assert!(client.refresh_all(&cx(Some("app:s1"))));
        assert!(client.is_refreshing());
        let sent = reads(&mut client);
        for want in [
            "get_snapshot",
            "list_sessions",
            "list_projects",
            "get_history",
        ] {
            assert!(
                sent.iter()
                    .any(|(_, c)| serde_json::to_value(c).unwrap()["type"] == want),
                "{want} in {sent:?}"
            );
        }
        for (id, command) in sent {
            let result = match command {
                Command::GetSnapshot => r#"{"type":"snapshot","seq":1,"state":{"sessions":[],"running_tasks":[],"pending_approvals":[]}}"#.to_owned(),
                Command::GetHistory { .. } => {
                    r#"{"type":"history","session_id":"app:s1","messages":[]}"#.to_owned()
                }
                Command::ListSessions { .. } => r#"{"type":"sessions","sessions":[]}"#.to_owned(),
                Command::ListProjects => r#"{"type":"projects","projects":[]}"#.to_owned(),
                _ => continue,
            };
            client.update(
                frame(&format!(
                    r#"{{"type":"ack","request_id":"{id}","result":{result}}}"#
                )),
                &cx(Some("app:s1")),
            );
        }
        assert!(!client.is_refreshing());
    }

    /// Back after a while away, the app reads everything again; a glance
    /// away (another window for a moment) reads nothing.
    #[test]
    fn coming_back_after_a_while_refreshes_a_moment_does_not() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        reads(&mut client);
        let at = |now_ms| Context {
            now_ms,
            ..Context::default()
        };
        client.went_away(1_000);
        assert!(!client.came_back(&at(5_000)));
        assert!(reads(&mut client).is_empty());
        client.went_away(10_000);
        client.went_away(20_000);
        assert!(client.came_back(&at(10_000 + AWAY_REFRESH_MS)));
        assert!(!reads(&mut client).is_empty());
        assert!(!client.came_back(&at(100_000)), "once per return");
    }

    /// A connection lost while the app was in the background reads as
    /// connected for a moment on return, while the link reconnects.
    #[test]
    fn a_drop_while_away_is_quiet_on_return() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.went_away(1_000);
        client.connection = Connection::Offline {
            kind: DropKind::Dropped,
            reason: "lost".into(),
            retry_at_ms: 0,
            since_ms: Some(2_000),
        };
        let back = 2_000 + LONG_DROP_MS * 4;
        client.came_back(&Context {
            now_ms: back,
            ..Context::default()
        });
        assert_eq!(client.connection.felt(back + 1_000), Felt::Online);
        assert!(matches!(
            client.connection.felt(back + LONG_DROP_MS),
            Felt::Down { .. }
        ));
    }

    /// A reconnect reads the open conversation again even when it shows
    /// lines: they may have missed what was said meanwhile.
    #[test]
    fn a_reconnect_reads_the_open_conversation_again() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(Some("app:s1")));
        let history = |client: &mut Client| {
            reads(client)
                .into_iter()
                .filter(|(_, c)| matches!(c, Command::GetHistory { .. }))
                .count()
        };
        assert_eq!(history(&mut client), 1);
        client.update(
            frame(
                r#"{"type":"event","seq":1,"at_ms":1,"session_id":"app:s1","event":{"type":"user_message","session_id":"app:s1","text":"hi","origin":"app"}}"#,
            ),
            &cx(Some("app:s1")),
        );
        client.update(Update::Connected, &cx(Some("app:s1")));
        assert_eq!(history(&mut client), 1);
    }

    /// `/clear` starts a conversation set to a coding agent fresh: its
    /// next message goes to a new session of the agent, not to the thread
    /// of one that holds what was cleared.
    #[test]
    fn clear_points_the_composer_at_a_new_session() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(Some("app:cleared")));
        client.session_models.insert(
            "app:cleared".into(),
            Read::Ready(SessionModel {
                session_id: "app:cleared".into(),
                model: ModelChoice::Agent {
                    agent: "Codex".into(),
                },
                effort: Effort::Auto,
            }),
        );
        client.set_composer_target(
            "app:cleared",
            ComposerTarget::Session {
                thread: "run-old".into(),
            },
        );
        assert_eq!(
            client.submit(Some("app:cleared"), "/clear", None, None),
            Ok(true)
        );
        assert_eq!(
            client.composer_targets.get("app:cleared"),
            Some(&ComposerTarget::NewAgent {
                agent: "Codex".into()
            })
        );
    }

    /// A conversation's agent is its lead: the composer's default never
    /// picks a member of the lead's team of the same agent, however busy or
    /// recent (the owner picks a member's thread to reach it).
    #[test]
    fn the_composer_defaults_to_the_lead_not_a_team_member() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(Some("app:team1")));
        client.update(
            frame(
                r#"{"type":"snapshot","seq":5,"state":{"sessions":[{"id":"app:team1","channel":"app","title":"Build it","writable":true,"project_id":"proj-1","agent":"Codex"}],"running_tasks":[],"pending_approvals":[],"runs":[{"id":"run-lead-1","session_id":"app:team1","label":"Lead","agent":"Codex","phase":"succeeded","background":true,"started_at_ms":100,"ended_at_ms":150,"can_continue":true,"team":{"tree":"tree-1","peer":"peer-root","lead_run":"run-lead-1"}},{"id":"run-member-1","session_id":"app:team1","label":"Tests","agent":"Codex","phase":"running","background":true,"started_at_ms":140,"can_continue":true,"team":{"tree":"tree-1","peer":"peer-2","lead_run":"run-lead-1"}}]}}"#,
            ),
            &cx(Some("app:team1")),
        );
        client.session_models.insert(
            "app:team1".into(),
            Read::Ready(SessionModel {
                session_id: "app:team1".into(),
                model: ModelChoice::Agent {
                    agent: "Codex".into(),
                },
                effort: Effort::Auto,
            }),
        );
        assert_eq!(
            client.composer_target("app:team1"),
            ComposerTarget::Session {
                thread: "run-lead-1".into()
            }
        );
    }

    #[test]
    fn a_reply_the_daemon_gives_to_a_new_agent_session_moves_the_composer_there() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(Some("app:code2")));
        client.update(
            frame(
                r#"{"type":"snapshot","seq":5,"state":{"sessions":[{"id":"app:code2","channel":"app","title":"Fix parser","writable":true,"project_id":"proj-1","agent":"agy"}],"running_tasks":[],"pending_approvals":[],"runs":[{"id":"run-agy-1","session_id":"app:code2","label":"First pass","agent":"Antigravity CLI","phase":"succeeded","background":true,"started_at_ms":100,"ended_at_ms":150,"can_continue":true},{"id":"run-codex-1","session_id":"app:code2","label":"Tests","agent":"Codex","phase":"succeeded","background":true,"started_at_ms":110,"ended_at_ms":160,"can_continue":true}]}}"#,
            ),
            &cx(Some("app:code2")),
        );
        let agy = || ComposerTarget::Session {
            thread: "run-agy-1".into(),
        };
        client.set_composer_target("app:code2", agy());
        client.take_outgoing();

        // Continued as usual: a run on its own thread; the target stays.
        assert_eq!(
            client.submit(Some("app:code2"), "One more", None, None),
            Ok(true)
        );
        client.update(
            frame(
                r#"{"type":"event","seq":6,"at_ms":200,"session_id":"app:code2","event":{"type":"run_updated","run":{"id":"run-agy-2","session_id":"app:code2","label":"One more","agent":"Antigravity CLI","phase":"running","background":true,"started_at_ms":200,"continues":"run-agy-1","thread":"run-agy-1"}}}"#,
            ),
            &cx(Some("app:code2")),
        );
        assert_eq!(client.composer_target("app:code2"), agy());
        // A later new session of the same agent (not from this reply) leaves it too.
        client.update(
            frame(
                r#"{"type":"event","seq":7,"at_ms":250,"session_id":"app:code2","event":{"type":"run_updated","run":{"id":"run-agy-9","session_id":"app:code2","label":"Side job","agent":"Antigravity CLI","phase":"running","background":true,"started_at_ms":250}}}"#,
            ),
            &cx(Some("app:code2")),
        );
        assert_eq!(client.composer_target("app:code2"), agy());

        // Not continued (its session was tied to a released worktree): the
        // reply's work runs in a new session of that agent, which the
        // composer follows; another agent's run on the way does not count.
        client.update(
            frame(
                r#"{"type":"event","seq":8,"at_ms":300,"session_id":"app:code2","event":{"type":"run_updated","run":{"id":"run-agy-2","session_id":"app:code2","label":"One more","agent":"Antigravity CLI","phase":"succeeded","background":true,"started_at_ms":200,"ended_at_ms":290,"continues":"run-agy-1","thread":"run-agy-1","can_continue":true}}}"#,
            ),
            &cx(Some("app:code2")),
        );
        assert_eq!(
            client.submit(Some("app:code2"), "Then this", None, None),
            Ok(true)
        );
        // The addressed run re-published (as a merge does): not an answer.
        client.update(
            frame(
                r#"{"type":"event","seq":9,"at_ms":305,"session_id":"app:code2","event":{"type":"run_updated","run":{"id":"run-agy-2","session_id":"app:code2","label":"One more","agent":"Antigravity CLI","phase":"succeeded","background":true,"started_at_ms":200,"ended_at_ms":290,"continues":"run-agy-1","thread":"run-agy-1","can_continue":true}}}"#,
            ),
            &cx(Some("app:code2")),
        );
        client.update(
            frame(
                r#"{"type":"event","seq":10,"at_ms":310,"session_id":"app:code2","event":{"type":"run_updated","run":{"id":"run-codex-2","session_id":"app:code2","label":"Tests","agent":"Codex","phase":"running","background":true,"started_at_ms":310}}}"#,
            ),
            &cx(Some("app:code2")),
        );
        assert_eq!(client.composer_target("app:code2"), agy());
        client.update(
            frame(
                r#"{"type":"event","seq":11,"at_ms":320,"session_id":"app:code2","event":{"type":"run_updated","run":{"id":"run-agy-3","session_id":"app:code2","label":"Then this","agent":"Antigravity CLI","phase":"running","background":true,"started_at_ms":320}}}"#,
            ),
            &cx(Some("app:code2")),
        );
        assert_eq!(
            client.composer_target("app:code2"),
            ComposerTarget::Session {
                thread: "run-agy-3".into()
            }
        );
        assert!(client.composer_target_view(Some("app:code2"), true).working);
    }

    /// A conversation whose only run is lined up waits to start, and its
    /// session reads so on the composer's chip; once the run starts, both
    /// read working. A follow-up lined up behind a working run leaves the
    /// session working.
    #[test]
    fn a_lined_up_run_reads_as_waiting_to_start_until_it_starts() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(Some("app:q1")));
        client.take_outgoing();
        client.update(
            frame(
                r#"{"type":"snapshot","seq":5,"state":{"sessions":[{"id":"app:q1","channel":"app","title":"Queued work","writable":true,"project_id":"proj-1","agent":"claude"}],"running_tasks":[{"id":"task-q-1","session_id":"app:q1","number":1,"description":"Claude Code: Fix it","state":"running","started_at_ms":100}],"pending_approvals":[],"runs":[{"id":"run-q-1","session_id":"app:q1","label":"Fix it","agent":"Claude Code","phase":"running","background":true,"started_at_ms":100,"step":"Waiting for a free slot","queued":true,"keeps_session":true}]}}"#,
            ),
            &cx(Some("app:q1")),
        );
        client.take_outgoing();
        assert!(client.waits_to_start("app:q1"));
        client.set_composer_target(
            "app:q1",
            ComposerTarget::Session {
                thread: "run-q-1".into(),
            },
        );
        let view = client.composer_target_view(Some("app:q1"), true);
        assert_eq!(view.chip, "To: Claude Code · waiting to start");

        // It started.
        client.update(
            frame(
                r#"{"type":"event","seq":6,"at_ms":200,"session_id":"app:q1","event":{"type":"run_updated","run":{"id":"run-q-1","session_id":"app:q1","label":"Fix it","agent":"Claude Code","phase":"running","background":true,"started_at_ms":100,"keeps_session":true}}}"#,
            ),
            &cx(Some("app:q1")),
        );
        assert!(!client.waits_to_start("app:q1"));
        let view = client.composer_target_view(Some("app:q1"), true);
        assert_eq!(view.chip, "To: Claude Code · working");

        // A follow-up lined up behind it: the session still works.
        client.update(
            frame(
                r#"{"type":"event","seq":7,"at_ms":300,"session_id":"app:q1","event":{"type":"run_updated","run":{"id":"run-q-2","session_id":"app:q1","label":"Continue","agent":"Claude Code","phase":"running","background":true,"started_at_ms":300,"thread":"run-q-1","step":"Waiting for Claude Code to finish","queued":true}}}"#,
            ),
            &cx(Some("app:q1")),
        );
        assert!(!client.waits_to_start("app:q1"));
        let view = client.composer_target_view(Some("app:q1"), true);
        assert_eq!(view.chip, "To: Claude Code · working");
    }

    #[test]
    fn composer_addresses_a_specific_session_sticks_and_shows_delivery_hint() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(Some("app:code1")));
        let sent = client.take_outgoing();
        let list_models_id = sent
            .iter()
            .find_map(|(id, cmd)| matches!(cmd, Command::ListModels).then(|| id.clone()))
            .unwrap_or_else(|| {
                client.refresh_models();
                client.take_outgoing().pop().unwrap().0
            });
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{list_models_id}","result":{{"type":"models","options":{{"providers":[],"agents":[{{"id":"claude","name":"Claude Code"}},{{"id":"codex","name":"Codex"}},{{"id":"agy","name":"Antigravity CLI"}}]}}}}}}"#
            )),
            &cx(Some("app:code1")),
        );
        // Conversation has two Antigravity sessions (1 idle, 2 working) and
        // one Codex session (working, accepts_mid_run: true).
        client.update(
            frame(
                r#"{"type":"snapshot","seq":5,"state":{"sessions":[{"id":"app:code1","channel":"app","title":"Fix parser","writable":true,"project_id":"proj-1","agent":"agy"}],"running_tasks":[],"pending_approvals":[],"runs":[{"id":"run-agy-1","session_id":"app:code1","label":"First pass","agent":"Antigravity CLI","phase":"succeeded","background":true,"started_at_ms":100,"ended_at_ms":150,"can_continue":true},{"id":"run-agy-2","session_id":"app:code1","label":"Second pass","agent":"Antigravity CLI","phase":"running","background":true,"started_at_ms":200},{"id":"run-codex-1","session_id":"app:code1","label":"Add tests","agent":"Codex","phase":"running","background":true,"started_at_ms":250,"accepts_mid_run":true}]}}"#,
            ),
            &cx(Some("app:code1")),
        );
        client.take_outgoing();

        // Addressing Antigravity CLI 2 (working, no mid-run steer).
        client.set_composer_target(
            "app:code1",
            ComposerTarget::Session {
                thread: "run-agy-2".into(),
            },
        );
        let view = client.composer_target_view(Some("app:code1"), true);
        assert_eq!(view.chip, "To: Antigravity CLI 2 · working");
        assert_eq!(
            view.hint.as_deref(),
            Some("Sent when Antigravity CLI 2 finishes")
        );
        assert!(view.working && !view.accepts_mid_run);

        // Another session finishing must NOT hijack the sticky target.
        client.update(
            frame(
                r#"{"type":"event","seq":6,"at_ms":300,"session_id":"app:code1","event":{"type":"run_updated","run":{"id":"run-codex-1","session_id":"app:code1","label":"Add tests","agent":"Codex","phase":"succeeded","background":true,"started_at_ms":250,"ended_at_ms":300,"can_continue":true}}}"#,
            ),
            &cx(Some("app:code1")),
        );
        assert_eq!(
            client.composer_target("app:code1"),
            ComposerTarget::Session {
                thread: "run-agy-2".into()
            }
        );

        // Sending addresses run-agy-2 directly.
        assert_eq!(
            client.submit(Some("app:code1"), "Check error paths", None, None),
            Ok(true)
        );
        let sent = client.take_outgoing();
        assert!(matches!(
            &sent[..],
            [(_, Command::SendMessage { in_run: Some(thread), fresh_agent_session: false, text, .. })]
                if thread == "run-agy-2" && text == "Check error paths"
        ));

        // Switching to Codex (now idle) shows idle chip and "Reply" hint.
        client.set_composer_target(
            "app:code1",
            ComposerTarget::Session {
                thread: "run-codex-1".into(),
            },
        );
        let view = client.composer_target_view(Some("app:code1"), true);
        assert_eq!(view.chip, "To: Codex · idle");
        assert_eq!(view.hint.as_deref(), Some("Reply"));

        // When Codex resumes working with accepts_mid_run: true, hint reflects mid-run steer.
        client.update(
            frame(
                r#"{"type":"event","seq":7,"at_ms":350,"session_id":"app:code1","event":{"type":"run_updated","run":{"id":"run-codex-2","session_id":"app:code1","label":"Follow up","agent":"Codex","phase":"running","background":true,"started_at_ms":350,"continues":"run-codex-1","thread":"run-codex-1","accepts_mid_run":true}}}"#,
            ),
            &cx(Some("app:code1")),
        );
        let view = client.composer_target_view(Some("app:code1"), true);
        assert_eq!(view.chip, "To: Codex · working");
        assert_eq!(view.hint.as_deref(), Some("Added to Codex's work"));
        assert!(view.working && view.accepts_mid_run);

        // Picking "New Codex" sends fresh_agent_session: true and adopts the new thread.
        client.set_composer_target(
            "app:code1",
            ComposerTarget::NewAgent {
                agent: "codex".into(),
            },
        );
        assert_eq!(
            client.composer_target_view(Some("app:code1"), true).chip,
            "To: New Codex"
        );
        assert_eq!(
            client.submit(Some("app:code1"), "Start a fresh task", None, None),
            Ok(true)
        );
        let sent = client.take_outgoing();
        assert!(matches!(
            &sent[..],
            [(_, Command::SendMessage {
                in_run: None,
                fresh_agent_session: true,
                start_from: None,
                worktree: None,
                model: Some(ModelChoice::Agent { agent }),
                ..
            })] if agent == "codex"
        ));
        // A second message before the new session's run shows asks for no
        // other new session: it goes to the conversation's agent, which
        // goes on after that run in its session.
        assert_eq!(
            client.submit(Some("app:code1"), "And add tests", None, None),
            Ok(true)
        );
        let sent = client.take_outgoing();
        assert!(matches!(
            &sent[..],
            [(
                _,
                Command::SendMessage {
                    in_run: None,
                    fresh_agent_session: false,
                    model: None,
                    ..
                }
            )]
        ));
        client.update(
            frame(
                r#"{"type":"event","seq":8,"at_ms":400,"session_id":"app:code1","event":{"type":"run_updated","run":{"id":"run-codex-fresh","session_id":"app:code1","label":"Fresh task","agent":"Codex","phase":"running","background":true,"started_at_ms":400,"accepts_mid_run":true}}}"#,
            ),
            &cx(Some("app:code1")),
        );
        assert_eq!(
            client.composer_target("app:code1"),
            ComposerTarget::Session {
                thread: "run-codex-fresh".into()
            }
        );
        assert_eq!(
            client.composer_target_view(Some("app:code1"), true).chip,
            "To: Codex 2 · working"
        );
    }

    /// A conversation set to a coding agent, with that agent's models
    /// listed and its session `run-agy-1` (`phase`) there.
    fn agy_conversation(phase: &str) -> Client {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(Some("app:code1")));
        let sent = client.take_outgoing();
        let list_models_id = sent
            .iter()
            .find_map(|(id, cmd)| matches!(cmd, Command::ListModels).then(|| id.clone()))
            .unwrap_or_else(|| {
                client.refresh_models();
                client.take_outgoing().pop().unwrap().0
            });
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{list_models_id}","result":{{"type":"models","options":{{"providers":[],"agents":[{{"id":"claude","name":"Claude Code"}},{{"id":"agy","name":"Antigravity CLI"}}]}}}}}}"#
            )),
            &cx(Some("app:code1")),
        );
        let ended = if phase == "running" {
            ""
        } else {
            r#","ended_at_ms":150,"can_continue":true"#
        };
        client.update(
            frame(&format!(
                r#"{{"type":"snapshot","seq":5,"state":{{"sessions":[{{"id":"app:code1","channel":"app","title":"Fix parser","writable":true,"project_id":"proj-1","agent":"agy"}}],"running_tasks":[],"pending_approvals":[],"runs":[{{"id":"run-agy-1","session_id":"app:code1","label":"First pass","agent":"Antigravity CLI","phase":"{phase}","background":true,"started_at_ms":100{ended}}}]}}}}"#
            )),
            &cx(Some("app:code1")),
        );
        client.session_models.insert(
            "app:code1".into(),
            Read::Ready(SessionModel {
                session_id: "app:code1".into(),
                model: ModelChoice::Agent {
                    agent: "agy".into(),
                },
                effort: Effort::Auto,
            }),
        );
        client.take_outgoing();
        client
    }

    /// The owner hands a conversation to another coding agent: the message
    /// sets the conversation to it without asking for a fresh session (the
    /// daemon goes on in that agent's own earlier session there, or starts
    /// one with the conversation handed over), the conversation shows as
    /// that agent's at once, and the composer follows the agent's run.
    #[test]
    fn continuing_with_another_agent_makes_it_the_lead_and_sends_the_request_again() {
        let mut client = agy_conversation("stopped");
        assert_eq!(
            client.continue_with("app:code1", "codex", "Fix the parser"),
            Ok(true)
        );
        let sent = client.take_outgoing();
        assert!(matches!(
            &sent[..],
            [(_, Command::SendMessage {
                session_id: Some(session),
                in_run: None,
                fresh_agent_session: false,
                model: Some(ModelChoice::Agent { agent }),
                text,
                ..
            })] if agent == "codex" && session == "app:code1" && text == "Fix the parser"
        ));
        assert_eq!(
            client.model_of(Some("app:code1")).0,
            ModelChoice::Agent {
                agent: "codex".into()
            }
        );
        // Nothing to send: nothing goes.
        assert_eq!(client.continue_with("app:code1", "claude", "  "), Ok(false));
    }

    #[test]
    fn switching_agent_hands_the_conversation_over_and_follows_its_run() {
        let mut client = agy_conversation("stopped");
        client.set_composer_target(
            "app:code1",
            ComposerTarget::SwitchAgent {
                agent: "claude".into(),
            },
        );
        let view = client.composer_target_view(Some("app:code1"), true);
        assert_eq!(view.chip, "To: Claude Code");
        assert_eq!(
            view.hint.as_deref(),
            Some("Claude Code leads this conversation from your next message")
        );
        assert!(view.shows_recipient && !view.working);

        assert_eq!(
            client.submit(Some("app:code1"), "Go on from there", None, None),
            Ok(true)
        );
        let sent = client.take_outgoing();
        assert!(matches!(
            &sent[..],
            [(_, Command::SendMessage {
                session_id: Some(session),
                in_run: None,
                fresh_agent_session: false,
                model: Some(ModelChoice::Agent { agent }),
                ..
            })] if agent == "claude" && session == "app:code1"
        ));
        assert_eq!(
            client.model_of(Some("app:code1")).0,
            ModelChoice::Agent {
                agent: "claude".into()
            }
        );
        // Sent: nothing more is promised while its run is on its way.
        let view = client.composer_target_view(Some("app:code1"), true);
        assert_eq!(view.chip, "To: Claude Code");
        assert_eq!(view.hint, None);
        // The earlier agent's run published again is not the new agent's.
        client.update(
            frame(
                r#"{"type":"event","seq":6,"at_ms":300,"session_id":"app:code1","event":{"type":"run_updated","run":{"id":"run-agy-1","session_id":"app:code1","label":"First pass","agent":"Antigravity CLI","phase":"stopped","background":true,"started_at_ms":100,"ended_at_ms":150,"can_continue":true}}}"#,
            ),
            &cx(Some("app:code1")),
        );
        assert_eq!(
            client.composer_target("app:code1"),
            ComposerTarget::SwitchAgent {
                agent: "claude".into()
            }
        );
        client.update(
            frame(
                r#"{"type":"event","seq":7,"at_ms":400,"session_id":"app:code1","event":{"type":"run_updated","run":{"id":"run-claude-1","session_id":"app:code1","label":"Go on","agent":"Claude Code","phase":"running","background":true,"started_at_ms":400}}}"#,
            ),
            &cx(Some("app:code1")),
        );
        assert_eq!(
            client.composer_target("app:code1"),
            ComposerTarget::Session {
                thread: "run-claude-1".into()
            }
        );
        assert_eq!(
            client.composer_target_view(Some("app:code1"), true).chip,
            "To: Claude Code · working"
        );
    }

    /// While the conversation's agent still works, the new lead
    /// starts after it: the composer says so.
    #[test]
    fn switching_agent_mid_run_says_it_takes_over_after() {
        let mut client = agy_conversation("running");
        client.set_composer_target(
            "app:code1",
            ComposerTarget::SwitchAgent {
                agent: "claude".into(),
            },
        );
        assert_eq!(
            client
                .composer_target_view(Some("app:code1"), true)
                .hint
                .as_deref(),
            Some("Claude Code leads once Antigravity CLI finishes")
        );
    }

    /// The daemon refuses the switch (the agent is out of usage): the
    /// conversation shows as its earlier agent's again and the composer
    /// goes back to it.
    #[test]
    fn a_refused_switch_leaves_the_conversation_with_its_agent() {
        let mut client = agy_conversation("stopped");
        client.set_composer_target(
            "app:code1",
            ComposerTarget::SwitchAgent {
                agent: "claude".into(),
            },
        );
        assert_eq!(
            client.submit(Some("app:code1"), "Go on from there", None, None),
            Ok(true)
        );
        let id = client.take_outgoing()[0].0.clone();
        client.update(
            frame(&format!(
                r#"{{"type":"error","request_id":"{id}","error":{{"code":"invalid","message":"Claude Code is out of usage on its plan","retryable":false}}}}"#
            )),
            &cx(Some("app:code1")),
        );
        assert_eq!(
            client.model_of(Some("app:code1")).0,
            ModelChoice::Agent {
                agent: "agy".into()
            }
        );
        assert_eq!(
            client.composer_target("app:code1"),
            ComposerTarget::Session {
                thread: "run-agy-1".into()
            }
        );
        assert!(client.sending("app:code1").is_empty());
    }

    /// Setting a conversation to another agent is a switch (its own earlier
    /// session there goes on); the same agent again is a new session of it.
    #[test]
    fn setting_a_conversation_to_another_agent_switches_it() {
        let mut client = agy_conversation("stopped");
        client.set_session_model(
            Some("app:code1"),
            Some(ModelChoice::Agent {
                agent: "claude".into(),
            }),
            None,
        );
        assert_eq!(
            client.composer_target("app:code1"),
            ComposerTarget::SwitchAgent {
                agent: "claude".into()
            }
        );
        client.set_session_model(
            Some("app:code1"),
            Some(ModelChoice::Agent {
                agent: "claude".into(),
            }),
            None,
        );
        assert_eq!(
            client.composer_target("app:code1"),
            ComposerTarget::NewAgent {
                agent: "claude".into()
            }
        );
    }

    /// A message sent shows at once, as sending, until the daemon shows
    /// it back with its turn (live 2026-11-26: a follow-up to a coding
    /// agent took seconds to appear, and looked lost).
    #[test]
    fn a_sent_message_shows_as_sending_until_the_daemon_shows_it_back() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.take_outgoing();
        assert_eq!(
            client.follow_up("app:s1", "cli-agent-1", " did you review it? "),
            Ok(true)
        );
        let id = client.take_outgoing()[0].0.clone();
        assert_eq!(client.sending("app:s1").len(), 1);
        assert_eq!(client.sending("app:s1")[0].text, "did you review it?");
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{id}","result":{{"type":"message_accepted","session_id":"app:s1"}}}}"#
            )),
            &cx(Some("app:s1")),
        );
        assert!(
            client.sending("app:s1")[0].accepted,
            "still sending once accepted"
        );
        // Someone else's message in the conversation is not this one.
        client.update(
            frame(r#"{"type":"event","seq":1,"at_ms":1,"session_id":"app:s1","event":{"type":"user_message","session_id":"app:s1","text":"other","origin":"app"}}"#),
            &cx(Some("app:s1")),
        );
        assert_eq!(client.sending("app:s1").len(), 1);
        client.update(
            frame(r#"{"type":"event","seq":2,"at_ms":2,"session_id":"app:s1","event":{"type":"user_message","session_id":"app:s1","text":"did you review it?","origin":"app"}}"#),
            &cx(Some("app:s1")),
        );
        assert!(
            client.sending("app:s1").is_empty(),
            "shown back: one line, not two"
        );
    }

    /// A refused send stops showing as sending; so does one the daemon
    /// answered without a turn, or found in the history read again.
    #[test]
    fn a_sending_message_settles_when_refused_answered_or_read_again() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.take_outgoing();

        client.ask("app:s1", "hello".into());
        let id = client.take_outgoing()[0].0.clone();
        client.update(
            frame(&format!(
                r#"{{"type":"error","request_id":"{id}","error":{{"code":"invalid","message":"No","retryable":false}}}}"#
            )),
            &cx(None),
        );
        assert!(client.sending("app:s1").is_empty());

        client.ask("app:s1", "stop".into());
        let id = client.take_outgoing()[0].0.clone();
        let answer = r#"{"type":"event","seq":3,"at_ms":3,"session_id":"app:s1","event":{"type":"assistant_message","session_id":"app:s1","text":"Nothing is running."}}"#;
        // Not accepted yet: a reply then is not its answer.
        client.update(frame(answer), &cx(None));
        assert_eq!(client.sending("app:s1").len(), 1);
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{id}","result":{{"type":"message_accepted","session_id":"app:s1"}}}}"#
            )),
            &cx(None),
        );
        client.update(
            frame(&answer.replace(r#""seq":3"#, r#""seq":4"#)),
            &cx(None),
        );
        assert!(client.sending("app:s1").is_empty());

        client.ask("app:s1", "again".into());
        let id = client.take_outgoing()[0].0.clone();
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{id}","result":{{"type":"message_accepted","session_id":"app:s1"}}}}"#
            )),
            &cx(None),
        );
        client.update(
            frame(r#"{"type":"ack","request_id":"h1","result":{"type":"history","session_id":"app:s1","messages":[{"id":"m1","role":"user","text":"again","at_ms":5}]}}"#),
            &cx(None),
        );
        assert!(client.sending("app:s1").is_empty());
    }

    #[test]
    fn memories_lifecycle_edit_archive_restore_and_forget_updates_state_and_overlaps() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.update(
            frame(
                r#"{"type":"welcome","version":{"major":1,"minor":61},"owner":{},"latest_seq":0}"#,
            ),
            &cx(None),
        );
        client.take_outgoing();
        assert!(client.can_manage_memories());

        client.refresh_memories();
        let req_id = client.take_outgoing()[0].0.clone();
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{req_id}","result":{{"type":"memories","total":2,"memories":[{{"id":"-10","category":"user","key":"preferred_name","value":"Alice","source":"canonical:user_stated","updated_ms":200,"editable":true,"kind":"canonical"}},{{"id":"42","category":"preference","key":"address_as","value":"Call owner Alice","source":"inferred","updated_ms":100,"editable":true,"kind":"fact","overlaps_with":"-10"}}],"archived":[{{"id":"7","category":"project","key":"old_host","value":"staging.acme.example","source":"derived","updated_ms":50,"archived":true,"editable":false,"kind":"fact"}}]}}}}"#
            )),
            &cx(None),
        );
        let Read::Ready(state) = &client.memories else {
            panic!("memories should be ready");
        };
        assert_eq!(state.total, Some(2));
        assert_eq!(state.items.len(), 2);
        assert_eq!(state.archived.len(), 1);

        // Edit active memory inline.
        client.edit_memory("-10", "Alicia");
        let (edit_req, edit_cmd) = client.take_outgoing().pop().unwrap();
        assert!(matches!(
            edit_cmd,
            Command::EditMemory { ref memory_id, ref value } if memory_id == "-10" && value == "Alicia"
        ));
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{edit_req}","result":{{"type":"memory_updated","memory":{{"id":"-10","category":"user","key":"preferred_name","value":"Alicia","source":"canonical:user_stated","updated_ms":300,"editable":true,"kind":"canonical"}}}}}}"#
            )),
            &cx(None),
        );
        // Clear the quiet follow-up refresh so later assertions stay deterministic.
        let refresh_req = client.take_outgoing().pop().unwrap().0;
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{refresh_req}","result":{{"type":"memories","total":2,"memories":[{{"id":"-10","category":"user","key":"preferred_name","value":"Alicia","source":"canonical:user_stated","updated_ms":300,"editable":true,"kind":"canonical"}},{{"id":"42","category":"preference","key":"address_as","value":"Call owner Alice","source":"inferred","updated_ms":100,"editable":true,"kind":"fact"}}],"archived":[{{"id":"7","category":"project","key":"old_host","value":"staging.acme.example","source":"derived","updated_ms":50,"archived":true,"editable":false,"kind":"fact"}}]}}}}"#
            )),
            &cx(None),
        );
        let Read::Ready(state) = &client.memories else {
            panic!();
        };
        assert_eq!(state.items[0].value, "Alicia");
        assert_eq!(state.items[1].overlaps_with, None);

        // Failed mutation surfaces Effect::Say instead of polluting state.notice.
        client.edit_memory("-10", "Bad value");
        let (bad_req, _) = client.take_outgoing().pop().unwrap();
        let effects = client.update(
            frame(&format!(
                r#"{{"type":"error","request_id":"{bad_req}","error":{{"code":"invalid","message":"Invalid value","retryable":false}}}}"#
            )),
            &cx(None),
        );
        assert!(
            effects
                .iter()
                .any(|e| matches!(e, Effect::Say(msg) if msg == "Invalid value")),
            "{effects:?}"
        );
        assert!(client.state.notice.is_none());

        // Archive flat memory 42 -> moves to archived and decrements total.
        client.archive_memory("42");
        let (arch_req, arch_cmd) = client.take_outgoing().pop().unwrap();
        assert!(matches!(
            arch_cmd,
            Command::ArchiveMemory { ref memory_id } if memory_id == "42"
        ));
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{arch_req}","result":{{"type":"memory_archived","memory_id":"42"}}}}"#
            )),
            &cx(None),
        );
        let Read::Ready(state) = &client.memories else {
            panic!();
        };
        assert_eq!(state.total, Some(1));
        assert_eq!(state.items.len(), 1);
        assert_eq!(state.archived.len(), 2);
        assert!(state.archived.iter().any(|m| m.id == "42" && m.archived));

        // Restore memory 7 -> moves back to active and increments total.
        client.restore_memory("7");
        let (rest_req, rest_cmd) = client.take_outgoing().pop().unwrap();
        assert!(matches!(
            rest_cmd,
            Command::RestoreMemory { ref memory_id } if memory_id == "7"
        ));
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{rest_req}","result":{{"type":"memory_restored","memory":{{"id":"7","category":"project","key":"old_host","value":"staging.acme.example","source":"derived","updated_ms":400,"archived":false,"editable":true,"kind":"fact"}}}}}}"#
            )),
            &cx(None),
        );
        client.take_outgoing();
        let Read::Ready(state) = &client.memories else {
            panic!();
        };
        assert_eq!(state.total, Some(2));
        assert_eq!(state.items.len(), 2);
        assert_eq!(state.archived.len(), 1);

        // Forget archived memory 42 -> removes from archived without changing active total.
        client.forget_memory("42");
        let (forget_req, _) = client.take_outgoing().pop().unwrap();
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{forget_req}","result":{{"type":"forgotten","memory_id":"42"}}}}"#
            )),
            &cx(None),
        );
        client.take_outgoing();
        let Read::Ready(state) = &client.memories else {
            panic!();
        };
        assert_eq!(state.total, Some(2));
        assert!(state.archived.is_empty());

        // Reconnect clears any wedged memories_request and refreshes.
        client.update(Update::Connected, &cx(None));
        let sent = client.take_outgoing();
        assert!(
            sent.iter()
                .any(|(_, cmd)| matches!(cmd, Command::ListMemories)),
            "expected reconnect to re-send ListMemories"
        );
    }

    #[test]
    fn memories_triage_merge_dismiss_and_confirm_update_state_without_full_refresh() {
        let mut client = Client::new();
        client.update(Update::Connected, &cx(None));
        client.update(
            frame(
                r#"{"type":"welcome","version":{"major":1,"minor":74},"owner":{},"latest_seq":0}"#,
            ),
            &cx(None),
        );
        client.take_outgoing();
        assert!(client.can_triage_memories());

        client.refresh_memories();
        let req_id = client.take_outgoing()[0].0.clone();
        client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{req_id}","result":{{"type":"memories","total":3,"memories":[{{"id":"10","category":"preference","key":"website_design_preference","value":"Prefers polished designs","source":"consolidation","updated_ms":300,"editable":true}},{{"id":"11","category":"preference","key":"website_design_quality","value":"Prefers nice polished websites","source":"consolidation","updated_ms":200,"editable":true,"overlaps_with":"10"}},{{"id":"12","category":"preference","key":"editor","value":"Uses Helix","source":"inferred","updated_ms":100,"editable":true,"overlaps_with":"10"}}],"archived":[]}}}}"#
            )),
            &cx(None),
        );

        // 1. Merge 11 into 10 -> removes 11, decrements total, does not force ListMemories.
        client.merge_memory("11", "10");
        let (merge_req, merge_cmd) = client.take_outgoing().pop().unwrap();
        assert!(matches!(
            merge_cmd,
            Command::MergeMemory { ref fold_id, ref keep_id } if fold_id == "11" && keep_id == "10"
        ));
        let out = client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{merge_req}","result":{{"type":"memory_merged","fold_id":"11","keep_id":"10"}}}}"#
            )),
            &cx(None),
        );
        assert!(
            out.iter()
                .any(|e| matches!(e, Effect::Say(s) if s == "Merged"))
        );
        assert!(client.take_outgoing().is_empty());
        let Read::Ready(state) = &client.memories else {
            panic!();
        };
        assert_eq!(state.total, Some(2));
        assert_eq!(state.items.len(), 2);
        assert!(!state.items.iter().any(|m| m.id == "11"));

        // 2. Dismiss overlap on 12 vs 10 -> clears overlaps_with locally.
        client.dismiss_memory_overlap("12", "10");
        let (dismiss_req, dismiss_cmd) = client.take_outgoing().pop().unwrap();
        assert!(matches!(
            dismiss_cmd,
            Command::DismissMemoryOverlap { ref memory_id, ref other_id } if memory_id == "12" && other_id == "10"
        ));
        let out = client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{dismiss_req}","result":{{"type":"memory_overlap_dismissed","memory_id":"12","other_id":"10"}}}}"#
            )),
            &cx(None),
        );
        assert!(
            out.iter()
                .any(|e| matches!(e, Effect::Say(s) if s == "Kept both"))
        );
        assert!(client.take_outgoing().is_empty());
        let Read::Ready(state) = &client.memories else {
            panic!();
        };
        assert_eq!(state.items[1].overlaps_with, None);

        // 3. Confirm inferred memory 12 -> updates source to user_stated in place.
        client.confirm_memory("12");
        let (confirm_req, confirm_cmd) = client.take_outgoing().pop().unwrap();
        assert!(matches!(
            confirm_cmd,
            Command::ConfirmMemory { ref memory_id } if memory_id == "12"
        ));
        let out = client.update(
            frame(&format!(
                r#"{{"type":"ack","request_id":"{confirm_req}","result":{{"type":"memory_confirmed","memory":{{"id":"12","category":"preference","key":"editor","value":"Uses Helix","source":"user_stated","updated_ms":400,"editable":true}}}}}}"#
            )),
            &cx(None),
        );
        assert!(
            out.iter()
                .any(|e| matches!(e, Effect::Say(s) if s == "Confirmed"))
        );
        assert!(client.take_outgoing().is_empty());
        let Read::Ready(state) = &client.memories else {
            panic!();
        };
        assert_eq!(state.items[1].source, "user_stated");
    }
}

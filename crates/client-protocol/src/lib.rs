//! # aidaemon-client-protocol
//!
//! The wire types of the AIDaemon Client Protocol v1, spoken between the
//! daemon's Client Gateway (`/client/v1`) and the owner's own clients: a
//! terminal UI, a web page, a desktop or phone app, a watch.
//!
//! Every frame is one JSON object with a `type` tag. Three families:
//!
//! - commands, client to daemon ([`ClientFrame::Command`]), each with a
//!   client-chosen `request_id`;
//! - replies, matched by that id: exactly one [`ServerFrame::Ack`] or
//!   [`ServerFrame::Error`] per command;
//! - events, daemon to client ([`ServerFrame::Event`]), ordered by a
//!   per-owner, gap-free `seq`. Ephemeral events (turn status) carry no
//!   `seq` and are never replayed.
//!
//! The same commands go over plain HTTP (`POST /client/v1/commands` takes a
//! [`ClientFrame::Command`] and answers with an ack or error frame) and the
//! same events long-poll (`GET /client/v1/events?since=<seq>&wait=<s>`
//! answers with an [`EventsPage`]).
//!
//! These types are the source of truth: [`schema`] generates the JSON Schema
//! checked in at `schemas/client-protocol/v1.schema.json`, from which
//! non-Rust clients generate theirs. Internal daemon types never go on the
//! wire directly; the gateway maps them onto these.
//!
//! Compatibility: within a major version, clients ignore unknown fields and
//! unknown event types (the Rust enums read them as `Unknown`). Adding an
//! optional field or a new event type is a minor bump; renaming, removing or
//! changing the meaning of a field is a major one.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub mod media;
pub mod participants;
pub mod shell;
pub mod unlock;

/// Most lines one `client_log` takes.
pub const CLIENT_LOG_MAX_LINES: usize = 200;
/// Longest line `client_log` takes, in bytes.
pub const CLIENT_LOG_MAX_LINE: usize = 2000;

/// The major version this crate speaks.
pub const PROTOCOL_MAJOR: u16 = 1;
/// The minor version this crate speaks.
pub const PROTOCOL_MINOR: u16 = 95;

/// Google Workspace Personal Mode setup link for a local loopback (desktop) OAuth client.
pub const GOOGLE_WORKSPACE_PERSONAL_MODE_DESKTOP_URL: &str = "https://console.cloud.google.com/auth/overview/personal?apis=ws,wsmcp,tasksmcp&clientType=desktop&isAgent=true";
/// Google Workspace Personal Mode setup link for a remote (web) OAuth client.
pub const GOOGLE_WORKSPACE_PERSONAL_MODE_WEB_URL: &str = "https://console.cloud.google.com/auth/overview/personal?apis=ws,wsmcp,tasksmcp&clientType=web&isAgent=true";

/// A protocol version. Same major: compatible.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct ProtocolVersion {
    pub major: u16,
    pub minor: u16,
}

impl ProtocolVersion {
    /// The version this crate speaks.
    pub const CURRENT: ProtocolVersion = ProtocolVersion {
        major: PROTOCOL_MAJOR,
        minor: PROTOCOL_MINOR,
    };

    /// Whether a peer speaking `self` can talk to one speaking `other`.
    pub fn compatible_with(self, other: ProtocolVersion) -> bool {
        self.major == other.major
    }
}

impl Default for ProtocolVersion {
    fn default() -> Self {
        Self::CURRENT
    }
}

// ---------------------------------------------------------------------------
// Frames
// ---------------------------------------------------------------------------

/// A frame from a client to the daemon.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ClientFrame {
    /// The first frame on a socket.
    Hello {
        version: ProtocolVersion,
        client: ClientInfo,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        capabilities: Vec<Capability>,
        /// The last `seq` the client applied; `None` for a client with no
        /// cache. Within the retention window the gateway replays every
        /// event after it, otherwise it sends a snapshot.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        resume_from: Option<u64>,
        /// The access token, for clients that cannot set an
        /// `Authorization` header on a WebSocket (browsers).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        token: Option<String>,
    },
    /// A command. Answered by exactly one ack or error with the same
    /// `request_id`; a retried id gets the original answer.
    Command {
        request_id: String,
        command: Command,
    },
    Ping,
}

/// A frame from the daemon to a client.
// Wire values live briefly between parse and use; boxing would only make
// them clumsier to build and match.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ServerFrame {
    /// The answer to `hello`.
    Welcome {
        version: ProtocolVersion,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        server_capabilities: Vec<Capability>,
        owner: OwnerInfo,
        /// The newest `seq` in the log when the socket opened.
        latest_seq: u64,
        /// First-run setup still to finish (protocol 1.5). `None`: the
        /// daemon is set up.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        setup: Option<SetupState>,
        /// Whether a model of AIDaemon's own is connected (protocol 1.68).
        /// `None`: an older daemon, which always has one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        model_connected: Option<bool>,
        /// Whether this device may connect a model (`model_setup`, protocol
        /// 1.68): only one that may use a shell here may. As the device
        /// stood when the socket opened; a changed standing closes the
        /// socket (a raise with no error, so the client resumes), and the
        /// next welcome says it. `None`: an older daemon, or
        /// not known; the client learns it from a refused step.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        may_connect_model: Option<bool>,
    },
    /// Everything a client needs when it cannot resume: drop the cache and
    /// start from this state. Events after `seq` follow.
    Snapshot {
        seq: u64,
        state: Snapshot,
    },
    Event {
        /// Per owner, gap-free; `None` for an ephemeral event.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        seq: Option<u64>,
        at_ms: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        session_id: Option<String>,
        event: Event,
    },
    Ack {
        request_id: String,
        result: CommandResult,
    },
    Error {
        /// `None` for an error that answers no command (a bad frame).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        request_id: Option<String>,
        error: ProtocolError,
    },
    Pong,
}

/// What a client is.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct ClientInfo {
    pub kind: ClientKind,
    /// The client program's name ("aidaemon-tui").
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    /// The device's name as the owner knows it ("Pixel 9").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device: Option<String>,
}

/// The kind of client, so the daemon can tailor what it sends and the owner
/// can see which device acted.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ClientKind {
    Tui,
    Web,
    Desktop,
    Mobile,
    /// A smartwatch: short actions, compact frames, a risk ceiling on what
    /// it may approve.
    Watch,
    /// A script or other program.
    Script,
    /// An e-ink reader paired over the bridge: a fixed small authority the
    /// daemon sets (protocol 1.62). Only the daemon records this kind; a
    /// client cannot pair as one.
    Eink,
    /// A VR headset's room (protocol 1.91): it watches, talks and approves,
    /// never more. Whatever its pairing asks for, the daemon grants it
    /// [`HEADSET_SCOPES`] at most, so it never reaches a shell or a live
    /// surface.
    Headset,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

/// An optional feature, named instead of a version bump. A client lists the
/// ones it wants in `hello`; the server lists the ones it offers in
/// `welcome`, and only those it offers apply.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Capability {
    /// Short frames: an approval's summary without its detail or card, no
    /// `turn_delta` or `turn_status`. The default for a watch.
    Compact,
    /// Streaming `turn_delta` events.
    Deltas,
    /// `goal_updated` events.
    Goals,
    /// Files with messages: `upload_file` before `send_message`, and the
    /// files of messages and replies, each with a `url` (protocol 1.11).
    Attachments,
    /// Push notifications through a relay.
    Push,
    /// The agent may move this connection's view (`view_action` events):
    /// open a session, show an approval or a piece of work, focus a pane.
    /// Sent only to the connection whose message started the turn, never
    /// replayed, and never able to answer, pair, send or stop anything.
    ViewActions,
    /// Live surfaces (protocol 1.30): `snapshot.surfaces`,
    /// `surface_updated` and `surface_closed` events, and the surface
    /// commands. Watching and controlling a surface also needs
    /// [`Scope::Control`].
    Surfaces,
    /// Conversation shells (protocol 1.42): `snapshot.shells`,
    /// `shell_updated` and `shell_closed` events, and the shell commands.
    /// Opening one also needs [`Scope::Control`] and a device that may
    /// answer every approval.
    Shells,
    /// The owner's own terminals (protocol 1.64): shells tied to no
    /// conversation (`session_id` empty) in `snapshot.shells` and the
    /// shell events, and `open_terminal`, `attach_shell` and
    /// `get_terminal_options`. Needs [`Capability::Shells`] too.
    Terminals,
    /// A voice session for the owner (protocol 1.91): `start_voice` gives a
    /// short-lived credential for a speech model whose setup the daemon
    /// fixed. Offered only while the daemon has a voice model configured.
    Voice,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

/// The daemon's owner, as the gateway knows them.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct OwnerInfo {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

// ---------------------------------------------------------------------------
// Commands
// ---------------------------------------------------------------------------

/// What a client asks the daemon to do.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Command {
    /// Start a session (no `session_id`) or continue one.
    SendMessage {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        session_id: Option<String>,
        text: String,
        /// Files uploaded beforehand; needs the `attachments` capability.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        attachments: Vec<AttachmentRef>,
        /// What to do with it when the session is already working
        /// (protocol 1.3). `None`: the agent reads it and decides.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        mid_run: Option<MidRun>,
        /// The project a new session starts in (protocol 1.10); ignored
        /// when continuing one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        project_id: Option<String>,
        /// The model the conversation answers with from this message on
        /// (protocol 1.16); absent: as it was. Only the app's own
        /// conversations take one. Naming a coding agent other than the
        /// one an existing conversation is set to switches it (protocol
        /// 1.78): the conversation, its project and where it works stay,
        /// and this message goes to that agent, which goes on in its own
        /// earlier session there (told what the conversation did since) or
        /// starts one, handed the conversation so far and the earlier
        /// agent's last run as the daemon recorded it. Refused, with
        /// nothing stored or sent, for an agent that is out of usage
        /// ([`AgentOption::out_of_usage`]).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        model: Option<ModelChoice>,
        /// How hard it thinks from this message on (protocol 1.16);
        /// absent: as it was.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        effort: Option<Effort>,
        /// The run or session thread this message addresses (protocol 1.48,
        /// extended in 1.55): the owner addresses that coding-agent session
        /// directly (continuing an idle session, steering a working one that
        /// accepts mid-run notes, or queuing after a working one that does
        /// not). Accepts either a thread id ([`RunSummary::thread`]) or a run
        /// id. Only the app's own conversations take one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        in_run: Option<String>,
        /// Start a fresh coding-agent session instead of continuing an
        /// earlier one of the same kind (protocol 1.55): set when the owner
        /// explicitly picks `"New <Agent>"` in the composer.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        fresh_agent_session: bool,
        /// The branch a new coding-agent conversation's own worktree starts
        /// from (protocol 1.69): another conversation's (`list_branches`),
        /// to build on its work; absent: the checkout's `HEAD`. Ignored when
        /// continuing a session.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        start_from: Option<String>,
        /// Whether a new coding-agent conversation works in a git worktree
        /// of its own, on its own branch, rather than in the project's
        /// folder (protocol 1.69); absent: the daemon's default. Ignored
        /// when continuing a session.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        worktree: Option<bool>,
    },
    /// Stop everything the session has running (`/cancel all`).
    StopTurn { session_id: String },
    ResolveApproval {
        approval_id: String,
        decision: ApprovalDecision,
    },
    /// Answer a dynamic multi-choice elicitation card with one of its offered
    /// `choice_id` values (protocol 1.85).
    ResolveElicitation {
        approval_id: String,
        choice_id: String,
    },
    /// Answer a [`CardAction::Unlock`] card with what this phone's own key
    /// made (protocol 1.95). Declining one is
    /// [`Self::ResolveApproval`], as for any card.
    AnswerUnlock {
        approval_id: String,
        answer: unlock::UnlockAnswer,
    },
    /// Stop one entry of the running-work list.
    CancelTask { task_id: String },
    /// What one run did, as its record keeps it (protocol 1.46): a coding
    /// agent's steps, plan, permission decisions and usage. Answers with
    /// `run`.
    GetRun { run_id: String },
    /// A conversation's teams of coding agents and their boards (protocol
    /// 1.73): every team its leads ran, with the newest posts. Answers with
    /// `board`.
    GetBoard { session_id: String },
    ListSessions {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cursor: Option<String>,
        #[serde(default = "default_limit")]
        limit: u32,
    },
    GetHistory {
        session_id: String,
        /// Messages before this one (its id); `None` for the newest.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        before: Option<String>,
        #[serde(default = "default_limit")]
        limit: u32,
    },
    /// Start the session afresh (`/clear`), keeping its history on record.
    ClearSession { session_id: String },
    /// An existing slash command, until it has a typed command of its own.
    RunSlash {
        session_id: String,
        /// Without the slash ("tasks").
        command: String,
        #[serde(default, skip_serializing_if = "String::is_empty")]
        args: String,
    },
    /// Running tasks, pending approvals and the last reply, in one call.
    GetGlance,
    /// The state a snapshot frame carries, on demand.
    GetSnapshot,
    /// How the daemon itself is doing: version, models, usage, schedules,
    /// background jobs, queues and health checks (protocol 1.2).
    GetSystem,
    /// Messages of every session whose text holds all of `query`'s words,
    /// newest first (protocol 1.3).
    SearchMessages {
        query: String,
        #[serde(default = "default_limit")]
        limit: u32,
    },
    /// The slash commands the owner can run, for a client's completion
    /// list (protocol 1.3).
    ListCommands,
    /// What the daemon remembers about the owner (protocol 1.3).
    ListMemories,
    /// Upload a file to send with a message (capability `attachments`,
    /// protocol 1.11): its bytes as standard base64. The reply's attachment
    /// goes in `send_message`'s `attachments`.
    UploadFile {
        name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        mime: Option<String>,
        data: String,
        /// The picture the owner drew marks over to make this one: its
        /// attachment `id`. The agent is told the marks are the owner's and
        /// where the unmarked picture is (protocol 1.25).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        marked_from: Option<String>,
    },
    /// Forget one remembered fact, by its `id` from `list_memories`.
    ForgetMemory { memory_id: String },
    /// Update one remembered fact's value in place (protocol 1.61).
    EditMemory { memory_id: String, value: String },
    /// Reversibly archive one remembered fact so it leaves active recall (protocol 1.61).
    ArchiveMemory { memory_id: String },
    /// Restore an archived memory back to active recall (protocol 1.61).
    RestoreMemory { memory_id: String },
    /// Fold duplicate memory `fold_id` into surviving memory `keep_id` (protocol 1.74).
    MergeMemory { fold_id: String, keep_id: String },
    /// Mark two overlapping memories as distinct so `Duplicate?` clears until either changes (protocol 1.74).
    DismissMemoryOverlap { memory_id: String, other_id: String },
    /// Confirm an inferred/derived memory as owner-verified without editing its text (protocol 1.74).
    ConfirmMemory { memory_id: String },
    /// The daemon's settings: every value its config file holds (secrets
    /// only as set or not), the settings it knows that are unset, its bots
    /// and MCP servers, and what waits for a reload or restart
    /// (protocol 1.4).
    GetSettings,
    /// Change the daemon's settings (protocol 1.4). A security-sensitive
    /// change asks for approval first, and the reply says so; its result
    /// then arrives as a `settings_updated` event.
    ChangeSettings { change: SettingsChange },
    /// Where first-run setup stands (protocol 1.5).
    GetSetup,
    /// A step of first-run setup (protocol 1.5). A daemon still in setup
    /// answers only this, `get_setup` and pings.
    Setup { action: SetupAction },
    /// A step of connecting a model on a running daemon (protocol 1.68):
    /// the model steps of first-run setup (`detect`, `use_found`,
    /// `sign_in`, `finish_sign_in`, `check_key`, `connect_model`). A model
    /// that passes its test is saved and applied at once. Answered with
    /// `model_setup`; channel actions are `invalid`.
    ModelSetup { action: SetupAction },
    /// The uncommitted changes in the git repositories a session worked
    /// in (protocol 1.9), for a client's code view.
    GetChanges { session_id: String },
    /// The owner's projects (protocol 1.10).
    ListProjects,
    /// A new project (protocol 1.10): a name, and the folder its
    /// conversations work in (any folder; none for a project without one).
    CreateProject {
        name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        path: Option<String>,
        /// Make `path` when it does not exist (protocol 1.24), after the
        /// owner confirmed it on a `folder_missing` error. Only folders
        /// under the daemon's home folder are made.
        #[serde(default, skip_serializing_if = "is_false")]
        create_folder: bool,
    },
    /// Rename a project or change its folder (protocol 1.10). `name` and
    /// `path` change only when given; an empty `path` removes the folder.
    UpdateProject {
        project_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        path: Option<String>,
        /// As `CreateProject`'s (protocol 1.24).
        #[serde(default, skip_serializing_if = "is_false")]
        create_folder: bool,
    },
    /// Delete a project (protocol 1.27): its conversations, goals and
    /// runs move to no project and its chat bots to none; its folder is
    /// left as it is. Answers with `projects`.
    DeleteProject { project_id: String },
    /// Put a session in a project, or take it out of every project
    /// (`project_id` absent) (protocol 1.10).
    SetSessionProject {
        session_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        project_id: Option<String>,
    },
    /// Send a chat bot's direct-message chats to a project, or to none
    /// (`project_id` absent) (protocol 1.12). `channel` is a session's
    /// `channel` (`telegram:coding_bot`). Answers with `projects`.
    SetChannelProject {
        channel: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        project_id: Option<String>,
    },
    /// Everything that runs on its own: scheduled work and reminders,
    /// watching automations and health checks (protocol 1.13). Answers with
    /// `automations`.
    ListAutomations,
    /// Pause, resume, cancel or run one automation now (protocol 1.13).
    /// Answers with `automations`: the list as it is after, and what
    /// happened.
    ChangeAutomation {
        automation_id: String,
        change: AutomationChange,
    },
    /// Change what an automation is called, when it runs or what its runs
    /// do (protocol 1.15); a field left out stays as it is. Only one whose
    /// summary carries `edit` takes it. Answers with `automations`.
    EditAutomation {
        automation_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        /// When it runs, in words ("every weekday at 9am").
        #[serde(default, skip_serializing_if = "Option::is_none")]
        when: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        instructions: Option<String>,
        /// What its runs tell the owner (protocol 1.15).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        notify: Option<AutomationNotify>,
    },
    /// The providers and models a conversation can be set to answer with
    /// (protocol 1.16). Answers with `models`.
    ListModels,
    /// The model and effort a conversation answers with (protocol 1.16).
    /// Answers with `session_model`.
    GetSessionModel { session_id: String },
    /// Set the model and effort an app conversation answers with from its
    /// next turn (protocol 1.16); a field left out stays as it is. Answers
    /// with `session_model`.
    SetSessionModel {
        session_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        model: Option<ModelChoice>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        effort: Option<Effort>,
    },
    /// Name a conversation (protocol 1.17); `title` absent or blank: back
    /// to the name taken from what was said. Answers with `reply`; the
    /// session's `session_updated` follows.
    RenameSession {
        session_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        title: Option<String>,
    },
    /// Name one of a conversation's agents (protocol 1.48): the agent
    /// session whose thread is `thread` (`RunSummary::thread`, or its first
    /// run's id), "Designer". `None` or blank: back to what it was started
    /// for. Answers with `reply`; `agent_renamed` follows.
    RenameAgent {
        session_id: String,
        thread: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
    },
    /// Archive a conversation, or bring it back (protocol 1.17). Answers
    /// with `reply`; `session_updated` follows.
    ArchiveSession { session_id: String, archived: bool },
    /// Delete a conversation for good (protocol 1.59): its running work
    /// stops and everything of it is erased (messages, runs, summaries,
    /// what clients were sent of it), as `/wipe` does. Facts already saved
    /// to memory are kept. Answers with `reply`; `session_deleted` follows.
    DeleteSession { session_id: String },
    /// Undo the uncommitted changes to one file of a session's changes
    /// (protocol 1.17): a changed or deleted file goes back to its last
    /// commit, a new one is removed. `root` and `path` as `get_changes`
    /// gave them. Answers with `changes`, as they are after.
    RevertFile {
        session_id: String,
        root: String,
        path: String,
    },
    /// Merge the branch of a conversation's own worktree (`root`, a
    /// repository of `get_changes` with `worktree`) into the branch its
    /// checkout has out (protocol 1.69). Uncommitted work in the worktree
    /// is committed to its branch first. A merge that conflicts is undone
    /// and refused, with the files. Answers with `changes`, as they are
    /// after.
    MergeWorktree { session_id: String, root: String },
    /// Take a conversation's worktree branch into its checkout (protocol
    /// 1.69): its uncommitted work committed, the worktree removed, and
    /// the checkout switched to the branch, where the conversation goes on
    /// working. Refused while the checkout has uncommitted changes.
    /// Answers with `changes`.
    CheckOutWorktree { session_id: String, root: String },
    /// The branches of a project's repository (protocol 1.69), for a new
    /// conversation's `send_message` `start_from`. Answers with `branches`.
    ListBranches { project_id: String },
    /// One folder of a project's files (protocol 1.32), read-only: what is
    /// in it, folders first. `path` is relative to the project's folder,
    /// `/`-separated; absent or empty: the folder itself. Files git ignores
    /// are left out unless `ignored`; `.git` never shows. Needs scope
    /// `chat`. Answers with `project_dir`.
    ListProjectFiles {
        project_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        path: Option<String>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        ignored: bool,
        /// The conversation whose files these are (protocol 1.70): one
        /// that works in a git worktree of its own reads that worktree,
        /// where its agent works, not the project's folder.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        session_id: Option<String>,
    },
    /// The folders in one folder of the daemon's computer (protocol 1.93),
    /// for choosing a project's folder from a device that cannot open the
    /// computer's own folder chooser (a phone, the web app, another
    /// computer). `path` is absolute, or `~` / `~/…` for the home folder;
    /// absent: the home folder. Folders only; hidden ones (a name starting
    /// with `.`) only when `hidden`. Needs scope `chat`, as naming a
    /// project's folder does. Answers with `folders`.
    ListFolders {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        path: Option<String>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        hidden: bool,
    },
    /// Make folder `name` in folder `parent` (protocol 1.93), as
    /// `list_folders` gave it; only inside the home folder, as a project's
    /// missing folder is. `name` is one folder's name, no `/`. Needs scope
    /// `chat`. Answers with `folders`, listing the new folder.
    MakeFolder { parent: String, name: String },
    /// One file of a project (protocol 1.32), read-only; `path` as
    /// `list_project_files`'s. A file that holds secrets, a binary one or
    /// one too large comes back without its text, and says why. Needs
    /// scope `chat`. Answers with `project_file`.
    ReadProjectFile {
        project_id: String,
        path: String,
        /// As `list_project_files`'s (protocol 1.70).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        session_id: Option<String>,
    },
    /// The messages waiting for a session's running work to end (protocol
    /// 1.17). Answers with `queued`.
    ListQueued { session_id: String },
    /// Change a waiting message's text, or take it out (`text` absent)
    /// (protocol 1.17). With `now` (protocol 1.41), a message sent to wait
    /// for its own turn (`after`) is given to the running work instead, as
    /// if it had been sent to be read now; `text` is then ignored and
    /// nothing is taken out. Answers with `queued`, as it is after.
    EditQueued {
        session_id: String,
        message_id: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        text: Option<String>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        now: bool,
    },
    /// Every live surface now (protocol 1.30, capability `surfaces`).
    /// Answers with `surfaces`.
    ListSurfaces,
    /// Watch a surface, and with `mode: control` take control of it
    /// (protocol 1.30; needs scope `control`). Answers with
    /// `surface_opened`: where to connect for frames.
    OpenSurface {
        surface_id: String,
        mode: SurfaceMode,
        #[serde(default)]
        accept: StreamAccept,
    },
    /// Stop watching (protocol 1.30). Answers with `reply`.
    CloseSurface { live_id: String },
    /// The conversation's shell, started in its folder when none runs
    /// (protocol 1.42, capability `shells`; scope `control` and a device
    /// that may answer every approval). `cols` and `rows` are the
    /// terminal's size in cells. Answers with `shell_opened`: where to
    /// connect for its output.
    OpenShell {
        session_id: String,
        cols: u16,
        rows: u16,
    },
    /// End a conversation's shell or a terminal (protocol 1.42). Answers
    /// with `reply`; `shell_closed` follows.
    CloseShell { shell_id: String },
    /// A new terminal of the owner's own (protocol 1.64, capability
    /// `terminals`; a device that may use a shell, or an e-ink reader
    /// granted `terminal`, in its home or a folder a project of its could
    /// be in): their login
    /// shell in `folder` (`None`: their home folder), with `program` (an id
    /// from `get_terminal_options`) started in it. Answers with
    /// `shell_opened`.
    OpenTerminal {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        program: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        folder: Option<String>,
        cols: u16,
        rows: u16,
    },
    /// Attach to a running shell or terminal by id (protocol 1.64), at
    /// this size. Answers with `shell_opened`.
    AttachShell {
        shell_id: String,
        cols: u16,
        rows: u16,
    },
    /// What a new terminal can run and where (protocol 1.64; whoever may
    /// start one). Answers with `terminal_options`.
    GetTerminalOptions,
    /// The owner's own terminals, running or ended (protocol 1.65; a device
    /// that may use a shell, or an e-ink reader granted `terminal`).
    /// Answers with `terminals`.
    ListTerminals,
    /// Terminal `shell_id`'s screen as text (protocol 1.65; as
    /// `list_terminals`). Answers with `terminal_screen`.
    ReadTerminal { shell_id: String },
    /// Send terminal `shell_id` a line or a key (protocol 1.65; as
    /// `list_terminals`), for a client without a live terminal. Answers
    /// with `terminal_screen`, a moment after.
    TypeInTerminal {
        shell_id: String,
        input: TerminalInput,
    },
    /// Lines a client wrote about itself for debugging it (protocol 1.66):
    /// how its input, drawing and screens behave on its device. The daemon
    /// appends them to its own log under the device's id, nothing more:
    /// no agent reads them and nothing runs. At most
    /// [`CLIENT_LOG_MAX_LINES`] lines of [`CLIENT_LOG_MAX_LINE`] bytes.
    /// Answers with `logged`.
    ClientLog { lines: Vec<String> },
    /// Let e-ink reader `device_id` read and type into the owner's
    /// terminals, or stop it (protocol 1.65): only at Full access, and
    /// only the owner's local token or a device that may answer every
    /// approval, never a reader. Changing its level takes it away. Answers
    /// with `devices`.
    SetEinkTerminal { device_id: String, allowed: bool },
    /// Take control of a surface (protocol 1.30; scope `control`).
    /// Answers with `surface_control`.
    TakeControl { surface_id: String },
    /// Give a surface back to the agent (protocol 1.30). Answers with
    /// `surface_control`.
    ReleaseControl { surface_id: String },
    /// Point the agent at what is at `(x, y)` (fractions of the frame) on a
    /// surface, with an optional `note` (protocol 1.31; scopes `chat` and
    /// `control`). The daemon says what is there and sends it, as the
    /// owner's message, to the surface's conversation. Answers with
    /// `message_accepted`.
    PointAt {
        surface_id: String,
        x: f64,
        y: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        note: Option<String>,
    },
    /// Offer this device's own screen as a live surface (protocol 1.31;
    /// scope `control`): another computer the owner paired shares its
    /// display. Answers with `screen_shared`: where to connect to send
    /// frames and take input.
    ShareScreen {
        /// What the owner calls this screen ("Studio Mac").
        name: String,
        width: u32,
        height: u32,
    },
    /// The paired devices (protocol 1.31). Answers with `devices`.
    ListDevices,
    /// What a paired device may do (protocol 1.31): only from the daemon's
    /// own computer (its local token), so a device never widens its own
    /// reach. Answers with `devices`, as they are after.
    SetDeviceScopes {
        device_id: String,
        scopes: Vec<Scope>,
    },
    /// Pair the e-ink reader whose screen shows `code` (protocol 1.62): the
    /// 25 Crockford Base32 characters it shows, spaces and dashes allowed.
    /// The owner's local token, or a device that may answer every approval
    /// (scope `approve`, no risk ceiling, not an e-ink reader). Answers with
    /// `eink_paired` once the reader finishes its handshake through the
    /// bridge (up to two minutes).
    PairEinkDevice { code: String },
    /// Pair the VR headset whose screen shows `code` (protocol 1.92): the
    /// twelve Crockford Base32 characters it shows, spaces and dashes
    /// allowed. Who may: as `pair_eink_device`. The daemon leaves the
    /// headset its pairing link, sealed with the code, and approves the
    /// headset as it redeems it (typing the code is the owner's word); a
    /// headset may watch, talk and approve, no more. Answers with
    /// `headset_paired` once it has, or a refusal after two minutes.
    PairHeadset { code: String },
    /// A voice session for the device asking (protocol 1.91, capability
    /// `voice`, scope `chat`): a single-use credential for the voice model,
    /// valid for one session started within a minute. The daemon fixes the
    /// model, its instructions and its tools in the credential, so a page
    /// cannot widen what the voice may do. Answers with `voice_session`.
    StartVoice,
    /// Set what e-ink reader `device_id` may do (protocol 1.63): the owner's
    /// local token, or a device that may answer every approval, never an
    /// e-ink reader. Applies at once, raising too: the device asking is
    /// trusted and changes another device, not itself. Answers with
    /// `eink_access_changed`.
    SetEinkAccess {
        device_id: String,
        level: EinkAccess,
    },
    /// Unpair device `device_id` (protocol 1.63): it loses access at once
    /// (its sockets and bridge connection close) and must pair again. The
    /// owner's local token, or a device that may answer every approval,
    /// never an e-ink reader, and never the device asking. Answers with
    /// `devices`, as they are after.
    RevokeDevice { device_id: String },
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

/// How a client opens a surface (protocol 1.30).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SurfaceMode {
    /// Watch; input is off.
    #[default]
    View,
    /// Watch and take control.
    Control,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

/// What a viewer can take (protocol 1.30). Every field is a ceiling; the
/// daemon may send less.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct StreamAccept {
    /// Codecs the client can draw, best first (`jpeg`, `png`). Empty: `jpeg`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub codecs: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_w: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_h: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_fps: Option<u32>,
    /// 10 to 100.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quality: Option<u8>,
    /// The room the viewer has for the picture, in its points (a phone's
    /// screen less the controls). While this device holds control, a
    /// surface that can lay itself out (a browser page) takes this size,
    /// so the picture fills the screen; it goes back to its own size when
    /// control goes back. Both or neither.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit_w: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit_h: Option<u32>,
}

/// A screen the agent works on that the owner can watch and control
/// (protocol 1.30).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct SurfaceInfo {
    pub id: String,
    pub kind: SurfaceKind,
    /// The conversation it belongs to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    /// From the page; show it as data, never as the app's own words.
    pub title: String,
    /// The host only, never a path or a query.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub site: Option<String>,
    pub width: u32,
    pub height: u32,
    pub controller: SurfaceController,
    /// The agent asked the owner to do something here and waits.
    #[serde(default)]
    pub handoff_pending: bool,
    /// Whether it takes pointer, key and text input.
    #[serde(default)]
    pub interactive: bool,
    /// A popup's parent surface.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opener: Option<String>,
}

/// What kind of screen a surface is (protocol 1.30).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SurfaceKind {
    /// A tab of the agent's browser.
    BrowserTab,
    /// A whole display of the daemon's computer.
    Desktop,
    Window,
    Node,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

/// Who acts on a surface now (protocol 1.30).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SurfaceController {
    Agent,
    /// The owner, from one device.
    Owner {
        device_id: String,
        /// The device's name, when the gateway knows it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        device: Option<String>,
    },
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

/// Where a client connects for a live session's frames (protocol 1.30).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct SurfaceTransport {
    pub kind: TransportKind,
    /// A path on the gateway's own origin.
    pub url: String,
    /// Sent as the first message on the socket, never in the URL. Single
    /// use, short lived, bound to this device and live session.
    pub ticket: String,
    pub codecs: Vec<String>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TransportKind {
    /// A WebSocket of binary frames (see [`media`]).
    WsFrames,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

/// A conversation's shell (protocol 1.42): a terminal on the daemon's
/// computer, started in the conversation's folder, that the owner and the
/// agent share.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct ShellInfo {
    pub id: String,
    /// Its conversation; empty for a terminal of the owner's own
    /// (protocol 1.64).
    #[serde(default)]
    pub session_id: String,
    /// What a terminal started in its shell, an id from
    /// `get_terminal_options` (protocol 1.64); `None`: just the shell.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub program: Option<String>,
    /// The folder it started in.
    pub folder: String,
    /// What the program called its window; show it as data.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub title: String,
    pub cols: u16,
    pub rows: u16,
    /// Absent while it runs; its exit code once it ended.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<u32>,
    pub started_at_ms: u64,
}

/// A terminal's screen as text (protocol 1.65): for a client that shows it
/// as text, not as a live terminal.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct TerminalScreen {
    pub shell: ShellInfo,
    /// Lines above the screen, then the screen's, trailing blanks left out.
    pub lines: Vec<String>,
    /// The cursor's line in `lines` and its column, from 0.
    pub cursor_line: u32,
    pub cursor_column: u16,
    /// A full-screen program (an editor, an agent's own interface) has the
    /// screen: there are no lines above it.
    pub full_screen: bool,
}

/// What a client without a live terminal sends one (protocol 1.65).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum TerminalInput {
    /// A line of text, then Enter. No control characters.
    Line { text: String },
    /// One key.
    Key { key: TerminalKey },
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

/// A key a client without a keyboard of its own sends (protocol 1.65).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TerminalKey {
    Enter,
    /// Interrupt (Ctrl+C).
    Interrupt,
    Escape,
    Tab,
    /// Shift+Tab, back-tab (protocol 1.67): a coding agent's next mode.
    ShiftTab,
    Backspace,
    Up,
    Down,
    Left,
    Right,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

impl TerminalKey {
    /// What the key sends to a terminal; `None` for one not known.
    pub fn bytes(self) -> Option<&'static str> {
        Some(match self {
            TerminalKey::Enter => "\r",
            TerminalKey::Interrupt => "\u{3}",
            TerminalKey::Escape => "\u{1b}",
            TerminalKey::Tab => "\t",
            TerminalKey::ShiftTab => "\u{1b}[Z",
            TerminalKey::Backspace => "\u{7f}",
            TerminalKey::Up => "\u{1b}[A",
            TerminalKey::Down => "\u{1b}[B",
            TerminalKey::Right => "\u{1b}[C",
            TerminalKey::Left => "\u{1b}[D",
            TerminalKey::Unknown => return None,
        })
    }
}

/// What a new terminal can run and where (protocol 1.64).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct TerminalOptions {
    /// The coding agents installed on the daemon's computer, each started
    /// in the terminal's shell as the owner would type it. A plain shell is
    /// always offered too.
    #[serde(default)]
    pub programs: Vec<AgentOption>,
    /// Folders to start in, most likely first: the owner's projects', then
    /// their home folder.
    #[serde(default)]
    pub folders: Vec<String>,
}

/// Where a client connects for a shell's output (protocol 1.42); see
/// [`shell`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct ShellTransport {
    /// A path on the gateway's own origin.
    pub url: String,
    /// Sent as the first message on the socket, never in the URL. Single
    /// use, short lived, bound to this device and shell.
    pub ticket: String,
}

/// The model a conversation answers with (protocol 1.16).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum ModelChoice {
    /// The daemon picks, turn by turn, as it does for every chat.
    #[default]
    Auto,
    /// This model of this provider (ids from `list_models`), every turn.
    Pinned { provider: String, model: String },
    /// This coding agent (an id from `list_models`' `agents`), every turn
    /// (protocol 1.49): each message goes straight to it in the
    /// conversation's project folder, with no model call first. Only a
    /// conversation in a project with a folder takes one.
    Agent { agent: String },
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

/// How hard the model thinks before it answers (protocol 1.16).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Effort {
    /// The model's own setting, raised by the daemon when it needs more.
    #[default]
    Auto,
    Low,
    Medium,
    High,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

/// What a conversation can be set to answer with (protocol 1.16).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct ModelOptions {
    /// The connected providers, the main one first, each listing only the
    /// models no earlier provider lists.
    pub providers: Vec<ModelProvider>,
    /// The coding agents installed and ready on the daemon's computer, the
    /// one it prefers first (protocol 1.49); an `agent` choice names one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub agents: Vec<AgentOption>,
}

/// A coding agent a code conversation can be set to (protocol 1.49).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct AgentOption {
    /// What an `agent` choice names it by.
    pub id: String,
    /// In plain words ("Claude Code", "Codex").
    pub name: String,
    /// The mark a client shows for it (protocol 1.53): the id of its
    /// maker's model provider ("anthropic", "openai", "gemini"). `None`: a
    /// generic agent mark.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mark: Option<String>,
    /// Its plan is out of usage now (protocol 1.78), as the agent itself
    /// said: a conversation cannot be switched to it until the usage
    /// resets, and a client says so instead of offering it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out_of_usage: Option<RunOutOfUsage>,
}

/// A connected provider, as a model picker lists it.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct ModelProvider {
    /// What a `pinned` choice names it by.
    pub id: String,
    /// In plain words ("Anthropic", "ChatGPT").
    pub name: String,
    pub billing: Billing,
    pub models: Vec<ModelOption>,
}

/// A model a conversation can be set to.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct ModelOption {
    pub id: String,
    /// The efforts it takes besides `auto`; empty: it takes none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub efforts: Vec<Effort>,
}

/// The model and effort a conversation answers with (protocol 1.16).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct SessionModel {
    pub session_id: String,
    pub model: ModelChoice,
    pub effort: Effort,
}

/// Where a message sent while its session works goes.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MidRun {
    /// Into the work running now: the agent takes it into account.
    Steer,
    /// After the work running now, as a turn of its own.
    Queue,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

fn is_false(value: &bool) -> bool {
    !*value
}

fn default_limit() -> u32 {
    50
}

/// A file with a message: one a client uploaded before sending it, or one
/// the daemon sent (a picture, a document).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct AttachmentRef {
    pub id: String,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mime: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<u64>,
    /// Where to fetch it, on the gateway's own origin
    /// (`/client/v1/files/...`). It needs no token: the path itself is the
    /// permission, so treat it like the file (protocol 1.11).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// A picture's size in pixels, so a client lays it out before it
    /// loads (protocol 1.12).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    /// The picture the owner marked up to make this one, by its `id`
    /// (`upload_file`'s `marked_from`; protocol 1.25).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub marked_from: Option<String>,
}

impl AttachmentRef {
    /// Whether it is a picture a client can show.
    pub fn is_image(&self) -> bool {
        self.mime
            .as_deref()
            .is_some_and(|m| m.starts_with("image/"))
    }
}

/// The answer to a command.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum CommandResult {
    /// `send_message`: the message was taken; what happens next arrives as
    /// events of `session_id`.
    MessageAccepted {
        session_id: String,
        /// The message started a session.
        #[serde(default)]
        new_session: bool,
    },
    /// `stop_turn` and `cancel_task`: what was stopped, in plain words, as
    /// read back afterwards.
    Stopped {
        report: String,
    },
    /// `resolve_approval`: this answer settled the approval.
    ApprovalResolved {
        approval_id: String,
        outcome: ApprovalOutcome,
    },
    Sessions {
        sessions: Vec<SessionSummary>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        next_cursor: Option<String>,
    },
    History {
        session_id: String,
        messages: Vec<HistoryMessage>,
        /// More, older messages exist.
        #[serde(default)]
        more: bool,
        /// The conversation's ended runs as the daemon kept them when each
        /// ended (protocol 1.46): which agents ran and how each ended, past
        /// a restart. A run the daemon still holds comes in its snapshot
        /// and events instead, which win.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        runs: Vec<RunSummary>,
        /// The names the owner gave its agents (protocol 1.48), by thread
        /// (`rename_agent`).
        #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
        agent_names: std::collections::BTreeMap<String, String>,
    },
    /// `clear_session` and `run_slash`: the command's reply.
    Reply {
        text: String,
    },
    Glance {
        glance: Glance,
    },
    Snapshot {
        seq: u64,
        state: Snapshot,
    },
    System {
        system: SystemStatus,
    },
    /// `search_messages`.
    SearchResults {
        hits: Vec<SearchHit>,
    },
    /// `list_commands`.
    Commands {
        commands: Vec<SlashCommand>,
    },
    /// `list_memories`.
    Memories {
        memories: Vec<MemoryItem>,
        /// Total active memories in the store before any truncation (protocol 1.61).
        /// Absent on older daemons.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        total: Option<u64>,
        /// Archived memories available for restore (protocol 1.61).
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        archived: Vec<MemoryItem>,
    },
    /// `client_log`: how many lines were written (protocol 1.66).
    Logged {
        lines: u32,
    },
    /// `forget_memory`: the fact is no longer recalled.
    Forgotten {
        memory_id: String,
    },
    /// `edit_memory`: the updated memory item (protocol 1.61).
    MemoryUpdated {
        memory: MemoryItem,
    },
    /// `archive_memory`: the memory left active recall and can be restored (protocol 1.61).
    MemoryArchived {
        memory_id: String,
    },
    /// `restore_memory`: the memory returned to active recall (protocol 1.61).
    MemoryRestored {
        memory: MemoryItem,
    },
    /// `merge_memory`: `fold_id` was folded into `keep_id` (protocol 1.74).
    MemoryMerged {
        fold_id: String,
        keep_id: String,
    },
    /// `dismiss_memory_overlap`: the pair was marked distinct (protocol 1.74).
    MemoryOverlapDismissed {
        memory_id: String,
        other_id: String,
    },
    /// `confirm_memory`: the memory was confirmed as owner-verified (protocol 1.74).
    MemoryConfirmed {
        memory: MemoryItem,
    },
    /// `upload_file`: the file is kept; send it with `send_message`.
    Uploaded {
        attachment: AttachmentRef,
    },
    /// `get_settings`.
    Settings {
        settings: Settings,
    },
    /// `change_settings`: done, or waiting for an approval.
    SettingsChanged {
        outcome: SettingsOutcome,
    },
    /// `get_setup` and `setup`: where setup stands now.
    Setup {
        setup: SetupState,
    },
    /// `model_setup` (protocol 1.68): where connecting a model stands.
    /// Never drives first-run setup.
    ModelSetup {
        setup: SetupState,
    },
    /// `get_changes`.
    Changes {
        changes: SessionChanges,
    },
    /// `list_branches` (protocol 1.69): the repository's local branches,
    /// the checked-out one first.
    Branches {
        project_id: String,
        branches: Vec<BranchInfo>,
    },
    /// `list_project_files` (protocol 1.32).
    ProjectDir {
        dir: ProjectDir,
    },
    /// `list_folders` and `make_folder` (protocol 1.93).
    Folders {
        listing: FolderListing,
    },
    /// `read_project_file` (protocol 1.32).
    ProjectFile {
        file: ProjectFile,
    },
    /// `list_projects` and `delete_project`.
    Projects {
        projects: Vec<ProjectSummary>,
    },
    /// `get_run`.
    Run {
        run: RunDetail,
    },
    /// `get_board` (protocol 1.73): the conversation's teams, newest last,
    /// and the newest posts of their boards, oldest first.
    Board {
        session_id: String,
        teams: Vec<TeamSummary>,
        posts: Vec<BoardPost>,
        /// Older posts were left out.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        more: bool,
    },
    /// `list_automations` and `change_automation`: every automation, next
    /// to run first; after a change, what happened (`note`) and whether it
    /// changed.
    Automations {
        automations: Vec<AutomationSummary>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        note: Option<String>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        changed: bool,
    },
    /// `create_project` and `update_project`: the project as it is now.
    Project {
        project: ProjectSummary,
    },
    /// `list_models` (protocol 1.16).
    Models {
        options: ModelOptions,
    },
    /// `get_session_model` and `set_session_model` (protocol 1.16).
    SessionModel {
        session_model: SessionModel,
    },
    /// `list_queued` and `edit_queued`: the session's waiting messages,
    /// oldest first (protocol 1.17).
    Queued {
        session_id: String,
        messages: Vec<QueuedMessage>,
    },
    /// `list_surfaces` (protocol 1.30).
    Surfaces {
        surfaces: Vec<SurfaceInfo>,
    },
    /// `open_surface` (protocol 1.30): connect to one of `transports`.
    SurfaceOpened {
        live_id: String,
        surface: SurfaceInfo,
        transports: Vec<SurfaceTransport>,
    },
    /// `take_control` and `release_control` (protocol 1.30): the surface
    /// as it is after.
    SurfaceControl {
        surface: SurfaceInfo,
    },
    /// `open_shell`, `open_terminal` and `attach_shell` (protocol 1.42):
    /// connect to `transport`.
    ShellOpened {
        shell: ShellInfo,
        transport: ShellTransport,
    },
    /// `get_terminal_options` (protocol 1.64).
    TerminalOptions {
        options: TerminalOptions,
    },
    /// `list_terminals` (protocol 1.65): the newest first.
    Terminals {
        terminals: Vec<ShellInfo>,
    },
    /// `read_terminal` and `type_in_terminal` (protocol 1.65).
    TerminalScreen {
        screen: TerminalScreen,
    },
    /// `share_screen` (protocol 1.31): connect to `url` (a path on the
    /// gateway) and send `ticket` first.
    ScreenShared {
        surface_id: String,
        url: String,
        ticket: String,
    },
    /// `list_devices` and `set_device_scopes` (protocol 1.31).
    Devices {
        devices: Vec<DeviceInfo>,
        /// This client may change what devices may do (it is on the
        /// daemon's own computer).
        #[serde(default)]
        can_change: bool,
        /// The device asking, when it is a paired one (protocol 1.63), so
        /// a list can mark it; `None` for the daemon's own computer.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        this_device: Option<String>,
    },
    /// `pair_eink_device` (protocol 1.62): the reader is paired, under the
    /// name it gave.
    EinkPaired {
        name: String,
    },
    /// `pair_headset` (protocol 1.92): the headset is paired, under the
    /// name it gave.
    HeadsetPaired {
        name: String,
    },
    /// `set_eink_access` (protocol 1.63): the reader's level now.
    /// `awaiting_approval` and `other_device` are kept for compatibility
    /// and never set: a change applies at once.
    EinkAccessChanged {
        device_id: String,
        level: EinkAccess,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        awaiting_approval: Option<String>,
        /// Only another device (or the owner at the computer) may approve it.
        #[serde(default)]
        other_device: bool,
    },
    /// `start_voice` (protocol 1.91): connect to `url` with `token` before
    /// `starts_before_ms`, and send `setup` as the session's first message.
    VoiceSession(VoiceSession),
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

/// A voice session the daemon arranged ([`CommandResult::VoiceSession`]).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct VoiceSession {
    /// The voice model's realtime socket, credential included (a URL: the
    /// browser's socket cannot carry a header).
    pub url: String,
    /// The single-use credential alone, for a client that sends it its own
    /// way.
    pub token: String,
    /// The model, as the session's setup names it (`models/<id>`).
    pub model: String,
    /// The session's first message, as the daemon fixed it in the
    /// credential: its instructions, tools and audio settings. The model
    /// holds the session to the credential's copy whatever is sent.
    pub setup: serde_json::Value,
    /// A session must start before this (ms since the epoch).
    pub starts_before_ms: u64,
    /// A started session ends by this (ms since the epoch).
    pub expires_at_ms: u64,
}

/// What an e-ink reader may do (protocol 1.63), chosen by the owner. Every
/// level keeps the reader's fixed command list and never reaches a shell,
/// settings, pairing, lasting grants or setup.
#[derive(
    Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum EinkAccess {
    /// Read only: conversations, runs, changes, projects.
    ViewOnly,
    /// Chat and approve medium-risk agent calls once; runs it starts or
    /// steers stay capped at medium risk.
    Limited,
    /// Chat and approve agent calls up to high risk once; its runs follow
    /// the owner's settings like any app message. The default.
    Full,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

/// A message that matched a search.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct SearchHit {
    pub session_id: String,
    pub message_id: String,
    /// `user` or `assistant`.
    pub role: String,
    /// The text around the first match, plain.
    pub snippet: String,
    pub at_ms: u64,
}

/// A slash command, as a completion list shows it.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct SlashCommand {
    /// Without the slash ("tasks").
    pub name: String,
    pub description: String,
}

/// One remembered fact.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct MemoryItem {
    pub id: String,
    pub category: String,
    pub key: String,
    pub value: String,
    /// Where it came from, in a word or two.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub source: String,
    pub updated_ms: u64,
    /// Short quote or context showing where this memory came from (protocol 1.61).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub excerpt: Option<String>,
    /// True when archived (hidden from active recall, restorable) (protocol 1.61).
    #[serde(default, skip_serializing_if = "is_false")]
    pub archived: bool,
    /// True when the value can be edited in place via `edit_memory` (protocol 1.61).
    #[serde(default, skip_serializing_if = "is_false")]
    pub editable: bool,
    /// Storage kind: absent for flat facts, `"canonical"` for structured personal
    /// memory (protocol 1.61).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    /// Id of another active memory this item appears to overlap or duplicate,
    /// for UI review hints (protocol 1.61).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overlaps_with: Option<String>,
}

// ---------------------------------------------------------------------------
// Code changes (protocol 1.9)
// ---------------------------------------------------------------------------

/// What a session changed in code: the git repositories its tools worked
/// in, each with its uncommitted changes. Empty when it worked in none.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct SessionChanges {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub repos: Vec<RepoChanges>,
    /// The last command the session ran after its last file change (a test
    /// or build, usually), and how it ended (protocol 1.12). `None` when no
    /// command ran since.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_check: Option<CheckRun>,
}

/// Something that runs on its own (protocol 1.13).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct AutomationSummary {
    pub id: String,
    pub kind: AutomationKind,
    /// The name the owner gave it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// What it does, in the owner's words.
    pub what: String,
    /// When it runs ("Every weekday at 9:00 AM ET").
    pub how_often: String,
    /// `active`, `paused`, `failed`, `awaiting_input`, `pending_confirmation`...
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_run_ms: Option<u64>,
    /// Its latest runs, newest first (a few): what it did, not only what
    /// it will do (protocol 1.14).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub recent_runs: Vec<AutomationRun>,
    /// The rest of its card, one `"<label>: <text>"` line each: what it may
    /// do, when it tells you, when it ends, its workspace and budget
    /// (protocol 1.15).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub details: Vec<String>,
    /// What can be changed here, as it is now; absent when it changes only
    /// by asking in a conversation (protocol 1.15).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edit: Option<AutomationEdit>,
    /// The conversation its runs work in (protocol 1.31): a run waiting for
    /// the owner on a live surface shows there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
}

/// An automation's changeable fields as they are now (protocol 1.15).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct AutomationEdit {
    /// When it runs, in the words it was set with ("every weekday at 9am").
    pub when: String,
    /// What its runs do; absent for a reminder, whose message is fixed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    /// What its runs tell the owner; absent for a reminder, which always
    /// does.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notify: Option<AutomationNotify>,
}

/// What a scheduled automation's runs tell the owner (protocol 1.15).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AutomationNotify {
    /// Every run's result.
    EveryRun,
    /// Only a run that found something new, or a problem.
    Changes,
    /// Only a run that failed or needs the owner.
    Problems,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

/// One run of an automation (protocol 1.14).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct AutomationRun {
    pub started_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finished_ms: Option<u64>,
    pub outcome: RunOutcome,
    /// What it found or did, or why it stopped, in a line or two.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
}

/// How a run ended, or that it has not yet.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RunOutcome {
    /// Waiting to start, or running now.
    Running,
    Done,
    Failed,
    /// It stopped on something it needs (an answer, access, a fix).
    Blocked,
    Cancelled,
    /// It was due but never ran: the daemon was not running then, and it
    /// was too late to catch up when it came back (protocol 1.28). Not a
    /// failure. An older client reads it as `Unknown`.
    Missed,
    /// It was cut off before it did anything outside (most often by a
    /// daemon restart) and tries again on its own (protocol 1.76). Not a
    /// failure. An older client reads it as `Unknown`.
    Interrupted,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AutomationKind {
    /// Runs an instruction or a reminder at set times.
    Scheduled,
    /// Works toward an objective within limits the owner approved.
    Watching,
    /// Checks a service, port, command or file on a schedule.
    Probe,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AutomationChange {
    Pause,
    Resume,
    Cancel,
    /// Scheduled work only.
    RunNow,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

/// A command a session ran to check its change (protocol 1.12).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct CheckRun {
    pub command: String,
    /// It exited with 0.
    pub passed: bool,
    /// Its exit code when it failed with one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
    pub at_ms: u64,
}

/// One repository's uncommitted changes against `HEAD`, the owner's and
/// other sessions' included: a working tree has no record of who made
/// them. `by_session` marks the files this session's tools wrote.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct RepoChanges {
    /// The repository's top directory, as an absolute path.
    pub root: String,
    /// The checked-out branch; `None` on a detached `HEAD`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<FileChange>,
    /// The unified diff of `files`, untracked files included.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub patch: String,
    /// `patch` was cut short to stay small enough to send.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub truncated: bool,
    /// Commits made on the checked-out branch since the session began
    /// working, newest first (protocol 1.60): a change an agent committed
    /// is no longer among `files`, and shows here.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub commits: Vec<RepoCommit>,
    /// `root` is the conversation's own git worktree, on a branch of its
    /// own (protocol 1.69): where its coding agent works instead of the
    /// checkout it was made from. `merge_worktree` and `check_out_worktree`
    /// act on it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worktree: Option<WorktreeOf>,
}

/// A branch of a project's repository (protocol 1.69).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct BranchInfo {
    pub name: String,
    /// The one the checkout has out.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub current: bool,
    /// The conversation whose own worktree branch it is, by session id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
}

/// The checkout a conversation's worktree belongs to (protocol 1.69).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct WorktreeOf {
    /// The checkout's top directory, as an absolute path.
    pub checkout: String,
    /// The branch checked out there, which a merge goes into; `None` on a
    /// detached `HEAD`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkout_branch: Option<String>,
    /// Everything the worktree's branch changed is in the checkout already
    /// (merged, squashed or fast-forwarded).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub merged: bool,
}

/// A commit in a repository the session worked in (protocol 1.60). Who
/// made it is not known: the owner may have committed in the same time.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct RepoCommit {
    /// The short commit id.
    pub id: String,
    /// The first line of its message.
    pub subject: String,
    /// Its changed files, relative to the repository's root.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<String>,
    /// Its unified diff, cut short when long.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub patch: String,
    pub at_ms: u64,
}

/// One changed file.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct FileChange {
    /// Relative to the repository's root, `/`-separated.
    pub path: String,
    pub status: FileStatus,
    /// Lines added and removed; 0 and 0 for a binary file.
    pub added: u32,
    pub removed: u32,
    /// This session's file tools wrote it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub by_session: bool,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FileStatus {
    Added,
    Modified,
    Deleted,
    Renamed,
    /// New, and not yet added to git.
    Untracked,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

// ---------------------------------------------------------------------------
// Project files (protocol 1.32)
// ---------------------------------------------------------------------------

/// One folder of a project's files.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct ProjectDir {
    pub project_id: String,
    /// Relative to the project's folder, `/`-separated; empty for the
    /// folder itself.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub path: String,
    /// Folders first, then files, each by name.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub entries: Vec<ProjectEntry>,
    /// The folder holds more than were sent.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub truncated: bool,
    /// The checked-out branch when the folder is in a git repository.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch: Option<String>,
}

/// One folder of the daemon's computer and the folders in it (protocol
/// 1.93), for choosing a folder from another device.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct FolderListing {
    /// Absolute, links resolved.
    pub path: String,
    /// The folder above; absent at the top of the disk.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent: Option<String>,
    /// The daemon's home folder, absolute.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub home: Option<String>,
    /// The folders in it, by name, case ignored.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub folders: Vec<FolderItem>,
    /// It holds more folders than were sent.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub truncated: bool,
    /// A folder may be made in it (`make_folder`): it is inside the home
    /// folder.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub can_make: bool,
}

/// A folder in a [`FolderListing`].
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct FolderItem {
    pub name: String,
    /// Its name starts with `.`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub hidden: bool,
    /// It is a git repository's top folder.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub repository: bool,
}

/// A file or folder in a [`ProjectDir`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct ProjectEntry {
    pub name: String,
    pub kind: EntryKind,
    /// A file's size.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modified_ms: Option<u64>,
    /// How a file differs from git's `HEAD`; `None` when it does not, or
    /// the folder is not in a repository.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<FileStatus>,
    /// A folder holding uncommitted changes.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub changed: bool,
    /// Git ignores it (sent only when asked for).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub ignored: bool,
    /// It holds secrets: its text is never sent.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub secret: bool,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EntryKind {
    Folder,
    File,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

/// One file of a project, as it is now.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct ProjectFile {
    pub project_id: String,
    pub path: String,
    pub size_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modified_ms: Option<u64>,
    /// A hash of the whole file's bytes (`sha256:<hex>`): what a later
    /// change to the file names as the version it was made against, so a
    /// file changed meanwhile is not overwritten.
    pub version: String,
    /// Its text (UTF-8); `None` when `withheld` says why not.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    /// `text` is only the file's start: the file is longer than is sent.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub truncated: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub withheld: Option<Withheld>,
    /// How it differs from git's `HEAD`, as in [`ProjectEntry::status`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<FileStatus>,
    /// Where to fetch the file itself, for one that is not text but can be
    /// shown (a picture, a PDF): a signed link, as a message's files have.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub link: Option<AttachmentRef>,
}

/// Why a [`ProjectFile`]'s text is not sent.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Withheld {
    /// Keys, credentials, env files: never shown.
    Secret,
    /// Not text.
    Binary,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

// ---------------------------------------------------------------------------
// Settings (protocol 1.4)
// ---------------------------------------------------------------------------

/// A secret's text: sent once, to be stored, and never shown or logged.
#[derive(Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(transparent)]
pub struct SecretText(pub String);

impl std::fmt::Debug for SecretText {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SecretText(***)")
    }
}

/// The daemon's settings, as the Settings page shows them.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct Settings {
    /// The config file the settings live in.
    pub config_path: String,
    /// The settings, by config table.
    pub groups: Vec<SettingGroup>,
    /// Bots connected at runtime (stored in the database, not the file).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bots: Vec<BotInfo>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mcp_servers: Vec<McpServerInfo>,
    /// Saved changes that take effect on a reload.
    #[serde(default)]
    pub reload_pending: bool,
    /// Saved changes that take effect on a restart.
    #[serde(default)]
    pub restart_pending: bool,
    /// What is scheduled or last happened to the database or the gateway's
    /// address, in plain words.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notices: Vec<String>,
    /// The database file.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub database_path: String,
    /// Whether the database is encrypted (its key can be rotated).
    #[serde(default)]
    pub database_encrypted: bool,
    /// The providers a failover entry can name (protocol 1.6), so the
    /// client offers a list rather than a preset id typed by hand.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub providers: Vec<ProviderOption>,
    /// The providers the daemon uses, main first, then each failover in
    /// the order it is tried (protocol 1.8).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub connected: Vec<ConnectedProvider>,
    /// A ChatGPT subscription sign-in is stored on the daemon's machine.
    #[serde(default)]
    pub chatgpt_signed_in: bool,
    /// A ChatGPT sign-in started from Settings, waiting for the owner.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sign_in: Option<SignIn>,
    /// The last key checked from Settings, with its account's models.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checked: Option<CheckedKey>,
    /// The coding agents the daemon can hand work to, each with how much
    /// it may do on its own (protocol 1.36).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub coding_agents: Vec<CodingAgent>,
    /// AIDaemon's own permission level: the most it, its sub-agents and
    /// every coding agent may do (protocol 1.43). `None`: a daemon from
    /// before levels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub permission_level: Option<PermissionLevel>,
    /// Read-only connector setup metadata (protocol 1.85): OAuth callback URL,
    /// loopback vs remote topology, Google Workspace Personal Mode deep-link,
    /// and scope bundles so Settings can show topology-aware setup guidance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub connector_setup: Option<Box<ConnectorSetupInfo>>,
    /// The daemon's version and what its update checks found (protocol
    /// 1.89). `None`: a daemon from before.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub updates: Option<UpdateStatus>,
    /// Using the Mac while it is locked (protocol 1.95). `None`: this
    /// daemon cannot (not a Mac, or not the signed Mac app).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub locked_use: Option<LockedUse>,
}

/// Whether AIDaemon may use the Mac while it is locked, each time after the
/// owner's phone approves (protocol 1.95).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct LockedUse {
    /// The Mac knows a phone's key and its unlock rule asks for it.
    #[serde(default)]
    pub on: bool,
    /// macOS's password window is open on the Mac.
    #[serde(default)]
    pub waiting: bool,
    /// Why the last change did not go through, in plain words.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// The daemon ships newer programs for it than the Mac has installed.
    #[serde(default)]
    pub outdated: bool,
}

/// The daemon's version and what its last update check found (protocol
/// 1.89).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct UpdateStatus {
    /// The daemon's version.
    pub current: String,
    /// The newest release the last check found; `None` before a check
    /// answers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latest: Option<String>,
    /// `latest` is newer than `current`.
    #[serde(default)]
    pub available: bool,
    /// When the last check ran (ms since the epoch), answered or not.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checked_at_ms: Option<u64>,
    /// Why the last check failed, in plain words; `None` when it answered.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// The release page of `latest`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub release_url: Option<String>,
    /// How this install takes a new version.
    #[serde(default)]
    pub how: UpdateHow,
    /// A check or an install is running now.
    #[serde(default)]
    pub busy: bool,
}

/// How an install of the daemon takes a new version (protocol 1.89).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum UpdateHow {
    /// It replaces itself: `SettingsChange::InstallUpdate`.
    #[default]
    Itself,
    /// It came inside the macOS app: download the app's new `.dmg`.
    AppDownload,
    /// Homebrew installed it: `brew upgrade aidaemon`.
    Homebrew,
    /// Download the new release and install it by hand (Windows, other
    /// systems, or a daemon running as root).
    Download,
}

/// Read-only topology and connector preset metadata exposed on [`Settings`]
/// (protocol 1.85).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct ConnectorSetupInfo {
    /// Effective OAuth callback URL (`http://localhost:8080/oauth/callback` or
    /// the configured public `https://…/oauth/callback`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub oauth_callback_url: String,
    /// Whether `oauth_callback_url` points to loopback (`localhost`,
    /// `127.0.0.1`, `::1`): local daemons use a Desktop OAuth client while
    /// remote daemons use a Web OAuth client.
    #[serde(default)]
    pub oauth_callback_is_loopback: bool,
    /// Google Workspace Personal Mode setup URL matching this daemon's
    /// topology (`clientType=desktop` for loopback, `clientType=web` for
    /// remote).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub google_personal_mode_url: String,
    /// Google Workspace scope bundles offered for profiles (`readonly` first).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub google_scope_bundles: Vec<ConnectorScopeBundle>,
    /// Existing Google profiles already connected or configured
    /// (`google:personal`, `google:work`, …).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub google_profiles: Vec<String>,
    /// Google profiles that already have both OAuth client credentials
    /// (`client_id` and `client_secret`) stored in the daemon keychain
    /// (protocol 1.86).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub google_credentials_saved: Vec<String>,
    /// A Google Workspace sign-in started from Settings, waiting for the
    /// owner to finish in the browser (protocol 1.86).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub google_sign_in: Option<GoogleWorkspaceSignIn>,
}

/// A Google Workspace OAuth sign-in under way from Settings (protocol 1.86).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct GoogleWorkspaceSignIn {
    /// The Google profile being connected (`google:personal`, `google:work`, …).
    pub profile: String,
    /// The Google authorization URL to open in a browser.
    pub url: String,
    /// The scope bundles requested for this sign-in (`readonly`, `gmail_write`, …).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scopes: Vec<String>,
}

/// One selectable scope bundle for connector setup guidance (protocol 1.85).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct ConnectorScopeBundle {
    /// Machine bundle name (`readonly`, `gmail_write`, …).
    pub name: String,
    /// Plain-language summary of what this bundle permits.
    pub description: String,
    /// Selected by default for a new profile.
    #[serde(default)]
    pub default_selected: bool,
}

/// AIDaemon's permission level (protocol 1.43).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PermissionLevel {
    /// Only tools that read; anything else is refused.
    ReadOnly,
    /// Every tool, with risky terminal commands asked first.
    Standard,
    /// Every terminal command runs unasked (the owner's `/trustall`).
    FullAccess,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

/// A coding agent the daemon can hand work to (Claude Code, Codex, ...)
/// and its permission mode (protocol 1.36).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct CodingAgent {
    /// Its name in the daemon (`claude`, `codex`, or one the owner added).
    pub name: String,
    /// The program it launches, in plain words ("Claude Code", "Codex").
    pub program: String,
    /// Its mode; `None`: it may not run delegated work until the owner
    /// picks one of `modes`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<AgentMode>,
    /// The modes it can run in, safest first: checking needs an agent
    /// whose approval requests the daemon can answer.
    pub modes: Vec<AgentMode>,
    /// Why some modes are not offered, in plain words; empty when all are.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub note: String,
    /// Whether it can do work now, as it last answered (protocol 1.38).
    #[serde(default)]
    pub readiness: AgentReadiness,
    /// For one that is not usable: why, in its own words when it gave them,
    /// and how the owner fixes it (protocol 1.38).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub readiness_reason: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub readiness_fix: String,
    /// The owner chose "same as AIDaemon": it follows the level
    /// (protocol 1.43).
    #[serde(default)]
    pub same_as_aidaemon: bool,
    /// The modes the owner may pick for it under AIDaemon's level, safest
    /// first: never more than AIDaemon itself (protocol 1.43).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub within_level: Vec<AgentMode>,
    /// The owner's pick is above the level, so it runs as `mode`, the most
    /// the level allows (protocol 1.43).
    #[serde(default)]
    pub capped: bool,
    /// Whose account it works with, in plain words: its own sign-in,
    /// never AIDaemon's providers (protocol 1.47).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub account: String,
    /// It can be given a model to work with (protocol 1.47).
    #[serde(default)]
    pub takes_model: bool,
    /// The model the owner chose for it; `None`: its own default
    /// (protocol 1.47).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// The model it uses when it is given none, as it said when last
    /// asked; `None`: it did not say (protocol 1.47).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_model: Option<String>,
    /// The models it said it offers, in its order; empty when it lists
    /// none (any id it knows may still be typed) (protocol 1.47).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub models: Vec<AgentModelOption>,
    /// The thinking level the owner chose for it; `None`: its model's own
    /// default. A level the model it runs does not list is not given: it
    /// thinks at its default (protocol 1.77).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
    /// The ways the owner can have it sign in besides its own saved
    /// sign-in, which is always offered; empty: only its own (protocol
    /// 1.54).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sign_ins: Vec<AgentSignIn>,
    /// How it signs in now (protocol 1.54).
    #[serde(default, skip_serializing_if = "AgentSignIn::is_own")]
    pub sign_in: AgentSignIn,
    /// A key is saved for it to sign in with (protocol 1.54).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub sign_in_key_saved: bool,
    /// A word about running it on its own sign-in, shown while that is the
    /// choice (protocol 1.54).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sign_in_note: Option<AgentSignInNote>,
    /// How much of each usage window its account has left, as it said
    /// when last asked; empty when it cannot be asked (protocol 1.71).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub usage: Vec<AgentUsageWindow>,
}

/// One usage window of a coding agent's account (protocol 1.71).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct AgentUsageWindow {
    /// The models that share it, as the agent names them ("Gemini
    /// Models"); empty when the agent has one group.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub group: String,
    /// The window, in plain words ("Weekly", "5-hour").
    pub window: String,
    /// How much of it is left, 0 to 100.
    pub remaining_percent: u8,
    /// When it fully refreshes, ms since the epoch; absent: not started
    /// (nothing used in it yet) or not said.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resets_at_ms: Option<u64>,
}

/// How a coding agent signs in to its own service (protocol 1.54).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AgentSignIn {
    /// Its own saved sign-in, whatever it is.
    #[default]
    Own,
    /// A Gemini API key the owner gave AIDaemon, handed to it at launch.
    GeminiApiKey,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

impl AgentSignIn {
    pub fn is_own(&self) -> bool {
        *self == Self::Own
    }
}

/// A word about a coding agent's own sign-in, with where to read more
/// (protocol 1.54).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct AgentSignInNote {
    pub text: String,
    /// A web page about it.
    pub link: String,
}

/// A model a coding agent offers (protocol 1.47).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct AgentModelOption {
    /// What selects it.
    pub id: String,
    /// Its name, as the agent gives it.
    pub name: String,
    /// The thinking levels it can be given, in the agent's order (lightest
    /// first); empty: none can be chosen for it (protocol 1.77).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub efforts: Vec<AgentEffortOption>,
    /// The level it thinks at when given none, as the agent said; `None`:
    /// it did not say (protocol 1.77).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_effort: Option<String>,
}

/// A thinking level a coding agent's model can be given (protocol 1.77).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct AgentEffortOption {
    /// What selects it, as the agent names it (`low`, `high`, `xhigh`).
    pub id: String,
    /// In plain words, as the agent gives it ("Extra"), else the id.
    pub name: String,
}

/// Whether a coding agent can do work now (protocol 1.38).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AgentReadiness {
    /// It answered that it is ready.
    Ready,
    /// It answered that it is not (not signed in, not served for this
    /// account): the daemon does not hand it work.
    NotUsable,
    /// It has not been asked, or could not say.
    #[default]
    Unchecked,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

/// How much a coding agent may do on its own (protocol 1.36).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AgentMode {
    /// Free inside the project folder (its sandbox); anything beyond it
    /// is asked first and checked by the daemon's rules, and the owner is
    /// asked only what those do not cover.
    Checked,
    /// On the machine itself, with every command and file change (but a
    /// few read-only commands) asked first and checked the same way.
    EveryCommand,
    /// On the machine itself, nothing asked: the daemon's rules do not
    /// see what it does.
    FullAccess,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

/// A provider the daemon uses: the main one or a failover.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct ConnectedProvider {
    /// `None`: the main provider; else failover `index` (from 0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failover: Option<u32>,
    /// The catalog preset it matches; empty when none does.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub preset: String,
    /// In plain words ("Anthropic", "OpenAI-compatible · example.com").
    pub name: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub base_url: String,
    /// Its default model first, then the others it uses.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub models: Vec<String>,
    /// The model it uses for the hardest work, the owner's choice or the
    /// catalog's when they named none (protocol 1.20). Empty when unknown.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub hard_model: String,
    /// The model it uses for quick jobs, chosen the same way (protocol 1.20).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub quick_model: String,
    /// The models its provider offers, from the daemon's catalog, for the
    /// client to offer as choices besides `models` (protocol 1.21). Empty
    /// when the catalog cannot know them (an OpenAI-compatible server,
    /// whose models depend on its address) or the daemon is older.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub offered_models: Vec<String>,
    pub credential: CredentialState,
    /// The setting its key is stored under (`provider.api_key`,
    /// `provider.fallbacks[0].api_key`); empty for a sign-in.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub key_setting: String,
    /// What it has used and has left, when its provider reports that
    /// (protocol 1.37): a ChatGPT plan's limits, an OpenRouter balance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<ProviderUsage>,
    /// A failover the owner turned off (protocol 1.72): kept with its key,
    /// models and place, but never tried. Always false for the main one.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub off: bool,
}

/// What a provider reports of its account's use (protocol 1.37).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct ProviderUsage {
    /// The plan, as the provider names it ("plus", "pro"); empty when unsaid.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub plan: String,
    /// Rolling limits, shortest window first.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub windows: Vec<UsageWindow>,
    /// Money spent and left, for an account billed from a balance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub balance: Option<UsageBalance>,
    /// When the daemon read it (ms since the epoch).
    #[serde(default)]
    pub read_at_ms: u64,
}

/// One rolling usage limit (protocol 1.37).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct UsageWindow {
    /// How long the window is, in minutes (300: five hours; 10080: a week).
    pub minutes: u32,
    /// How much of it is used, 0 to 100.
    pub used_percent: u8,
    /// When it starts over (ms since the epoch), when the provider says.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resets_at_ms: Option<u64>,
}

/// Money spent and left, in US cents (protocol 1.37).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct UsageBalance {
    /// Spent so far.
    pub used_cents: u64,
    /// The most that may be spent; `None`: no cap.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit_cents: Option<u64>,
    /// Left to spend; `None`: no cap.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remaining_cents: Option<u64>,
}

/// How a connected provider is signed in.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CredentialState {
    /// Its key is in the keychain.
    KeyStored,
    /// Its key is written in config.toml.
    KeyInFile,
    /// It needs a key and has none.
    KeyMissing,
    /// The ChatGPT subscription is signed in.
    SignedIn,
    /// The ChatGPT subscription is not signed in.
    SignedOut,
    /// It needs no key.
    NotNeeded,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

/// The settings of one config table.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct SettingGroup {
    /// The table's name in the file (`provider`, `memory`, ...).
    pub name: String,
    pub settings: Vec<Setting>,
}

/// One setting.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct Setting {
    /// Its dotted path, a list entry as `a[2]` (`provider.models.default`).
    pub key: String,
    /// Its value as TOML (`"gpt-x"`, `true`, `[1, 2]`); `None` when it is
    /// not set (the default applies) or is a secret.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    pub kind: SettingKind,
    /// For a secret: whether it is set.
    #[serde(default)]
    pub secret_set: bool,
    /// What it does, from the example config.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub description: String,
    /// The example config's value, as TOML.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub example: Option<String>,
    pub applies: Applies,
    /// Changing it asks for approval.
    #[serde(default)]
    pub guarded: bool,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SettingKind {
    Text,
    Number,
    Bool,
    List,
    /// A table or a list of tables, edited as TOML.
    Table,
    /// Stored in the keychain; set with `SettingsChange::Secret`.
    Secret,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

/// When a saved change takes effect.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Applies {
    /// Already in effect.
    Now,
    /// On `apply` with `reload`.
    Reload,
    /// On `apply` with `restart`.
    Restart,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

/// A bot connected at runtime.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct BotInfo {
    pub id: i64,
    /// `telegram`, `discord` or `slack`.
    pub platform: String,
    /// Who may talk to it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_user_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub created_at: String,
}

/// An MCP server the daemon runs.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct McpServerInfo {
    pub name: String,
    /// The command line it runs.
    pub command: String,
    pub enabled: bool,
    /// The tools it offers while running.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<String>,
    /// From the config file (changed as settings) rather than added at
    /// runtime.
    #[serde(default)]
    pub from_config: bool,
    /// The OAuth sign-in its requests carry (`google:personal`), for a
    /// remote server that uses one. Servers that share one were added
    /// together under that sign-in (one Google account's Gmail, Drive,
    /// Calendar, ...), and apps show them as one (protocol 1.90).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub oauth_service: Option<String>,
}

/// One change to the daemon's settings.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SettingsChange {
    /// Set `key` to `value` (TOML), or remove it (`None`) so its default
    /// applies.
    Set {
        key: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        value: Option<String>,
    },
    /// Store a secret in the keychain and point `key` at it.
    Secret {
        key: String,
        value: SecretText,
    },
    /// Make a provider preset the primary provider. `key` (protocol 1.8):
    /// its API key, stored in the main provider's keychain slot first.
    SwitchProvider {
        provider: ProviderChoice,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        key: Option<SecretText>,
    },
    /// Add a failover provider after the others. `key` (protocol 1.8): its
    /// API key, stored in the new failover's keychain slot first.
    AddFailover {
        provider: ProviderChoice,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        key: Option<SecretText>,
    },
    /// Check a provider's key (nothing is saved) and read the models its
    /// account offers: the settings' `checked` (protocol 1.8).
    CheckKey {
        provider: ProviderChoice,
        key: SecretText,
    },
    /// Start a ChatGPT subscription sign-in: the settings' `sign_in`.
    /// `paste`: the browser is on another device (protocol 1.8).
    SignIn {
        #[serde(default)]
        paste: bool,
    },
    /// The address the sign-in's browser ended on (protocol 1.8).
    FinishSignIn {
        redirect: String,
    },
    /// Drop a sign-in under way (protocol 1.8).
    CancelSignIn,
    /// Remove failover provider `index` (from 0).
    RemoveFailover {
        index: u32,
        /// The `name` the client showed at `index` (protocol 1.23): the
        /// daemon refuses when another provider is there now. Empty: no
        /// check (an older client).
        #[serde(default, skip_serializing_if = "String::is_empty")]
        expect: String,
    },
    /// Move failover `index` to place `to` (both from 0), its keys with it:
    /// failovers are tried in order (protocol 1.22).
    MoveFailover {
        index: u32,
        to: u32,
        /// As `RemoveFailover`'s `expect` (protocol 1.23).
        #[serde(default, skip_serializing_if = "String::is_empty")]
        expect: String,
    },
    /// Turn failover `index` off (`on: false`) or back on, keeping its
    /// key, models and place: an off one is never tried (protocol 1.72).
    TurnFailover {
        index: u32,
        on: bool,
        /// As `RemoveFailover`'s `expect`.
        #[serde(default, skip_serializing_if = "String::is_empty")]
        expect: String,
    },
    /// Put back the config file as it was before the last change.
    RestoreBackup,
    /// Remove a bot connected at runtime.
    RemoveBot {
        bot_id: i64,
    },
    Mcp {
        name: String,
        action: McpAction,
    },
    /// Put saved changes into effect.
    Apply {
        how: ApplyHow,
    },
    /// Database upkeep, done at the next restart.
    Database {
        action: DatabaseAction,
    },
    /// Delete every sign-in the agent's own browser profile kept (protocol
    /// 1.30). Asks first; open tabs close.
    ForgetSignIns,
    /// Set coding agent `agent`'s permission mode (protocol 1.36). Full
    /// access asks first.
    SetAgentMode {
        agent: String,
        mode: AgentMode,
    },
    /// Ask every coding agent again whether it can do work now (protocol
    /// 1.38).
    CheckAgents,
    /// Check for a newer version now: the settings' `updates` (protocol
    /// 1.89).
    CheckForUpdate,
    /// Install the newer version the last check found and restart
    /// (protocol 1.89). Asks first; only where `UpdateHow::Itself`.
    InstallUpdate,
    /// Set AIDaemon's permission level (protocol 1.43). A wider level asks
    /// first.
    SetPermissionLevel {
        level: PermissionLevel,
    },
    /// Have coding agent `agent` follow AIDaemon's level (protocol 1.43).
    AgentSameAsAidaemon {
        agent: String,
    },
    /// Set the model coding agent `agent` works with; `None`: its own
    /// default (protocol 1.47).
    SetAgentModel {
        agent: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        model: Option<String>,
    },
    /// Set the thinking level coding agent `agent` works at; `None`: its
    /// model's own default. It must be one of the levels its model lists
    /// (`AgentModelOption::efforts`) (protocol 1.77).
    SetAgentEffort {
        agent: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        effort: Option<String>,
    },
    /// Set how coding agent `agent` signs in (protocol 1.54). `key`: the
    /// key it signs in with, stored first (needed for a key sign-in when
    /// none is saved; replaces a saved one).
    SetAgentSignIn {
        agent: String,
        sign_in: AgentSignIn,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        key: Option<SecretText>,
    },
    /// Save Google Workspace Personal Mode OAuth client credentials (when
    /// supplied), start browser sign-in for `profile` with the chosen scope
    /// bundles, and enable the 9 Google Workspace remote MCP servers once
    /// sign-in completes (protocol 1.86).
    ConnectGoogleWorkspace {
        /// Profile name (`google:personal`, `google:work`, or `google:<name>`).
        profile: String,
        /// Google Workspace scope bundles (`readonly`, `gmail_write`, …).
        /// Empty defaults to `readonly`.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        scopes: Vec<String>,
        /// OAuth Client ID to store in the daemon keychain; omit when already
        /// stored for `profile`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        client_id: Option<String>,
        /// OAuth Client Secret to store in the daemon keychain; omit when
        /// already stored for `profile`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        client_secret: Option<SecretText>,
    },
    /// Cancel a Google Workspace sign-in currently waiting for browser
    /// completion (protocol 1.86).
    CancelGoogleWorkspaceSignIn,
    /// Finish the Google Workspace sign-in waiting for its browser with the
    /// address Google's last page opened, pasted from a device where that
    /// page could not load (the daemon's loopback callback on a phone). It
    /// carries a one-time code (protocol 1.88).
    FinishGoogleWorkspaceSignIn {
        /// The full address, `http://localhost:…/oauth/callback?state=…&code=…`.
        address: SecretText,
    },
    /// Disconnect a Google Workspace profile: remove its OAuth connection and
    /// tokens, purge its derived memory and redact tagged history, and remove
    /// its registered Google Workspace MCP servers (protocol 1.86).
    DisconnectGoogleWorkspace {
        /// Profile name (`google:personal`, `google:work`, …).
        profile: String,
    },
    /// Let the phone with this key approve unlocking the Mac (protocol
    /// 1.95): macOS asks for an administrator's password on the Mac, in a
    /// window that names the key's code ([`unlock::key_code`]). The phone
    /// shows the code it worked out itself, so another key is noticed.
    TurnOnLockedUse {
        /// An uncompressed P-256 point (65 bytes), base64url.
        public_key: String,
    },
    /// Install the daemon's programs for locked use in place of older ones,
    /// after the owner enters the Mac's password. The phone's key stays
    /// (protocol 1.95).
    UpdateLockedUse,
    /// Take locked use off the Mac again, which asks for the password too;
    /// while the window of an earlier change is open, close that instead
    /// (protocol 1.95).
    TurnOffLockedUse,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

/// A provider, by preset (`openai`, `anthropic`, `openrouter`, ...).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct ProviderChoice {
    pub preset: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub base_url: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub primary_model: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub fast_model: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub smart_model: String,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum McpAction {
    Enable,
    Disable,
    Restart,
    Remove,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ApplyHow {
    /// Reload the config in place (providers and models).
    Reload,
    /// Restart the daemon. Clients reconnect.
    Restart,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DatabaseAction {
    /// Move the database file to `path` (absolute, or relative to the
    /// config file).
    MoveTo { path: String },
    /// Re-encrypt the database under a new key.
    RotateKey,
    /// Drop what is scheduled.
    Cancel,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

/// What a `change_settings` did.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SettingsOutcome {
    /// Done: `message` says what changed.
    Done {
        message: String,
        /// When a saved change takes effect.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        applies: Option<Applies>,
    },
    /// Waiting for an approval (shown like any other); the result arrives
    /// as a `settings_updated` event.
    AwaitingApproval {
        approval_id: String,
        /// Only another device (or the owner at the computer) may approve.
        #[serde(default)]
        other_device: bool,
    },
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

// ---------------------------------------------------------------------------
// First-run setup (protocol 1.5)
// ---------------------------------------------------------------------------

/// Where first-run setup stands.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct SetupState {
    pub step: SetupStep,
    /// Models already on this machine (a sign-in, a key in the
    /// environment), each tried once.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub found: Vec<FoundModel>,
    /// Every provider the owner may pick, subscription sign-in first.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub providers: Vec<ProviderOption>,
    /// The model that passed its test, in plain words.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// A subscription sign-in under way.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sign_in: Option<SignIn>,
    /// A key the provider accepted, and the models its account offers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checked: Option<CheckedKey>,
    /// The chats this daemon can be reached on.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub channels: Vec<ChannelOption>,
    /// A chat connected in this setup, waiting for (or past) its first
    /// message.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub channel: Option<ChannelWait>,
    /// What the owner should know (where secrets were stored, why a check
    /// failed), in plain words.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notices: Vec<String>,
    /// The daemon runs on a machine of its own (a server), not this
    /// computer: what it says about sleep and sign-in differs.
    #[serde(default)]
    pub on_server: bool,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SetupStep {
    /// Connect a model (required).
    #[default]
    Model,
    /// The model works and the daemon is starting with it.
    Starting,
    /// Reach the agent from a phone (may be skipped).
    Channel,
    /// Set up.
    Done,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

/// How a provider is paid for.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Billing {
    /// Uses a subscription the owner already pays for; it has limits.
    Plan,
    /// Billed per token by the provider.
    PerToken,
    /// Runs on the owner's own machine (Ollama): nothing is billed.
    Local,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

/// A model connection already on this machine.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct FoundModel {
    /// The provider preset (`openai_chatgpt`, `openai`, ...).
    pub preset: String,
    /// The provider and model, in plain words.
    pub name: String,
    /// Where it was found ("ChatGPT sign-in on this computer").
    pub source: String,
    pub billing: Billing,
    /// It answered a test call.
    pub works: bool,
    /// Why not, when it did not.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub detail: String,
}

/// A provider the owner may connect.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct ProviderOption {
    pub preset: String,
    pub name: String,
    pub billing: Billing,
    /// Connected with an API key (else with a sign-in).
    pub needs_key: bool,
    /// Where to get one.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub key_url: String,
    /// The owner names the address (a custom endpoint).
    #[serde(default)]
    pub needs_base_url: bool,
    /// The model it usually starts with (the account's list decides).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub model: String,
}

/// A key its provider accepted, with what the account offers.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct CheckedKey {
    pub preset: String,
    /// The account's models, as the provider lists them.
    pub models: Vec<String>,
    /// The one to preselect, when the account has the provider's usual
    /// starting model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suggested: Option<String>,
}

/// A subscription sign-in waiting for the owner.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct SignIn {
    /// Open this in a browser.
    pub url: String,
    /// The browser cannot return to the daemon by itself: paste the address
    /// it ends on (`finish_sign_in`).
    #[serde(default)]
    pub paste: bool,
}

/// A chat the daemon can be reached on.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct ChannelOption {
    /// `telegram`, `slack` or `discord`.
    pub platform: String,
    pub name: String,
    /// Where to make a bot and get its token.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub help_url: String,
    /// It takes a second token (Slack's app token).
    #[serde(default)]
    pub needs_app_token: bool,
}

/// A chat connected during setup.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct ChannelWait {
    pub platform: String,
    /// The bot, as the owner finds it (`@synthetic_bot`).
    pub bot: String,
    /// The owner's first message arrived and was answered there.
    #[serde(default)]
    pub connected: bool,
    /// The one-time code whose direct message claims the bot (`None` for a
    /// bot connected before). Only this screen shows it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub claim_code: Option<String>,
}

/// One step of first-run setup.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SetupAction {
    /// Look for models on this machine again, and test them.
    Detect,
    /// Use `found` entry `index` (from 0).
    UseFound { index: u32 },
    /// Start the subscription sign-in. `paste`: the browser is on another
    /// device and cannot reach the daemon's sign-in listener.
    SignIn {
        #[serde(default)]
        paste: bool,
    },
    /// The address the sign-in's browser ended on.
    FinishSignIn { redirect: String },
    /// Check a provider's key (nothing is saved) and read the models its
    /// account offers: the answer's `checked`.
    CheckKey {
        provider: ProviderChoice,
        key: SecretText,
    },
    /// Connect a provider with an API key (`None` for one that needs none)
    /// and a model; it is tested before anything is saved.
    ConnectModel {
        provider: ProviderChoice,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        key: Option<SecretText>,
    },
    /// Connect a chat bot by its token.
    ConnectChannel {
        platform: String,
        token: SecretText,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        app_token: Option<SecretText>,
    },
    /// Leave the chat step for later.
    SkipChannel,
    /// The chat step is done.
    Finish,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

/// A feature the agent can ask to have turned on.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Feature {
    /// Browsing websites.
    Browser,
    /// Understanding voice notes.
    Voice,
    /// Seeing and using this computer's screen.
    ComputerUse,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

// ---------------------------------------------------------------------------
// Events
// ---------------------------------------------------------------------------

/// Something that happened. Durable unless noted.
// Wire values live briefly between parse and use; boxing would only make
// them clumsier to build and match.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Event {
    SessionCreated {
        session: SessionSummary,
    },
    SessionUpdated {
        session: SessionSummary,
    },
    /// The owner (or someone in a shared chat) said something.
    UserMessage {
        session_id: String,
        text: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        attachments: Vec<AttachmentRef>,
        /// Where it was said: `app`, `telegram`, `slack`...
        origin: String,
        /// The coding agent's thread (the run it answered) the owner sent
        /// it to (protocol 1.87): a client shows it there and sends it
        /// again there.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        in_run: Option<String>,
    },
    /// A message from the daemon outside a turn's reply: a queued-message
    /// notice, an answer about running work, a background job's report.
    AssistantMessage {
        session_id: String,
        text: String,
        /// Files sent with it: a picture the agent made or took, a document
        /// (protocol 1.11).
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        attachments: Vec<AttachmentRef>,
        /// Things the owner might ask next, shown as prompts to press
        /// (protocol 1.5).
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        suggestions: Vec<String>,
    },
    TurnStarted {
        turn_id: String,
        session_id: String,
        origin: String,
    },
    /// Ephemeral: a chunk of the reply as it streams (capability `deltas`).
    TurnDelta {
        turn_id: String,
        text: String,
    },
    /// Ephemeral: what the turn is doing.
    TurnStatus {
        turn_id: String,
        status: TurnStatus,
    },
    /// The turn waits for the owner to do something outside the chat
    /// (finish an OAuth sign-in in a browser).
    UserActionRequired {
        turn_id: String,
        message: String,
    },
    TurnCompleted {
        turn_id: String,
        /// The final reply, as Markdown; empty when there was none.
        text: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        attachments: Vec<AttachmentRef>,
        state: TurnState,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error: Option<String>,
        /// The provider and model that wrote the reply (protocol 1.35);
        /// `None` when there was none or it is not known.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        served_by: Option<ServedBy>,
        /// Work result when known (protocol 1.94).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        outcome: Option<WorkOutcome>,
    },
    ApprovalRequested {
        approval: Approval,
    },
    ApprovalResolved {
        approval_id: String,
        outcome: ApprovalOutcome,
        /// Who answered; `None` when nobody did (expired, withdrawn).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        resolved_by: Option<ResolvedBy>,
    },
    TaskUpdated {
        task: TaskSummary,
    },
    /// A helper run started or ended (protocol 1.46): a sub-agent, a coding
    /// agent the daemon launched or a background command, from the daemon's
    /// own record of the run, so a client shows work that goes on after the
    /// turn that started it is over.
    RunUpdated {
        run: RunSummary,
    },
    /// A team of coding agents changed (protocol 1.73): a member joined,
    /// started, ended or was stopped. The whole roster as it stands.
    TeamUpdated {
        team: TeamSummary,
    },
    /// A post reached a team's board (protocol 1.73).
    BoardPosted {
        post: BoardPost,
    },
    /// The daemon kept a message in a conversation's history outside a
    /// turn's reply (protocol 1.82): another conversation's message
    /// (`from_conversation`) or a change of lead (`lead_change`). A client
    /// adds it as a history read would show it.
    HistoryMarked {
        session_id: String,
        message: HistoryMessage,
    },
    /// Ephemeral (protocol 1.46): what a running run is doing now. Sent at
    /// most every few seconds per run; its start and end are `run_updated`.
    RunStep {
        run_id: String,
        session_id: String,
        /// The step in plain words; empty when it says nothing worth showing.
        #[serde(default, skip_serializing_if = "String::is_empty")]
        step: String,
        /// What kind of step it is (protocol 1.80), as
        /// [`RunSummary::step_kind`].
        #[serde(default, skip_serializing_if = "RunStepKind::is_unknown")]
        kind: RunStepKind,
        at_ms: u64,
    },
    /// The owner named one of a conversation's agents (protocol 1.48,
    /// `rename_agent`); `None`: the name was taken away.
    AgentRenamed {
        session_id: String,
        thread: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
    },
    /// A project was created or changed (protocol 1.10).
    ProjectUpdated {
        project: ProjectSummary,
    },
    /// A project was deleted (protocol 1.27); its conversations are in no
    /// project now.
    ProjectDeleted {
        project_id: String,
    },
    /// A conversation was erased (protocol 1.59): deleted, or wiped with
    /// `/wipe`. Clients drop everything they hold of it (its messages,
    /// turns, runs, approvals) and leave it if it is open.
    SessionDeleted {
        session_id: String,
    },
    /// Only with capability `goals`.
    GoalUpdated {
        goal: GoalSummary,
    },
    /// Ephemeral, and only to the one connection that declared
    /// `view_actions` and sent the turn's message: the agent asks this
    /// client to move its view. The client shows a short note of what moved
    /// and why. A view action only changes what is on screen; it never
    /// answers an approval, pairs or revokes a device, sends a message or
    /// stops work.
    ViewAction {
        action: ViewAction,
        /// Why, in a few plain words, for the note the client shows.
        #[serde(default, skip_serializing_if = "String::is_empty")]
        reason: String,
    },
    /// Ephemeral: the settings changed (or a change waiting for approval
    /// ended): read them again (protocol 1.4). From 1.60 a sign-in's start
    /// sends none: its answer is for the device that started it, in the
    /// ack; how the sign-in ends is sent to every client.
    SettingsUpdated {
        ok: bool,
        message: String,
    },
    /// Ephemeral: first-run setup moved on (a sign-in finished, a model
    /// passed its test, a channel heard its first message); protocol 1.5.
    SetupUpdated {
        setup: SetupState,
    },
    /// Ephemeral (protocol 1.68): a model was connected, or the last one
    /// removed.
    ModelConnectionChanged {
        connected: bool,
    },
    /// Ephemeral (protocol 1.68): connecting a model on a running daemon
    /// moved on (a sign-in finished).
    ModelSetupUpdated {
        setup: SetupState,
    },
    /// The agent needs a feature that is off for what it was asked to do
    /// (protocol 1.5). The client offers to turn it on; nothing changes
    /// until the owner does.
    FeatureRequested {
        session_id: String,
        feature: Feature,
        /// What it is needed for, in the agent's words.
        reason: String,
    },
    /// Ephemeral, capability `surfaces` (protocol 1.30): a surface appeared
    /// or changed (title, site, controller, handoff).
    SurfaceUpdated {
        surface: SurfaceInfo,
    },
    /// Ephemeral, capability `surfaces` (protocol 1.30).
    SurfaceClosed {
        surface_id: String,
    },
    /// Ephemeral, capability `shells` (protocol 1.42): a shell started,
    /// was retitled or ended.
    ShellUpdated {
        shell: ShellInfo,
    },
    /// Ephemeral, capability `shells` (protocol 1.42): a shell is gone.
    ShellClosed {
        shell_id: String,
        session_id: String,
    },
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

impl Event {
    /// Whether the event is kept in the log and replayed on resume.
    pub fn is_durable(&self) -> bool {
        !matches!(
            self,
            Event::TurnDelta { .. }
                | Event::TurnStatus { .. }
                | Event::ViewAction { .. }
                | Event::SettingsUpdated { .. }
                | Event::SetupUpdated { .. }
                | Event::ModelConnectionChanged { .. }
                | Event::ModelSetupUpdated { .. }
                | Event::SurfaceUpdated { .. }
                | Event::SurfaceClosed { .. }
                | Event::ShellUpdated { .. }
                | Event::ShellClosed { .. }
                | Event::RunStep { .. }
        )
    }

    /// The event's `type` tag.
    pub fn kind(&self) -> &'static str {
        match self {
            Event::SessionCreated { .. } => "session_created",
            Event::SessionUpdated { .. } => "session_updated",
            Event::UserMessage { .. } => "user_message",
            Event::AssistantMessage { .. } => "assistant_message",
            Event::TurnStarted { .. } => "turn_started",
            Event::TurnDelta { .. } => "turn_delta",
            Event::TurnStatus { .. } => "turn_status",
            Event::UserActionRequired { .. } => "user_action_required",
            Event::TurnCompleted { .. } => "turn_completed",
            Event::ApprovalRequested { .. } => "approval_requested",
            Event::ApprovalResolved { .. } => "approval_resolved",
            Event::TaskUpdated { .. } => "task_updated",
            Event::RunUpdated { .. } => "run_updated",
            Event::TeamUpdated { .. } => "team_updated",
            Event::BoardPosted { .. } => "board_posted",
            Event::HistoryMarked { .. } => "history_marked",
            Event::RunStep { .. } => "run_step",
            Event::AgentRenamed { .. } => "agent_renamed",
            Event::ProjectUpdated { .. } => "project_updated",
            Event::ProjectDeleted { .. } => "project_deleted",
            Event::SessionDeleted { .. } => "session_deleted",
            Event::GoalUpdated { .. } => "goal_updated",
            Event::ViewAction { .. } => "view_action",
            Event::SettingsUpdated { .. } => "settings_updated",
            Event::SetupUpdated { .. } => "setup_updated",
            Event::ModelConnectionChanged { .. } => "model_connection_changed",
            Event::ModelSetupUpdated { .. } => "model_setup_updated",
            Event::FeatureRequested { .. } => "feature_requested",
            Event::SurfaceUpdated { .. } => "surface_updated",
            Event::SurfaceClosed { .. } => "surface_closed",
            Event::ShellUpdated { .. } => "shell_updated",
            Event::ShellClosed { .. } => "shell_closed",
            Event::Unknown => "unknown",
        }
    }
}

/// Where the agent asks a client to take its view. Every variant only
/// changes what is on screen: none carries a decision, a message or a
/// device, so none can answer an approval or act for the owner. Kinds a
/// client does not know read as `Unknown` and are ignored.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ViewAction {
    /// Open a session's transcript.
    OpenSession { session_id: String },
    /// Bring a waiting approval's card into view (not answer it).
    ShowApproval { approval_id: String },
    /// Show an entry of the running-work list.
    ShowTask { task_id: String },
    /// Move the keyboard to a pane.
    FocusPane { pane: Pane },
    /// Clear the composer's target, so the next message starts a session.
    NewSession,
    /// Show the paired devices.
    ShowDevices,
    /// Bring a surface's viewer forward (protocol 1.30). It opens no
    /// stream and takes no control.
    ShowSurface { surface_id: String },
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

/// A part of a client's screen.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Pane {
    Sessions,
    Chat,
    Approvals,
    Tasks,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

/// The result of the work, independent of reply delivery (protocol 1.94).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WorkOutcome {
    Succeeded,
    Partial,
    Failed,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

/// How a turn ended.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TurnState {
    /// The reply was delivered.
    Completed,
    /// The agent had nothing to say.
    Empty,
    Failed,
    Cancelled,
    /// The work goes on in the background; its report comes later.
    HandedOff,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

/// What a running turn is doing.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TurnStatus {
    Thinking,
    /// Built with [`TurnStatus::tool_started`]: non-exhaustive so a new
    /// field changes one constructor, not every sender.
    #[non_exhaustive]
    ToolStarted {
        name: String,
        #[serde(default, skip_serializing_if = "String::is_empty")]
        summary: String,
        /// What kind of work it is (protocol 1.29).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        activity: Option<ToolKind>,
        /// The call's arguments as history shows them, redacted and cut to
        /// size (protocol 1.40); empty when the daemon gave none.
        #[serde(default, skip_serializing_if = "String::is_empty")]
        input: String,
    },
    ToolProgress {
        name: String,
        chunk: String,
    },
    /// Built with [`TurnStatus::tool_completed`].
    #[non_exhaustive]
    ToolCompleted {
        name: String,
        #[serde(default, skip_serializing_if = "String::is_empty")]
        summary: String,
        /// The call's result as history shows it, redacted and cut to size
        /// (protocol 1.40); empty when the daemon gave none.
        #[serde(default, skip_serializing_if = "String::is_empty")]
        output: String,
    },
    /// A call ended by handing its work to something that keeps running (a
    /// helper or a background run), built with [`TurnStatus::tool_handed_off`]
    /// (protocol 1.50). The work has not finished, so it never reads as a
    /// finished call: `text` says the work goes on, and `output` is the
    /// call's own result (its launch line) for the call's row.
    #[non_exhaustive]
    ToolHandedOff {
        name: String,
        text: String,
        /// The call's result as history shows it, redacted and cut to size;
        /// empty when the daemon gave none.
        #[serde(default, skip_serializing_if = "String::is_empty")]
        output: String,
    },
    PlanStep {
        /// 0-based.
        step: u32,
        total: u32,
        description: String,
        state: StepState,
    },
    /// A rendered checklist of the turn's plan, as Markdown.
    Checklist {
        text: String,
    },
    /// Anything else worth a line ("helper started: …").
    Note {
        text: String,
    },
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

impl TurnStatus {
    /// A call starting; [`Self::with_detail`] adds its shown arguments.
    pub fn tool_started(
        name: impl Into<String>,
        summary: impl Into<String>,
        activity: Option<ToolKind>,
    ) -> Self {
        TurnStatus::ToolStarted {
            name: name.into(),
            summary: summary.into(),
            activity,
            input: String::new(),
        }
    }

    /// A call finished; [`Self::with_detail`] adds its shown result.
    pub fn tool_completed(name: impl Into<String>, summary: impl Into<String>) -> Self {
        TurnStatus::ToolCompleted {
            name: name.into(),
            summary: summary.into(),
            output: String::new(),
        }
    }

    /// A call that handed its work off; [`Self::with_detail`] adds its
    /// shown result.
    pub fn tool_handed_off(name: impl Into<String>, text: impl Into<String>) -> Self {
        TurnStatus::ToolHandedOff {
            name: name.into(),
            text: text.into(),
            output: String::new(),
        }
    }

    /// A started call with its shown arguments, or a finished or handed-off
    /// one with its shown result. Other statuses are unchanged.
    pub fn with_detail(mut self, detail: impl Into<String>) -> Self {
        match &mut self {
            TurnStatus::ToolStarted { input: shown, .. }
            | TurnStatus::ToolCompleted { output: shown, .. }
            | TurnStatus::ToolHandedOff { output: shown, .. } => *shown = detail.into(),
            _ => {}
        }
        self
    }

    /// What a tool row shows for this status: a started call's arguments or
    /// a completed or handed-off call's result, else its summary (a handed-off
    /// call's words) when the daemon sent none (an older daemon). `None` for
    /// a status that is not a call.
    pub fn call_detail(&self) -> Option<&str> {
        let (shown, summary) = match self {
            TurnStatus::ToolStarted { input, summary, .. } => (input, summary),
            TurnStatus::ToolCompleted {
                output, summary, ..
            } => (output, summary),
            TurnStatus::ToolHandedOff { output, text, .. } => (output, text),
            _ => return None,
        };
        Some(if shown.trim().is_empty() {
            summary
        } else {
            shown
        })
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum StepState {
    Started,
    Completed,
    Failed,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

// ---------------------------------------------------------------------------
// Approvals
// ---------------------------------------------------------------------------

/// A question the owner must answer before work goes on. Pending until
/// exactly one of: answered, expired (nobody answered in time: the call is
/// not run, and it is not a refusal) or withdrawn (its turn stopped, or the
/// daemon restarted).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct Approval {
    pub id: String,
    pub session_id: String,
    pub kind: ApprovalKind,
    pub risk: Risk,
    /// One plain sentence: what will happen.
    pub summary: String,
    /// The exact command or arguments. Left out in compact frames.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    /// The card's typed facts, when the asker gave them. Left out in
    /// compact frames.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub card: Option<ApprovalCard>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    /// The answers offered, in display order.
    pub options: Vec<ApprovalDecision>,
    /// Dynamic multi-choice answers offered for an elicitation card
    /// (protocol 1.85), such as MCP confirmation actions (`ALLOW_ONCE`,
    /// `ALLOW_RESOURCE_ALWAYS`, `DENY_ONCE`). When non-empty, clients render
    /// one button per choice and answer with [`Command::ResolveElicitation`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub choices: Vec<ApprovalChoice>,
    /// Server-rendered Markdown preview for a dynamic elicitation card
    /// (protocol 1.85), rendered safely with HTML disabled. Left out in
    /// compact frames.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body_markdown: Option<String>,
    pub requested_at_ms: u64,
    /// When it expires unanswered; `None` when the asker set no deadline.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_at_ms: Option<u64>,
    /// The chat the card is also shown in (`telegram`...), if any besides
    /// the app.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub channel: Option<String>,
}

/// One selectable choice on a dynamic multi-choice approval/elicitation card
/// (protocol 1.85).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash, JsonSchema)]
pub struct ApprovalChoice {
    /// Opaque choice identifier returned verbatim to the daemon on selection.
    pub id: String,
    /// Human-readable button label rendered to the user.
    pub label: String,
}

/// Whether a dynamic elicitation `choice_id` represents a denial/cancellation
/// action (protocol choice-id token check, never prose inference).
pub fn is_deny_choice_id(choice_id: &str) -> bool {
    let upper = choice_id.trim().to_ascii_uppercase();
    // Machine protocol tokens from MCP confirmation / elicitation choices.
    matches!(
        upper.as_str(),
        "DENY" | "DENY_ONCE" | "DENY_ALWAYS" | "CANCEL" | "DECLINE" | "REJECT"
    ) || upper.starts_with("DENY_")
        || upper.starts_with("REJECT_")
}

impl Approval {
    /// The approval as compact frames carry it: no detail, no card, no
    /// Markdown preview.
    pub fn compact(mut self) -> Self {
        self.detail = None;
        self.card = None;
        self.body_markdown = None;
        self
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalKind {
    /// Allow a call (a command, a request, a tool use).
    Command,
    /// Confirm a scheduled goal.
    GoalConfirmation,
    /// Confirm an Autopilot posture.
    AutopilotConfirmation,
    /// The agent asks the owner to do something themselves on a surface
    /// (protocol 1.30): `approve_once` means done, `deny` means not now.
    Handoff,
    /// A dynamic multi-choice elicitation prompt from an external tool or
    /// MCP server (protocol 1.85): answered with [`Command::ResolveElicitation`].
    Elicitation,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

/// How much is at stake, from the daemon's typed rating. Ordered.
#[derive(
    Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord, Hash, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Risk {
    Low,
    Medium,
    High,
    Critical,
}

/// An answer to an approval.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalDecision {
    ApproveOnce,
    /// Allow it for the rest of this session.
    ApproveSession,
    /// Allow this kind of call from now on.
    ApproveAlways,
    Deny,
}

/// How an approval ended.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalOutcome {
    ApprovedOnce,
    ApprovedSession,
    ApprovedAlways,
    Denied,
    /// Nobody answered in time. The call did not run; this is not a
    /// refusal.
    Expired,
    /// The question went away unanswered: its turn was stopped, the card
    /// could not be shown, or the daemon restarted.
    Withdrawn,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

impl ApprovalOutcome {
    /// The outcome an answer gives.
    pub fn from_decision(decision: ApprovalDecision) -> Self {
        match decision {
            ApprovalDecision::ApproveOnce => Self::ApprovedOnce,
            ApprovalDecision::ApproveSession => Self::ApprovedSession,
            ApprovalDecision::ApproveAlways => Self::ApprovedAlways,
            ApprovalDecision::Deny => Self::Denied,
        }
    }
}

/// Who answered an approval.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct ResolvedBy {
    /// `app` for a client of this protocol, else the chat (`telegram`...).
    pub channel: String,
    /// The client's device, when `channel` is `app`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device: Option<String>,
}

/// An approval card's content as facts: who asks, what will happen, why the
/// owner is asked and the one effect worth a warning. Plain words only;
/// never authority.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct ApprovalCard {
    /// The helper asking; `None` for the assistant itself.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asked_by: Option<String>,
    /// The run asking (protocol 1.48), when a coding agent a run launched
    /// asks: the agent a client shows as waiting on the owner.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run: Option<String>,
    pub action: CardAction,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<AskReason>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub impact: Option<Impact>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CardAction {
    /// Run a command on the owner's computer.
    Command {
        line: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        title: Option<String>,
        /// Folders a read-only command only looks inside.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        looks_inside: Vec<String>,
    },
    /// Let the browser open a site on this computer.
    OpenLocalSite { site: String, once_minutes: u64 },
    /// Use a tool; `what` completes "wants to …".
    Use {
        what: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detail: Option<String>,
    },
    /// Click a button on a web site in the browser (protocol 1.34): one
    /// whose effect the page's script decides. Allow once covers this
    /// click; allowing it for the session covers buttons on `site` (an
    /// origin) until the browser session ends. Forms, passwords and
    /// payment fields still ask. Older clients read it as `Unknown` and
    /// show the approval's `summary` and `detail`.
    ClickOnSite {
        site: String,
        /// The selector the click targets.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target: Option<String>,
    },
    /// Do something on a surface yourself (protocol 1.30): sign in, enter
    /// a code. `what` is the agent's few words; `site` the host only.
    TakeOver {
        surface_id: String,
        what: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        site: Option<String>,
        /// Whether a sign-in made there is kept for later tasks.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        keeps_sign_in: Option<bool>,
    },
    /// Unlock the Mac for one task (protocol 1.95), answered with
    /// [`Command::AnswerUnlock`]. `message` is the guard's own
    /// ([`unlock::UnlockMessage`]), base64url: a client shows what it reads
    /// in it, never the card's `summary`, which nothing vouches for. The
    /// `options` offer only [`ApprovalDecision::Deny`], so no other surface
    /// can allow it.
    Unlock { message: String },
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AskReason {
    /// The work read content from outside and the clean check could not
    /// confirm this step fits the request.
    ReadOutsideContent {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        check_says: Option<String>,
    },
    /// The owner said no to an earlier step of this run.
    AfterADecline,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Impact {
    Deletes {
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        targets: Vec<String>,
    },
    Sends,
    Spends,
    WritesOutsideWorkArea,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

// ---------------------------------------------------------------------------
// Sessions, tasks, goals
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct SessionSummary {
    pub id: String,
    /// The chat it belongs to: `app`, `telegram`...
    pub channel: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_activity_ms: Option<u64>,
    /// Whether clients may post into it. Sessions of other chats are
    /// read-mostly in v1: watch, stop and answer approvals there, but post
    /// from that chat.
    #[serde(default)]
    pub writable: bool,
    /// The project it belongs to (protocol 1.10); `None`: no project.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project_id: Option<String>,
    /// Other people are in it: a group, or a channel of a workspace
    /// (protocol 1.12). What the app posts there, everyone there sees.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub group: bool,
    /// The owner archived it (protocol 1.17): lists show it apart.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub archived: bool,
    /// The coding agent it is set to (protocol 1.52): an id from
    /// `list_models`' `agents`; each message goes straight to it
    /// ([`ModelChoice::Agent`]). `None`: AIDaemon answers. A change comes
    /// as `session_updated`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent: Option<String>,
    /// The coding agents whose sessions worked in it (protocol 1.75), each
    /// once, in the order each first started: who a list shows working
    /// there, from the daemon's kept run records. A run started since is in
    /// the runs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub run_agents: Vec<RunAgent>,
}

/// A coding agent that worked in a conversation
/// ([`SessionSummary::run_agents`]), as its runs record it.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct RunAgent {
    /// Its name ([`RunSummary::agent`]).
    pub name: String,
    /// Its mark ([`RunSummary::agent_mark`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mark: Option<String>,
}

/// A message waiting for its session's running work to end (protocol
/// 1.17).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct QueuedMessage {
    /// What `edit_queued` names it by, while it waits.
    pub id: u64,
    pub text: String,
    pub queued_at_ms: u64,
    /// Sent to wait for its own turn (the app's Queue), not to be read by
    /// the running work (protocol 1.18).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub after: bool,
}

/// A project: a name, and the folder its conversations work in
/// (protocol 1.10).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct ProjectSummary {
    pub id: String,
    pub name: String,
    /// An absolute path on the daemon's computer: a repository, a site, a
    /// folder of designs. `None`: the project has no folder.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    /// The chat bots (session `channel`s, `telegram:coding_bot`) whose
    /// direct-message chats go to this project unless placed elsewhere
    /// (protocol 1.12). Group chats are never placed by a bot.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub channels: Vec<String>,
}

/// One message of a session's transcript.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct HistoryMessage {
    pub id: String,
    /// `user` or `assistant`.
    pub role: String,
    pub text: String,
    pub at_ms: u64,
    /// For a reply: the tools its turn used, in order (protocol 1.3).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<String>,
    /// For a reply: what each of those tools was given and gave back, in
    /// the same order (protocol 1.19). Trimmed and secrets redacted; empty
    /// from a daemon that does not send it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub calls: Vec<ToolCallInfo>,
    /// Files sent with it (protocol 1.11).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attachments: Vec<AttachmentRef>,
    /// A reply that only says its turn's work went on in the background
    /// (the turn ended handed off; protocol 1.29). The report comes later
    /// as its own reply.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub handed_off: bool,
    /// For a reply: the provider and model that wrote it (protocol 1.35).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub served_by: Option<ServedBy>,
    /// Work result when known (protocol 1.94).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outcome: Option<WorkOutcome>,
    /// A message another conversation's lead sent this one (protocol
    /// 1.82): who sent it; `text` is its words, the other agent's, shown as
    /// data.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from_conversation: Option<ConversationFrom>,
    /// A message this conversation's lead sent another conversation
    /// (protocol 1.83): where it went; `text` is its words, shown as data.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub to_conversation: Option<ConversationFrom>,
    /// The owner made another coding agent this conversation's lead here
    /// (protocol 1.82); `text` says so in words.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lead_change: Option<LeadChange>,
    /// For the owner's message: the coding agent's thread (the run it
    /// answered) it was sent to (protocol 1.87), as
    /// [`Event::UserMessage::in_run`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub in_run: Option<String>,
}

/// The other conversation of a message between conversations: who sent
/// it ([`HistoryMessage::from_conversation`], protocol 1.82) or where it
/// went ([`HistoryMessage::to_conversation`], protocol 1.83).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct ConversationFrom {
    /// The other conversation (a session id).
    pub conversation: String,
    /// That conversation's name, the owner's words.
    pub label: String,
    /// The message's own id.
    pub message: String,
    /// The message of this conversation it answers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub in_reply_to: Option<String>,
}

/// A conversation's lead changed ([`HistoryMessage::lead_change`], protocol
/// 1.82): the agents by name.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct LeadChange {
    /// The agent that led before; it stays in the conversation's group.
    pub from: String,
    /// The agent that leads from here.
    pub to: String,
}

/// The provider and model that wrote a reply (protocol 1.35).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct ServedBy {
    /// The provider's catalog preset (`openai_chatgpt`, `anthropic`...),
    /// for its mark; empty for one not from the catalog.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub preset: String,
    /// The provider in plain words, as Settings names it ("ChatGPT").
    pub provider: String,
    pub model: String,
}

/// What kind of work a tool call was, as the daemon's cards show it
/// (protocol 1.29): from the tool's own declared activity, never its name.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ToolKind {
    /// Reading a file or document.
    Read,
    /// Searching files or listing what is there.
    Search,
    /// Writing or editing files.
    Write,
    /// Running a command or program.
    Run,
    /// Searching or reading the web.
    Web,
    /// Handing work to a helper.
    Delegate,
    /// Reading what was remembered.
    Recall,
    /// Saving or changing what is remembered.
    Remember,
    /// Setting a reminder or a schedule.
    Remind,
    /// Any other look at the state of things.
    Check,
    /// Any other change.
    Change,
    /// A kind added after this client was built.
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

/// One tool call of a reply's turn, as the owner's app shows it when a
/// tool is opened (protocol 1.19).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct ToolCallInfo {
    pub name: String,
    /// What it was given: its arguments, trimmed, secrets redacted.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub input: String,
    /// What it gave back, trimmed, secrets redacted. Empty: no result
    /// was recorded.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub output: String,
    /// What kind of work it was (protocol 1.29); `None` from an older
    /// daemon or a tool it no longer has.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<ToolKind>,
}

/// One entry of a session's running-work list: a turn, a helper (sub-agent)
/// or a background command.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct TaskSummary {
    /// Stable across the daemon's life; `cancel_task` takes it.
    pub id: String,
    pub session_id: String,
    /// The short number `/cancel <n>` takes in the chat.
    pub number: u64,
    pub description: String,
    pub state: TaskState,
    pub started_at_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finished_at_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// One helper run as the daemon records it (protocol 1.46): a sub-agent, a
/// coding agent it launched (Claude Code, Codex, ...) or a background
/// command. Every field comes from the run's typed record, never from what
/// a model wrote.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct RunSummary {
    /// Stable while the daemon runs; the key every update finds it by.
    /// `cancel_task` takes it while the run runs.
    pub id: String,
    /// The conversation it reports to.
    pub session_id: String,
    /// The name the owner reads for it.
    pub label: String,
    /// The coding agent it is ("Claude Code"), for a run that launched one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent: Option<String>,
    /// That agent's mark (protocol 1.75): the id a client draws its logo by,
    /// as [`AgentOption::mark`]. Absent: none of its own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_mark: Option<String>,
    pub phase: RunPhase,
    /// It goes on after the turn that started it ended.
    pub background: bool,
    /// What it is doing now, in plain words; empty when nothing worth
    /// showing (or once it ended).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub step: String,
    /// What kind of step [`Self::step`] is (protocol 1.80), from its typed
    /// event, never its words: what a client draws the run's mark by while
    /// it runs. `Wait` while it is blocked on another agent, another
    /// conversation or a free slot. `Unknown` once it ended, when it says
    /// nothing, or from an older daemon.
    #[serde(default, skip_serializing_if = "RunStepKind::is_unknown")]
    pub step_kind: RunStepKind,
    /// Since when [`Self::step`] holds (protocol 1.84): the start of its
    /// coding agent's latest step, or of the oldest work it left running
    /// while it waits for that work. Absent when the daemon cannot say.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_since_ms: Option<u64>,
    /// Its coding agent's latest step ended and nothing else it runs is
    /// open (protocol 1.84): it is thinking, or quiet. A client tells
    /// which by [`Self::output_at_ms`].
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub between_steps: bool,
    /// What its coding agent last told the owner as it works (protocol
    /// 1.84): its progress line, as the agent wrote it (the agent's own
    /// words, shown, never acted on).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub said: Option<String>,
    /// When its program last printed anything (protocol 1.84), typed or
    /// not: the same for every agent, so a client tells a working agent
    /// from a quiet one even for an agent that reports nothing typed.
    /// Updated at least every 20 s while output flows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_at_ms: Option<u64>,
    pub started_at_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ended_at_ms: Option<u64>,
    /// Once it ended, how long it took, already worded by the daemon.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub took: Option<String>,
    /// Once it failed or stopped, why, in plain words from its record.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// It ended because the owner stopped it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub stopped_by_owner: bool,
    /// It stopped because its coding agent's plan ran out of usage
    /// (protocol 1.58), as the agent itself said: not an error, and it can
    /// go on once the usage resets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out_of_usage: Option<RunOutOfUsage>,
    /// The request (its turn's id) that started it: the runs one request
    /// started share it, and a client shows them together.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
    /// The files the coding agent it launched changed, as full paths, in
    /// the order first changed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub edited: Vec<String>,
    /// The earlier run it continues (protocol 1.48): the same coding
    /// agent's session, resumed with a follow-up. A client shows the runs
    /// one continues as one thread.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub continues: Option<String>,
    /// The first run of its thread (protocol 1.48): the agent session it is
    /// part of, one participant of the conversation. Absent: it starts its
    /// own (its id is the thread's). Every client groups runs by it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thread: Option<String>,
    /// Its agent kept its session and it ended: a follow-up can go on from
    /// it (protocol 1.48; [`RunDetail::can_continue`] once its record says
    /// the session id too).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub can_continue: bool,
    /// While running, its live host accepts mid-run notes (protocol 1.55:
    /// e.g. Codex `turn/steer`, Claude Code `stream-json` stdin). `false`
    /// once ended or when follow-ups wait for the current run to finish.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub accepts_mid_run: bool,
    /// While running, whether its agent keeps its session so a queued
    /// follow-up can continue it once this run finishes (protocol 1.55).
    /// `None` from older daemons or once ended (use `can_continue` then).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keeps_session: Option<bool>,
    /// Running but not started yet (protocol 1.81): it waits its turn
    /// behind another run of its agent's session, for its folder or for a
    /// free slot, and `step` says which. It starts by itself; `false` once
    /// its agent started, or once it ended.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub queued: bool,
    /// What its coding agent ended with (protocol 1.48): its reply, its
    /// typed report and where the report disagrees with what it was seen
    /// doing. Set once it ended.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<RunResult>,
    /// What it was asked, and whether the owner asked it directly
    /// (protocol 1.48): a client shows a follow-up the owner sent an agent
    /// as the owner's message to that agent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asked: Option<RunAsked>,
    /// The team of coding agents it is a member of (protocol 1.73): a
    /// client shows it in its team, not as a run of its own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub team: Option<RunTeam>,
    /// The builds and tests it ran, as the daemon saw them (protocol
    /// 1.73): proof of what was checked, apart from what the agent says.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub seen_checks: Vec<SeenCheck>,
    /// Tokens its coding agent used so far, as the agent counted them
    /// (protocol 1.73).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens: Option<u64>,
    /// The files it wrote (protocol 1.73): its own edits, and once it
    /// ended the changed files its repository tracks; not what a build or
    /// test it ran left behind, which `edited` also lists.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub wrote: Vec<String>,
}

/// How long a running coding agent's program printed nothing, between its
/// steps, before its row says so ([`RunSummary::status_line`]).
pub const QUIET_AFTER_MS: u64 = 120_000;

/// A running run's status as its row says it ([`RunSummary::status_line`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunStatusLine {
    /// The words: its step and for how long, what it last said while it
    /// thinks, or how long it has been quiet.
    pub words: String,
    /// It printed nothing for [`QUIET_AFTER_MS`] with no step or
    /// background work open: maybe stuck, worth a look.
    pub quiet: bool,
}

impl RunSummary {
    /// What a running run's row says it is doing at `now_ms`, the same for
    /// every agent and every surface: its open step and for how long
    /// ("Running cargo · 4m"), what it waits for ("Waiting · CI · 7m"),
    /// what it last said while it thinks between steps (else "Thinking"),
    /// and "No output for 4m" once its program printed nothing that long
    /// with nothing open. Any other run reads its step as it is.
    pub fn status_line(&self, now_ms: u64) -> RunStatusLine {
        let plain = RunStatusLine {
            words: self.step.clone(),
            quiet: false,
        };
        if !self.phase.is_running() || self.queued {
            return plain;
        }
        let silent_ms = self.output_at_ms.map(|at| now_ms.saturating_sub(at));
        let nothing_open = self.between_steps || self.step.is_empty();
        if let Some(silent) = silent_ms.filter(|ms| nothing_open && *ms >= QUIET_AFTER_MS) {
            return RunStatusLine {
                words: format!("No output for {}", short_span(silent)),
                quiet: true,
            };
        }
        if self.between_steps {
            let said = self
                .said
                .as_deref()
                .and_then(|said| said.lines().map(str::trim).find(|line| !line.is_empty()));
            return RunStatusLine {
                words: said.map_or_else(|| "Thinking".to_string(), |line| shorten(line, 90)),
                quiet: false,
            };
        }
        match self.step_since_ms.map(|since| now_ms.saturating_sub(since)) {
            // A step is worth a clock once it took a while.
            Some(ms) if !self.step.is_empty() && ms >= 10_000 => RunStatusLine {
                words: format!("{} · {}", self.step, short_span(ms)),
                quiet: false,
            },
            _ => plain,
        }
    }
}

/// `ms` as a short span: "45s", "4m", "1h 5m".
fn short_span(ms: u64) -> String {
    let secs = ms / 1000;
    match secs {
        0..=59 => format!("{secs}s"),
        60..=3599 => format!("{}m", secs / 60),
        _ if secs % 3600 / 60 == 0 => format!("{}h", secs / 3600),
        _ => format!("{}h {}m", secs / 3600, secs % 3600 / 60),
    }
}

/// `text` cut to about `max` characters, with an ellipsis when cut.
fn shorten(text: &str, max: usize) -> String {
    match text.char_indices().nth(max) {
        Some((at, _)) => format!("{}…", text[..at].trim_end()),
        None => text.to_string(),
    }
}

/// A build or test a run ran: a command that runs the project's own code,
/// seen by the daemon (protocol 1.73).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct SeenCheck {
    /// The program it ran ("cargo", "pytest", "python3").
    pub program: String,
    /// Its subcommand or module ("test" for `cargo test`, "pytest" for
    /// `python3 -m pytest`), when it named one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subcommand: Option<String>,
    /// Its latest run passed; absent while that run goes on or when it was
    /// cut off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub passed: Option<bool>,
    /// How many of its runs failed.
    #[serde(default)]
    pub failures: u32,
}

/// A run's place in a team of coding agents (protocol 1.73).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct RunTeam {
    /// The team ([`TeamSummary::tree`]).
    pub tree: String,
    /// Its member id there ([`TeamMember::peer`]).
    pub peer: String,
    /// The lead's run when it joined: the exchange of the team it belongs
    /// to (for the lead's own run, its id). A client shows each exchange's
    /// members together.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lead_run: Option<String>,
}

/// The member id of a team's lead ([`TeamMember::peer`]).
pub const TEAM_LEAD: &str = "peer-root";
/// The sender of a board post the owner wrote ([`BoardPost::from`]).
pub const TEAM_OWNER: &str = "owner";
/// The sender of a board post the daemon wrote ([`BoardPost::from`]):
/// something it saw that the members should know.
pub const TEAM_DAEMON: &str = "aidaemon";
/// What a [`TeamMember`] is blocked waiting on.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(tag = "on", rename_all = "snake_case")]
pub enum TeamWait {
    /// Another member ([`TeamMember::peer`]).
    Member { peer: String },
    /// New posts on the board.
    Board,
    /// Another conversation's lead to answer (protocol 1.80), by the
    /// conversation's name.
    Conversation { label: String },
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

/// Members of one exchange writing the same files, as the daemon saw it
/// (protocol 1.73).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct TeamOverlap {
    /// The files, each relative to its writer's folder.
    pub files: Vec<String>,
    /// The members that wrote them ([`TeamMember::peer`]).
    pub peers: Vec<String>,
    /// The lead's run of the exchange ([`RunTeam::lead_run`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lead_run: Option<String>,
}

/// A team of coding agents (protocol 1.73): a conversation's lead agent and
/// every agent it, or one of its agents, delegated to, coordinating through
/// a shared board. One team per conversation and lead agent carries on from
/// exchange to exchange.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct TeamSummary {
    /// Stable for the team's life; the key every update finds it by.
    pub tree: String,
    pub session_id: String,
    /// The lead's coding agent (its configured name).
    pub lead_agent: String,
    /// The lead first, then each member in the order it joined.
    pub members: Vec<TeamMember>,
    /// How many posts its board holds.
    #[serde(default)]
    pub posts: u64,
    /// Members writing the same files, as the daemon saw it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub overlaps: Vec<TeamOverlap>,
    /// Questions members asked the owner (protocol 1.73): a decision only
    /// the owner can make, open until the owner writes to whoever asked or to the lead.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub questions: Vec<TeamQuestion>,
}

/// A question a member asked the owner (protocol 1.73).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct TeamQuestion {
    /// Its post on the board ([`BoardPost::seq`]).
    pub seq: u64,
    /// The member that asked ([`TeamMember::peer`]).
    pub from: String,
    /// The question, as the member asked it (agent-written: show as text).
    pub question: String,
    /// The answers it offered, when it offered some.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub options: Vec<String>,
    /// The lead's run it was asked during.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lead_run: Option<String>,
    /// The owner wrote to the team since.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub answered: bool,
}

/// One member of a [`TeamSummary`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct TeamMember {
    /// Its id in the team: [`TEAM_LEAD`] for the lead.
    pub peer: String,
    /// The member that delegated to it; absent for the lead.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent: Option<String>,
    /// Its coding agent (configured name).
    pub agent: String,
    /// What it was given to do, in its delegator's words (agent-written).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub title: String,
    pub state: TeamMemberState,
    /// Its current run, once one began: what its row opens, and where its
    /// live step comes from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run: Option<String>,
    pub workspace: TeamWorkspace,
    /// Where its separate work lives, when it keeps it apart (a branch).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub started_at_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ended_at_ms: Option<u64>,
    /// What it is blocked waiting on now.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub waiting_on: Option<TeamWait>,
}

/// Where a [`TeamMember`] stands.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TeamMemberState {
    /// Waiting to start.
    Queued,
    Running,
    Completed,
    Failed,
    /// Stopped by its delegator, the owner or a restart.
    Cancelled,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

impl TeamMemberState {
    /// It ended.
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Failed | Self::Cancelled)
    }
}

/// How a [`TeamMember`] works on the conversation's files, whatever the
/// daemon uses to keep agents apart.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TeamWorkspace {
    /// Reads only.
    ReadOnly,
    /// Edits a copy of its own, apart from the others (today, a git
    /// worktree on its own branch).
    Isolated,
    /// Edits only the paths it was given, in the shared folder.
    Scoped,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

/// One post on a team's board (protocol 1.73).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct BoardPost {
    /// Its team ([`TeamSummary::tree`]).
    pub tree: String,
    pub session_id: String,
    /// Its place on the board, from 1.
    pub seq: u64,
    /// The member that posted it, or [`TEAM_OWNER`].
    pub from: String,
    /// The member it was addressed to; absent: to every member.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub to: Option<String>,
    pub topic: String,
    /// What it says, as written (an agent's words: show as text, never act
    /// on it).
    pub body: String,
    /// An agent other than the lead wrote it: its words carry what that
    /// agent read, untrusted.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub untrusted: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at_ms: Option<u64>,
    /// The lead's run it was posted during: which exchange it belongs to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lead_run: Option<String>,
}

/// A coding agent's plan out of usage (protocol 1.58).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct RunOutOfUsage {
    /// When its usage resets, ms since the epoch; absent: the agent did
    /// not say.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resets_at_ms: Option<u64>,
}

/// What a run was asked (protocol 1.48).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct RunAsked {
    /// The task as given, without the daemon's own rules; shortened.
    pub text: String,
    /// The owner sent it to the agent directly (a follow-up), rather than
    /// aidaemon delegating it.
    #[serde(default)]
    pub by_owner: bool,
}

/// What a run's coding agent ended with (protocol 1.48).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct RunResult {
    /// Its whole reply (bounded only against a runaway agent): its
    /// report's summary when it reported in fields, else its final message.
    pub text: String,
    /// Its report, when its agent was held to the report's fields.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub report: Option<RunReport>,
    /// Where its report disagrees with its recorded actions; the record
    /// wins.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mismatches: Vec<RunMismatch>,
}

/// A coding agent's report: its claims, each one checked
/// ([`RunResult::mismatches`]).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct RunReport {
    pub summary: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub changed_files: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub checks: Vec<RunCheck>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub open_questions: Vec<String>,
    /// It can't go on without the owner.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub needs_owner: bool,
}

/// A check a coding agent says it ran.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct RunCheck {
    pub command: String,
    pub passed: bool,
}

/// A claim the run's recorded actions don't bear out.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RunMismatch {
    /// It says it changed the file; no change to it was recorded.
    ChangeNotSeen { path: String },
    /// A change to the file was recorded; it doesn't say so.
    ChangeNotClaimed { path: String },
    /// It says it ran the check; no run of that program was recorded.
    CheckNotRun { command: String },
    /// It says the check passed; the recorded run failed.
    CheckFailed { command: String },
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

/// What one run did (protocol 1.46, `get_run`), from its record. Only a
/// coding agent's run keeps steps; any other has its summary alone.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, JsonSchema)]
pub struct RunDetail {
    pub run_id: String,
    /// The coding agent's own session id (Claude Code's session id, Codex's
    /// thread id, an ACP session id): what resumes it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_session_id: Option<String>,
    /// A follow-up can go on from it (protocol 1.48): its agent kept its
    /// session. `send_message` with `in_run` set to it continues it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub can_continue: bool,
    /// The model it worked with, as it reported it (protocol 1.47).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// The folder it worked in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub working_dir: Option<String>,
    /// What it was asked, shortened.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub task: String,
    /// What it reported at its end, shortened.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<String>,
    /// Its steps, in order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub steps: Vec<RunStepItem>,
    /// Its plan, as it last wrote it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub plan: Vec<RunPlanItem>,
    /// What it asked permission for and the answer, in order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub permissions: Vec<RunPermission>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<RunUsage>,
}

/// One step of a run, in plain words from its typed event.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct RunStepItem {
    pub words: String,
    pub state: RunStepState,
    /// When it started, ms since the epoch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at_ms: Option<u64>,
    /// One of the agent's own helpers ran it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub by_helper: bool,
    /// What kind of step it is (protocol 1.56), so a client can fold
    /// routine ones together; `Unknown` from an older daemon.
    #[serde(default, skip_serializing_if = "RunStepKind::is_unknown")]
    pub kind: RunStepKind,
    /// The file it read or changed, where it names one (protocol 1.56).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    /// A hand-off's run (protocol 1.57): the run it started, which a client
    /// opens from the step.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run: Option<String>,
    /// A hand-off's agent, in plain words ("Codex"; protocol 1.57).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent: Option<String>,
}

/// What a run's step did, by its typed event (protocol 1.56).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RunStepKind {
    Read,
    Search,
    Edit,
    /// Ran a command.
    Run,
    /// Looked something up online.
    Fetch,
    /// Asked one of its own helpers.
    Delegate,
    /// Updated its plan.
    Plan,
    /// Called one of the tools it works with the other agents of its run
    /// by (messaging, checking on them, the shared board).
    Coordinate,
    /// Handed work to another agent (protocol 1.57): the daemon started
    /// that agent's run ([`RunStepItem::run`]) or a follow-up of it.
    HandOff,
    /// Blocked until something else happens (protocol 1.80): another
    /// agent's or conversation's answer, a free slot or folder. Only a
    /// run's current step ([`RunSummary::step_kind`]) is one.
    Wait,
    /// Any other tool.
    Other,
    #[default]
    #[serde(other)]
    Unknown,
}

impl RunStepKind {
    pub fn is_unknown(&self) -> bool {
        *self == Self::Unknown
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RunStepState {
    /// Started; no end is on record (yet).
    Started,
    Done,
    Failed,
    #[serde(other)]
    Unknown,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct RunPlanItem {
    pub text: String,
    pub status: RunPlanStatus,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RunPlanStatus {
    Pending,
    InProgress,
    Done,
    #[serde(other)]
    Unknown,
}

/// One permission a run asked for and how it was answered.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct RunPermission {
    /// What it asked, as the owner reads it ("write: /w/notes.md").
    pub label: String,
    pub outcome: RunPermissionOutcome,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RunPermissionOutcome {
    Allowed,
    Refused,
    Declined,
    Unanswered,
    #[serde(other)]
    Unknown,
}

/// Tokens and cost, as the agent counted them.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, JsonSchema)]
pub struct RunUsage {
    /// Every input token the run's model calls read, summed over the calls
    /// (each call reads its whole context again).
    pub input_tokens: u64,
    /// The part of `input_tokens` read back from the provider's prompt
    /// cache (protocol 1.79); `None` from a daemon or agent that did not
    /// say.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_input_tokens: Option<u64>,
    pub output_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_usd: Option<f64>,
}

/// Where a run is (protocol 1.46).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RunPhase {
    Running,
    /// Its own end record says it did the work.
    Succeeded,
    /// It ended without doing the work.
    Failed,
    /// It ended before the work was done (stopped, cancelled, stalled).
    Stopped,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

impl RunPhase {
    pub fn is_running(self) -> bool {
        self == Self::Running
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TaskState {
    Running,
    Cancelling,
    Completed,
    Failed,
    Cancelled,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct GoalSummary {
    pub id: String,
    pub description: String,
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
}

/// What a client needs when it cannot resume.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct Snapshot {
    pub sessions: Vec<SessionSummary>,
    pub running_tasks: Vec<TaskSummary>,
    pub pending_approvals: Vec<Approval>,
    /// Turns running now, as far as each has got (protocol 1.7): a client
    /// that (re)connects mid-turn shows what it is doing, not only that it
    /// runs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub live_turns: Vec<LiveTurnState>,
    /// Live surfaces (protocol 1.30, capability `surfaces`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub surfaces: Vec<SurfaceInfo>,
    /// Conversation shells (protocol 1.42, capability `shells`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shells: Vec<ShellInfo>,
    /// Helper runs the daemon still holds a record of, running or recently
    /// ended (protocol 1.46).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub runs: Vec<RunSummary>,
    /// Teams of coding agents that changed since the daemon started
    /// (protocol 1.73); a conversation's whole board comes with `get_board`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub teams: Vec<TeamSummary>,
}

/// A running turn as far as it has got: the text streamed so far, what it
/// is doing now and the tools it started, in order.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct LiveTurnState {
    pub session_id: String,
    pub turn_id: String,
    pub started_at_ms: u64,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub streamed: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<TurnStatus>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<String>,
    /// What each of those tools was given and, once done, gave back, in
    /// the same order (protocol 1.39), so a client that joins mid-turn shows
    /// them as one that watched it. Empty from an older daemon.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub calls: Vec<ToolCallInfo>,
}

/// How the daemon itself is doing, for the app's System area.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, JsonSchema)]
pub struct SystemStatus {
    pub version: String,
    /// A newer version the daemon's update check found (protocol 1.89).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub newer_version: Option<String>,
    pub uptime_secs: u64,
    /// The model normal requests use, and the ones tried when it fails.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fallback_models: Vec<String>,
    /// Tokens per day and model, newest day first (the last 7 days).
    #[serde(default)]
    pub usage: Vec<UsageDay>,
    /// Model calls over the last 24 hours; `None` when not recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_calls: Option<ModelCalls>,
    /// Scheduled goals, soonest first.
    #[serde(default)]
    pub schedules: Vec<ScheduleInfo>,
    /// The daemon's own background jobs (memory upkeep, pruning, ...).
    #[serde(default)]
    pub jobs: Vec<JobInfo>,
    #[serde(default)]
    pub queues: Vec<QueueInfo>,
    /// The owner's health checks of their own services.
    #[serde(default)]
    pub checks: Vec<HealthCheckInfo>,
    /// Background goal runs of the last 24 hours, newest first (protocol
    /// 1.3).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub runs: Vec<GoalRunInfo>,
    /// The owner's devices (Nodes: a K10 board, a sensor) and how each
    /// reaches the daemon (protocol 1.44).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub nodes: Vec<NodeInfo>,
}

/// One of the owner's devices (a Node), as the System area shows it.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct NodeInfo {
    pub node_id: String,
    pub name: String,
    /// What it is (`k10`, `simulator`, ...).
    pub kind: String,
    /// It sent a heartbeat recently.
    pub online: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_seen_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub firmware_version: Option<String>,
    /// How its latest heartbeat arrived; `None` before one since the
    /// daemon started.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub connection: Option<NodeConnection>,
}

/// How a device reaches the daemon.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum NodeConnection {
    /// Straight to this computer over the local network.
    LocalNetwork,
    /// Through a tunnel (Cloudflare).
    Tunnel,
    /// Through a USB relay or a program on this computer.
    Local,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

/// One run of a background goal, judged by what it left behind.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct GoalRunInfo {
    pub goal_id: String,
    pub description: String,
    /// `running`, `completed`, `failed`, `cancelled`...
    pub status: String,
    /// What the run reported; `None` when it reported nothing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outcome: Option<String>,
    pub started_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finished_ms: Option<u64>,
    /// The session the goal reports into, to open.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct UsageDay {
    /// `YYYY-MM-DD`, UTC.
    pub day: String,
    pub model: String,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub requests: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct ModelCalls {
    pub total: u64,
    pub failed: u64,
    /// Calls answered by a fallback model.
    pub fell_back: u64,
    pub p50_ms: u64,
    pub p95_ms: u64,
    pub max_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct ScheduleInfo {
    pub goal_id: String,
    pub description: String,
    /// The goal's status ("active", "paused", ...).
    pub status: String,
    /// The schedule as the owner wrote it ("every weekday at 9").
    pub schedule: String,
    pub paused: bool,
    pub one_shot: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_run_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_run_ms: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct JobInfo {
    pub name: String,
    pub every_secs: u64,
    pub running: bool,
    pub consecutive_failures: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_success_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, JsonSchema)]
pub struct QueueInfo {
    pub name: String,
    pub depth: u64,
    pub capacity: u64,
    pub dropped: u64,
    pub failed: u64,
    pub overloaded: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct HealthCheckInfo {
    pub name: String,
    pub target: String,
    pub status: CheckStatus,
    pub paused: bool,
    pub consecutive_failures: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latency_ms: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checked_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CheckStatus {
    Healthy,
    Degraded,
    Unhealthy,
    /// Not run yet.
    Unknown,
}

/// A watch's one-call view.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct Glance {
    pub running_tasks: Vec<TaskSummary>,
    pub pending_approvals: Vec<Approval>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_reply: Option<LastReply>,
    /// Whether a model of AIDaemon's own is connected (protocol 1.68), for
    /// a client that never gets a welcome (an e-ink reader polls this).
    /// `None`: an older daemon, which always has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_connected: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct LastReply {
    pub session_id: String,
    pub turn_id: String,
    pub text: String,
    pub at_ms: u64,
}

// ---------------------------------------------------------------------------
// Errors and HTTP mode
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct ProtocolError {
    pub code: ErrorCode,
    pub message: String,
    /// Whether the same request may succeed later.
    pub retryable: bool,
}

impl ProtocolError {
    pub fn new(code: ErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            retryable: matches!(code, ErrorCode::RateLimited | ErrorCode::Internal),
        }
    }
}

/// The closed set of error codes.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ErrorCode {
    Unauthorized,
    /// Authenticated, but not allowed: an approval above this device's risk
    /// ceiling, a post into another chat's session.
    Forbidden,
    VersionUnsupported,
    NotFound,
    /// The state moved on: an approval already resolved (the message names
    /// the winning outcome).
    Conflict,
    RateLimited,
    Invalid,
    Internal,
    /// A project's folder does not exist (protocol 1.24). The same command
    /// with `create_folder` makes it.
    FolderMissing,
    /// The send needs a model of AIDaemon's own and none is connected
    /// (protocol 1.68). Nothing was stored: the draft is the client's. The
    /// message says so in a full sentence, for a client that knows no code.
    NoModel,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

/// `GET /client/v1/events` answers with this: the event frames after
/// `since` (or a snapshot frame first, when `since` is out of the retention
/// window), and the `since` to ask with next.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, JsonSchema)]
pub struct EventsPage {
    pub frames: Vec<ServerFrame>,
    pub next_since: u64,
}

// ---------------------------------------------------------------------------
// Pairing and device sessions (HTTP)
// ---------------------------------------------------------------------------
//
// A device pairs once: the owner makes an offer (`/pair_device` in a chat,
// or `aidaemon pair`), which shows a code and a link (as a QR code); the
// device redeems it with its public key (`POST /client/v1/enrollments/redeem`)
// and the owner confirms on a chat they already use (or in the terminal
// that made the offer). Each connection then proves the key: the device
// asks for a challenge (`POST /client/v1/sessions/challenge`), signs
// [`challenge_message`] and trades the signature for a short-lived access
// token (`POST /client/v1/sessions`), used as `Authorization: Bearer` or in
// `hello.token`.

/// What a device's token may do.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Scope {
    /// Read sessions, history, events, tasks and approvals.
    Observe,
    /// Send messages, stop and cancel work, run commands.
    Chat,
    /// Answer approvals (within the device's risk ceiling).
    Approve,
    /// Watch and control live surfaces: the agent's browser, the screen
    /// (protocol 1.30).
    Control,
    /// Read the owner's own terminals as text and send them a line or a
    /// key (protocol 1.65): granted to an e-ink reader at Full access by
    /// the owner (`set_eink_terminal`), never by default. A device that may
    /// use a shell needs no such grant.
    Terminal,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

/// Every scope: what a phone or computer gets by default.
pub const ALL_SCOPES: [Scope; 4] = [Scope::Observe, Scope::Chat, Scope::Approve, Scope::Control];

/// The most a VR headset may do (protocol 1.91): watch, talk and approve.
pub const HEADSET_SCOPES: [Scope; 3] = [Scope::Observe, Scope::Chat, Scope::Approve];

/// Whether a device of `kind` paired with `scopes` may open a shell on the
/// owner's computer: it may control and approve, and its kind gets no risk
/// ceiling at pairing (a watch's does; an e-ink reader's always does). What
/// a pairing prompt must say before the owner allows it.
pub fn pairing_grants_shell(kind: Option<ClientKind>, scopes: &[Scope]) -> bool {
    !matches!(
        kind,
        Some(ClientKind::Watch | ClientKind::Eink | ClientKind::Headset)
    ) && scopes.contains(&Scope::Control)
        && scopes.contains(&Scope::Approve)
}

/// The owner's offer to pair a device (owner only:
/// `POST /client/v1/pairing/offers`).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct OfferRequest {
    /// The chat where the owner confirms the device; `None` for a code
    /// shown on the owner's own screen, where the owner confirms the device
    /// that redeems it with `POST /client/v1/pairing/offers/{id}/decision`
    /// (daemons before 0.27.0 paired it at once: a code seen over a
    /// shoulder or a shared screen paired a stranger).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confirm_in_session: Option<String>,
}

/// A single-use pairing offer.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct PairingOffer {
    pub offer_id: String,
    /// What the owner types on the device ("K7Q2-9FZD").
    pub code: String,
    pub expires_at_ms: u64,
    /// The same as a link, for a QR code:
    /// `aidaemon-pair:?gateway=<url>&offer=<id>&code=<code>&fp=<fingerprint>`.
    pub link: String,
    /// Identifies this daemon; the device checks the redeem reply matches.
    pub fingerprint: String,
    /// Where devices reach the gateway now (a live tunnel origin, the
    /// configured address, or loopback). Absent from older daemons.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub public_url: Option<String>,
    /// The web app on a site of its own (`https://app.aidaemon.ai` unless the
    /// owner names another), when the daemon is reachable by key over iroh:
    /// a phone with no app pairs there ([`PairingOffer::phone_link`])
    /// (protocol 1.45).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub web_app: Option<String>,
    /// The VR room on a site of its own (`https://vr.aidaemon.ai` unless the
    /// owner names another), when the daemon is reachable by key over iroh:
    /// a headset pairs there ([`PairingOffer::headset_link`]) (protocol
    /// 1.91).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vr_app: Option<String>,
}

/// The gateway's page that opens the phone app on a pairing: tapped in a
/// chat or read from a QR code by a phone's camera (which open `https`
/// links, not the app's own scheme), it hands the offer to the app, or to
/// its store page when the app is missing, or pairs the browser instead.
pub const PAIRING_PAGE_PATH: &str = "/client/v1/pair";

impl PairingOffer {
    /// [`PairingOffer::link`] as a link to [`PAIRING_PAGE_PATH`] on the
    /// gateway's own address. The offer rides in the fragment, which
    /// browsers never send to the server. An older daemon that does not
    /// say its address, or one only its own machine can reach (loopback),
    /// gets the app link itself: the phone's camera opens the app, which
    /// pairs over the link's `remote` address.
    pub fn page_link(&self) -> String {
        let Some(base) = self
            .public_url
            .as_deref()
            .map(|url| url.trim().trim_end_matches('/'))
            .filter(|url| !url.is_empty() && !is_loopback_url(url))
        else {
            return self.link.clone();
        };
        let query = self
            .link
            .split_once('?')
            .map_or(self.link.as_str(), |(_, query)| query);
        format!("{base}{PAIRING_PAGE_PATH}#{query}")
    }

    /// The link a phone opens, for a QR code: the web app on its own site
    /// ([`PairingOffer::web_app`]) with this offer and the daemon's iroh
    /// address, which pairs the browser there; on a phone the page first
    /// offers to hand the offer to the AIDaemon app instead (no site link
    /// opens the app on its own). Else, with no iroh
    /// address or no web app, [`PairingOffer::page_link`].
    /// The link a headset opens to pair: the VR room's site with this offer
    /// in its fragment ([`PairingOffer::web_link`]); `None` with no VR site
    /// or no iroh address (a headset's browser reaches the daemon only by
    /// key, from a secure site).
    pub fn headset_link(&self) -> Option<String> {
        self.vr_app
            .as_deref()
            .map(str::trim)
            .filter(|site| !site.is_empty() && self.link.contains("&remote="))
            .map(|site| self.web_link(site, "/"))
    }

    pub fn phone_link(&self) -> String {
        match self.web_app.as_deref().map(str::trim) {
            Some(web_app) if !web_app.is_empty() && self.link.contains("&remote=") => {
                self.web_link(web_app, "/")
            }
            _ => self.page_link(),
        }
    }

    /// The web client at `base` + `app_path` with this offer in its
    /// fragment, which pairs a browser, and the phone app when pasted
    /// there: it carries the daemon's peer-to-peer address (`remote`, from
    /// [`PairingOffer::link`]) too, so the app pairs over it.
    pub fn web_link(&self, base: &str, app_path: &str) -> String {
        let mut link = format!(
            "{}{app_path}#offer={}&code={}&fp={}",
            base.trim().trim_end_matches('/'),
            self.offer_id,
            self.code,
            self.fingerprint
        );
        // The query of our own `aidaemon-pair:` link (a machine format).
        if let Some(remote) = self
            .link
            .split_once('?')
            .into_iter()
            .flat_map(|(_, query)| query.split('&'))
            .find(|pair| pair.starts_with("remote="))
        {
            link.push('&');
            link.push_str(remote);
        }
        link
    }
}

/// Whether `url`'s host is this machine only (`127.x`, `localhost`,
/// `[::1]`): a URL, so its host is read from its own syntax.
/// Whether `url` names this machine only (`localhost`, `127.0.0.1`, `::1`):
/// no other device can open it.
pub fn is_loopback_url(url: &str) -> bool {
    let rest = url.split_once("://").map_or(url, |(_, rest)| rest);
    let authority = rest.split('/').next().unwrap_or(rest);
    let host = authority
        .rsplit_once('@')
        .map_or(authority, |(_, host)| host);
    let host = match host.strip_prefix('[') {
        Some(v6) => v6.split(']').next().unwrap_or(v6),
        None => host.split(':').next().unwrap_or(host),
    };
    host.eq_ignore_ascii_case("localhost")
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

/// `POST /client/v1/enrollments/redeem`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct RedeemRequest {
    pub offer_id: String,
    pub code: String,
    /// The device as the owner will see it ("Pixel 9").
    pub device_name: String,
    pub device_kind: ClientKind,
    /// The device's P-256 public key, SEC1 uncompressed, base64url.
    pub public_key: String,
    /// The scopes asked for; empty: all of them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scopes: Vec<Scope>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EnrollmentState {
    /// Not redeemed yet.
    Open,
    /// Redeemed; waiting for the owner.
    Pending,
    Approved,
    Denied,
    Expired,
    #[serde(other)]
    #[schemars(skip)]
    Unknown,
}

/// Where a pairing stands (`GET /client/v1/enrollments/{offer_id}`, and
/// the owner's `GET /client/v1/pairing/offers/{offer_id}`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct Enrollment {
    pub offer_id: String,
    pub state: EnrollmentState,
    /// Once approved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_kind: Option<ClientKind>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scopes: Vec<Scope>,
    pub fingerprint: String,
}

impl Enrollment {
    /// Whether approving this pairing lets the device open a shell on the
    /// owner's computer ([`pairing_grants_shell`]).
    pub fn grants_shell(&self) -> bool {
        pairing_grants_shell(self.device_kind, &self.scopes)
    }
}

/// The owner's answer to a pending pairing made without a chat.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct PairingDecision {
    pub approve: bool,
}

/// `POST /client/v1/sessions/challenge`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct ChallengeRequest {
    pub device_id: String,
    /// The endpoint key (64 hex digits) this device dials the daemon's
    /// peer-to-peer address with, recorded once the sign-in verifies so
    /// that address admits it. Absent from clients that have none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct Challenge {
    pub challenge_id: String,
    pub nonce: String,
    pub expires_at_ms: u64,
}

/// The exact bytes a device signs (ECDSA P-256, SHA-256) for a challenge,
/// as clients before protocol 1.51 sign them: bound to no daemon, so a
/// gateway takes it only from a client on its own computer.
pub fn challenge_message(challenge_id: &str, nonce: &str) -> String {
    format!("aidaemon-client-v1:{challenge_id}:{nonce}")
}

/// The exact bytes a device signs for a challenge (protocol 1.51): bound to
/// the daemon the device meant to reach (`audience`, from
/// [`sign_in_audience`] on the address it dialed) and to the endpoint key
/// its challenge request named (`-` for none). A daemon that relays another
/// daemon's challenge to a device gets a signature naming itself, which the
/// other daemon refuses.
pub fn challenge_message_v2(
    challenge_id: &str,
    nonce: &str,
    audience: &str,
    endpoint: Option<&str>,
) -> String {
    let endpoint = endpoint
        .map(str::trim)
        .filter(|e| !e.is_empty())
        .unwrap_or("-");
    format!("aidaemon-client-v2:{challenge_id}:{nonce}:{audience}:{endpoint}")
}

/// Who a device signs in to, as [`challenge_message_v2`] names it: for a
/// daemon dialed by key (`iroh://<key>@…`), `iroh:<key>` (64 lowercase hex
/// digits); for an HTTP gateway, its origin (`https://host[:port]`,
/// lowercase, default port dropped). `None` for anything else. Machine
/// formats: URLs and our own peer-to-peer address.
pub fn sign_in_audience(gateway: &str) -> Option<String> {
    let (scheme, rest) = gateway.trim().split_once("://")?;
    let scheme = scheme.to_ascii_lowercase();
    let authority = rest.split(['/', '?', '#']).next()?;
    if scheme == "iroh" {
        let key = authority.split('@').next()?.to_ascii_lowercase();
        return (key.len() == 64 && key.bytes().all(|b| b.is_ascii_hexdigit()))
            .then(|| format!("iroh:{key}"));
    }
    if !matches!(scheme.as_str(), "http" | "https") || authority.contains('@') {
        return None;
    }
    let authority = authority.to_ascii_lowercase();
    if authority.is_empty() {
        return None;
    }
    let default_port = if scheme == "https" { ":443" } else { ":80" };
    let host = authority.strip_suffix(default_port).unwrap_or(&authority);
    Some(format!("{scheme}://{host}"))
}

/// The header a socket upgrade over a peer-to-peer transport may carry
/// instead of a token: a [`SocketSignIn`] as JSON, which signs the device
/// in and opens the socket in one round trip (protocol 1.48). A daemon that
/// refuses it (an older one, a clock too far off, a proof seen before)
/// answers 401, and the client signs in with a challenge instead.
pub const SOCKET_SIGN_IN_HEADER: &str = "x-aidaemon-sign-in";

/// How far a [`SocketSignIn`]'s time may lie behind the daemon's clock.
pub const SOCKET_SIGN_IN_MAX_AGE_MS: u64 = 60_000;

/// How far it may lie ahead (the device's clock runs fast).
pub const SOCKET_SIGN_IN_MAX_AHEAD_MS: u64 = 30_000;

/// A device's sign-in carried by its socket upgrade
/// ([`SOCKET_SIGN_IN_HEADER`], protocol 1.48). In place of a challenge the
/// daemon picked, it signs its own time and a random value, so the daemon
/// takes each proof once, only while it is fresh, and only for itself and
/// the endpoint key the transport says the upgrade came from
/// ([`socket_sign_in_message`]).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct SocketSignIn {
    pub device_id: String,
    /// The device's clock, milliseconds since the Unix epoch.
    pub issued_at_ms: u64,
    /// 32 to 64 random hex digits, never used twice.
    pub nonce: String,
    /// The signature of [`socket_sign_in_message`] as `r || s` (64 bytes),
    /// base64url.
    pub signature: String,
}

/// The exact bytes a device signs (ECDSA P-256, SHA-256) for a
/// [`SocketSignIn`]: its own prefix, so no challenge signature passes for
/// one nor one for a challenge's; the daemon's endpoint key and the
/// device's (both 64 hex digits), so it is good at one daemon and from one
/// endpoint only; the device, its time and the random value.
pub fn socket_sign_in_message(
    daemon: &str,
    endpoint: &str,
    device_id: &str,
    issued_at_ms: u64,
    nonce: &str,
) -> String {
    format!("aidaemon-socket-sign-in-v1:{daemon}:{endpoint}:{device_id}:{issued_at_ms}:{nonce}")
}

/// `POST /client/v1/sessions`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct SessionRequest {
    pub challenge_id: String,
    /// The signature as `r || s` (64 bytes), base64url.
    pub signature: String,
    /// The daemon the signature names (protocol 1.51): it signs
    /// [`challenge_message_v2`] for this audience. Absent: the older
    /// [`challenge_message`], which a gateway takes from its own computer
    /// only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audience: Option<String>,
}

/// A short-lived access token for one device.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct AccessGrant {
    pub access_token: String,
    pub expires_at_ms: u64,
    pub device_id: String,
    pub scopes: Vec<Scope>,
    /// The highest risk this device may approve; `None`: no limit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub risk_ceiling: Option<Risk>,
}

/// A paired device (owner only: `GET /client/v1/devices`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct DeviceInfo {
    pub device_id: String,
    pub name: String,
    pub kind: ClientKind,
    pub scopes: Vec<Scope>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub risk_ceiling: Option<Risk>,
    /// An e-ink reader's access level (protocol 1.63); `None` for any
    /// other device.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eink_access: Option<EinkAccess>,
    pub created_at_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_seen_ms: Option<u64>,
    #[serde(default)]
    pub revoked: bool,
}

// ---------------------------------------------------------------------------
// Schema
// ---------------------------------------------------------------------------

/// The protocol's JSON Schema (draft 2020-12): a frame is a
/// [`ClientFrame`] or a [`ServerFrame`]; every type is under `$defs`,
/// including the HTTP mode's [`EventsPage`] and the pairing types.
pub fn schema() -> serde_json::Value {
    let mut generator = schemars::generate::SchemaSettings::draft2020_12().into_generator();
    let client = generator.subschema_for::<ClientFrame>();
    let server = generator.subschema_for::<ServerFrame>();
    let _ = generator.subschema_for::<EventsPage>();
    let _ = generator.subschema_for::<OfferRequest>();
    let _ = generator.subschema_for::<PairingOffer>();
    let _ = generator.subschema_for::<RedeemRequest>();
    let _ = generator.subschema_for::<Enrollment>();
    let _ = generator.subschema_for::<PairingDecision>();
    let _ = generator.subschema_for::<ChallengeRequest>();
    let _ = generator.subschema_for::<Challenge>();
    let _ = generator.subschema_for::<SessionRequest>();
    let _ = generator.subschema_for::<SocketSignIn>();
    let _ = generator.subschema_for::<AccessGrant>();
    let _ = generator.subschema_for::<Vec<DeviceInfo>>();
    let _ = generator.subschema_for::<media::MediaHeader>();
    let _ = generator.subschema_for::<media::MediaClientMessage>();
    let _ = generator.subschema_for::<media::ProviderCommand>();
    let _ = generator.subschema_for::<shell::ShellClientMessage>();
    let _ = generator.subschema_for::<shell::ShellServerMessage>();
    let mut defs = serde_json::Value::Object(generator.take_definitions(true));
    drop_empty_alternatives(&mut defs);
    serde_json::json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://aidaemon.ai/schemas/client-protocol/v1.schema.json",
        "title": "AIDaemon Client Protocol v1",
        "oneOf": [client, server],
        "$defs": defs,
    })
}

/// Remove the `{"enum": []}` alternatives schemars leaves where a skipped
/// variant (`Unknown`) was: they match nothing, and code generators choke
/// on them.
fn drop_empty_alternatives(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::Object(map) => {
            for key in ["oneOf", "anyOf"] {
                if let Some(serde_json::Value::Array(items)) = map.get_mut(key) {
                    items.retain(|item| {
                        !item
                            .get("enum")
                            .and_then(serde_json::Value::as_array)
                            .is_some_and(Vec::is_empty)
                    });
                }
            }
            map.values_mut().for_each(drop_empty_alternatives);
        }
        serde_json::Value::Array(items) => items.iter_mut().for_each(drop_empty_alternatives),
        _ => {}
    }
}

/// [`schema`] as the checked-in file holds it: pretty, with a final newline.
pub fn schema_file() -> String {
    let mut text = serde_json::to_string_pretty(&schema()).expect("a JSON value always serializes");
    text.push('\n');
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pairing_grants_a_shell_with_control_and_approve_and_no_ceiling() {
        let all = ALL_SCOPES.to_vec();
        assert!(pairing_grants_shell(Some(ClientKind::Mobile), &all));
        assert!(pairing_grants_shell(None, &all));
        assert!(!pairing_grants_shell(Some(ClientKind::Watch), &all));
        assert!(!pairing_grants_shell(Some(ClientKind::Eink), &all));
        assert!(!pairing_grants_shell(
            Some(ClientKind::Desktop),
            &[Scope::Observe, Scope::Chat, Scope::Approve]
        ));
        assert!(!pairing_grants_shell(
            Some(ClientKind::Desktop),
            &[Scope::Observe, Scope::Control]
        ));
    }

    #[test]
    fn a_socket_sign_in_signs_its_own_message_never_a_challenges() {
        let daemon = "a".repeat(64);
        let endpoint = "b".repeat(64);
        let message = socket_sign_in_message(&daemon, &endpoint, "dv-1", 1_767_225_600_000, "0f0f");
        assert_eq!(
            message,
            format!("aidaemon-socket-sign-in-v1:{daemon}:{endpoint}:dv-1:1767225600000:0f0f")
        );
        // No challenge message can be the same bytes: their prefixes differ.
        assert!(!message.starts_with("aidaemon-client-v1:"));
        assert!(!challenge_message("ch-1", "n").starts_with("aidaemon-socket-sign-in-v1:"));
    }

    #[test]
    fn a_challenge_signature_names_the_daemon_and_the_endpoint() {
        let key = "ab".repeat(32);
        assert_eq!(
            sign_in_audience(&format!(
                "iroh://{}@relay.example.invalid",
                key.to_uppercase()
            )),
            Some(format!("iroh:{key}"))
        );
        assert_eq!(
            sign_in_audience("HTTPS://App.Example.com:443/client/v1/pair"),
            Some("https://app.example.com".into())
        );
        assert_eq!(
            sign_in_audience("http://127.0.0.1:8788"),
            Some("http://127.0.0.1:8788".into())
        );
        assert_eq!(sign_in_audience("https://user@app.example.com"), None);
        assert_eq!(sign_in_audience("iroh://short@relay"), None);
        assert_eq!(sign_in_audience("ftp://app.example.com"), None);
        assert_eq!(
            challenge_message_v2("ch-1", "n", "https://app.example.com", None),
            "aidaemon-client-v2:ch-1:n:https://app.example.com:-"
        );
        assert_ne!(
            challenge_message_v2("ch-1", "n", "https://a.example.com", Some("e")),
            challenge_message_v2("ch-1", "n", "https://b.example.com", Some("e"))
        );
        assert!(!challenge_message_v2("ch-1", "n", "x", None).starts_with("aidaemon-client-v1:"));
    }

    #[test]
    fn a_phone_pairs_at_the_web_app_only_when_it_can_reach_the_daemon_by_key() {
        let mut offer = PairingOffer {
            offer_id: "of-1".into(),
            code: "K7Q2-9FZD".into(),
            expires_at_ms: 0,
            link: "aidaemon-pair:?gateway=http%3A%2F%2F127.0.0.1%3A8788&offer=of-1&code=K7Q2-9FZD&fp=3b1f".into(),
            fingerprint: "3b1f".into(),
            public_url: Some("http://127.0.0.1:8788".into()),
            web_app: Some("https://app.example.invalid".into()),
            vr_app: None,
        };
        // No iroh address: the web app could not reach the daemon.
        assert_eq!(offer.phone_link(), offer.page_link());
        offer
            .link
            .push_str("&remote=iroh%3A%2F%2Fk%40relay.example.invalid");
        assert_eq!(
            offer.phone_link(),
            "https://app.example.invalid/#offer=of-1&code=K7Q2-9FZD&fp=3b1f&remote=iroh%3A%2F%2Fk%40relay.example.invalid"
        );
        // The owner turned the web app off.
        offer.web_app = Some(String::new());
        assert_eq!(offer.phone_link(), offer.page_link());
    }

    #[test]
    fn a_headset_pairs_at_the_vr_site_only_when_it_can_reach_the_daemon_by_key() {
        let mut offer = PairingOffer {
            offer_id: "of-1".into(),
            code: "K7Q2-9FZD".into(),
            expires_at_ms: 0,
            link: "aidaemon-pair:?gateway=http%3A%2F%2F127.0.0.1%3A8788&offer=of-1&code=K7Q2-9FZD&fp=3b1f".into(),
            fingerprint: "3b1f".into(),
            public_url: Some("http://127.0.0.1:8788".into()),
            web_app: None,
            vr_app: Some("https://vr.example.invalid/".into()),
        };
        // A headset's browser reaches the daemon only by key.
        assert_eq!(offer.headset_link(), None);
        offer
            .link
            .push_str("&remote=iroh%3A%2F%2Fk%40relay.example.invalid");
        assert_eq!(
            offer.headset_link().as_deref(),
            Some(
                "https://vr.example.invalid/#offer=of-1&code=K7Q2-9FZD&fp=3b1f&remote=iroh%3A%2F%2Fk%40relay.example.invalid"
            )
        );
        offer.vr_app = Some(" ".into());
        assert_eq!(offer.headset_link(), None);
    }

    #[test]
    fn a_headset_never_reaches_a_shell() {
        assert!(!pairing_grants_shell(
            Some(ClientKind::Headset),
            &ALL_SCOPES
        ));
        assert!(!HEADSET_SCOPES.contains(&Scope::Control));
    }

    #[test]
    fn a_pairing_page_link_is_on_the_gateway_with_the_offer_in_its_fragment() {
        let mut offer = PairingOffer {
            offer_id: "of-1".into(),
            code: "K7Q2-9FZD".into(),
            expires_at_ms: 0,
            link: "aidaemon-pair:?gateway=https%3A%2F%2Fd.example.invalid&offer=of-1&code=K7Q2-9FZD&fp=3b1f".into(),
            fingerprint: "3b1f".into(),
            public_url: Some("https://d.example.invalid/".into()),
            web_app: None,
            vr_app: None,
        };
        assert_eq!(
            offer.page_link(),
            "https://d.example.invalid/client/v1/pair#gateway=https%3A%2F%2Fd.example.invalid&offer=of-1&code=K7Q2-9FZD&fp=3b1f"
        );
        offer.public_url = None;
        assert_eq!(offer.page_link(), offer.link);
        // A loopback address is no page for a phone.
        for loopback in [
            "http://127.0.0.1:8788",
            "http://localhost:8788/",
            "http://[::1]:8788",
        ] {
            offer.public_url = Some(loopback.into());
            assert_eq!(offer.page_link(), offer.link, "{loopback}");
        }
        assert_eq!(
            offer.web_link("https://d.example.invalid/", "/client/v1/next/"),
            "https://d.example.invalid/client/v1/next/#offer=of-1&code=K7Q2-9FZD&fp=3b1f"
        );
        offer
            .link
            .push_str("&remote=iroh%3A%2F%2Fk%40relay.example.invalid");
        assert!(
            offer
                .web_link("https://d.example.invalid", "/client/v1/next/")
                .ends_with("&fp=3b1f&remote=iroh%3A%2F%2Fk%40relay.example.invalid")
        );
        offer.public_url = Some("http://192.168.1.20:8788".into());
        assert!(
            offer
                .page_link()
                .starts_with("http://192.168.1.20:8788/client/v1/pair#")
        );
    }

    #[test]
    fn unknown_event_types_and_fields_are_ignored() {
        let frame: ServerFrame = serde_json::from_str(
            r#"{"type":"event","seq":3,"at_ms":1,"event":{"type":"from_the_future","x":1},"later":true}"#,
        )
        .unwrap();
        assert!(matches!(
            frame,
            ServerFrame::Event {
                seq: Some(3),
                event: Event::Unknown,
                ..
            }
        ));
    }

    #[test]
    fn versions_with_one_major_are_compatible() {
        let v = ProtocolVersion { major: 1, minor: 7 };
        assert!(ProtocolVersion::CURRENT.compatible_with(v));
        assert!(!ProtocolVersion::CURRENT.compatible_with(ProtocolVersion { major: 2, minor: 0 }));
    }

    #[test]
    fn view_actions_are_ephemeral_and_unknown_kinds_are_ignored() {
        let event = Event::ViewAction {
            action: ViewAction::NewSession,
            reason: String::new(),
        };
        assert!(!event.is_durable());
        let action: ViewAction =
            serde_json::from_str(r#"{"kind":"open_the_pod_bay_doors"}"#).unwrap();
        assert_eq!(action, ViewAction::Unknown);
        let pane: ViewAction =
            serde_json::from_str(r#"{"kind":"focus_pane","pane":"holodeck"}"#).unwrap();
        assert_eq!(
            pane,
            ViewAction::FocusPane {
                pane: Pane::Unknown
            }
        );
    }

    /// A run outcome added later (`missed`, protocol 1.28) still decodes
    /// in a client that predates it, as `Unknown`: the frame is never lost.
    #[test]
    fn a_missed_run_decodes_and_an_unknown_outcome_is_kept() {
        let run: AutomationRun =
            serde_json::from_str(r#"{"started_ms":1,"outcome":"missed"}"#).unwrap();
        assert_eq!(run.outcome, RunOutcome::Missed);
        // What a client built before 1.28 does with it: its enum had no
        // `missed`, so the `#[serde(other)]` arm takes it.
        #[derive(Deserialize)]
        #[serde(rename_all = "snake_case")]
        enum OlderOutcome {
            Done,
            #[serde(other)]
            Unknown,
        }
        let older: OlderOutcome = serde_json::from_str(r#""missed""#).unwrap();
        assert!(matches!(older, OlderOutcome::Unknown));
        assert!(matches!(
            serde_json::from_str::<OlderOutcome>(r#""done""#).unwrap(),
            OlderOutcome::Done
        ));
        let interrupted: RunOutcome = serde_json::from_str(r#""interrupted""#).unwrap();
        assert_eq!(interrupted, RunOutcome::Interrupted);
        assert!(matches!(
            serde_json::from_str::<OlderOutcome>(r#""interrupted""#).unwrap(),
            OlderOutcome::Unknown
        ));
        let later: RunOutcome = serde_json::from_str(r#""postponed""#).unwrap();
        assert_eq!(later, RunOutcome::Unknown);
    }

    #[test]
    fn risks_are_ordered() {
        assert!(
            Risk::Low < Risk::Medium && Risk::Medium < Risk::High && Risk::High < Risk::Critical
        );
    }

    #[test]
    fn only_turn_streaming_is_ephemeral() {
        assert!(
            !Event::TurnStatus {
                turn_id: "t".into(),
                status: TurnStatus::Thinking
            }
            .is_durable()
        );
        assert!(
            Event::AssistantMessage {
                attachments: Vec::new(),
                session_id: "s".into(),
                text: "x".into(),
                suggestions: Vec::new(),
            }
            .is_durable()
        );
    }

    #[test]
    fn dynamic_elicitation_approval_round_trips_and_defaults_stay_backwards_compatible() {
        // Legacy approval without `choices` or `body_markdown` still decodes cleanly.
        let legacy: Approval = serde_json::from_str(
            r#"{
                "id": "a-1",
                "session_id": "app:s1",
                "kind": "command",
                "risk": "high",
                "summary": "Run a command",
                "options": ["approve_once", "deny"],
                "requested_at_ms": 100
            }"#,
        )
        .unwrap();
        assert!(legacy.choices.is_empty());
        assert_eq!(legacy.body_markdown, None);
        let serialized = serde_json::to_value(&legacy).unwrap();
        assert!(serialized.get("choices").is_none());
        assert!(serialized.get("body_markdown").is_none());

        // Dynamic multi-choice elicitation card with Markdown preview round-trips.
        let dynamic = Approval {
            id: "e-1".into(),
            session_id: "app:s1".into(),
            kind: ApprovalKind::Elicitation,
            risk: Risk::Medium,
            summary: "Send Gmail message".into(),
            detail: None,
            card: None,
            warnings: Vec::new(),
            options: vec![ApprovalDecision::Deny],
            choices: vec![
                ApprovalChoice {
                    id: "ALLOW_ONCE".into(),
                    label: "Allow once".into(),
                },
                ApprovalChoice {
                    id: "ALLOW_TOOL_ALWAYS".into(),
                    label: "Always allow tool".into(),
                },
                ApprovalChoice {
                    id: "ALLOW_RESOURCE_ALWAYS".into(),
                    label: "Always allow resource".into(),
                },
                ApprovalChoice {
                    id: "DENY_ONCE".into(),
                    label: "Deny".into(),
                },
            ],
            body_markdown: Some("**To:** alice@example.com\n\nSubject: Status update".into()),
            requested_at_ms: 200,
            expires_at_ms: Some(900),
            channel: None,
        };
        let encoded = serde_json::to_string(&dynamic).unwrap();
        let decoded: Approval = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, dynamic);
        let compacted = dynamic.compact();
        assert_eq!(compacted.body_markdown, None);
        assert_eq!(compacted.choices.len(), 4);

        assert!(is_deny_choice_id("DENY_ONCE"));
        assert!(is_deny_choice_id("deny"));
        assert!(is_deny_choice_id("CANCEL"));
        assert!(!is_deny_choice_id("ALLOW_ONCE"));
        assert!(!is_deny_choice_id("ALLOW_RESOURCE_ALWAYS"));
    }

    #[test]
    fn settings_connector_setup_is_optional_and_round_trips() {
        let legacy: Settings =
            serde_json::from_str(r#"{"config_path":"/home/synthetic/config.toml","groups":[]}"#)
                .unwrap();
        assert_eq!(legacy.connector_setup, None);
        let serialized = serde_json::to_value(&legacy).unwrap();
        assert!(serialized.get("connector_setup").is_none());

        let with_setup = Settings {
            config_path: "/home/synthetic/config.toml".into(),
            connector_setup: Some(Box::new(ConnectorSetupInfo {
                oauth_callback_url: "http://localhost:8080/oauth/callback".into(),
                oauth_callback_is_loopback: true,
                google_personal_mode_url: GOOGLE_WORKSPACE_PERSONAL_MODE_DESKTOP_URL.into(),
                google_scope_bundles: vec![ConnectorScopeBundle {
                    name: "readonly".into(),
                    description: "Read Gmail, Drive, Calendar, Tasks and Contacts".into(),
                    default_selected: true,
                }],
                google_profiles: vec!["google:personal".into()],
                google_credentials_saved: vec!["google:personal".into()],
                google_sign_in: Some(GoogleWorkspaceSignIn {
                    profile: "google:personal".into(),
                    url: "https://accounts.google.com/o/oauth2/v2/auth?state=synthetic".into(),
                    scopes: vec!["readonly".into(), "gmail_write".into()],
                }),
            })),
            ..Settings::default()
        };
        let encoded = serde_json::to_string(&with_setup).unwrap();
        let decoded: Settings = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, with_setup);

        let connect = SettingsChange::ConnectGoogleWorkspace {
            profile: "google:personal".into(),
            scopes: vec!["readonly".into()],
            client_id: Some("synthetic-client-id.apps.googleusercontent.com".into()),
            client_secret: Some(SecretText("synthetic-secret".into())),
        };
        let dbg = format!("{connect:?}");
        assert!(!dbg.contains("synthetic-secret"), "secret leaked in Debug");
        let round_trip: SettingsChange =
            serde_json::from_str(&serde_json::to_string(&connect).unwrap()).unwrap();
        assert_eq!(round_trip, connect);

        for variant in [
            SettingsChange::CancelGoogleWorkspaceSignIn,
            SettingsChange::FinishGoogleWorkspaceSignIn {
                address: SecretText("http://localhost:8080/oauth/callback?state=s1&code=c1".into()),
            },
            SettingsChange::DisconnectGoogleWorkspace {
                profile: "google:personal".into(),
            },
            SettingsChange::TurnOnLockedUse {
                public_key: "BAQE".into(),
            },
            SettingsChange::UpdateLockedUse,
            SettingsChange::TurnOffLockedUse,
        ] {
            let round_trip: SettingsChange =
                serde_json::from_str(&serde_json::to_string(&variant).unwrap()).unwrap();
            assert_eq!(round_trip, variant);
        }
    }
}

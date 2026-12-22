//! # aidaemon-client-gateway
//!
//! **Tier: internal.** Internal to aidaemon, no stability promise.
//!
//! The Client Gateway serves the AIDaemon Client Protocol v1
//! ([`aidaemon_client_protocol`]) so the owner's own apps (a terminal UI, a
//! web page, a phone, a watch) drive and watch the daemon:
//!
//! - an app's message runs as a turn on the same
//!   [`aidaemon_channels::turns::TurnRunner`] the chat bots use,
//!   with the same queueing, stop and approval behaviour ([`AppSurface`]);
//! - every chat's turns are reported as client events
//!   ([`TurnObserver`](aidaemon_channels::turns::TurnObserver)), so a turn
//!   started from Telegram shows in the app too;
//! - every approval card the hub routes is shown to clients
//!   ([`ApprovalTap`](aidaemon_channels::hub::ApprovalTap)) and the first
//!   answer, from a client or the chat, settles it;
//! - durable events go to the `client_events` log first, so a client that
//!   reconnects resumes from its last `seq` without loss or duplicates, or
//!   gets a snapshot when it is too far behind;
//! - commands are idempotent by `request_id` for 24 hours.
//!
//! Loopback only, with a local token from `aidaemon client-token`. The
//! application supplies what only it knows through [`ClientHost`].

// Feature unification only (cargo-hakari); keeps the unused-dependency lint quiet.
use workspace_hack as _;

mod approvals;

/// A tool call's kind of work as the app is told it: the daemon's card
/// kind, one to one.
pub fn tool_kind(kind: aidaemon_core::card::ActivityKind) -> aidaemon_client_protocol::ToolKind {
    use aidaemon_client_protocol::ToolKind;
    use aidaemon_core::card::ActivityKind;
    match kind {
        ActivityKind::Read => ToolKind::Read,
        ActivityKind::Search => ToolKind::Search,
        ActivityKind::Write => ToolKind::Write,
        ActivityKind::Run => ToolKind::Run,
        ActivityKind::Web => ToolKind::Web,
        ActivityKind::Delegate => ToolKind::Delegate,
        ActivityKind::Recall => ToolKind::Recall,
        ActivityKind::Remember => ToolKind::Remember,
        ActivityKind::Remind => ToolKind::Remind,
        ActivityKind::Check => ToolKind::Check,
        ActivityKind::Change => ToolKind::Change,
    }
}
mod bus;
pub mod client_feature;
pub mod client_view;
mod config;
mod eink;
pub mod files;
pub mod first_run;
pub mod folders;
pub mod git;
pub mod headset_code;
mod observer;
mod pair_page;
pub mod pairing;
pub mod project_files;
mod remote;
pub mod remote_screens;
mod server;
pub mod setup;
pub mod shells;
#[cfg(feature = "ssh")]
pub mod ssh;
pub mod surfaces;
pub mod token;
pub mod unlock;
mod util;
pub mod views;
pub mod voice;

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use aidaemon_channels::hub::{ChannelHub, HubChannel};
use aidaemon_channels::stop::{self, StopRequest};
use aidaemon_channels::turns::{MidRunPlacement, Turn, TurnDeps, TurnRunner};
use aidaemon_client_protocol::{
    Applies, ApprovalDecision, ClientKind, Command, CommandResult, ErrorCode, Event, Glance,
    HistoryMessage, LastReply, MemoryItem, MidRun, OwnerInfo, ProjectSummary, ProtocolError, Risk,
    Scope, SearchHit, ServerFrame, SessionChanges, SessionSummary, Settings, SettingsChange,
    SettingsOutcome, SetupAction, SetupState, SlashCommand, Snapshot, TaskState, TaskSummary,
    TurnState,
};
use aidaemon_store_sqlite::SqliteClientEventLog;
use aidaemon_tools::semantics::UserRole;
use async_trait::async_trait;
use tokio::sync::mpsc;
use tracing::{info, warn};

pub use approvals::Approvals;
pub use bus::{EventBus, OWNER};
pub use config::{ClientGatewayConfig, SshAccessConfig};
pub use observer::{AppChannel, AppSurface, GatewayObserver, Ids};
pub use pairing::{BridgePairer, Pairing, Principal};
pub use remote::bridge_router;
pub use remote::remote_router;
pub use server::{exposed_router, local_router, router, serve};
pub use views::{ViewError, ViewTargets};

/// The hub channel and turn platform name of the app.
pub const APP_CHANNEL: &str = "app";
/// Sessions started from a client: `app:<id>`.
pub const APP_SESSION_PREFIX: &str = "app:";
/// How long a command's reply is remembered for a retry.
const REPLY_MEMORY: Duration = Duration::from_secs(24 * 60 * 60);
/// How often the log is trimmed.
const UPKEEP_EVERY: Duration = Duration::from_secs(60 * 60);

/// A program a new terminal can start (protocol 1.64): how apps show it,
/// and the command line typed into the terminal's shell to start it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TerminalProgram {
    pub option: aidaemon_client_protocol::AgentOption,
    /// Quoted already, as the owner would type it.
    pub line: String,
    /// Variables its shell starts with (a launcher's), set, never typed.
    pub env: Vec<(String, String)>,
}

/// A conversation's teams and their boards, as [`ClientHost::board`] reads
/// them: teams newest last, posts oldest first.
#[derive(Debug, Clone, Default)]
pub struct Board {
    pub teams: Vec<aidaemon_client_protocol::TeamSummary>,
    pub posts: Vec<aidaemon_client_protocol::BoardPost>,
    /// Older posts were left out.
    pub more: bool,
}

/// What only the application knows: its sessions, their transcripts and
/// its slash commands.
#[async_trait]
pub trait ClientHost: Send + Sync {
    /// Every session the daemon knows, any order.
    async fn sessions(&self) -> anyhow::Result<Vec<SessionSummary>>;
    /// Up to `limit` of the session's newest user and assistant messages,
    /// oldest first.
    async fn history(&self, session_id: &str, limit: usize) -> anyhow::Result<Vec<HistoryMessage>>;
    /// Run slash command `command` (without the slash) as the owner; `None`
    /// when there is no such command.
    async fn slash(&self, session_id: &str, command: &str, args: &str) -> Option<String>;
    /// Whether slash command `command` (without the slash) changes who may
    /// use the daemon (pairing or unpairing a device): only the owner's
    /// local token runs it here, never a paired device, which may not
    /// change what it or another device may do.
    fn owner_only_command(&self, _command: &str) -> bool {
        false
    }
    fn owner(&self) -> OwnerInfo {
        OwnerInfo::default()
    }
    /// The connected provider that offers `model`, with it, for a reply
    /// written by it (protocol 1.35); `None` when no provider lists it.
    /// Called inline as a turn ends: answer from memory and config only.
    fn served_by(&self, _model: &str) -> Option<aidaemon_client_protocol::ServedBy> {
        None
    }
    /// How the daemon itself is doing; `None` when this host does not say.
    async fn system(&self) -> Option<aidaemon_client_protocol::SystemStatus> {
        None
    }
    /// Up to `limit` messages of any session holding every word of
    /// `query`, newest first.
    async fn search(&self, _query: &str, _limit: usize) -> anyhow::Result<Vec<SearchHit>> {
        Ok(Vec::new())
    }
    /// The slash commands the owner can run.
    fn commands(&self) -> Vec<SlashCommand> {
        Vec::new()
    }
    /// What the daemon remembers about the owner.
    async fn memories(&self) -> anyhow::Result<Vec<MemoryItem>> {
        Ok(Vec::new())
    }
    /// Active memories, the true active total before any truncation, and
    /// archived memories available for restore (protocol 1.61).
    async fn memories_snapshot(
        &self,
    ) -> anyhow::Result<(Vec<MemoryItem>, Option<u64>, Vec<MemoryItem>)> {
        let items = self.memories().await?;
        let total = Some(items.len() as u64);
        Ok((items, total, Vec::new()))
    }
    /// Forget memory `id`; `false` when there is no such memory.
    async fn forget(&self, _id: &str) -> anyhow::Result<bool> {
        Ok(false)
    }
    /// Update memory `id`'s value in place (protocol 1.61). `Ok(None)` when
    /// not found or not editable.
    async fn edit_memory(&self, _id: &str, _value: &str) -> anyhow::Result<Option<MemoryItem>> {
        Ok(None)
    }
    /// Reversibly archive memory `id` (protocol 1.61). `false` when not found
    /// or not archivable.
    async fn archive_memory(&self, _id: &str) -> anyhow::Result<bool> {
        Ok(false)
    }
    /// Restore archived memory `id` back to active recall (protocol 1.61).
    async fn restore_memory(&self, _id: &str) -> anyhow::Result<Option<MemoryItem>> {
        Ok(None)
    }
    /// Fold duplicate memory `fold_id` into surviving memory `keep_id` (protocol 1.74).
    async fn merge_memory(&self, _fold_id: &str, _keep_id: &str) -> anyhow::Result<bool> {
        Ok(false)
    }
    /// Mark two overlapping memories as distinct (protocol 1.74).
    async fn dismiss_memory_overlap(
        &self,
        _memory_id: &str,
        _other_id: &str,
    ) -> anyhow::Result<bool> {
        Ok(false)
    }
    /// Confirm an inferred/derived memory as owner-verified (protocol 1.74).
    async fn confirm_memory(&self, _id: &str) -> anyhow::Result<Option<MemoryItem>> {
        Ok(None)
    }

    /// The uncommitted changes in the git repositories session
    /// `session_id` worked in; empty when it worked in none.
    async fn changes(&self, _session_id: &str) -> anyhow::Result<SessionChanges> {
        Ok(SessionChanges::default())
    }

    /// What a new terminal can start (protocol 1.64): the coding agents
    /// installed here. A plain shell needs no entry.
    async fn terminal_programs(&self) -> Vec<TerminalProgram> {
        Vec::new()
    }

    /// Folders a new terminal may start in, most likely first (protocol
    /// 1.64): the owner's projects'. The home folder is added after them.
    async fn terminal_folders(&self) -> Vec<PathBuf> {
        Vec::new()
    }

    /// The folder conversation `session_id`'s shell starts in (its
    /// project's); `None`: the owner's home folder.
    async fn shell_folder(&self, _session_id: &str) -> anyhow::Result<Option<std::path::PathBuf>> {
        Ok(None)
    }

    /// Name conversation `session_id` (`None` or blank: back to the name
    /// taken from what was said) (protocol 1.17). `Err`: why not.
    async fn rename_session(&self, _session_id: &str, _title: Option<&str>) -> Result<(), String> {
        Err("This daemon does not rename conversations".to_string())
    }

    /// Archive conversation `session_id`, or bring it back (protocol 1.17).
    async fn archive_session(&self, _session_id: &str, _archived: bool) -> Result<(), String> {
        Err("This daemon does not archive conversations".to_string())
    }

    /// Delete conversation `session_id` for good, as a confirmed `/wipe`
    /// erases it (protocol 1.59): its work stops and everything of it goes.
    /// The host's erase tells the gateway ([`TurnObserver::session_erased`]),
    /// which drops what clients were sent of it. `Err`: why not.
    ///
    /// [`TurnObserver::session_erased`]: aidaemon_channels::turns::TurnObserver::session_erased
    async fn delete_session(&self, _session_id: &str) -> Result<(), String> {
        Err("This daemon does not delete conversations".to_string())
    }

    /// Undo the uncommitted changes to `path` in repository `root`, one of
    /// session `session_id`'s; the changes after (protocol 1.17).
    async fn revert_file(
        &self,
        _session_id: &str,
        _root: &str,
        _path: &str,
    ) -> Result<SessionChanges, String> {
        Err("This daemon does not undo changes".to_string())
    }

    /// Session `session_id`'s own git worktree and the checkout it is a
    /// worktree of, when it works in one (protocol 1.70: its Files read
    /// it). `None`: it works in its project's folder.
    async fn conversation_worktree(
        &self,
        _session_id: &str,
    ) -> Option<(std::path::PathBuf, std::path::PathBuf)> {
        None
    }

    /// Merge the branch of session `session_id`'s own worktree `root` into
    /// its checkout; the changes after (protocol 1.69).
    async fn merge_worktree(
        &self,
        _session_id: &str,
        _root: &str,
    ) -> Result<SessionChanges, String> {
        Err("This daemon does not merge worktrees".to_string())
    }

    /// Take session `session_id`'s worktree branch into its checkout; the
    /// changes after (protocol 1.69).
    async fn check_out_worktree(
        &self,
        _session_id: &str,
        _root: &str,
    ) -> Result<SessionChanges, String> {
        Err("This daemon does not check out worktrees".to_string())
    }

    /// The local branches of project `project_id`'s repository, the
    /// checked-out one first (protocol 1.69).
    async fn branches(
        &self,
        _project_id: &str,
    ) -> Result<Vec<aidaemon_client_protocol::BranchInfo>, String> {
        Err("This daemon does not list branches".to_string())
    }

    /// Where new coding-agent conversation `session_id` works (protocol
    /// 1.69): in a git worktree of its own or in the project's folder
    /// (`None`: the daemon's default), and the branch its worktree starts
    /// from. A host without worktrees ignores it.
    async fn set_session_workspace(
        &self,
        _session_id: &str,
        _worktree: Option<bool>,
        _start_from: Option<&str>,
    ) -> Result<(), String> {
        Ok(())
    }

    /// Whether `path` holds secrets (keys, credentials, env files, the
    /// daemon's own config): a project's Files view shows its name, never
    /// its text (protocol 1.32).
    fn is_secret_path(&self, path: &std::path::Path) -> bool {
        aidaemon_tools::path_class::DaemonPaths::default().is_secret(path)
    }

    /// The owner's projects.
    async fn projects(&self) -> anyhow::Result<Vec<ProjectSummary>> {
        Ok(Vec::new())
    }

    /// Make a project; with `create_folder`, make its missing folder too.
    /// `Err`: it could not be made, and why in plain words
    /// (`FolderMissing` when only the folder is missing).
    async fn create_project(
        &self,
        _name: &str,
        _path: Option<&str>,
        _create_folder: bool,
    ) -> Result<ProjectSummary, ProtocolError> {
        Err(ProtocolError::new(
            ErrorCode::Invalid,
            "This daemon has no projects",
        ))
    }

    /// Rename a project or change its folder (`Some("")` removes it).
    /// `Err`: nothing changed, and why.
    async fn update_project(
        &self,
        _id: &str,
        _name: Option<&str>,
        _path: Option<&str>,
        _create_folder: bool,
    ) -> Result<ProjectSummary, ProtocolError> {
        Err(ProtocolError::new(
            ErrorCode::Invalid,
            "This daemon has no projects",
        ))
    }

    /// Delete a project: its conversations, goals and runs go to no
    /// project and its bots to none; its folder stays. `Err`: nothing
    /// changed, and why.
    async fn delete_project(&self, _id: &str) -> Result<(), ProtocolError> {
        Err(ProtocolError::new(
            ErrorCode::Invalid,
            "This daemon has no projects",
        ))
    }

    /// The providers and models a conversation can be set to answer with
    /// (protocol 1.16).
    async fn model_options(&self) -> anyhow::Result<aidaemon_client_protocol::ModelOptions> {
        Ok(Default::default())
    }

    /// The model and effort conversation `session_id` answers with.
    async fn session_model(
        &self,
        session_id: &str,
    ) -> anyhow::Result<aidaemon_client_protocol::SessionModel> {
        Ok(aidaemon_client_protocol::SessionModel {
            session_id: session_id.to_string(),
            ..Default::default()
        })
    }

    /// Set what conversation `session_id` answers with from its next turn;
    /// a `None` stays as it is. `Err`: nothing changed, and why.
    async fn set_session_model(
        &self,
        _session_id: &str,
        _model: Option<aidaemon_client_protocol::ModelChoice>,
        _effort: Option<aidaemon_client_protocol::Effort>,
    ) -> Result<aidaemon_client_protocol::SessionModel, String> {
        Err("This daemon cannot change a conversation's model".to_string())
    }

    /// Put session `session_id` in project `project_id` (`None`: in no
    /// project). `Err`: it stayed where it was, and why.
    async fn set_session_project(
        &self,
        _session_id: &str,
        _project_id: Option<&str>,
    ) -> Result<(), String> {
        Err("This daemon has no projects".to_string())
    }

    /// Send chat bot `channel`'s direct-message chats to project
    /// `project_id` (`None`: to no project).
    async fn set_channel_project(
        &self,
        _channel: &str,
        _project_id: Option<&str>,
    ) -> Result<(), String> {
        Err("This daemon has no projects".to_string())
    }

    /// Keep `run` as it stands, for its conversation's history
    /// ([`Self::past_runs`]): called inline on each change the app is told
    /// of, its end included, so a run a restart cuts off keeps its record.
    /// Hand the write off rather than wait on it.
    fn keep_run(&self, _run: &aidaemon_client_protocol::RunSummary) {}

    /// Name the agent session whose thread is `thread` in conversation
    /// `session_id` (`None`: take its name away). `Err`: why not, in plain
    /// words.
    async fn rename_agent(
        &self,
        _session_id: &str,
        _thread: &str,
        _name: Option<&str>,
    ) -> Result<(), String> {
        Err("This daemon can't name agents".to_string())
    }

    /// The names the owner gave conversation `session_id`'s agents, by
    /// thread.
    async fn agent_names(
        &self,
        _session_id: &str,
    ) -> anyhow::Result<std::collections::BTreeMap<String, String>> {
        Ok(Default::default())
    }

    /// Conversation `session_id`'s runs as [`Self::keep_run`] last kept
    /// them, oldest first (a live run's is held in memory too, and that one
    /// wins).
    async fn past_runs(
        &self,
        _session_id: &str,
    ) -> anyhow::Result<Vec<aidaemon_client_protocol::RunSummary>> {
        Ok(Vec::new())
    }

    /// Conversation `session_id`'s teams of coding agents and the newest
    /// posts of their boards (`get_board`).
    async fn board(&self, _session_id: &str) -> anyhow::Result<Board> {
        Ok(Board::default())
    }

    /// What run `run_id` did, as its record keeps it (`get_run`).
    async fn run_detail(
        &self,
        run_id: &str,
    ) -> anyhow::Result<aidaemon_client_protocol::RunDetail> {
        Ok(aidaemon_client_protocol::RunDetail {
            run_id: run_id.to_string(),
            agent_session_id: None,
            can_continue: false,
            model: None,
            working_dir: None,
            task: String::new(),
            result: None,
            steps: Vec::new(),
            plan: Vec::new(),
            permissions: Vec::new(),
            usage: None,
        })
    }

    /// Everything that runs on its own, next to run first.
    async fn automations(
        &self,
    ) -> anyhow::Result<Vec<aidaemon_client_protocol::AutomationSummary>> {
        Ok(Vec::new())
    }

    /// Change automation `id` as its owner: whether it changed, and what
    /// to tell them. `Err`: it could not be tried.
    async fn change_automation(
        &self,
        _id: &str,
        _change: aidaemon_client_protocol::AutomationChange,
    ) -> Result<(bool, String), String> {
        Err("This daemon has no automations".to_string())
    }

    /// Rename, reschedule or re-instruct one automation (protocol 1.15); a
    /// `None` field stays. Returns whether it changed, and what happened.
    async fn edit_automation(
        &self,
        _id: &str,
        _name: Option<&str>,
        _when: Option<&str>,
        _instructions: Option<&str>,
        _notify: Option<aidaemon_client_protocol::AutomationNotify>,
    ) -> Result<(bool, String), String> {
        Err("This daemon has no automations".to_string())
    }

    /// The daemon's settings; `None` when this host does not show them.
    async fn settings(&self) -> anyhow::Result<Option<Settings>> {
        Ok(None)
    }

    /// What `change` needs before it runs: nothing, or the owner's
    /// approval. `Err`: it cannot be made (why, in plain words).
    async fn settings_gate(&self, _change: &SettingsChange) -> Result<SettingsGate, String> {
        Err("This daemon does not change its settings from apps".to_string())
    }

    /// Make `change`; `approved`: the owner approved it (what
    /// [`Self::settings_gate`] asked for). `Err`: nothing was changed, and why.
    async fn change_settings(
        &self,
        _change: SettingsChange,
        _approved: bool,
    ) -> Result<SettingsDone, String> {
        Err("This daemon does not change its settings from apps".to_string())
    }

    /// A signed-in client sent a command: it reaches the gateway.
    fn client_seen(&self) {}

    /// First-run setup still to finish; `None` when there is none.
    async fn setup(&self) -> Option<SetupState> {
        None
    }

    /// Take a step of first-run setup. `Err`: it could not be taken, and
    /// why, in plain words.
    async fn setup_step(&self, _action: SetupAction) -> Result<SetupState, String> {
        Err("This daemon is already set up".to_string())
    }

    /// The voice model the owner's devices may talk with (protocol 1.91,
    /// `start_voice`); `None`: none configured, and `voice` is not offered.
    /// Called on each welcome and each start: answer from config only.
    fn voice(&self) -> Option<voice::VoiceConfig> {
        None
    }

    /// Whether a model of AIDaemon's own is connected. Default: true (a
    /// host that cannot run without one).
    fn model_connected(&self) -> bool {
        true
    }

    /// Take a step of connecting a model on the running daemon (the model
    /// steps of [`SetupAction`]). `Err`: it could not be taken, and why, in
    /// plain words.
    async fn model_setup_step(&self, _action: SetupAction) -> Result<SetupState, String> {
        Err("This daemon does not connect models from apps".to_string())
    }
}

/// What a settings change needs before it runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SettingsGate {
    Free,
    /// The owner's approval, with what the card says.
    Ask {
        summary: String,
        warnings: Vec<String>,
        risk: Risk,
        /// Only another device (or the owner at the computer) may approve:
        /// it widens what the daemon may do.
        other_device: bool,
    },
}

/// A settings change made.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SettingsDone {
    pub message: String,
    pub applies: Option<Applies>,
}

/// The session a settings change's approval card belongs to.
pub const SETTINGS_SESSION: &str = "app:settings";

/// What the owner's chats are told when a settings change waits on a paired
/// device: what it is and where to answer it. No buttons: a chat never
/// approves a settings change.
fn settings_waiting_notice(summary: &str) -> String {
    format!(
        "⏳ A settings change waits for your approval in the AIDaemon app: {summary}\n\n\
         Approve or deny it on a paired device; a chat can't approve settings."
    )
}

/// A new app conversation's id.
pub fn new_app_session_id() -> String {
    format!("{APP_SESSION_PREFIX}{}", uuid::Uuid::new_v4().simple())
}

/// How long a settings change waits for its approval.
const SETTINGS_APPROVAL_WAIT: Duration = Duration::from_secs(10 * 60);

/// Hands events to the bus in the order they were raised, from code that
/// cannot wait (the turn observer, the approval tap).
#[derive(Clone)]
pub struct Publisher(mpsc::UnboundedSender<(Option<String>, Event)>);

impl Publisher {
    pub fn publish(&self, session_id: Option<String>, event: Event) {
        let _ = self.0.send((session_id, event));
    }
}

/// What a send that needs AIDaemon's model, with none connected, is refused
/// with: a full sentence, since an older app shows only the text.
pub const NO_MODEL_MESSAGE: &str = "AIDaemon needs a model to answer here. Connect one in \
                                    Settings, or set this conversation to a coding agent.";

/// The scope a device needs for `command`; `None`: none beyond pairing, or
/// a check of its own. `Observe` commands only read.
fn needed_scope(command: &Command) -> Option<Scope> {
    match command {
        Command::SendMessage { .. }
        | Command::StopTurn { .. }
        | Command::CancelTask { .. }
        | Command::ClearSession { .. }
        | Command::RunSlash { .. } => Some(Scope::Chat),
        Command::ResolveApproval { .. }
        | Command::ResolveElicitation { .. }
        | Command::AnswerUnlock { .. } => Some(Scope::Approve),
        Command::ListSessions { .. }
        | Command::GetHistory { .. }
        | Command::GetGlance
        | Command::GetSnapshot
        | Command::GetSystem
        | Command::SearchMessages { .. }
        | Command::ListCommands
        | Command::ListMemories
        | Command::GetSettings
        | Command::GetSetup
        | Command::GetChanges { .. }
        | Command::ListProjects
        | Command::ListAutomations
        | Command::GetRun { .. }
        | Command::GetBoard { .. }
        | Command::ListModels
        | Command::GetSessionModel { .. } => Some(Scope::Observe),
        Command::SetSessionModel { .. } => Some(Scope::Chat),
        Command::ListQueued { .. } => Some(Scope::Observe),
        Command::RenameSession { .. }
        | Command::RenameAgent { .. }
        | Command::ArchiveSession { .. }
        | Command::DeleteSession { .. }
        | Command::RevertFile { .. }
        | Command::MergeWorktree { .. }
        | Command::CheckOutWorktree { .. }
        | Command::EditQueued { .. } => Some(Scope::Chat),
        // A project's branch names: what its Code tab starts from.
        Command::ListBranches { .. } => Some(Scope::Chat),
        // A project's source is more than a watch should read; a device
        // that may chat could ask the agent for it anyway.
        Command::ListProjectFiles { .. } | Command::ReadProjectFile { .. } => Some(Scope::Chat),
        // The folders of the daemon's computer, for a project's folder,
        // which a device that may chat can already name.
        Command::ListFolders { .. } | Command::MakeFolder { .. } => Some(Scope::Chat),
        Command::CreateProject { .. }
        | Command::UpdateProject { .. }
        | Command::DeleteProject { .. }
        | Command::SetSessionProject { .. }
        | Command::SetChannelProject { .. }
        | Command::ChangeAutomation { .. }
        | Command::EditAutomation { .. } => Some(Scope::Chat),
        Command::ForgetMemory { .. }
        | Command::EditMemory { .. }
        | Command::ArchiveMemory { .. }
        | Command::RestoreMemory { .. }
        | Command::MergeMemory { .. }
        | Command::DismissMemoryOverlap { .. }
        | Command::ConfirmMemory { .. }
        | Command::UploadFile { .. }
        | Command::ChangeSettings { .. }
        | Command::Setup { .. }
        | Command::ModelSetup { .. } => Some(Scope::Chat),
        Command::ListDevices => Some(Scope::Observe),
        // A client's lines about itself, only written to the daemon's log.
        Command::ClientLog { .. } => Some(Scope::Observe),
        // The agent's screens (their sites and titles) are for a device
        // that may watch them.
        Command::ListSurfaces => Some(Scope::Control),
        Command::PointAt { .. } | Command::ShareScreen { .. } => Some(Scope::Control),
        Command::SetDeviceScopes { .. } => None,
        // And more, checked below: no ceiling, not an e-ink reader.
        Command::PairEinkDevice { .. }
        | Command::PairHeadset { .. }
        | Command::SetEinkAccess { .. }
        | Command::RevokeDevice { .. } => Some(Scope::Approve),
        // Talking with the voice ends in messages the device could send.
        Command::StartVoice => Some(Scope::Chat),
        Command::OpenSurface { .. }
        | Command::CloseSurface { .. }
        | Command::TakeControl { .. }
        | Command::ReleaseControl { .. } => Some(Scope::Control),
        // A shell runs anything here: checked below, beyond a scope.
        Command::OpenShell { .. } | Command::CloseShell { .. } | Command::AttachShell { .. } => {
            Some(Scope::Control)
        }
        // The owner's terminals as text, and starting one: checked below,
        // beyond a scope (typing into one runs anything already, so starting
        // one asks no more).
        Command::ListTerminals
        | Command::ReadTerminal { .. }
        | Command::TypeInTerminal { .. }
        | Command::OpenTerminal { .. }
        | Command::GetTerminalOptions => Some(Scope::Observe),
        Command::SetEinkTerminal { .. } => Some(Scope::Approve),
        Command::Unknown => None,
    }
}

/// The gateway's address as pairing links name it: the first origin of
/// `endpoints`, else `fallback` (config `public_url` or loopback).
#[derive(Clone)]
pub(crate) struct PublicUrl {
    pub endpoints: aidaemon_core::EndpointSource,
    pub fallback: String,
}

impl PublicUrl {
    pub fn get(&self) -> String {
        self.endpoints
            .current()
            .into_iter()
            .next()
            .map(|origin| origin.trim_end_matches('/').to_string())
            .unwrap_or_else(|| self.fallback.clone())
    }
}

/// Everything the gateway runs on.
pub struct GatewayDeps {
    /// The turn runner's services (the same the bots run on).
    pub turns: TurnDeps,
    pub hub: Arc<ChannelHub>,
    pub host: Arc<dyn ClientHost>,
    /// The log, on the daemon's database.
    pub log: SqliteClientEventLog,
    pub config: ClientGatewayConfig,
    /// Where devices reach the gateway: a live tunnel origin, then
    /// `config.public_url`. `EndpointSource::fixed(vec![])` serves the
    /// configured or loopback address only.
    pub endpoints: aidaemon_core::EndpointSource,
    /// The local token's hash.
    pub token_file: PathBuf,
    /// Where pairing confirmations go: the hub's approval queue (the same
    /// one the agent's cards use). `None`: pairings are confirmed only
    /// through the owner's decision call.
    pub approvals: Option<mpsc::Sender<aidaemon_channels::hub::ApprovalRequest>>,
    /// Files with messages (uploads, and pictures and documents the agent
    /// sends). `None`: the gateway takes no attachments.
    pub files: Option<Arc<files::FileStore>>,
}

/// Who sent a command.
#[derive(Debug, Clone)]
pub struct Caller {
    pub kind: Option<ClientKind>,
    pub device: Option<String>,
    pub compact: bool,
    /// The token's owner: the local owner or a paired device.
    pub principal: Principal,
    /// The caller's socket, when it declared `view_actions`: a message it
    /// sends makes it the session's view target.
    pub view_connection: Option<u64>,
    /// It declared `terminals` (protocol 1.64): it tells the owner's own
    /// terminals from conversations' shells.
    pub terminals: bool,
}

impl Caller {
    /// The device an answer is attributed to: its paired name first, since
    /// the name a client declares is its own say and would let one device
    /// answer as another.
    pub fn answering_device(&self) -> Option<String> {
        self.principal
            .device_name
            .clone()
            .or_else(|| self.device.clone())
    }

    /// The owner at the machine, with nothing else known.
    pub fn owner() -> Self {
        Self {
            kind: None,
            device: None,
            compact: false,
            principal: Principal::owner(),
            view_connection: None,
            terminals: false,
        }
    }
}

/// The running gateway.
pub struct ClientGateway {
    pub(crate) bus: Arc<EventBus>,
    pub(crate) publisher: Publisher,
    pub(crate) approvals: Arc<Approvals>,
    pub(crate) ids: Ids,
    runner: TurnRunner,
    turns: TurnDeps,
    host: Arc<dyn ClientHost>,
    active: Arc<Mutex<HashSet<String>>>,
    /// Chat conversations' contexts, for replies from the app.
    contexts: observer::Contexts,
    /// Turns running now, as far as each has got.
    live: observer::LiveTurns,
    /// Teams of coding agents as they last changed this boot.
    teams: observer::Teams,
    hub: Arc<ChannelHub>,
    pub(crate) config: ClientGatewayConfig,
    endpoints: aidaemon_core::EndpointSource,
    pub(crate) token_file: PathBuf,
    pub(crate) pairing: Arc<Pairing>,
    pub(crate) views: Arc<ViewTargets>,
    /// Requests being handled now, so a retry waits for the first answer.
    in_flight: Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>,
    /// `client_log` lines each device wrote this minute.
    client_logs: ClientLogBudget,
    pub(crate) files: Option<Arc<files::FileStore>>,
    /// Live surfaces, once the daemon attaches its registry.
    pub(crate) surfaces: std::sync::OnceLock<Arc<surfaces::SurfaceDesk>>,
    /// Conversation shells, once the daemon attaches its registry.
    pub(crate) shells: std::sync::OnceLock<Arc<shells::ShellDesk>>,
    /// The guard that lets the owner's phone unlock this Mac, once attached.
    unlock_guard: std::sync::OnceLock<Arc<dyn unlock::UnlockGuard>>,
    /// A client signed in with the local token since start (the owner at
    /// this computer): first-run codes stop ([`first_run`]).
    pub(crate) local_token_used: std::sync::atomic::AtomicBool,
}

impl ClientGateway {
    /// Wire the gateway into the daemon: see every turn and approval card,
    /// take app sessions on the hub, and start the event writer and the
    /// log's upkeep. Serving is separate ([`serve`]).
    pub async fn start(deps: GatewayDeps) -> anyhow::Result<Arc<Self>> {
        let boot = uuid::Uuid::new_v4().simple().to_string()[..8].to_string();
        let ids = Ids { boot: boot.clone() };
        let bus = Arc::new(EventBus::new(deps.log));
        let (tx, mut rx) = mpsc::unbounded_channel::<(Option<String>, Event)>();
        let publisher = Publisher(tx);
        {
            let bus = bus.clone();
            tokio::spawn(async move {
                while let Some((session_id, event)) = rx.recv().await {
                    bus.publish(session_id, event).await;
                }
            });
        }

        let approvals = Arc::new(Approvals::new(publisher.clone(), boot));
        // Cards do not survive a restart: settle those a previous process
        // left open in the log.
        match bus
            .log()
            .open_refs(OWNER, "approval_requested", "approval_resolved")
            .await
        {
            Ok(rows) => approvals.withdraw_stale(
                rows.into_iter()
                    .filter_map(|row| row.ref_id.map(|id| (id, row.session_id)))
                    .collect(),
            ),
            Err(error) => warn!(%error, "Could not read open approvals from the client log"),
        }
        // Turns do not survive a restart either: end those a previous
        // process left running in the log, so a client that resumes stops
        // showing them as working (and offering Stop).
        match bus
            .log()
            .open_refs(OWNER, "turn_started", "turn_completed")
            .await
        {
            Ok(rows) => {
                for row in rows {
                    let Some(turn_id) = row.ref_id else { continue };
                    bus.publish(
                        row.session_id,
                        Event::TurnCompleted {
                            turn_id,
                            text: String::new(),
                            attachments: Vec::new(),
                            state: TurnState::Cancelled,
                            error: Some("The daemon restarted before this turn finished.".into()),
                            outcome: None,
                            served_by: None,
                        },
                    )
                    .await;
                }
            }
            Err(error) => warn!(%error, "Could not read open turns from the client log"),
        }
        // Nor do tasks: one whose last update says it runs ends cancelled,
        // or a client keeps counting it as work and offering Stop.
        match bus.log().latest_per_ref(OWNER, "task_updated").await {
            Ok(rows) => {
                for row in rows {
                    let Ok(Event::TaskUpdated { mut task }) =
                        serde_json::from_str::<Event>(&row.payload)
                    else {
                        continue;
                    };
                    if !matches!(task.state, TaskState::Running | TaskState::Cancelling) {
                        continue;
                    }
                    task.state = TaskState::Cancelled;
                    task.finished_at_ms = Some(bus::now_ms());
                    task.error = Some("The daemon restarted before this task finished.".into());
                    bus.publish(row.session_id, Event::TaskUpdated { task })
                        .await;
                }
            }
            Err(error) => warn!(%error, "Could not read open tasks from the client log"),
        }

        let active = Arc::new(Mutex::new(HashSet::new()));
        let contexts = observer::Contexts::default();
        let live = observer::LiveTurns::default();
        let teams = observer::Teams::default();
        deps.turns.watch.set(Arc::new(GatewayObserver {
            publisher: publisher.clone(),
            ids: ids.clone(),
            active: active.clone(),
            running: Mutex::default(),
            live: live.clone(),
            contexts: contexts.clone(),
            files: deps.files.clone(),
            host: deps.host.clone(),
            teams: teams.clone(),
        }));
        deps.hub.set_approval_tap(approvals.clone());
        let kept = observer::Kept::default();
        if let Some(files) = deps.files.clone() {
            deps.hub.set_media_tap(Arc::new(observer::MediaToClients {
                publisher: publisher.clone(),
                files,
                kept: kept.clone(),
            }));
        }
        deps.hub
            .register_channel(Arc::new(AppChannel {
                publisher: publisher.clone(),
                approvals: approvals.clone(),
                files: deps.files.clone(),
                kept,
            }) as Arc<dyn HubChannel>)
            .await;

        let pairing = Arc::new(Pairing::new(
            bus.log().clone(),
            deps.approvals,
            PublicUrl {
                endpoints: deps.endpoints.clone(),
                fallback: deps.config.public_url(),
            },
            deps.config.watch_risk_ceiling,
            crate::token::install_fingerprint(&deps.token_file),
        ));
        if let Some(files) = deps.files.clone() {
            pairing.set_files(files);
        }
        let gateway = Arc::new(Self {
            pairing,
            bus,
            publisher,
            approvals,
            ids,
            runner: TurnRunner::new(deps.turns.clone()),
            turns: deps.turns,
            host: deps.host,
            active,
            contexts,
            live,
            teams,
            hub: deps.hub.clone(),
            config: deps.config,
            endpoints: deps.endpoints,
            token_file: deps.token_file,
            views: Arc::default(),
            in_flight: Mutex::default(),
            client_logs: ClientLogBudget::default(),
            files: deps.files,
            surfaces: std::sync::OnceLock::new(),
            unlock_guard: std::sync::OnceLock::new(),
            shells: std::sync::OnceLock::new(),
            local_token_used: std::sync::atomic::AtomicBool::new(false),
        });
        let upkeep = Arc::downgrade(&gateway);
        tokio::spawn(async move {
            loop {
                let Some(gateway) = upkeep.upgrade() else {
                    return;
                };
                gateway.upkeep().await;
                drop(gateway);
                tokio::time::sleep(UPKEEP_EVERY).await;
            }
        });
        Ok(gateway)
    }

    /// Trim the log to its retention and forget old replies.
    pub async fn upkeep(&self) {
        let now = bus::now_ms();
        let day_ms = 24 * 60 * 60 * 1000;
        let before = now.saturating_sub(self.config.retention_days.saturating_mul(day_ms));
        match self
            .bus
            .log()
            .prune(OWNER, before, self.config.max_events)
            .await
        {
            Ok(0) => {}
            Ok(removed) => info!(removed, "Trimmed the client event log"),
            Err(error) => warn!(%error, "Could not trim the client event log"),
        }
        // A run's update carries the whole run, so only its newest is worth
        // replaying (one long run's thousands of updates filled 12 GB).
        match self.bus.log().drop_superseded(OWNER, "run_updated").await {
            Ok(0) => {}
            Ok(removed) => info!(
                removed,
                "Dropped superseded run updates from the client event log"
            ),
            Err(error) => warn!(%error, "Could not drop superseded run updates"),
        }
        let forget = now.saturating_sub(u64::try_from(REPLY_MEMORY.as_millis()).unwrap_or(0));
        if let Err(error) = self.bus.log().forget_replies_before(forget).await {
            warn!(%error, "Could not forget old client replies");
        }
    }

    pub fn bus(&self) -> &EventBus {
        &self.bus
    }

    /// The address devices reach the gateway at: a live tunnel origin, else
    /// `public_url`, else the loopback address.
    pub fn public_base(&self) -> String {
        PublicUrl {
            endpoints: self.endpoints.clone(),
            fallback: self.config.public_url(),
        }
        .get()
    }

    /// Take phones' answers to cards about unlocking the Mac (protocol 1.95)
    /// to `guard`. Once only.
    pub fn attach_unlock_guard(&self, guard: Arc<dyn unlock::UnlockGuard>) {
        let _ = self.unlock_guard.set(guard);
    }

    /// Carry what a phone's key made for card `approval_id` to the guard. A
    /// signature it takes allows the card. A key allows nothing by itself:
    /// the card then stays until the owner typed the key's code on the Mac.
    async fn answer_unlock(
        &self,
        approval_id: String,
        answer: aidaemon_client_protocol::unlock::UnlockAnswer,
        device: Option<String>,
        ceiling: Option<Risk>,
        eink: bool,
    ) -> Result<CommandResult, ProtocolError> {
        use aidaemon_client_protocol::CardAction;
        use aidaemon_client_protocol::unlock::{UnlockAnswer, UnlockMessage};
        use base64::Engine;
        use base64::engine::general_purpose::URL_SAFE_NO_PAD;
        let invalid = |what: &str| ProtocolError::new(ErrorCode::Invalid, what);
        let Some(guard) = self.unlock_guard.get().cloned() else {
            return Err(ProtocolError::new(
                ErrorCode::NotFound,
                "This Mac is not set up to be unlocked from a phone.",
            ));
        };
        match (
            self.approvals.unlock_asked(&approval_id, ceiling, eink)?,
            &answer,
        ) {
            (CardAction::Unlock { message }, UnlockAnswer::Signature { .. }) => {
                let proof = unlock::proof_bytes(&answer)
                    .ok_or_else(|| invalid("The signature could not be read"))?;
                if guard.approve(&proof).await.is_ok() {
                    let outcome = self.approvals.unlock_allowed(&approval_id, device);
                    if outcome.is_err() {
                        // The task ended meanwhile: nothing may use the yes.
                        guard.revoke().await;
                    }
                    return Ok(CommandResult::ApprovalResolved {
                        approval_id,
                        outcome: outcome?,
                    });
                }
                // The guard forgot the message with that answer. The same
                // text again, read from the message itself, can be signed.
                let text = URL_SAFE_NO_PAD
                    .decode(&message)
                    .ok()
                    .and_then(|bytes| UnlockMessage::read(&bytes))
                    .and_then(|message| message.text.to_text());
                if let Some(text) = text
                    && let Ok(message) = guard.request(&text).await
                {
                    self.approvals
                        .unlock_asked_again(&approval_id, URL_SAFE_NO_PAD.encode(message));
                }
                Err(ProtocolError::new(
                    ErrorCode::Forbidden,
                    "Your Mac did not accept this approval. Try again on the phone you set up \
                     for it.",
                ))
            }
            (CardAction::SetUpUnlock, UnlockAnswer::Key { public_key }) => {
                let key = unlock::key_bytes(public_key)
                    .ok_or_else(|| invalid("This is not a phone's key"))?;
                guard.keep_phone_key(&key).await.map_err(|error| {
                    warn!(%error, "Could not keep the phone's key");
                    ProtocolError::new(ErrorCode::Internal, "Your Mac could not keep the key.")
                })?;
                let approvals = self.approvals.clone();
                tokio::spawn(async move {
                    while approvals.waits(&approval_id) {
                        if guard.status().await == unlock::GuardStatus::Ready {
                            let _ = approvals.unlock_allowed(&approval_id, device);
                            return;
                        }
                        tokio::time::sleep(std::time::Duration::from_secs(1)).await;
                    }
                });
                Ok(CommandResult::UnlockKeyKept)
            }
            _ => Err(invalid("This card asks for another answer")),
        }
    }

    /// Offer live surfaces to the owner's apps (protocol 1.30): their
    /// events, the surface commands and the frame socket. Once only.
    pub fn attach_surfaces(&self, registry: aidaemon_surfaces::SurfaceRegistry) {
        let desk = surfaces::SurfaceDesk::new(registry);
        if self.surfaces.set(desk.clone()).is_ok() {
            desk.spawn_pump(self.publisher.clone(), self.views.clone());
        }
    }

    /// Offer conversation shells to the owner's apps (protocol 1.42):
    /// their events, the shell commands and the shell socket. Once only.
    pub fn attach_shells(&self, registry: aidaemon_shells::ShellRegistry) {
        let desk = shells::ShellDesk::with_log(registry, self.pairing.log().clone());
        if self.shells.set(desk.clone()).is_ok() {
            desk.spawn_pump(self.publisher.clone());
            // Restore persisted e-ink reader terminal ownership for shells that
            // outlived a restart, and close any whose reader lost access while
            // the daemon was down.
            {
                let desk = desk.clone();
                let pairing = self.pairing.clone();
                tokio::spawn(async move {
                    desk.adopt_readers(&pairing).await;
                });
            }
            // An unpaired reader's terminals close with it, however it was
            // unpaired (an app, the CLI).
            let pairing = self.pairing.clone();
            let weak = Arc::downgrade(&desk);
            let mut seen = pairing.revocations_seen();
            tokio::spawn(async move {
                while seen.changed().await.is_ok() {
                    let Some(desk) = weak.upgrade() else { return };
                    desk.close_lost_live(&pairing).await;
                }
            });
        }
    }

    /// Close the terminals readers opened that they may no longer use,
    /// after a change to a device's access.
    async fn close_lost_terminals(&self) {
        if let Some(desk) = self.shells.get() {
            desk.close_lost_live(&self.pairing).await;
        }
    }

    /// The shells desk, when shells are attached and turned on.
    pub(crate) fn shell_desk(&self) -> Option<Arc<shells::ShellDesk>> {
        self.shells.get().filter(|desk| desk.enabled()).cloned()
    }

    /// The surfaces desk, when surfaces are attached and turned on.
    pub(crate) fn surface_desk(&self) -> Option<Arc<surfaces::SurfaceDesk>> {
        self.surfaces.get().filter(|desk| desk.enabled()).cloned()
    }

    pub fn owner(&self) -> OwnerInfo {
        self.host.owner()
    }

    /// First-run setup still to finish.
    pub async fn setup(&self) -> Option<SetupState> {
        self.host.setup().await
    }

    /// Whether a model of AIDaemon's own is connected.
    pub fn model_connected(&self) -> bool {
        self.host.model_connected()
    }

    /// Tell every client a model was connected, or the last one removed
    /// (however it happened: an app, a chat, a reload).
    pub fn model_connection_changed(&self, connected: bool) {
        self.publisher
            .publish(None, Event::ModelConnectionChanged { connected });
    }

    /// Tell every client how connecting a model stands (a sign-in that
    /// finished in the browser).
    pub fn model_setup_updated(&self, setup: SetupState) {
        self.publisher
            .publish(None, Event::ModelSetupUpdated { setup });
    }

    pub fn pairing(&self) -> &Arc<Pairing> {
        &self.pairing
    }

    /// The connections the agent may move, by session (the agent-driven
    /// view).
    pub fn views(&self) -> &Arc<ViewTargets> {
        &self.views
    }

    /// The path of the web client pairing links open
    /// ([`ClientGatewayConfig::web_app_path`]).
    /// Whether a voice model is set up ([`ClientHost::voice`]).
    pub(crate) fn voice_on(&self) -> bool {
        self.host.voice().is_some()
    }

    pub fn web_app_path(&self) -> &'static str {
        self.config.web_app_path()
    }

    /// Where devices reach the gateway now: the live tunnel origin, else
    /// `public_url` from config, else the loopback address.
    pub fn public_url(&self) -> String {
        PublicUrl {
            endpoints: self.endpoints.clone(),
            fallback: self.config.public_url(),
        }
        .get()
    }

    /// Who `token` belongs to: the owner's local token, or a paired
    /// device's live access token.
    pub fn principal(&self, token: &str) -> Option<Principal> {
        if crate::token::verify(&self.token_file, token) {
            self.local_token_used
                .store(true, std::sync::atomic::Ordering::SeqCst);
            return Some(Principal::owner());
        }
        self.pairing.principal(token)
    }

    /// Answer `command` once per `request_id`: a retry gets the first reply.
    pub async fn command(
        &self,
        request_id: &str,
        command: Command,
        caller: &Caller,
    ) -> ServerFrame {
        let gate = {
            let mut in_flight = self.in_flight.lock().unwrap_or_else(|p| p.into_inner());
            in_flight
                .entry(request_id.to_string())
                .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(())))
                .clone()
        };
        let reply = {
            let _turn = gate.lock().await;
            self.command_once(request_id, command, caller).await
        };
        let mut in_flight = self.in_flight.lock().unwrap_or_else(|p| p.into_inner());
        if in_flight
            .get(request_id)
            .is_some_and(|gate| Arc::strong_count(gate) <= 2)
        {
            in_flight.remove(request_id);
        }
        reply
    }

    async fn command_once(
        &self,
        request_id: &str,
        command: Command,
        caller: &Caller,
    ) -> ServerFrame {
        // An e-ink device's limits come first, even before a remembered
        // reply: what it may do is judged from its record on every request.
        if caller.principal.eink
            && let Err(error) = eink::check(
                &command,
                eink::level(&caller.principal),
                dirs::home_dir().as_deref(),
            )
        {
            return ServerFrame::Error {
                request_id: Some(request_id.to_string()),
                error,
            };
        }
        let log = self.bus.log();
        // Remembered per caller: one device never reads the reply another
        // got (history, memories, a live-view ticket) by presenting its
        // request id.
        let remembered_as = match caller.principal.device_id.as_deref() {
            Some(device_id) => format!("{device_id}/{request_id}"),
            None => request_id.to_string(),
        };
        let reads_only = needed_scope(&command) == Some(Scope::Observe);
        match log.remembered_reply(OWNER, &remembered_as).await {
            Ok(Some(reply)) => {
                if let Ok(frame) = serde_json::from_str::<ServerFrame>(&reply) {
                    return frame;
                }
            }
            Ok(None) => {}
            Err(error) => warn!(%error, "Could not read a remembered client reply"),
        }
        let reply = match self.dispatch(request_id, command, caller).await {
            Ok(result) => ServerFrame::Ack {
                request_id: request_id.to_string(),
                result,
            },
            Err(error) => ServerFrame::Error {
                request_id: Some(request_id.to_string()),
                error,
            },
        };
        // A reply worth retrying for is not remembered, nor a read's: reading
        // again is the same as replaying it, and a read's reply (history,
        // search) holds conversation text an erase must not leave behind.
        let keep =
            !reads_only && !matches!(&reply, ServerFrame::Error { error, .. } if error.retryable);
        if keep && let Ok(text) = serde_json::to_string(&reply) {
            match log
                .remember_reply(OWNER, &remembered_as, bus::now_ms(), &text)
                .await
            {
                Ok(kept) => {
                    if let Ok(frame) = serde_json::from_str(&kept) {
                        return frame;
                    }
                }
                Err(error) => warn!(%error, "Could not remember a client reply"),
            }
        }
        reply
    }

    async fn dispatch(
        &self,
        request_id: &str,
        command: Command,
        caller: &Caller,
    ) -> Result<CommandResult, ProtocolError> {
        let needs = needed_scope(&command);
        if let Some(scope) = needs
            && !self.pairing.may_now(&caller.principal, scope)
        {
            return Err(ProtocolError::new(
                ErrorCode::Forbidden,
                format!("This device may not {scope:?}"),
            ));
        }
        if matches!(
            command,
            Command::OpenShell { .. } | Command::CloseShell { .. } | Command::AttachShell { .. }
        ) && !self.pairing.may_shell_now(&caller.principal)
        {
            return Err(ProtocolError::new(
                ErrorCode::Forbidden,
                "Only a device that may answer every approval may use a shell",
            ));
        }
        if matches!(
            command,
            Command::ListTerminals
                | Command::ReadTerminal { .. }
                | Command::TypeInTerminal { .. }
                | Command::OpenTerminal { .. }
                | Command::GetTerminalOptions
        ) && !self.pairing.may_use_terminals_now(&caller.principal)
        {
            return Err(ProtocolError::new(
                ErrorCode::Forbidden,
                "This device may not use your terminals: allow it in the app",
            ));
        }
        // A setup step can connect a chat bot (a new way in, with an owner
        // of its own) and restarts the daemon: that is for the owner's own
        // computer or a device that may answer any approval, never one with
        // only Chat or a risk ceiling.
        // Connecting a model replaces what every conversation thinks with,
        // and may name any address: the standing a shell asks for, since a
        // shell could rewrite the config too.
        if matches!(command, Command::ModelSetup { .. })
            && !self.pairing.may_shell_now(&caller.principal)
        {
            return Err(ProtocolError::new(
                ErrorCode::Forbidden,
                "Only a device that may answer every approval may connect a model",
            ));
        }
        if matches!(command, Command::Setup { .. })
            && !caller.principal.is_owner()
            && (!self.pairing.may_now(&caller.principal, Scope::Approve)
                || caller.principal.ceiling.is_some())
        {
            return Err(ProtocolError::new(
                ErrorCode::Forbidden,
                "This device may not change the daemon's setup",
            ));
        }
        self.host.client_seen();
        match command {
            Command::SendMessage {
                session_id,
                text,
                attachments,
                mid_run,
                project_id,
                model,
                effort,
                in_run,
                fresh_agent_session,
                start_from,
                worktree,
            } => {
                let placement = match mid_run {
                    Some(MidRun::Steer) => Some(MidRunPlacement::Steer),
                    Some(MidRun::Queue) => Some(MidRunPlacement::Queue),
                    Some(MidRun::Unknown) | None => None,
                };
                self.send_message(
                    request_id,
                    session_id,
                    text,
                    attachments,
                    caller.view_connection,
                    placement,
                    project_id,
                    (model, effort),
                    in_run,
                    (fresh_agent_session, start_from, worktree),
                    crate::eink::sender_ceiling(&caller.principal),
                )
                .await
            }
            Command::RenameSession { session_id, title } => {
                self.host
                    .rename_session(&session_id, title.as_deref())
                    .await
                    .map_err(|why| ProtocolError::new(ErrorCode::Invalid, why))?;
                self.publish_session(&session_id).await;
                Ok(CommandResult::Reply {
                    text: "Renamed".to_string(),
                })
            }
            Command::RenameAgent {
                session_id,
                thread,
                name,
            } => {
                let name = name
                    .map(|name| name.trim().to_string())
                    .filter(|name| !name.is_empty());
                if name.as_ref().is_some_and(|name| name.chars().count() > 40) {
                    return Err(ProtocolError::new(
                        ErrorCode::Invalid,
                        "An agent's name is at most 40 characters",
                    ));
                }
                self.host
                    .rename_agent(&session_id, &thread, name.as_deref())
                    .await
                    .map_err(|why| ProtocolError::new(ErrorCode::Invalid, why))?;
                self.publisher.publish(
                    Some(session_id.clone()),
                    Event::AgentRenamed {
                        session_id,
                        thread,
                        name,
                    },
                );
                Ok(CommandResult::Reply {
                    text: "Renamed".to_string(),
                })
            }
            Command::ArchiveSession {
                session_id,
                archived,
            } => {
                self.host
                    .archive_session(&session_id, archived)
                    .await
                    .map_err(|why| ProtocolError::new(ErrorCode::Invalid, why))?;
                self.publish_session(&session_id).await;
                if archived && let Some(desk) = self.shells.get() {
                    desk.registry().close_session(&session_id);
                }
                Ok(CommandResult::Reply {
                    text: if archived { "Archived" } else { "Brought back" }.to_string(),
                })
            }
            Command::DeleteSession { session_id } => {
                self.host
                    .delete_session(&session_id)
                    .await
                    .map_err(|why| ProtocolError::new(ErrorCode::Invalid, why))?;
                if let Some(desk) = self.shells.get() {
                    desk.registry().close_session(&session_id);
                }
                Ok(CommandResult::Reply {
                    text: "Deleted".to_string(),
                })
            }
            Command::RevertFile {
                session_id,
                root,
                path,
            } => Ok(CommandResult::Changes {
                changes: self
                    .host
                    .revert_file(&session_id, &root, &path)
                    .await
                    .map_err(|why| ProtocolError::new(ErrorCode::Invalid, why))?,
            }),
            Command::MergeWorktree { session_id, root } => Ok(CommandResult::Changes {
                changes: self
                    .host
                    .merge_worktree(&session_id, &root)
                    .await
                    .map_err(|why| ProtocolError::new(ErrorCode::Invalid, why))?,
            }),
            Command::CheckOutWorktree { session_id, root } => Ok(CommandResult::Changes {
                changes: self
                    .host
                    .check_out_worktree(&session_id, &root)
                    .await
                    .map_err(|why| ProtocolError::new(ErrorCode::Invalid, why))?,
            }),
            Command::ListBranches { project_id } => Ok(CommandResult::Branches {
                branches: self
                    .host
                    .branches(&project_id)
                    .await
                    .map_err(|why| ProtocolError::new(ErrorCode::Invalid, why))?,
                project_id,
            }),
            Command::ListQueued { session_id } => Ok(self.queued(session_id).await),
            Command::EditQueued {
                session_id,
                message_id,
                now: true,
                ..
            } => {
                if !self
                    .turns
                    .task_registry
                    .send_queued_now(&session_id, message_id)
                    .await
                {
                    return Err(ProtocolError::new(
                        ErrorCode::Conflict,
                        "That message is no longer waiting for its own turn",
                    ));
                }
                Ok(self.queued(session_id).await)
            }
            Command::EditQueued {
                session_id,
                message_id,
                text,
                now: false,
            } => {
                let text = text.map(|t| t.trim().to_string());
                if text.as_deref().is_some_and(str::is_empty) {
                    return Err(ProtocolError::new(
                        ErrorCode::Invalid,
                        "A waiting message needs some text; remove it instead",
                    ));
                }
                if !self
                    .turns
                    .task_registry
                    .edit_queued_message(&session_id, message_id, text)
                    .await
                {
                    return Err(ProtocolError::new(
                        ErrorCode::Conflict,
                        "That message is no longer waiting: it has gone to the agent",
                    ));
                }
                Ok(self.queued(session_id).await)
            }
            Command::ListModels => Ok(CommandResult::Models {
                options: self.host.model_options().await.map_err(internal)?,
            }),
            Command::GetSessionModel { session_id } => Ok(CommandResult::SessionModel {
                session_model: self
                    .host
                    .session_model(&session_id)
                    .await
                    .map_err(internal)?,
            }),
            Command::SetSessionModel {
                session_id,
                model,
                effort,
            } => {
                if !session_id.starts_with(APP_SESSION_PREFIX) {
                    return Err(ProtocolError::new(
                        ErrorCode::Invalid,
                        "Only the app's own conversations can be set to a model",
                    ));
                }
                let session_model = self
                    .host
                    .set_session_model(&session_id, model, effort)
                    .await
                    .map_err(|why| ProtocolError::new(ErrorCode::Invalid, why))?;
                // Lists show who answers it (protocol 1.52).
                self.publish_session(&session_id).await;
                Ok(CommandResult::SessionModel { session_model })
            }
            Command::StopTurn { session_id } => {
                let report = stop::stop(
                    &self.turns.task_registry,
                    self.turns.agent.as_ref(),
                    &session_id,
                    StopRequest::All,
                )
                .await;
                Ok(CommandResult::Stopped { report })
            }
            Command::CancelTask { task_id } => {
                // A task's id, or a run's (protocol 1.46: a run's card stops
                // it by the id its `run_updated` carries).
                let found = match self.ids.parse_task(&task_id) {
                    Some(found) => Some(found),
                    None => self.running_run(&task_id).await,
                };
                let Some((session_id, number)) = found else {
                    return Err(ProtocolError::new(
                        ErrorCode::NotFound,
                        format!("No task {task_id} is running"),
                    ));
                };
                let report = stop::stop(
                    &self.turns.task_registry,
                    self.turns.agent.as_ref(),
                    &session_id,
                    StopRequest::Numbers(vec![number]),
                )
                .await;
                Ok(CommandResult::Stopped { report })
            }
            Command::ResolveApproval {
                approval_id,
                decision,
            } => {
                let ceiling = self.ceiling_of(caller);
                let device = caller.answering_device();
                // Who answered: a card that goes away is traceable to the
                // client and device that answered it.
                tracing::info!(
                    approval_id = %approval_id,
                    ?decision,
                    client = ?caller.kind,
                    device = device.as_deref().unwrap_or("this machine"),
                    "An approval was answered from a client"
                );
                self.resolve_approval(
                    &approval_id,
                    decision,
                    device,
                    caller.principal.device_id.as_deref(),
                    ceiling,
                    caller.principal.eink,
                )
            }
            Command::ResolveElicitation {
                approval_id,
                choice_id,
            } => {
                let ceiling = self.ceiling_of(caller);
                let device = caller.answering_device();
                tracing::info!(
                    approval_id = %approval_id,
                    choice_id = %choice_id,
                    client = ?caller.kind,
                    device = device.as_deref().unwrap_or("this machine"),
                    "A dynamic elicitation was answered from a client"
                );
                self.resolve_elicitation(
                    &approval_id,
                    &choice_id,
                    device,
                    caller.principal.device_id.as_deref(),
                    ceiling,
                    caller.principal.eink,
                )
            }
            Command::AnswerUnlock {
                approval_id,
                answer,
            } => {
                let ceiling = self.ceiling_of(caller);
                let device = caller.answering_device();
                tracing::info!(
                    approval_id = %approval_id,
                    client = ?caller.kind,
                    device = device.as_deref().unwrap_or("this machine"),
                    "A card about unlocking the Mac was answered from a client"
                );
                self.answer_unlock(approval_id, answer, device, ceiling, caller.principal.eink)
                    .await
            }
            Command::ListSessions { cursor, limit } => self.list_sessions(cursor, limit).await,
            Command::GetHistory {
                session_id,
                before,
                limit,
            } => self.history(session_id, before, limit).await,
            Command::ClearSession { session_id } => self.slash(&session_id, "clear", "").await,
            Command::RunSlash {
                session_id,
                command,
                args,
            } => {
                let command = command.trim().trim_start_matches('/').to_string();
                // Exact command words: `/trustall on` raises AIDaemon's
                // level, so it takes the same check (and card) as Settings.
                if command == "trustall" && args.trim().eq_ignore_ascii_case("on") {
                    return self.trust_all_on(caller).await;
                }
                if !caller.principal.is_owner() && self.host.owner_only_command(&command) {
                    return Err(ProtocolError::new(
                        ErrorCode::Forbidden,
                        format!(
                            "/{command} pairs or unpairs devices: run it on the machine \
                             AIDaemon runs on, or in a chat with it, not from a paired device."
                        ),
                    ));
                }
                let result = self.slash(&session_id, &command, &args).await;
                // Exact command words: `/model` and `/auto` may set or clear
                // a coding agent, which lists show (protocol 1.52).
                if matches!(command.as_str(), "model" | "auto") {
                    self.publish_session(&session_id).await;
                }
                result
            }
            Command::GetGlance => Ok(CommandResult::Glance {
                glance: self.glance(caller.compact).await,
            }),
            Command::GetSnapshot => {
                let (seq, mut state) = self.snapshot().await;
                if !self.pairing.may_now(&caller.principal, Scope::Control) {
                    state.surfaces.clear();
                }
                if !self.pairing.may_shell_now(&caller.principal) {
                    state.shells.clear();
                }
                // An app that does not know terminals would take one for a
                // conversation's shell.
                if !caller.terminals {
                    state.shells.retain(|shell| !shell.session_id.is_empty());
                }
                Ok(CommandResult::Snapshot { seq, state })
            }
            Command::GetSystem => match self.host.system().await {
                Some(system) => Ok(CommandResult::System { system }),
                None => Err(ProtocolError::new(
                    ErrorCode::NotFound,
                    "This daemon does not report its status",
                )),
            },
            Command::SearchMessages { query, limit } => {
                let query = query.trim();
                if query.is_empty() {
                    return Ok(CommandResult::SearchResults { hits: Vec::new() });
                }
                let limit = (limit as usize).clamp(1, 100);
                let hits = self.host.search(query, limit).await.map_err(|e| {
                    warn!(error = %e, "Message search failed");
                    ProtocolError::new(ErrorCode::Internal, "Search failed")
                })?;
                Ok(CommandResult::SearchResults { hits })
            }
            Command::ListCommands => Ok(CommandResult::Commands {
                commands: self.host.commands(),
            }),
            Command::ListMemories => {
                let (memories, total, archived) =
                    self.host.memories_snapshot().await.map_err(|e| {
                        warn!(error = %e, "Listing memories failed");
                        ProtocolError::new(ErrorCode::Internal, "Could not read memories")
                    })?;
                Ok(CommandResult::Memories {
                    memories,
                    total,
                    archived,
                })
            }
            Command::UploadFile {
                name,
                mime,
                data,
                marked_from,
            } => self.upload(name, mime, data, marked_from),
            Command::ClientLog { lines } => {
                let device = caller.principal.device_id.as_deref();
                self.client_logs.take(device, lines.len())?;
                client_log(device, &lines)
            }
            Command::ForgetMemory { memory_id } => match self.host.forget(&memory_id).await {
                Ok(true) => Ok(CommandResult::Forgotten { memory_id }),
                Ok(false) => Err(ProtocolError::new(ErrorCode::NotFound, "No such memory")),
                Err(e) => {
                    warn!(error = %e, "Forgetting a memory failed");
                    Err(ProtocolError::new(
                        ErrorCode::Internal,
                        "Could not forget it",
                    ))
                }
            },
            Command::EditMemory { memory_id, value } => {
                let trimmed = value.trim();
                if trimmed.is_empty() {
                    return Err(ProtocolError::new(
                        ErrorCode::Invalid,
                        "Memory value cannot be empty",
                    ));
                }
                match self.host.edit_memory(&memory_id, trimmed).await {
                    Ok(Some(memory)) => Ok(CommandResult::MemoryUpdated { memory }),
                    Ok(None) => Err(ProtocolError::new(
                        ErrorCode::NotFound,
                        "No editable memory with that id",
                    )),
                    Err(e) => {
                        warn!(error = %e, "Editing a memory failed");
                        Err(ProtocolError::new(
                            ErrorCode::Internal,
                            "Could not update memory",
                        ))
                    }
                }
            }
            Command::ArchiveMemory { memory_id } => {
                match self.host.archive_memory(&memory_id).await {
                    Ok(true) => Ok(CommandResult::MemoryArchived { memory_id }),
                    Ok(false) => Err(ProtocolError::new(
                        ErrorCode::NotFound,
                        "No archivable memory with that id",
                    )),
                    Err(e) => {
                        warn!(error = %e, "Archiving a memory failed");
                        Err(ProtocolError::new(
                            ErrorCode::Internal,
                            "Could not archive memory",
                        ))
                    }
                }
            }
            Command::RestoreMemory { memory_id } => {
                match self.host.restore_memory(&memory_id).await {
                    Ok(Some(memory)) => Ok(CommandResult::MemoryRestored { memory }),
                    Ok(None) => Err(ProtocolError::new(
                        ErrorCode::NotFound,
                        "No archived memory with that id",
                    )),
                    Err(e) => {
                        warn!(error = %e, "Restoring a memory failed");
                        Err(ProtocolError::new(
                            ErrorCode::Internal,
                            "Could not restore memory",
                        ))
                    }
                }
            }
            Command::MergeMemory { fold_id, keep_id } => {
                if fold_id == keep_id {
                    return Err(ProtocolError::new(
                        ErrorCode::Invalid,
                        "Cannot merge a memory into itself",
                    ));
                }
                match self.host.merge_memory(&fold_id, &keep_id).await {
                    Ok(true) => Ok(CommandResult::MemoryMerged { fold_id, keep_id }),
                    Ok(false) => Err(ProtocolError::new(
                        ErrorCode::NotFound,
                        "Those memories cannot be merged",
                    )),
                    Err(e) => {
                        warn!(error = %e, "Merging memories failed");
                        Err(ProtocolError::new(
                            ErrorCode::Internal,
                            "Could not merge memories",
                        ))
                    }
                }
            }
            Command::DismissMemoryOverlap {
                memory_id,
                other_id,
            } => {
                if memory_id == other_id {
                    return Err(ProtocolError::new(
                        ErrorCode::Invalid,
                        "Overlap requires two different memories",
                    ));
                }
                match self
                    .host
                    .dismiss_memory_overlap(&memory_id, &other_id)
                    .await
                {
                    Ok(true) => Ok(CommandResult::MemoryOverlapDismissed {
                        memory_id,
                        other_id,
                    }),
                    Ok(false) => Err(ProtocolError::new(
                        ErrorCode::NotFound,
                        "No active memory pair with those ids",
                    )),
                    Err(e) => {
                        warn!(error = %e, "Dismissing memory overlap failed");
                        Err(ProtocolError::new(
                            ErrorCode::Internal,
                            "Could not dismiss overlap",
                        ))
                    }
                }
            }
            Command::ConfirmMemory { memory_id } => {
                match self.host.confirm_memory(&memory_id).await {
                    Ok(Some(memory)) => Ok(CommandResult::MemoryConfirmed { memory }),
                    Ok(None) => Err(ProtocolError::new(
                        ErrorCode::NotFound,
                        "No confirmable memory with that id",
                    )),
                    Err(e) => {
                        warn!(error = %e, "Confirming memory failed");
                        Err(ProtocolError::new(
                            ErrorCode::Internal,
                            "Could not confirm memory",
                        ))
                    }
                }
            }
            Command::ListProjects => {
                let projects = self.host.projects().await.map_err(|e| {
                    warn!(error = %e, "Listing projects failed");
                    ProtocolError::new(ErrorCode::Internal, "Could not read the projects")
                })?;
                Ok(CommandResult::Projects { projects })
            }
            Command::CreateProject {
                name,
                path,
                create_folder,
            } => {
                let project = self
                    .host
                    .create_project(&name, path.as_deref(), create_folder)
                    .await?;
                self.publisher.publish(
                    None,
                    Event::ProjectUpdated {
                        project: project.clone(),
                    },
                );
                Ok(CommandResult::Project { project })
            }
            Command::UpdateProject {
                project_id,
                name,
                path,
                create_folder,
            } => {
                let project = self
                    .host
                    .update_project(&project_id, name.as_deref(), path.as_deref(), create_folder)
                    .await?;
                self.publisher.publish(
                    None,
                    Event::ProjectUpdated {
                        project: project.clone(),
                    },
                );
                Ok(CommandResult::Project { project })
            }
            Command::DeleteProject { project_id } => {
                // Its conversations, read before they move, are sent again
                // in no project.
                let moved: Vec<String> = match self.host.sessions().await {
                    Ok(sessions) => sessions
                        .into_iter()
                        .filter(|s| s.project_id.as_deref() == Some(project_id.as_str()))
                        .map(|s| s.id)
                        .collect(),
                    Err(e) => {
                        warn!(error = %e, "Reading sessions before a project delete failed");
                        Vec::new()
                    }
                };
                self.host.delete_project(&project_id).await?;
                self.publisher.publish(
                    None,
                    Event::ProjectDeleted {
                        project_id: project_id.clone(),
                    },
                );
                for session in moved {
                    self.publish_session(&session).await;
                }
                let projects = self.host.projects().await.map_err(|e| {
                    warn!(error = %e, "Listing projects failed");
                    ProtocolError::new(ErrorCode::Internal, "Could not read the projects")
                })?;
                Ok(CommandResult::Projects { projects })
            }
            Command::SetSessionProject {
                session_id,
                project_id,
            } => {
                self.host
                    .set_session_project(&session_id, project_id.as_deref())
                    .await
                    .map_err(|why| ProtocolError::new(ErrorCode::Invalid, why))?;
                self.publish_session(&session_id).await;
                Ok(CommandResult::Reply {
                    text: match project_id {
                        Some(_) => "Moved to the project".to_string(),
                        None => "Taken out of its project".to_string(),
                    },
                })
            }
            Command::SetChannelProject {
                channel,
                project_id,
            } => {
                self.host
                    .set_channel_project(&channel, project_id.as_deref())
                    .await
                    .map_err(|why| ProtocolError::new(ErrorCode::Invalid, why))?;
                let projects = self.host.projects().await.map_err(|e| {
                    warn!(error = %e, "Listing projects failed");
                    ProtocolError::new(ErrorCode::Internal, "Could not list the projects")
                })?;
                for project in &projects {
                    self.publisher.publish(
                        None,
                        Event::ProjectUpdated {
                            project: project.clone(),
                        },
                    );
                }
                Ok(CommandResult::Projects { projects })
            }
            Command::GetBoard { session_id } => {
                let board = self.host.board(&session_id).await.map_err(|e| {
                    warn!(error = %e, "Reading a conversation's board failed");
                    ProtocolError::new(ErrorCode::Internal, "Could not read the board")
                })?;
                Ok(CommandResult::Board {
                    session_id,
                    teams: board.teams,
                    posts: board.posts,
                    more: board.more,
                })
            }
            Command::GetRun { run_id } => {
                let run = self.host.run_detail(&run_id).await.map_err(|e| {
                    warn!(error = %e, "Reading a run failed");
                    ProtocolError::new(ErrorCode::Internal, "Could not read the run")
                })?;
                Ok(CommandResult::Run { run })
            }
            Command::ListAutomations => {
                let automations = self.host.automations().await.map_err(|e| {
                    warn!(error = %e, "Listing automations failed");
                    ProtocolError::new(ErrorCode::Internal, "Could not list the automations")
                })?;
                Ok(CommandResult::Automations {
                    automations,
                    note: None,
                    changed: false,
                })
            }
            Command::ChangeAutomation {
                automation_id,
                change,
            } => {
                // A run started now would need the model.
                if change == aidaemon_client_protocol::AutomationChange::RunNow
                    && !self.host.model_connected()
                {
                    return Err(ProtocolError::new(
                        ErrorCode::NoModel,
                        "This automation needs a model to run. Connect one in Settings.",
                    ));
                }
                let (changed, note) = self
                    .host
                    .change_automation(&automation_id, change)
                    .await
                    .map_err(|why| ProtocolError::new(ErrorCode::Invalid, why))?;
                let automations = self.host.automations().await.map_err(|e| {
                    warn!(error = %e, "Listing automations failed");
                    ProtocolError::new(ErrorCode::Internal, "Could not list the automations")
                })?;
                Ok(CommandResult::Automations {
                    automations,
                    note: Some(note),
                    changed,
                })
            }
            Command::EditAutomation {
                automation_id,
                name,
                when,
                instructions,
                notify,
            } => {
                let (changed, note) = self
                    .host
                    .edit_automation(
                        &automation_id,
                        name.as_deref(),
                        when.as_deref(),
                        instructions.as_deref(),
                        notify,
                    )
                    .await
                    .map_err(|why| ProtocolError::new(ErrorCode::Invalid, why))?;
                let automations = self.host.automations().await.map_err(|e| {
                    warn!(error = %e, "Listing automations failed");
                    ProtocolError::new(ErrorCode::Internal, "Could not list the automations")
                })?;
                Ok(CommandResult::Automations {
                    automations,
                    note: Some(note),
                    changed,
                })
            }
            Command::ListProjectFiles {
                project_id,
                path,
                ignored,
                session_id,
            } => {
                let folder = self
                    .files_folder(&project_id, session_id.as_deref())
                    .await?;
                let host = self.host.clone();
                let dir = tokio::task::spawn_blocking(move || {
                    project_files::list(
                        &folder,
                        &project_id,
                        path.as_deref().unwrap_or(""),
                        ignored,
                        &|p| host.is_secret_path(p),
                    )
                })
                .await
                .map_err(|_| {
                    ProtocolError::new(ErrorCode::Internal, "Could not read the folder")
                })??;
                Ok(CommandResult::ProjectDir { dir })
            }
            Command::ListFolders { path, hidden } => {
                let listing = tokio::task::spawn_blocking(move || {
                    folders::list(path.as_deref(), hidden, dirs::home_dir().as_deref())
                })
                .await
                .map_err(|_| {
                    ProtocolError::new(ErrorCode::Internal, "Could not read the folder")
                })??;
                Ok(CommandResult::Folders { listing })
            }
            Command::MakeFolder { parent, name } => {
                let listing = tokio::task::spawn_blocking(move || {
                    folders::make(&parent, &name, dirs::home_dir().as_deref())
                })
                .await
                .map_err(|_| {
                    ProtocolError::new(ErrorCode::Internal, "Could not make the folder")
                })??;
                Ok(CommandResult::Folders { listing })
            }
            Command::ReadProjectFile {
                project_id,
                path,
                session_id,
            } => {
                let folder = self
                    .files_folder(&project_id, session_id.as_deref())
                    .await?;
                let host = self.host.clone();
                let files = self.files.clone();
                let file = tokio::task::spawn_blocking(move || {
                    project_files::read_linked(
                        &folder,
                        &project_id,
                        &path,
                        &|p| host.is_secret_path(p),
                        &|shown| {
                            let mut link = files
                                .as_ref()?
                                .register(shown.path, shown.name, shown.mime, shown.size_bytes)
                                .map_err(|e| warn!(error = %e, "Could not link a project file"))
                                .ok()?;
                            // A new version is a new address, so no cached
                            // copy of the old one shows.
                            let version = shown.version.trim_start_matches("sha256:");
                            link.url = link.url.map(|url| {
                                format!("{url}?v={}", &version[..version.len().min(16)])
                            });
                            Some(link)
                        },
                    )
                })
                .await
                .map_err(|_| {
                    ProtocolError::new(ErrorCode::Internal, "Could not read the file")
                })??;
                Ok(CommandResult::ProjectFile { file })
            }
            Command::GetChanges { session_id } => {
                let changes = self.host.changes(&session_id).await.map_err(|e| {
                    warn!(error = %e, "Reading a session's changes failed");
                    ProtocolError::new(ErrorCode::Internal, "Could not read the changes")
                })?;
                Ok(CommandResult::Changes { changes })
            }
            Command::GetSettings => match self.host.settings().await {
                Ok(Some(settings)) => Ok(CommandResult::Settings { settings }),
                Ok(None) => Err(ProtocolError::new(
                    ErrorCode::NotFound,
                    "This daemon does not show its settings",
                )),
                Err(e) => {
                    warn!(error = %e, "Reading settings failed");
                    Err(ProtocolError::new(
                        ErrorCode::Internal,
                        "Could not read the settings",
                    ))
                }
            },
            Command::ChangeSettings { change } => self.change_settings(change, caller).await,
            Command::GetSetup => Ok(CommandResult::Setup {
                setup: self.host.setup().await.unwrap_or_else(|| SetupState {
                    step: aidaemon_client_protocol::SetupStep::Done,
                    ..SetupState::default()
                }),
            }),
            Command::Setup { action } => {
                let setup = self
                    .host
                    .setup_step(action)
                    .await
                    .map_err(|message| ProtocolError::new(ErrorCode::Invalid, message))?;
                self.publisher.publish(
                    None,
                    Event::SetupUpdated {
                        setup: setup.clone(),
                    },
                );
                Ok(CommandResult::Setup { setup })
            }
            // A model it connects is announced by the host's own watch of
            // the runtime ([`ClientGateway::model_connection_changed`]).
            Command::ModelSetup { action } => {
                let setup = self
                    .host
                    .model_setup_step(action)
                    .await
                    .map_err(|message| ProtocolError::new(ErrorCode::Invalid, message))?;
                Ok(CommandResult::ModelSetup { setup })
            }
            Command::PointAt {
                surface_id,
                x,
                y,
                note,
            } => {
                // It sends a message too.
                if !self.pairing.may_now(&caller.principal, Scope::Chat) {
                    return Err(ProtocolError::new(
                        ErrorCode::Forbidden,
                        "This device may not Chat",
                    ));
                }
                let (session, text) = self
                    .need_surfaces()?
                    .point_message(surface_id, x, y, note)
                    .await?;
                self.send_message(
                    request_id,
                    Some(session),
                    text,
                    Vec::new(),
                    caller.view_connection,
                    None,
                    None,
                    (None, None),
                    None,
                    (false, None, None),
                    crate::eink::sender_ceiling(&caller.principal),
                )
                .await
            }
            Command::ShareScreen {
                name,
                width,
                height,
            } => self
                .need_surfaces()?
                .share(&caller.principal, name, width, height),
            Command::ListDevices => self.devices_for(caller).await,
            Command::SetDeviceScopes { device_id, scopes } => {
                // Only the daemon's own computer: a paired device never
                // changes what it, or another device, may do.
                if caller.principal.device_id.is_some() {
                    return Err(ProtocolError::new(
                        ErrorCode::Forbidden,
                        "Change what devices may do on the computer AIDaemon runs on",
                    ));
                }
                if !self.pairing.set_scopes(&device_id, &scopes).await? {
                    return Err(ProtocolError::new(ErrorCode::NotFound, "No such device"));
                }
                self.close_lost_terminals().await;
                self.devices_for(caller).await
            }
            Command::PairEinkDevice { code } => {
                eink::may_pair(&caller.principal)?;
                let name = self.pairing.pair_bridge_device(&code).await?;
                Ok(CommandResult::EinkPaired { name })
            }
            Command::PairHeadset { code } => {
                eink::may_pair(&caller.principal)?;
                let name = self.pairing.pair_headset(&code).await?;
                info!(name, "Paired a headset by its code");
                Ok(CommandResult::HeadsetPaired { name })
            }
            Command::SetEinkAccess { device_id, level } => {
                eink::may_pair(&caller.principal)?;
                let changed = self.set_eink_access(device_id, level).await;
                self.close_lost_terminals().await;
                changed
            }
            Command::StartVoice => {
                let Some(config) = self.host.voice() else {
                    return Err(ProtocolError::new(
                        ErrorCode::NotFound,
                        "No voice model is set up: add [voice] to the daemon's config",
                    ));
                };
                let http = reqwest::Client::new();
                let session = voice::start(&http, &config, bus::now_ms()).await?;
                info!(
                    device = caller.principal.device_id.as_deref().unwrap_or("owner"),
                    model = %session.model,
                    "Voice session arranged"
                );
                Ok(CommandResult::VoiceSession(session))
            }
            Command::RevokeDevice { device_id } => {
                eink::may_revoke(&caller.principal, &device_id)?;
                // Revoking only narrows access: no second device is asked.
                if !self.pairing.revoke(&device_id).await? {
                    return Err(ProtocolError::new(ErrorCode::NotFound, "No such device"));
                }
                self.close_lost_terminals().await;
                self.devices_for(caller).await
            }
            Command::ListSurfaces => Ok(CommandResult::Surfaces {
                surfaces: self
                    .surface_desk()
                    .map(|desk| desk.list())
                    .unwrap_or_default(),
            }),
            Command::OpenSurface {
                surface_id,
                mode,
                accept,
            } => {
                self.need_surfaces()?
                    .open(&caller.principal, surface_id, mode, accept)
                    .await
            }
            Command::OpenShell {
                session_id,
                cols,
                rows,
            } => {
                let desk = self.shell_desk().ok_or_else(|| {
                    ProtocolError::new(ErrorCode::Forbidden, "Shells are turned off")
                })?;
                let folder = match self.host.shell_folder(&session_id).await {
                    Ok(Some(folder)) => folder,
                    Ok(None) => dirs::home_dir().ok_or_else(|| {
                        ProtocolError::new(ErrorCode::Internal, "No home folder for the shell")
                    })?,
                    Err(error) => {
                        warn!(%error, "Finding a conversation's folder failed");
                        return Err(ProtocolError::new(
                            ErrorCode::Internal,
                            "Could not find the conversation's folder",
                        ));
                    }
                };
                // Opening may wait on the terminal host (started on the
                // first shell): off the async workers.
                let principal = caller.principal.clone();
                blocking(move || desk.open(&principal, &session_id, &folder, cols, rows)).await
            }
            Command::CloseShell { shell_id } => self
                .shell_desk()
                .ok_or_else(|| ProtocolError::new(ErrorCode::Forbidden, "Shells are turned off"))?
                .close(&shell_id),
            Command::OpenTerminal {
                program,
                folder,
                cols,
                rows,
            } => {
                let desk = self.shell_desk().ok_or_else(|| {
                    ProtocolError::new(ErrorCode::Forbidden, "Shells are turned off")
                })?;
                let launch = match program {
                    None => None,
                    Some(id) => {
                        let found = self
                            .host
                            .terminal_programs()
                            .await
                            .into_iter()
                            .find(|p| p.option.id == id)
                            .ok_or_else(|| {
                                ProtocolError::new(
                                    ErrorCode::Invalid,
                                    "That program is not installed on this computer",
                                )
                            })?;
                        Some(aidaemon_shells::Launch {
                            program: found.option.id,
                            line: found.line,
                            env: found.env,
                        })
                    }
                };
                let folder = terminal_folder(folder.as_deref())?;
                let principal = caller.principal.clone();
                blocking(move || desk.open_terminal(&principal, &folder, launch, cols, rows)).await
            }
            Command::AttachShell {
                shell_id,
                cols,
                rows,
            } => self
                .shell_desk()
                .ok_or_else(|| ProtocolError::new(ErrorCode::Forbidden, "Shells are turned off"))?
                .attach(&caller.principal, &shell_id, cols, rows),
            Command::ListTerminals => Ok(CommandResult::Terminals {
                terminals: self.need_shells()?.terminals(),
            }),
            Command::ReadTerminal { shell_id } => self.need_shells()?.read_terminal(&shell_id),
            Command::TypeInTerminal { shell_id, input } => {
                self.need_shells()?
                    .type_in_terminal(&caller.principal, &shell_id, input)
                    .await
            }
            Command::SetEinkTerminal { device_id, allowed } => {
                eink::may_pair(&caller.principal)?;
                // Letting a reader type into the owner's shells is for a
                // device that may use a shell itself; stopping it is not.
                if allowed && !self.pairing.may_shell_now(&caller.principal) {
                    return Err(ProtocolError::new(
                        ErrorCode::Forbidden,
                        "Allow terminals from a device that may use a shell itself",
                    ));
                }
                if !self.pairing.set_eink_terminal(&device_id, allowed).await? {
                    return Err(ProtocolError::new(
                        ErrorCode::NotFound,
                        "No such e-ink device",
                    ));
                }
                self.close_lost_terminals().await;
                self.devices_for(caller).await
            }
            Command::GetTerminalOptions => {
                if self.shell_desk().is_none() {
                    return Err(ProtocolError::new(
                        ErrorCode::Forbidden,
                        "Shells are turned off",
                    ));
                }
                let programs = self
                    .host
                    .terminal_programs()
                    .await
                    .into_iter()
                    .map(|p| p.option)
                    .collect();
                let mut folders: Vec<String> = Vec::new();
                let home = dirs::home_dir();
                for folder in self.host.terminal_folders().await.into_iter().chain(home) {
                    let shown = folder.display().to_string();
                    if folder.is_dir() && !folders.contains(&shown) {
                        folders.push(shown);
                    }
                }
                Ok(CommandResult::TerminalOptions {
                    options: aidaemon_client_protocol::TerminalOptions { programs, folders },
                })
            }
            Command::CloseSurface { live_id } => {
                self.need_surfaces()?.close(&caller.principal, &live_id)
            }
            Command::TakeControl { surface_id } => {
                self.need_surfaces()?
                    .take(&caller.principal, surface_id)
                    .await
            }
            Command::ReleaseControl { surface_id } => {
                self.need_surfaces()?.release(&caller.principal, surface_id)
            }
            Command::Unknown => Err(ProtocolError::new(
                ErrorCode::Invalid,
                "Unknown command for this gateway version",
            )),
        }
    }

    /// Set an e-ink reader's access level, at once: the caller already
    /// passed [`eink::may_pair`] (the owner's computer, or a trusted device
    /// that may answer every approval), and it changes another device, not
    /// its own reach, so a raise needs no second device. The protocol's
    /// `awaiting_approval` is never set.
    async fn set_eink_access(
        &self,
        device_id: String,
        level: aidaemon_client_protocol::EinkAccess,
    ) -> Result<CommandResult, ProtocolError> {
        use aidaemon_client_protocol::EinkAccess;
        if level == EinkAccess::Unknown {
            return Err(ProtocolError::new(
                ErrorCode::Invalid,
                "Unknown access level",
            ));
        }
        if !self.pairing.set_eink_access(&device_id, level).await? {
            return Err(ProtocolError::new(
                ErrorCode::NotFound,
                "No such e-ink device",
            ));
        }
        Ok(CommandResult::EinkAccessChanged {
            device_id,
            level,
            awaiting_approval: None,
            other_device: false,
        })
    }

    async fn devices_for(&self, caller: &Caller) -> Result<CommandResult, ProtocolError> {
        Ok(CommandResult::Devices {
            devices: self.pairing.devices().await?,
            can_change: caller.principal.device_id.is_none(),
            this_device: caller.principal.device_id.clone(),
        })
    }

    fn need_shells(&self) -> Result<Arc<shells::ShellDesk>, ProtocolError> {
        self.shell_desk()
            .ok_or_else(|| ProtocolError::new(ErrorCode::Forbidden, "Shells are turned off"))
    }

    fn need_surfaces(&self) -> Result<Arc<surfaces::SurfaceDesk>, ProtocolError> {
        self.surface_desk().ok_or_else(|| {
            ProtocolError::new(
                ErrorCode::Forbidden,
                "Watching the agent's screens is turned off in Settings",
            )
        })
    }

    /// A settings change from a client: made now, or after the owner
    /// approves it. Every client is told to read the settings again.
    async fn change_settings(
        &self,
        change: SettingsChange,
        caller: &Caller,
    ) -> Result<CommandResult, ProtocolError> {
        let invalid = |message: String| ProtocolError::new(ErrorCode::Invalid, message);
        // A browser on the daemon's machine finishes a sign-in on its
        // loopback port; a paired device's may be elsewhere, so it may also
        // paste the address its browser ends on.
        let change = match change {
            SettingsChange::SignIn { paste } => SettingsChange::SignIn {
                paste: paste || !caller.principal.is_owner(),
            },
            other => other,
        };
        // A sign-in's start answer ("finish signing in in the browser") is
        // for the device starting it, which says it from the ack (protocol
        // 1.60); how the sign-in ends is announced to every client.
        let own_answer = matches!(change, SettingsChange::SignIn { .. });
        if own_answer {
            // Who started it: a sign-in toast on another device is then
            // traceable to the device (or the local owner) that asked.
            tracing::info!(
                device = caller.principal.device_id.as_deref().unwrap_or("local owner"),
                name = caller.principal.device_name.as_deref().unwrap_or_default(),
                client = ?caller.kind,
                "A ChatGPT sign-in was started"
            );
        }
        match self.host.settings_gate(&change).await.map_err(invalid)? {
            SettingsGate::Free => {
                let done = self
                    .host
                    .change_settings(change, false)
                    .await
                    .map_err(invalid)?;
                if !own_answer {
                    self.settings_updated(true, done.message.clone());
                }
                Ok(CommandResult::SettingsChanged {
                    outcome: SettingsOutcome::Done {
                        message: done.message,
                        applies: done.applies,
                    },
                })
            }
            SettingsGate::Ask {
                summary,
                warnings,
                risk,
                other_device,
            } => {
                let mut warnings = warnings;
                let mut not_from = other_device
                    .then(|| caller.principal.device_id.clone())
                    .flatten();
                // With no other device to ask, the device asking confirms
                // it itself, on a card that says what widens.
                if let Some(device) = not_from.as_deref()
                    && !self.another_approver(device).await
                {
                    not_from = None;
                    warnings.push(
                        "No other device is paired, so this device confirms it. Only allow it \
                         if you asked for it just now."
                            .to_string(),
                    );
                }
                let other_device = not_from.is_some();
                let approval_id = self
                    .ask_settings_change(change, summary, warnings, risk, not_from, None)
                    .await;
                Ok(CommandResult::SettingsChanged {
                    outcome: SettingsOutcome::AwaitingApproval {
                        approval_id,
                        other_device,
                    },
                })
            }
        }
    }

    /// Open a card for `change` on the owner's apps (not on device
    /// `not_from`), and make it when one approves; what happened is
    /// announced to the apps and, when `chat` names the chat that asked,
    /// told there too. Returns the card's id.
    async fn ask_settings_change(
        &self,
        change: SettingsChange,
        summary: String,
        warnings: Vec<String>,
        risk: Risk,
        not_from: Option<String>,
        chat: Option<String>,
    ) -> String {
        self.runner
            .register_session(SETTINGS_SESSION, APP_CHANNEL)
            .await;
        // A chat never approves a settings change, so where the owner may
        // not see the apps, their chats are only told one waits.
        let notice = self.hub.owner_reach_after().map(|after| {
            let hub = self.hub.clone();
            let text = settings_waiting_notice(&summary);
            tokio::spawn(async move {
                tokio::time::sleep(after).await;
                hub.tell_owner_chats(&text).await;
            })
        });
        let (approval_id, answer) = self.approvals.ask(approvals::OwnAsk {
            session_id: SETTINGS_SESSION.to_string(),
            summary,
            warnings,
            risk,
            expires_at_ms: bus::now_ms().saturating_add(SETTINGS_APPROVAL_WAIT.as_millis() as u64),
            not_from,
        });
        let host = self.host.clone();
        let approvals = self.approvals.clone();
        let publisher = self.publisher.clone();
        let hub = self.hub.clone();
        let id = approval_id.clone();
        tokio::spawn(async move {
            let answer = tokio::time::timeout(SETTINGS_APPROVAL_WAIT, answer)
                .await
                .ok()
                .and_then(Result::ok);
            let approved = matches!(
                answer,
                Some((
                    aidaemon_tools::semantics::ApprovalResponse::AllowOnce
                        | aidaemon_tools::semantics::ApprovalResponse::AllowSession
                        | aidaemon_tools::semantics::ApprovalResponse::AllowAlways,
                    _
                ))
            );
            if let Some(notice) = notice {
                notice.abort();
            }
            let answered = answer.is_some();
            approvals.settle(&id, answer);
            let (ok, message) = if approved {
                match host.change_settings(change, true).await {
                    Ok(done) => (true, done.message),
                    Err(reason) => (false, reason),
                }
            } else if answered {
                (false, "Declined: nothing was changed.".to_string())
            } else {
                (
                    false,
                    "Nobody approved it in time: nothing was changed.".to_string(),
                )
            };
            if let Some(chat) = chat
                && let Err(error) = hub.send_text(&chat, &message).await
            {
                warn!(%error, "Could not tell the chat how its settings change ended");
            }
            publisher.publish(None, Event::SettingsUpdated { ok, message });
        });
        approval_id
    }

    /// Ask the owner's paired devices to approve `change` for a chat that
    /// cannot answer an app's card itself (a slash command sent in
    /// Telegram): the chat is never the one that approves. `None` when no
    /// paired device can answer; else what to tell the chat now, or why
    /// nothing was asked.
    pub async fn ask_devices_for_chat(
        &self,
        change: SettingsChange,
        chat_session: &str,
    ) -> Option<Result<String, String>> {
        let devices = self.pairing.devices().await.unwrap_or_default();
        if !devices.iter().any(|device| !device.revoked) {
            return None;
        }
        Some(match self.host.settings_gate(&change).await {
            Err(reason) => Err(reason),
            Ok(SettingsGate::Free) => match self.host.change_settings(change, false).await {
                Ok(done) => {
                    self.settings_updated(true, done.message.clone());
                    Ok(done.message)
                }
                Err(reason) => Err(reason),
            },
            Ok(SettingsGate::Ask {
                summary,
                warnings,
                risk,
                ..
            }) => {
                self.ask_settings_change(
                    change,
                    summary,
                    warnings,
                    risk,
                    None,
                    Some(chat_session.to_string()),
                )
                .await;
                Ok(
                    "Approve it in the AIDaemon app on one of your paired devices; I'll say \
                     here when it's done."
                        .to_string(),
                )
            }
        })
    }

    /// Whether a device other than `device_id` can answer an approval this
    /// gateway opens: another paired device. A chat cannot (these cards
    /// reach the owner's apps only), so it does not count.
    async fn another_approver(&self, device_id: &str) -> bool {
        self.pairing.another_approver(device_id).await
    }

    /// Start an app conversation with a message from the daemon itself (the
    /// first-run greeting), with prompts the owner may press. The host keeps
    /// the message in `session_id`'s history first ([`new_app_session_id`]).
    pub async fn post_greeting(
        &self,
        session_id: &str,
        title: &str,
        text: &str,
        suggestions: Vec<String>,
    ) {
        let session_id = session_id.to_string();
        self.runner.register_session(&session_id, APP_CHANNEL).await;
        self.publisher.publish(
            Some(session_id.clone()),
            Event::SessionCreated {
                session: SessionSummary {
                    archived: false,
                    id: session_id.clone(),
                    channel: APP_CHANNEL.to_string(),
                    title: Some(title.to_string()),
                    last_activity_ms: Some(bus::now_ms()),
                    writable: true,
                    project_id: None,
                    group: false,
                    agent: None,
                    run_agents: Vec::new(),
                },
            },
        );
        self.publisher.publish(
            Some(session_id.clone()),
            Event::AssistantMessage {
                attachments: Vec::new(),
                session_id: session_id.clone(),
                text: text.to_string(),
                suggestions,
            },
        );
    }

    /// The agent needs `feature`, which is off: every client offers to turn
    /// it on.
    pub fn feature_requested(
        &self,
        session_id: &str,
        feature: aidaemon_client_protocol::Feature,
        reason: &str,
    ) {
        self.publisher.publish(
            Some(session_id.to_string()),
            Event::FeatureRequested {
                session_id: session_id.to_string(),
                feature,
                reason: reason.to_string(),
            },
        );
    }

    /// Tell every client where setup stands.
    pub fn setup_updated(&self, setup: SetupState) {
        self.publisher.publish(None, Event::SetupUpdated { setup });
    }

    /// Tell every client to read the settings again: `message` says what
    /// changed (a sign-in that finished on its own, say).
    /// `upload_file`: keep the file for a message to send.
    fn upload(
        &self,
        name: String,
        mime: Option<String>,
        data: String,
        marked_from: Option<String>,
    ) -> Result<CommandResult, ProtocolError> {
        use base64::Engine as _;
        let Some(files) = &self.files else {
            return Err(ProtocolError::new(
                ErrorCode::Invalid,
                "This gateway does not take files",
            ));
        };
        let too_big = || {
            ProtocolError::new(
                ErrorCode::Invalid,
                format!(
                    "The file is too large: up to {} MB",
                    files::MAX_UPLOAD_BYTES / (1024 * 1024)
                ),
            )
        };
        if data.len() / 4 * 3 > files::MAX_UPLOAD_BYTES + 3 {
            return Err(too_big());
        }
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(data.trim())
            .map_err(|_| ProtocolError::new(ErrorCode::Invalid, "The file is not base64"))?;
        if bytes.is_empty() {
            return Err(ProtocolError::new(ErrorCode::Invalid, "The file is empty"));
        }
        if bytes.len() > files::MAX_UPLOAD_BYTES {
            return Err(too_big());
        }
        let mut attachment = files.save(&name, mime.as_deref(), &bytes).map_err(|e| {
            warn!(error = %e, "Saving an uploaded file failed");
            ProtocolError::new(ErrorCode::Internal, "Could not keep the file")
        })?;
        if let Some(original) = marked_from {
            match files.mark_up(&attachment.id, &original) {
                Ok(true) => attachment.marked_from = Some(original),
                Ok(false) => warn!("A marked-up picture names a file the gateway does not have"),
                Err(e) => warn!(error = %e, "Noting a marked-up picture failed"),
            }
        }
        Ok(CommandResult::Uploaded { attachment })
    }

    /// The uploaded files a message names, as the agent takes them.
    fn message_files(
        &self,
        attachments: &[aidaemon_client_protocol::AttachmentRef],
    ) -> Result<Vec<aidaemon_tools::semantics::MessageAttachment>, ProtocolError> {
        if attachments.is_empty() {
            return Ok(Vec::new());
        }
        let Some(files) = &self.files else {
            return Err(ProtocolError::new(
                ErrorCode::Invalid,
                "This gateway does not take files",
            ));
        };
        attachments
            .iter()
            .map(|attachment| {
                let record = files.get(&attachment.id).ok_or_else(|| {
                    ProtocolError::new(
                        ErrorCode::NotFound,
                        format!("No uploaded file {}: upload it again", attachment.id),
                    )
                })?;
                let mut file = aidaemon_channels::attachments::message_attachment(
                    record.path,
                    record.name,
                    record.mime,
                    record.size_bytes,
                );
                // Drawn over another picture: the agent is told so, and
                // where the unmarked one is.
                file.marked_up_from = record
                    .marked_from
                    .and_then(|original| files.get(&original))
                    .map(|original| original.path.to_string_lossy().into_owned());
                Ok(file)
            })
            .collect()
    }

    pub fn settings_updated(&self, ok: bool, message: String) {
        self.publisher
            .publish(None, Event::SettingsUpdated { ok, message });
    }

    /// The highest risk `caller` may allow; `None` for no limit.
    fn ceiling_of(&self, caller: &Caller) -> Option<Risk> {
        let watch =
            (caller.kind == Some(ClientKind::Watch)).then_some(self.config.watch_risk_ceiling);
        match (watch, caller.principal.ceiling) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    fn resolve_approval(
        &self,
        approval_id: &str,
        decision: ApprovalDecision,
        device: Option<String>,
        device_id: Option<&str>,
        ceiling: Option<Risk>,
        eink: bool,
    ) -> Result<CommandResult, ProtocolError> {
        let outcome =
            self.approvals
                .resolve(approval_id, decision, device, device_id, ceiling, eink)?;
        Ok(CommandResult::ApprovalResolved {
            approval_id: approval_id.to_string(),
            outcome,
        })
    }

    fn resolve_elicitation(
        &self,
        approval_id: &str,
        choice_id: &str,
        device: Option<String>,
        device_id: Option<&str>,
        ceiling: Option<Risk>,
        eink: bool,
    ) -> Result<CommandResult, ProtocolError> {
        let outcome = self.approvals.resolve_elicitation(
            approval_id,
            choice_id,
            device,
            device_id,
            ceiling,
            eink,
        )?;
        Ok(CommandResult::ApprovalResolved {
            approval_id: approval_id.to_string(),
            outcome,
        })
    }

    /// A message from the app into a chat's own conversation: echoed to the
    /// chat, then run as a turn of that conversation, under the context its
    /// channel last gave it (its visibility decides what memory the turn may
    /// use). A conversation not seen this boot runs as public, so nothing
    /// private reaches a shared channel. The answer goes to the chat, and
    /// the app sees the turn as its own.
    async fn reply_in_chat(
        &self,
        request_id: &str,
        session_id: String,
        text: String,
        placement: Option<MidRunPlacement>,
        sender_ceiling: Option<aidaemon_channels::context::SenderCeiling>,
    ) -> Result<CommandResult, ProtocolError> {
        let known = self
            .contexts
            .lock()
            .ok()
            .and_then(|contexts| contexts.get(&session_id).cloned());
        let channel_ctx = match known {
            Some(context) => context,
            None => {
                let platform = self
                    .hub
                    .session_map()
                    .read()
                    .await
                    .get(&session_id)
                    .cloned()
                    .ok_or_else(|| {
                        ProtocolError::new(
                            ErrorCode::NotFound,
                            "That conversation's chat is not connected right now",
                        )
                    })?;
                // Not seen since the daemon started: a chat recorded as a
                // direct message stays private; anything else is treated
                // as seen by others.
                let direct = self
                    .host
                    .sessions()
                    .await
                    .ok()
                    .and_then(|all| all.into_iter().find(|s| s.id == session_id))
                    .is_some_and(|s| !s.group);
                let mut context = aidaemon_channels::context::ChannelContext::private(&platform);
                if !direct {
                    context.visibility = aidaemon_core::ChannelVisibility::Public;
                }
                context
            }
        };
        self.hub
            .send_text(&session_id, &format!("↪ From the AIDaemon app: {text}"))
            .await
            .map_err(|error| {
                ProtocolError::new(
                    ErrorCode::Internal,
                    format!("Could not post to that chat: {error}"),
                )
            })?;
        let turn = Turn {
            session_id: session_id.clone(),
            text,
            attachments: Vec::new(),
            user_role: UserRole::Owner,
            // The ceiling of the device that sent it, for the run it starts
            // or steers in that chat.
            channel_ctx: aidaemon_channels::context::ChannelContext {
                sender_ceiling,
                ..channel_ctx
            },
            dedup_key: Some(request_id.to_string()),
            ingress_timing: None,
        };
        let surface = Arc::new(observer::ChatReplySurface {
            publisher: self.publisher.clone(),
            hub: self.hub.clone(),
            session_id: session_id.clone(),
        });
        self.submit(surface, turn, placement).await;
        Ok(CommandResult::MessageAccepted {
            session_id,
            new_session: false,
        })
    }

    /// Tell every client how session `session_id` looks now (after a move
    /// between projects).
    /// `session_id`'s waiting messages, as `queued` gives them.
    /// Project `id`'s folder, for its Files view.
    /// The folder a conversation's Files read: its own worktree of project
    /// `id`'s folder when it works in one, else the project's folder.
    async fn files_folder(
        &self,
        id: &str,
        session_id: Option<&str>,
    ) -> Result<std::path::PathBuf, ProtocolError> {
        let folder = self.project_folder(id).await?;
        let Some(session_id) = session_id else {
            return Ok(folder);
        };
        let same = |a: &std::path::Path, b: &std::path::Path| match (
            std::fs::canonicalize(a),
            std::fs::canonicalize(b),
        ) {
            (Ok(a), Ok(b)) => a == b,
            _ => a == b,
        };
        match self.host.conversation_worktree(session_id).await {
            Some((worktree, checkout)) if same(&checkout, &folder) => Ok(worktree),
            _ => Ok(folder),
        }
    }

    async fn project_folder(&self, id: &str) -> Result<std::path::PathBuf, ProtocolError> {
        let projects = self.host.projects().await.map_err(|e| {
            warn!(error = %e, "Listing projects failed");
            ProtocolError::new(ErrorCode::Internal, "Could not read the projects")
        })?;
        let project = projects
            .into_iter()
            .find(|p| p.id == id)
            .ok_or_else(|| ProtocolError::new(ErrorCode::NotFound, "No such project"))?;
        project
            .path
            .filter(|p| !p.trim().is_empty())
            .map(std::path::PathBuf::from)
            .ok_or_else(|| ProtocolError::new(ErrorCode::Invalid, "This project has no folder"))
    }

    async fn queued(&self, session_id: String) -> CommandResult {
        let messages = self
            .turns
            .task_registry
            .queued_messages(&session_id)
            .await
            .into_iter()
            .map(
                |(id, text, at, after)| aidaemon_client_protocol::QueuedMessage {
                    id,
                    text,
                    queued_at_ms: u64::try_from(at.timestamp_millis()).unwrap_or(0),
                    after,
                },
            )
            .collect();
        CommandResult::Queued {
            session_id,
            messages,
        }
    }

    async fn publish_session(&self, session_id: &str) {
        match self.host.sessions().await {
            Ok(sessions) => {
                if let Some(session) = sessions.into_iter().find(|s| s.id == session_id) {
                    self.publisher.publish(
                        Some(session_id.to_string()),
                        Event::SessionUpdated { session },
                    );
                }
            }
            Err(e) => warn!(error = %e, "Reading sessions after a project move failed"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn send_message(
        &self,
        request_id: &str,
        session_id: Option<String>,
        text: String,
        attachments: Vec<aidaemon_client_protocol::AttachmentRef>,
        view_connection: Option<u64>,
        placement: Option<MidRunPlacement>,
        project_id: Option<String>,
        (model, effort): (
            Option<aidaemon_client_protocol::ModelChoice>,
            Option<aidaemon_client_protocol::Effort>,
        ),
        in_run: Option<String>,
        (fresh_agent_session, start_from, worktree): (bool, Option<String>, Option<bool>),
        sender_ceiling: Option<aidaemon_channels::context::SenderCeiling>,
    ) -> Result<CommandResult, ProtocolError> {
        let files = self.message_files(&attachments)?;
        if text.trim().is_empty() && files.is_empty() {
            return Err(ProtocolError::new(
                ErrorCode::Invalid,
                "The message is empty",
            ));
        }
        // With no model connected, a send that AIDaemon's model would answer
        // is refused before anything is stored or started; one its own
        // `model` sets to a coding agent, to a conversation set to one, or
        // to an agent's thread (`in_run`, the agent's own session), still
        // runs.
        if !self.host.model_connected() {
            let answered_by_agent = match (&model, &session_id) {
                (Some(aidaemon_client_protocol::ModelChoice::Agent { .. }), _) => true,
                (_, Some(id)) if in_run.is_some() && id.starts_with(APP_SESSION_PREFIX) => true,
                (Some(_), _) | (None, None) => false,
                (None, Some(id)) if id.starts_with(APP_SESSION_PREFIX) => {
                    self.host.session_model(id).await.is_ok_and(|current| {
                        matches!(
                            current.model,
                            aidaemon_client_protocol::ModelChoice::Agent { .. }
                        )
                    })
                }
                // A chat bot's conversation is always the model's.
                (None, Some(_)) => false,
            };
            if !answered_by_agent {
                return Err(ProtocolError::new(ErrorCode::NoModel, NO_MODEL_MESSAGE));
            }
        }
        let (session_id, new_session) = match session_id {
            None => (
                format!("{APP_SESSION_PREFIX}{}", uuid::Uuid::new_v4().simple()),
                true,
            ),
            Some(session_id) if session_id.starts_with(APP_SESSION_PREFIX) => (session_id, false),
            Some(_) if model.is_some() || effort.is_some() || in_run.is_some() => {
                return Err(ProtocolError::new(
                    ErrorCode::Invalid,
                    "Only the app's own conversations take a model or a run's thread",
                ));
            }
            Some(session_id) => {
                if !files.is_empty() {
                    return Err(ProtocolError::new(
                        ErrorCode::Invalid,
                        "Files go only to the app's own conversations for now; send them \
                         in a new conversation",
                    ));
                }
                return self
                    .reply_in_chat(request_id, session_id, text, placement, sender_ceiling)
                    .await;
            }
        };
        self.runner.register_session(&session_id, APP_CHANNEL).await;
        // A new conversation started inside a project is placed there
        // before its first turn, so that turn already works in its folder.
        let project_id = match project_id.filter(|_| new_session) {
            Some(project_id) => match self
                .host
                .set_session_project(&session_id, Some(&project_id))
                .await
            {
                Ok(()) => Some(project_id),
                Err(why) => {
                    return Err(ProtocolError::new(ErrorCode::Invalid, why));
                }
            },
            None => None,
        };
        // Where a new coding-agent conversation works, and the branch its
        // worktree starts from, stored before its first turn: a branch to
        // start from is a worktree's.
        let start_from = start_from.filter(|b| !b.trim().is_empty());
        let worktree = if start_from.is_some() {
            Some(true)
        } else {
            worktree
        };
        if new_session && (worktree.is_some() || start_from.is_some()) {
            self.host
                .set_session_workspace(&session_id, worktree, start_from.as_deref())
                .await
                .map_err(|why| ProtocolError::new(ErrorCode::Invalid, why))?;
        }
        // The model and effort this message sets apply from its own turn,
        // so they are stored before it starts (after its project: a coding
        // agent needs the project's folder).
        let mut agent = None;
        if model.is_some() || effort.is_some() {
            let set = self
                .host
                .set_session_model(&session_id, model, effort)
                .await
                .map_err(|why| ProtocolError::new(ErrorCode::Invalid, why))?;
            if let aidaemon_client_protocol::ModelChoice::Agent { agent: id } = set.model {
                agent = Some(id);
            }
            // A conversation already listed shows who answers it now.
            if !new_session {
                self.publish_session(&session_id).await;
            }
        }
        // The turn this message starts may move the sender's view, and only
        // the sender's, when it declared the capability.
        self.views.message_from(&session_id, view_connection);
        if new_session {
            self.publisher.publish(
                Some(session_id.clone()),
                Event::SessionCreated {
                    session: SessionSummary {
                        archived: false,
                        id: session_id.clone(),
                        channel: APP_CHANNEL.to_string(),
                        title: Some(if text.trim().is_empty() {
                            files
                                .first()
                                .map(|f| f.filename.clone())
                                .unwrap_or_default()
                        } else {
                            aidaemon_channels::presentation::word_preview(&text, 60)
                        }),
                        last_activity_ms: Some(bus::now_ms()),
                        writable: true,
                        project_id,
                        group: false,
                        agent,
                        run_agents: Vec::new(),
                    },
                },
            );
        }
        let mut channel_ctx = aidaemon_channels::context::ChannelContext::private(APP_CHANNEL);
        channel_ctx.channel_id = Some(session_id.clone());
        // Typed: the thread the app showed it in. Which run it is, and
        // whether it is this conversation's, the agent's tool checks.
        // Who works in it: its agents as the owner sees and names them.
        if !new_session {
            channel_ctx.agents = self.conversation_agents(&session_id).await;
        }
        channel_ctx.fresh_agent_session = fresh_agent_session;
        channel_ctx.sender_ceiling = sender_ceiling;
        channel_ctx.in_run = match in_run.filter(|_| !new_session) {
            Some(run) => {
                // Where its agent worked, from the run's record: the
                // follow-up goes on there, and may write there. Only for a
                // run of this conversation, and never from a capped device
                // (an e-ink reader), whose turn keeps the project's bounds.
                let ours = sender_ceiling.is_none()
                    && self
                        .host
                        .past_runs(&session_id)
                        .await
                        .is_ok_and(|runs| runs.iter().any(|past| past.id == run));
                let working_dir = if ours {
                    match self.host.run_detail(&run).await {
                        Ok(detail) => detail.working_dir,
                        Err(error) => {
                            warn!(%error, %run, "Could not read a followed-up run's record");
                            None
                        }
                    }
                } else {
                    None
                };
                Some(aidaemon_channels::context::RunThread {
                    run,
                    working_dir,
                    queue_only: placement == Some(MidRunPlacement::Queue),
                })
            }
            None => None,
        };
        let text = if files.is_empty() {
            text
        } else {
            aidaemon_channels::attachments::build_inbound_text(&text, &files)
        };
        let turn = Turn {
            session_id: session_id.clone(),
            text,
            attachments: files,
            user_role: UserRole::Owner,
            channel_ctx,
            dedup_key: Some(request_id.to_string()),
            ingress_timing: None,
        };
        let surface = Arc::new(AppSurface {
            publisher: self.publisher.clone(),
            session_id: session_id.clone(),
        });
        self.submit(surface, turn, placement).await;
        Ok(CommandResult::MessageAccepted {
            session_id,
            new_session,
        })
    }

    /// Hand `turn` to the session's turns before its ack when the app placed
    /// it mid-run (`placement`): the ack then means it waits in the queue
    /// (or its turn started), so the app's waiting list read on the ack
    /// shows it, and a daemon stopping right after cannot lose a message the
    /// app was told it accepted (the app sends again what was never acked).
    /// Placed, it is not read against a running turn, so this is quick
    /// (only a turn that ended meanwhile, with background work still
    /// running, has it read, within that reading's limit). Unplaced,
    /// submitting may first read it against running work, which can take
    /// seconds: the ack does not wait for that.
    async fn submit(
        &self,
        surface: Arc<dyn aidaemon_channels::turns::TurnSurface>,
        turn: Turn,
        placement: Option<MidRunPlacement>,
    ) {
        let runner = self.runner.clone();
        if placement.is_some() {
            Box::pin(runner.submit_placed(surface, turn, placement)).await;
        } else {
            tokio::spawn(async move { runner.submit_placed(surface, turn, placement).await });
        }
    }

    async fn list_sessions(
        &self,
        cursor: Option<String>,
        limit: u32,
    ) -> Result<CommandResult, ProtocolError> {
        let mut sessions = self.host.sessions().await.map_err(internal)?;
        sessions.sort_by(|a, b| {
            b.last_activity_ms
                .cmp(&a.last_activity_ms)
                .then_with(|| a.id.cmp(&b.id))
        });
        let start: usize = match cursor {
            Some(cursor) => cursor
                .parse()
                .map_err(|_| ProtocolError::new(ErrorCode::Invalid, "Bad cursor"))?,
            None => 0,
        };
        let limit = usize::try_from(limit.clamp(1, 500)).unwrap_or(50);
        let end = start.saturating_add(limit).min(sessions.len());
        let page = sessions.get(start..end).unwrap_or_default().to_vec();
        Ok(CommandResult::Sessions {
            sessions: page,
            next_cursor: (end < sessions.len()).then(|| end.to_string()),
        })
    }

    async fn history(
        &self,
        session_id: String,
        before: Option<String>,
        limit: u32,
    ) -> Result<CommandResult, ProtocolError> {
        let limit = usize::try_from(limit.clamp(1, 500)).unwrap_or(50);
        // Read enough to page back past `before`.
        let mut messages = self
            .host
            .history(&session_id, 2_000)
            .await
            .map_err(internal)?;
        if let Some(before) = before {
            match messages.iter().position(|m| m.id == before) {
                Some(at) => messages.truncate(at),
                None => {
                    return Err(ProtocolError::new(
                        ErrorCode::NotFound,
                        format!("No message {before} in this session's history"),
                    ));
                }
            }
        }
        let more = messages.len() > limit;
        let messages = messages.split_off(messages.len().saturating_sub(limit));
        // Its ended runs, from the first message shown on: older ones
        // belong to older pages.
        let from = messages.first().map_or(0, |m| m.at_ms);
        let runs = match self.host.past_runs(&session_id).await {
            Ok(runs) => runs
                .into_iter()
                .filter(|run| run.ended_at_ms.unwrap_or(run.started_at_ms) >= from)
                .collect(),
            Err(error) => {
                tracing::warn!(%error, "Could not read a conversation's past runs");
                Vec::new()
            }
        };
        let agent_names = match self.host.agent_names(&session_id).await {
            Ok(names) => names,
            Err(error) => {
                tracing::warn!(%error, "Could not read a conversation's agent names");
                Default::default()
            }
        };
        Ok(CommandResult::History {
            session_id,
            messages,
            more,
            runs,
            agent_names,
        })
    }

    /// `/trustall on` from an app: Settings' change to Full access, through
    /// its check, answered as the command's reply.
    async fn trust_all_on(&self, caller: &Caller) -> Result<CommandResult, ProtocolError> {
        let change = SettingsChange::SetPermissionLevel {
            level: aidaemon_client_protocol::PermissionLevel::FullAccess,
        };
        let text = match self.change_settings(change, caller).await {
            Ok(CommandResult::SettingsChanged {
                outcome: SettingsOutcome::Done { message, .. },
            }) => message,
            Ok(CommandResult::SettingsChanged {
                outcome: SettingsOutcome::AwaitingApproval { other_device, .. },
            }) => if other_device {
                "Approve it on another of your devices: raising AIDaemon to Full access \
                 needs a second device."
            } else {
                "Confirm it on the card: raising AIDaemon to Full access asks first."
            }
            .to_string(),
            Ok(_) => "Nothing was changed.".to_string(),
            Err(error) => error.message,
        };
        Ok(CommandResult::Reply { text })
    }

    async fn slash(
        &self,
        session_id: &str,
        command: &str,
        args: &str,
    ) -> Result<CommandResult, ProtocolError> {
        match self.host.slash(session_id, command, args).await {
            Some(text) => Ok(CommandResult::Reply { text }),
            None => Err(ProtocolError::new(
                ErrorCode::NotFound,
                format!("No command /{command}"),
            )),
        }
    }

    /// Everything running for every session that ran a turn this boot.
    pub async fn running_tasks(&self) -> Vec<TaskSummary> {
        self.running_work_tasks(false).await
    }

    /// The running work of every active conversation as tasks; with
    /// `turns_only`, its chat turns alone: the tasks `task_updated` reports
    /// and ends. A helper run or background command is no such task (its
    /// end comes as its `run_updated`), so a snapshot that listed one gave
    /// an event-driven client a task nothing ever ended: the conversation
    /// read as working, with Stop, until the next snapshot (live
    /// 2026-12-05).
    async fn running_work_tasks(&self, turns_only: bool) -> Vec<TaskSummary> {
        let sessions: Vec<String> = self
            .active
            .lock()
            .map(|active| active.iter().cloned().collect())
            .unwrap_or_default();
        let mut tasks = Vec::new();
        for session_id in sessions {
            let list = stop::running_work(
                &self.turns.task_registry,
                self.turns.agent.as_ref(),
                &session_id,
            )
            .await;
            for entry in list.entries {
                if turns_only && entry.work.is_some() {
                    continue;
                }
                tasks.push(TaskSummary {
                    id: self.ids.task(&session_id, entry.number),
                    session_id: session_id.clone(),
                    number: entry.number,
                    description: entry.title.clone(),
                    state: TaskState::Running,
                    started_at_ms: u64::try_from(entry.started_at.timestamp_millis()).unwrap_or(0),
                    finished_at_ms: None,
                    error: None,
                });
            }
        }
        tasks.sort_by_key(|task| task.started_at_ms);
        tasks
    }

    /// The state a client starts from when it cannot resume, and the `seq`
    /// it is current to. The `seq` is read first, so events after it may
    /// repeat what the state shows but none are missed.
    pub async fn snapshot(&self) -> (u64, Snapshot) {
        let seq = self.bus.latest().await;
        let sessions = match self.host.sessions().await {
            Ok(sessions) => sessions,
            Err(error) => {
                warn!(%error, "Could not list sessions for a snapshot");
                Vec::new()
            }
        };
        (
            seq,
            Snapshot {
                sessions,
                running_tasks: self.running_work_tasks(true).await,
                pending_approvals: self.approvals.pending(),
                live_turns: self.live_turns(),
                surfaces: self
                    .surface_desk()
                    .map(|desk| desk.list())
                    .unwrap_or_default(),
                shells: self
                    .shell_desk()
                    .map(|desk| desk.list())
                    .unwrap_or_default(),
                runs: self.runs().await,
                teams: self
                    .teams
                    .lock()
                    .map(|teams| teams.values().cloned().collect())
                    .unwrap_or_default(),
            },
        )
    }

    /// The conversation and running-work number of run `run_id`, while it
    /// runs: what a stop of it takes.
    async fn running_run(&self, run_id: &str) -> Option<(String, u64)> {
        let sessions: Vec<String> = self
            .active
            .lock()
            .map(|active| active.iter().cloned().collect())
            .unwrap_or_default();
        for session_id in sessions {
            let list = stop::running_work(
                &self.turns.task_registry,
                self.turns.agent.as_ref(),
                &session_id,
            )
            .await;
            if let Some(entry) = list
                .entries
                .iter()
                .find(|entry| entry.run.as_deref() == Some(run_id))
            {
                return Some((session_id, entry.number));
            }
        }
        None
    }

    /// Conversation `session_id`'s coding agent sessions as the owner sees
    /// them (its participants, named as the owner named them): what its
    /// turn is told about who works in it.
    async fn conversation_agents(
        &self,
        session_id: &str,
    ) -> Vec<aidaemon_channels::context::ConversationAgent> {
        use aidaemon_channels::context::{AgentState, ConversationAgent};
        // Its runs: those the runtime holds win over the kept records.
        let mut runs: Vec<aidaemon_client_protocol::RunSummary> = Vec::new();
        for run in self.turns.agent.chat_runs(session_id).await.runs {
            runs.push(observer::run_summary(
                session_id,
                &run.id,
                &run.view,
                observer::RunRecord {
                    activity: run.activity.as_deref(),
                    activity_kind: run.activity_kind,
                    agent: run.agent.as_deref(),
                    agent_mark: run.agent_mark.as_deref(),
                    group: run.group.as_deref(),
                    edited: &run.edited,
                    continues: run.continues.as_deref(),
                    thread: run.thread.as_deref(),
                    keeps_session: run.keeps_session,
                    accepts_mid_run: run.accepts_mid_run,
                    queued: run.queued,
                    result: run.result.as_ref(),
                    asked: run.asked.as_ref(),
                    started_at: run.started_at,
                    ended_at: run.ended_at,
                    team: run.team.as_ref(),
                    seen_checks: &run.seen_checks,
                    tokens: run.tokens,
                    wrote: &run.wrote,
                    pulse: &run.pulse,
                },
            ));
        }
        match self.host.past_runs(session_id).await {
            Ok(past) => {
                for run in past {
                    if !runs.iter().any(|held| held.id == run.id) {
                        runs.push(run);
                    }
                }
            }
            Err(error) => warn!(%error, "Could not read a conversation's past runs"),
        }
        if !runs.iter().any(|run| run.agent.is_some()) {
            return Vec::new();
        }
        let names = self.host.agent_names(session_id).await.unwrap_or_default();
        let asking: std::collections::BTreeSet<String> = self
            .approvals
            .pending()
            .into_iter()
            .filter(|approval| approval.session_id == session_id)
            .filter_map(|approval| approval.card.and_then(|card| card.run))
            .collect();
        // How many of an agent's runs its turn is told the results of.
        const RECENT_RESULTS: usize = 3;
        let recent = |thread: &str| -> Vec<String> {
            let mut ended: Vec<&aidaemon_client_protocol::RunSummary> = runs
                .iter()
                .filter(|run| run.thread.as_deref().unwrap_or(run.id.as_str()) == thread)
                .filter(|run| run.result.is_some())
                .collect();
            ended.sort_by_key(|run| run.started_at_ms);
            let skip = ended.len().saturating_sub(RECENT_RESULTS);
            ended.into_iter().skip(skip).filter_map(run_line).collect()
        };
        aidaemon_client_protocol::participants::participants(&runs, &names, &asking)
            .into_iter()
            // The most recent few: a long conversation's oldest agents are
            // in its history.
            .take(12)
            .map(|p| ConversationAgent {
                state: if p.waiting {
                    AgentState::WaitingOnOwner
                } else if p.working() {
                    AgentState::Working
                } else if p.can_continue() {
                    AgentState::CanContinue
                } else {
                    AgentState::Ended
                },
                recent_results: recent(&p.thread),
                name: p.name,
                agent: p.agent,
                latest_run: p.latest.id,
            })
            .collect()
    }

    /// The helper runs of every session that ran a turn this boot, running
    /// or ended and still on record, oldest first.
    async fn runs(&self) -> Vec<aidaemon_client_protocol::RunSummary> {
        let sessions: Vec<String> = self
            .active
            .lock()
            .map(|active| active.iter().cloned().collect())
            .unwrap_or_default();
        let mut runs = Vec::new();
        for session_id in sessions {
            for run in self.turns.agent.chat_runs(&session_id).await.runs {
                runs.push(observer::run_summary(
                    &session_id,
                    &run.id,
                    &run.view,
                    observer::RunRecord {
                        activity: run.activity.as_deref(),
                        activity_kind: run.activity_kind,
                        agent: run.agent.as_deref(),
                        agent_mark: run.agent_mark.as_deref(),
                        group: run.group.as_deref(),
                        edited: &run.edited,
                        continues: run.continues.as_deref(),
                        thread: run.thread.as_deref(),
                        keeps_session: run.keeps_session,
                        accepts_mid_run: run.accepts_mid_run,
                        queued: run.queued,
                        result: run.result.as_ref(),
                        asked: run.asked.as_ref(),
                        started_at: run.started_at,
                        ended_at: run.ended_at,
                        team: run.team.as_ref(),
                        seen_checks: &run.seen_checks,
                        tokens: run.tokens,
                        wrote: &run.wrote,
                        pulse: &run.pulse,
                    },
                ));
            }
        }
        runs.sort_by_key(|run| run.started_at_ms);
        runs
    }

    /// Turns running now, oldest first, as far as each has got.
    fn live_turns(&self) -> Vec<aidaemon_client_protocol::LiveTurnState> {
        let mut turns: Vec<_> = self
            .live
            .lock()
            .map(|live| live.values().cloned().collect())
            .unwrap_or_default();
        turns.sort_by_key(|turn: &aidaemon_client_protocol::LiveTurnState| turn.started_at_ms);
        turns
    }

    pub async fn glance(&self, compact: bool) -> Glance {
        let last_reply = match self.bus.log().latest_of_kind(OWNER, "turn_completed").await {
            Ok(Some(row)) => match serde_json::from_str::<Event>(&row.payload) {
                Ok(Event::TurnCompleted { turn_id, text, .. }) => Some(LastReply {
                    session_id: row.session_id.unwrap_or_default(),
                    turn_id,
                    text,
                    at_ms: row.at_ms,
                }),
                _ => None,
            },
            _ => None,
        };
        let pending = self.approvals.pending();
        Glance {
            running_tasks: self.running_tasks().await,
            pending_approvals: if compact {
                pending.into_iter().map(|a| a.compact()).collect()
            } else {
                pending
            },
            last_reply,
            model_connected: Some(self.host.model_connected()),
        }
    }
}

fn internal(error: anyhow::Error) -> ProtocolError {
    warn!(%error, "Client command failed");
    ProtocolError::new(
        ErrorCode::Internal,
        "The daemon could not complete the command",
    )
}

/// A run's result in one short line for its conversation's turn: its reply,
/// then its typed facts. Every part is from the typed result.
/// One ended run as an agent's turn is told it: who asked it what (the
/// owner directly, or the turn's own agent), how it ended when not well,
/// then its result. From the run's typed record.
fn run_line(run: &aidaemon_client_protocol::RunSummary) -> Option<String> {
    use aidaemon_client_protocol::RunPhase;
    let result = result_line(run.result.as_ref()?);
    let asked = run.asked.as_ref().map(|asked| {
        let what = aidaemon_channels::presentation::word_preview(&asked.text, 120);
        // Named, never "you": a reader took "You asked" for the owner.
        if asked.by_owner {
            format!("Asked by the owner, directly (not by aidaemon): \"{what}\"")
        } else {
            format!("Asked by aidaemon: \"{what}\"")
        }
    });
    let ended = match run.phase {
        RunPhase::Failed => Some("It failed."),
        RunPhase::Stopped => Some("It was stopped."),
        _ => None,
    };
    let mut line = String::new();
    for part in [asked.as_deref(), ended].into_iter().flatten() {
        line.push_str(part);
        line.push_str(" → ");
    }
    line.push_str(&result);
    Some(line)
}

fn result_line(result: &aidaemon_client_protocol::RunResult) -> String {
    use aidaemon_client_protocol::RunMismatch;
    let mut line = aidaemon_channels::presentation::word_preview(&result.text, 240);
    if let Some(report) = &result.report {
        if !report.changed_files.is_empty() {
            line.push_str(&format!(" Changed: {}.", report.changed_files.join(", ")));
        }
        if !report.checks.is_empty() {
            let checks: Vec<String> = report
                .checks
                .iter()
                .map(|check| {
                    format!(
                        "{} {}",
                        check.command,
                        if check.passed { "passed" } else { "failed" }
                    )
                })
                .collect();
            line.push_str(&format!(" Checks: {}.", checks.join("; ")));
        }
        if !report.open_questions.is_empty() {
            line.push_str(&format!(" Open: {}.", report.open_questions.join("; ")));
        }
        if report.needs_owner {
            line.push_str(" It needs the owner.");
        }
    }
    let mismatches: Vec<String> = result
        .mismatches
        .iter()
        .filter_map(|mismatch| match mismatch {
            RunMismatch::ChangeNotSeen { path } => {
                Some(format!("claimed {path} changed, no change seen"))
            }
            RunMismatch::ChangeNotClaimed { path } => {
                Some(format!("changed {path} without saying so"))
            }
            RunMismatch::CheckNotRun { command } => {
                Some(format!("claimed `{command}` ran, no run seen"))
            }
            RunMismatch::CheckFailed { command } => {
                Some(format!("claimed `{command}` passed, it failed"))
            }
            RunMismatch::Unknown => None,
        })
        .collect();
    if !mismatches.is_empty() {
        line.push_str(&format!(" Record disagrees: {}.", mismatches.join("; ")));
    }
    line
}

/// The folder a new terminal starts in: `asked` (`~` is the home folder),
/// or the home folder. It must be a whole path to a folder.
/// `work` (a shell's open, which may wait on the terminal host) on a
/// thread that may block, not on the async workers.
async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> Result<T, ProtocolError> + Send + 'static,
) -> Result<T, ProtocolError> {
    tokio::task::spawn_blocking(work).await.map_err(|error| {
        warn!(%error, "Opening a shell failed");
        ProtocolError::new(ErrorCode::Internal, "Could not open the shell")
    })?
}

fn terminal_folder(asked: Option<&str>) -> Result<PathBuf, ProtocolError> {
    let home = || {
        dirs::home_dir().ok_or_else(|| {
            ProtocolError::new(ErrorCode::Internal, "No home folder for the terminal")
        })
    };
    let asked = asked.map(str::trim).filter(|a| !a.is_empty());
    let folder = match asked {
        None | Some("~") => home()?,
        Some(path) => match path.strip_prefix("~/") {
            Some(rest) => home()?.join(rest),
            None => PathBuf::from(path),
        },
    };
    if !folder.is_absolute() || !folder.is_dir() {
        return Err(ProtocolError::new(
            ErrorCode::Invalid,
            "That folder does not exist on this computer",
        ));
    }
    Ok(folder)
}

/// Lines one device may write with `client_log` in a minute: plenty for a
/// page's debug log, too few for a device to roll the daemon's log over and
/// push out what it did (the log rotates by size).
const CLIENT_LOG_LINES_PER_MINUTE: usize = 600;

/// How many `client_log` lines each device wrote in the current minute.
#[derive(Default)]
struct ClientLogBudget {
    used: Mutex<HashMap<String, (std::time::Instant, usize)>>,
}

impl ClientLogBudget {
    /// Count `lines` against `device`'s minute, or refuse them all.
    fn take(&self, device: Option<&str>, lines: usize) -> Result<(), ProtocolError> {
        let now = std::time::Instant::now();
        let mut used = self.used.lock().unwrap_or_else(|p| p.into_inner());
        used.retain(|_, (since, _)| now.duration_since(*since) < Duration::from_secs(60));
        let (_, count) = used
            .entry(device.unwrap_or("owner").to_string())
            .or_insert((now, 0));
        if count.saturating_add(lines) > CLIENT_LOG_LINES_PER_MINUTE {
            return Err(ProtocolError::new(
                ErrorCode::RateLimited,
                format!("At most {CLIENT_LOG_LINES_PER_MINUTE} log lines a minute"),
            ));
        }
        *count += lines;
        Ok(())
    }
}

/// `client_log`: a client's lines about itself, written to the daemon's log
/// under its device (and nowhere else: no agent reads them, nothing runs).
/// Control characters are dropped and each line is written quoted and
/// escaped (`{:?}`: line separators, bidi overrides), so a line cannot
/// forge another or a field such as `device=`.
fn client_log(device: Option<&str>, lines: &[String]) -> Result<CommandResult, ProtocolError> {
    use aidaemon_client_protocol::{CLIENT_LOG_MAX_LINE, CLIENT_LOG_MAX_LINES};
    if lines.len() > CLIENT_LOG_MAX_LINES {
        return Err(ProtocolError::new(
            ErrorCode::Invalid,
            format!("At most {CLIENT_LOG_MAX_LINES} log lines at a time"),
        ));
    }
    if lines.iter().any(|line| line.len() > CLIENT_LOG_MAX_LINE) {
        return Err(ProtocolError::new(
            ErrorCode::Invalid,
            format!("A log line may be at most {CLIENT_LOG_MAX_LINE} bytes"),
        ));
    }
    let device = device.unwrap_or("owner");
    for line in lines {
        let clean: String = line.chars().filter(|c| !c.is_control()).collect();
        info!(target: "aidaemon_client_gateway::client_log", device, "{clean:?}");
    }
    Ok(CommandResult::Logged {
        lines: u32::try_from(lines.len()).unwrap_or(u32::MAX),
    })
}

#[cfg(test)]
mod client_log_tests {
    use super::*;
    use aidaemon_client_protocol::{CLIENT_LOG_MAX_LINE, CLIENT_LOG_MAX_LINES};

    #[test]
    fn a_device_writes_a_minutes_lines_at_most() {
        let budget = ClientLogBudget::default();
        let reader = Some("dv-synthetic-reader");
        for _ in 0..CLIENT_LOG_LINES_PER_MINUTE / CLIENT_LOG_MAX_LINES {
            budget.take(reader, CLIENT_LOG_MAX_LINES).unwrap();
        }
        let refused = budget.take(reader, 1).unwrap_err();
        assert_eq!(refused.code, ErrorCode::RateLimited);
        // Another device has its own minute.
        budget.take(Some("dv-synthetic-phone"), 1).unwrap();
    }

    #[test]
    fn writes_lines_within_limits_and_refuses_more() {
        let lines = vec!["ink 72 updates/s".to_string(), "touch\n50x50".to_string()];
        assert!(matches!(
            client_log(Some("dv-synthetic-reader"), &lines),
            Ok(CommandResult::Logged { lines: 2 })
        ));
        let many = vec![String::new(); CLIENT_LOG_MAX_LINES + 1];
        assert!(client_log(None, &many).is_err());
        let long = vec!["x".repeat(CLIENT_LOG_MAX_LINE + 1)];
        assert!(client_log(None, &long).is_err());
    }
}

#[cfg(test)]
mod run_line_tests {
    use super::run_line;

    /// An agent's turn reads who asked each run: the owner's direct
    /// follow-up is never its own delegation.
    #[test]
    fn a_run_line_says_who_asked_and_how_it_ended() {
        let run = |asked: serde_json::Value, phase: &str| {
            serde_json::from_value::<aidaemon_client_protocol::RunSummary>(serde_json::json!({
                "id": "cli-agent-1", "session_id": "app:synthetic", "label": "x",
                "phase": phase, "background": true, "started_at_ms": 1,
                "asked": asked, "result": {"text": "Appended a line."},
            }))
            .unwrap()
        };
        assert_eq!(
            run_line(&run(serde_json::json!({"text": "What did you append?", "by_owner": true}), "succeeded")),
            Some(
                "Asked by the owner, directly (not by aidaemon): \"What did you append?\" → Appended a line."
                    .into()
            )
        );
        assert_eq!(
            run_line(&run(serde_json::json!({"text": "Fix the slug"}), "failed")),
            Some("Asked by aidaemon: \"Fix the slug\" → It failed. → Appended a line.".into())
        );
    }
}

#[cfg(test)]
mod public_url_tests {
    use super::PublicUrl;

    #[test]
    fn live_origin_then_config_then_loopback() {
        let (endpoints, publisher) = aidaemon_core::EndpointSource::live(Vec::new());
        let url = PublicUrl {
            endpoints,
            fallback: "http://127.0.0.1:8788".into(),
        };
        assert_eq!(url.get(), "http://127.0.0.1:8788");
        publisher.set(Some("https://app.example.com/".into()));
        assert_eq!(url.get(), "https://app.example.com");
        publisher.set(None);
        assert_eq!(url.get(), "http://127.0.0.1:8788");
    }
}

#[cfg(test)]
mod caller_tests {
    use super::{Caller, Principal};

    #[test]
    fn an_answer_is_attributed_to_the_paired_name_not_the_declared_one() {
        let mut principal = Principal::owner();
        principal.device_id = Some("device-1".into());
        principal.device_name = Some("Synthetic Phone".into());
        let caller = Caller {
            device: Some("Synthetic Laptop".into()),
            principal,
            ..Caller::owner()
        };
        assert_eq!(
            caller.answering_device().as_deref(),
            Some("Synthetic Phone")
        );
        let local = Caller {
            device: Some("Synthetic Laptop".into()),
            ..Caller::owner()
        };
        assert_eq!(
            local.answering_device().as_deref(),
            Some("Synthetic Laptop")
        );
    }
}

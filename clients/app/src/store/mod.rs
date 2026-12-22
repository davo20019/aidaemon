//! The app's state: the shared [`Client`] (the reducer, the connection,
//! the reads, turns' activity, uploads, everything that is not drawing),
//! held in one signal, and the screen's own state beside it: the page,
//! the panes, what is selected and typed, toasts, the sidebar's filters,
//! this device's pins and drafts. Pages read it through these methods and
//! change it only through them. Protocol and connection logic lives in
//! `aidaemon_client_core::client`, never here.

use std::collections::{BTreeMap, BTreeSet};

use aidaemon_client_core::client::{Client, Context, Effect, Touched};
use aidaemon_client_core::machine::Update;
use aidaemon_client_core::state::{Line, LiveTurn, SessionView, ViewRequest};
use aidaemon_client_protocol::{
    AgentMode, Approval, ApprovalDecision, AttachmentRef, Command, Feature, MidRun, ProjectSummary,
    RunSummary, SessionChanges, Settings, SettingsChange, SetupAction, SetupState, SlashCommand,
    TaskSummary,
};
use aidaemon_client_protocol::{Pane, ViewAction};
use nsh_core::prelude::*;

use crate::ui::Room;

mod shells;
pub use shells::{ShellLink, ShellSink, TerminalTarget};

pub use aidaemon_client_core::client::{
    Activity, ActivityKind, Bot, Connection, DraftFile, DraftFileState, DraftKey, Felt,
    MemoriesState, Read, SearchRead, Source, SystemRead, TurnLog, channel_name, platform_name,
    platform_of,
};

/// The Automations page's list, as last read.
pub type AutomationsRead = Read<Vec<aidaemon_client_protocol::AutomationSummary>>;
/// A conversation's agents at work, as its row in the drawer counts them
/// ([`Store::agent_work`]).
#[derive(Debug, Clone, PartialEq)]
pub struct AgentWork {
    /// Each kind of agent (its name and mark, as its runs record them) and
    /// how many, in the order they started.
    pub kinds: Vec<(String, Option<String>, usize)>,
    pub total: usize,
    /// How many of them ended.
    pub done: usize,
    /// How many of them are lined up and have not started.
    pub queued: usize,
    /// The agents that failed, by name.
    pub failed: Vec<String>,
    /// When the first of them started.
    pub began_at_ms: u64,
}

impl AgentWork {
    /// Every one of them still running is lined up: none started yet.
    pub fn lined_up(&self) -> bool {
        self.queued > 0 && self.queued == self.total - self.done
    }
}

/// What a run is counted with: its team's exchange (the lead and the
/// agents it delegated to), else the request that started it.
fn work_key(run: &RunSummary) -> Option<String> {
    aidaemon_client_core::teams::exchange_key(run).or_else(|| run.group.clone())
}

/// The work a drawer row counts, from its runs: while one runs, the runs
/// started with it (its team's exchange, or the same request:
/// `RunSummary.group`), else the running runs that belong to neither.
/// `None` when nothing runs.
pub fn agent_work(runs: &[RunSummary]) -> Option<AgentWork> {
    let running = runs.iter().rev().find(|run| run.phase.is_running())?;
    let members: Vec<&RunSummary> = match work_key(running) {
        // A team's agents, each once: its latest run (one it ran again
        // counts as the same agent).
        Some(key) if running.team.is_some() => {
            let mut latest: Vec<&RunSummary> = Vec::new();
            for run in runs
                .iter()
                .filter(|run| work_key(run).as_ref() == Some(&key))
            {
                let peer = run.team.as_ref().map(|t| t.peer.as_str());
                match latest
                    .iter_mut()
                    .find(|kept| kept.team.as_ref().map(|t| t.peer.as_str()) == peer)
                {
                    Some(kept) if kept.started_at_ms <= run.started_at_ms => *kept = run,
                    Some(_) => {}
                    None => latest.push(run),
                }
            }
            latest
        }
        Some(key) => runs
            .iter()
            .filter(|run| work_key(run).as_ref() == Some(&key))
            .collect(),
        None => runs
            .iter()
            .filter(|run| run.phase.is_running() && work_key(run).is_none())
            .collect(),
    };
    let mut kinds: Vec<(String, Option<String>, usize)> = Vec::new();
    for run in &members {
        let name = run.agent.clone().unwrap_or_else(|| "Agent".to_string());
        match kinds.iter_mut().find(|(kind, _, _)| *kind == name) {
            Some((_, _, count)) => *count += 1,
            None => kinds.push((name, run.agent_mark.clone(), 1)),
        }
    }
    Some(AgentWork {
        kinds,
        total: members.len(),
        done: members.iter().filter(|run| !run.phase.is_running()).count(),
        queued: members
            .iter()
            .filter(|run| run.phase.is_running() && run.queued)
            .count(),
        failed: members
            .iter()
            .filter(|run| run.phase == aidaemon_client_protocol::RunPhase::Failed)
            .map(|run| run.agent.clone().unwrap_or_else(|| run.label.clone()))
            .collect(),
        began_at_ms: members
            .iter()
            .map(|run| run.started_at_ms)
            .min()
            .unwrap_or(0),
    })
}

/// The record of the run whose view is open.
pub type RunRead = Read<aidaemon_client_protocol::RunDetail>;
/// The details pane's Changes: a session's uncommitted changes.
pub type ChangesRead = Read<SessionChanges>;
/// The details pane's Files: a folder of the project, as last read.
pub type FolderRead = Read<aidaemon_client_protocol::ProjectDir>;
/// The folder chooser's folder of the daemon's computer.
pub type FoldersRead = Read<aidaemon_client_protocol::FolderListing>;
/// The file open in the Files tab.
pub type FileRead = Read<aidaemon_client_protocol::ProjectFile>;
/// The Memory page's data.
pub type MemoryRead = Read<MemoriesState>;
/// The Settings page's data.
pub type SettingsRead = Read<Box<Settings>>;

/// What the main area shows.
/// A Settings tab a view move can ask for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettingsTab {
    /// Bots, paired devices and MCP servers.
    Connections,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Page {
    #[default]
    Conversation,
    /// How the daemon itself is doing.
    System,
    /// What the daemon remembers about the owner.
    Memory,
    /// The daemon's settings.
    Settings,
    /// What runs on its own: scheduled work, watching, health checks.
    Automations,
    /// A project's files, opened from its page (no conversation needed).
    Files,
    /// One of the owner's own terminals, or one being started (protocol
    /// 1.64).
    Terminal,
}

/// How much of each turn's tool use the transcript shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ActivityMode {
    /// None: replies only.
    Hidden,
    /// One line per turn ("Used 4 tools"), opened on demand.
    #[default]
    Collapsed,
    /// Every tool, in order.
    Expanded,
}

impl ActivityMode {
    fn key(self) -> &'static str {
        match self {
            Self::Hidden => "hidden",
            Self::Collapsed => "collapsed",
            Self::Expanded => "expanded",
        }
    }

    fn from_key(key: &str) -> Self {
        match key {
            "hidden" => Self::Hidden,
            "expanded" => Self::Expanded,
            _ => Self::Collapsed,
        }
    }

    /// The next mode, as the palette cycles them.
    pub fn next(self) -> Self {
        match self {
            Self::Hidden => Self::Collapsed,
            Self::Collapsed => Self::Expanded,
            Self::Expanded => Self::Hidden,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Hidden => "hidden",
            Self::Collapsed => "one line per reply",
            Self::Expanded => "every tool",
        }
    }
}

/// The details pane's tabs, by index: [`detail_tabs`] says which a
/// conversation shows.
pub const DETAIL_TABS: [&str; 6] = ["Changes", "Files", "Steps", "Terminal", "Browser", "Agents"];
/// The Changes tab's index in [`DETAIL_TABS`].
pub const CHANGES_TAB: usize = 0;
/// The Files tab's index: the project's files, read-only.
pub const FILES_TAB: usize = 1;
/// The Steps tab's index in [`DETAIL_TABS`].
pub const STEPS_TAB: usize = 2;
/// The conversation's shell, shared with the agent.
pub const TERMINAL_TAB: usize = 3;
/// The agent's browser in this conversation, watched in the pane.
pub const BROWSER_TAB: usize = 4;
/// The conversation's participants: each coding agent session in it.
pub const AGENTS_TAB: usize = 5;

/// The details tabs a conversation shows, as `(index, label)`: Changes and
/// Files only for code, Steps only beside the page (a `drawer`, the details
/// of a window with no room for them there, leaves them under each reply),
/// Agents once a coding agent worked in it, Terminal and Browser always.
pub fn detail_tabs(coding: bool, drawer: bool, agents: bool) -> Vec<(usize, &'static str)> {
    // The work's tabs first (what changed, the files, who did it), then
    // the turn's steps and the shared terminal and browser.
    const ORDER: [usize; 6] = [
        CHANGES_TAB,
        FILES_TAB,
        AGENTS_TAB,
        STEPS_TAB,
        TERMINAL_TAB,
        BROWSER_TAB,
    ];
    ORDER
        .iter()
        .map(|&index| (index, DETAIL_TABS[index]))
        .filter(|(index, _)| match *index {
            CHANGES_TAB | FILES_TAB => coding,
            STEPS_TAB => !drawer,
            AGENTS_TAB => agents,
            _ => true,
        })
        .collect()
}

/// Where drafts are kept between runs.
const DRAFT_KEY: &str = "aidaemon.draft.";
const PINS_KEY: &str = "aidaemon.pins";
/// What this device last ran and where, in a new terminal.
const TERMINAL_PROGRAM_KEY: &str = "aidaemon.terminal-program";
const TERMINAL_FOLDER_KEY: &str = "aidaemon.terminal-folder";
/// The projects kept at the top of the sidebar, and the order the owner put
/// the projects in, one id a line.
const PROJECT_PINS_KEY: &str = "aidaemon.project-pins";
const PROJECT_ORDER_KEY: &str = "aidaemon.project-order";
const OPEN_KEY: &str = "aidaemon.open";
/// The project this device last started work on code in.
/// What the sidebar shows.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum SidebarView {
    /// What needs the owner, a few projects and every conversation.
    #[default]
    Home,
    /// Every project.
    Projects,
    /// One project's conversations.
    Project(String),
}

/// Said when the details are asked for in a conversation away from code.
const NO_DETAILS: &str = "Each reply lists the tools it used under it";

const LAST_PROJECT_KEY: &str = "aidaemon.last_project";
/// Whether new Code conversations work in a worktree of their own, as last
/// chosen on this device.
const NEW_WORKTREE_KEY: &str = "aidaemon.new_worktree";
/// Who did the work in this device's last code conversation: `auto`
/// (AIDaemon) or a coding agent's id. A new code conversation starts with
/// it.
const LAST_WORKER_KEY: &str = "aidaemon.last_code_worker";
const ACTIVITY_KEY: &str = "aidaemon.activity";
const AUTOMATIONS_SEEN_KEY: &str = "aidaemon.automations-seen";
const ENTER_QUEUES_KEY: &str = "aidaemon.enter-queues";
/// How long after a send the composer's Stop ignores a press.
const SEND_THEN_STOP_GUARD_MS: u64 = 1_000;
/// The first approval card says how approvals work, once per device.
const APPROVALS_TAUGHT_KEY: &str = "aidaemon.approvals-taught";

/// The draft key of a conversation not started yet.
const NEW: &str = "";

/// Where commands go: the link of this platform.
pub type Outbox = Box<dyn Fn(String, Command)>;

/// A ticketed socket (a live view's frames, a shell's output) as the
/// platform's link opened it: send a message to it, or close it.
pub struct SocketLink {
    pub send: Box<dyn Fn(String)>,
    pub close: Box<dyn Fn()>,
}

/// A live view's frame socket.
pub type MediaLink = SocketLink;

/// The client's reads that pages build from, each a memo: a page rebuilds
/// when its own read changes, not on every frame.
#[derive(Clone, Copy)]
struct Reads {
    connection: Memo<Connection>,
    refreshing: Memo<bool>,
    setup: Memo<Option<SetupState>>,
    setup_busy: Memo<bool>,
    setup_error: Memo<Option<String>>,
    model_connected: Memo<bool>,
    model_setup: Memo<Option<SetupState>>,
    model_setup_busy: Memo<bool>,
    model_setup_error: Memo<Option<String>>,
    model_setup_forbidden: Memo<bool>,
    system: Memo<SystemRead>,
    automations: Memo<AutomationsRead>,
    run_view: Memo<RunRead>,
    run_view_of: Memo<Option<String>>,
    automation_busy: Memo<Option<String>>,
    memories: Memo<MemoryRead>,
    can_manage_memories: Memo<bool>,
    can_triage_memories: Memo<bool>,
    settings: Memo<SettingsRead>,
    settings_busy: Memo<bool>,
    settings_error: Memo<Option<String>>,
    settings_unsupported: Memo<bool>,
    settings_waiting: Memo<usize>,
    can_connect_google_workspace: Memo<bool>,
    can_finish_google_sign_in_from_address: Memo<bool>,
    search: Memo<SearchRead>,
    /// The settings approvals this device answers itself, in order.
    settings_asking_here: Memo<Vec<String>>,
    changes: Memo<ChangesRead>,
    folder: Memo<FolderRead>,
    folders: Memo<FoldersRead>,
    file: Memo<FileRead>,
    draft_files: Memo<Vec<DraftFile>>,
    starting: Memo<bool>,
    projects: Memo<Vec<ProjectSummary>>,
    project_error: Memo<Option<String>>,
    project_missing_folder: Memo<Option<String>>,
    sources: Memo<Vec<Source>>,
    bots: Memo<Vec<Bot>>,
    approvals: Memo<Vec<Approval>>,
    running: Memo<Vec<TaskSummary>>,
    runs: Memo<Vec<RunSummary>>,
    /// [`Reads::runs`] by conversation, oldest first: a row or page reads
    /// its own runs without going through every run on record, and only
    /// when a run changes (not on each streamed word).
    runs_by_session: Memo<BTreeMap<String, Vec<RunSummary>>>,
    notice: Memo<Option<String>>,
    session_ids: Memo<Vec<String>>,
    unread: Memo<BTreeSet<String>>,
    finished: Memo<Option<(String, u64)>>,
    commands: Memo<Vec<SlashCommand>>,
    models: Memo<Read<aidaemon_client_protocol::ModelOptions>>,
    /// Whether a live view is open: the view is built once per opening,
    /// so its zoom and keyboard survive the client's other changes.
    live_open: Memo<bool>,
    /// What each listed conversation's row shows, computed once per change
    /// of the client and equal when no row changed: a streamed word re-runs
    /// this one read, not every row's (500 rows cost 7 ms a word before).
    rows: Memo<BTreeMap<String, RowFacts>>,
}

/// The client, as the screens read it. A read follows every change but a
/// streamed word ([`Touched::Streamed`]); only [`ClientCell::with_streamed`]
/// follows those too. A reply streams a word at a time, and before this
/// every word re-ran every read of the client (each page's, the
/// transcript's rows, the sidebar's): now it re-runs the reply's text.
#[derive(Clone, Copy)]
struct ClientCell {
    /// Never read tracked: what follows the client tracks `rev`.
    value: Signal<Client>,
    /// Bumped by every change but a streamed word.
    rev: Signal<u64>,
    /// Bumped by a streamed word.
    streamed: Signal<u64>,
    /// Bumped by a running turn's status or activity alone (a tool's
    /// output so far).
    turn: Signal<u64>,
}

impl ClientCell {
    fn new() -> Self {
        Self {
            value: signal_with(Client::new(), SignalEquals::Never),
            rev: signal(0),
            streamed: signal(0),
            turn: signal(0),
        }
    }

    /// `f` of the client, following every change but a streamed word.
    fn with<R>(&self, f: impl FnOnce(&Client) -> R) -> R {
        self.rev.with(|_| ());
        self.value.with_untracked(f)
    }

    /// `f` of the client, following streamed words too.
    fn with_streamed<R>(&self, f: impl FnOnce(&Client) -> R) -> R {
        self.streamed.with(|_| ());
        self.with(f)
    }

    /// `f` of the client, following a running turn's status and activity
    /// too ([`Touched::Turn`]).
    fn with_turn<R>(&self, f: impl FnOnce(&Client) -> R) -> R {
        self.turn.with(|_| ());
        self.with(f)
    }

    fn with_untracked<R>(&self, f: impl FnOnce(&Client) -> R) -> R {
        self.value.with_untracked(f)
    }

    /// Changes the client, as `touched` says it does ([`Client::touches`]):
    /// only the readers that follow that change run again.
    fn update(&self, touched: &Touched, f: impl FnOnce(&mut Client)) {
        self.value.update(f);
        match touched {
            Touched::Streamed(_) => self.streamed.update(|r| *r += 1),
            Touched::Turn(_) => self.turn.update(|r| *r += 1),
            Touched::Any => self.rev.update(|r| *r += 1),
        }
    }
}

/// A conversation as its row and header show it.
#[derive(Clone, Debug, PartialEq)]
struct RowFacts {
    title: String,
    place: String,
    source: Source,
    group: bool,
    needs_you: bool,
    running: bool,
    /// A turn of its own runs (not counting tasks).
    turn: bool,
    background: bool,
    archived: bool,
    project: Option<String>,
    /// The coding agent it is set to, by name.
    agent: Option<String>,
    /// That agent's mark (a provider id), when the daemon names one.
    agent_mark: Option<String>,
    /// Who works there, for a Code conversation ([`Client::workers`]).
    workers: Vec<aidaemon_client_core::client::Worker>,
    last_activity: Option<u64>,
}

/// The mark of the coding agent conversation `id` is set to.
fn agent_mark_of(c: &Client, id: &str) -> Option<String> {
    let agent = c
        .state
        .sessions
        .get(id)?
        .summary
        .as_ref()?
        .agent
        .as_deref()?;
    c.models
        .ready()?
        .agents
        .iter()
        .find(|a| a.id == agent)?
        .mark
        .clone()
}

impl RowFacts {
    fn of(c: &Client, id: &str) -> Self {
        Self {
            title: c.title(id),
            place: c.place(id),
            source: c.source(id),
            group: c.is_group(id),
            needs_you: c.needs_you(id),
            running: c.is_running(id),
            turn: c.state.sessions.get(id).is_some_and(|v| v.live.is_some()),
            background: c.in_background(id),
            archived: c.is_archived(id),
            project: c.session_project(id),
            agent: c.session_agent(id),
            agent_mark: agent_mark_of(c, id),
            workers: c.workers(id),
            last_activity: c.last_activity(id),
        }
    }
}

impl Reads {
    fn new(client: ClientCell, list_rev: Signal<u64>) -> Self {
        let runs = computed(move || client.with(Client::runs));
        Self {
            connection: computed(move || client.with(|c| c.connection.clone())),
            refreshing: computed(move || client.with(Client::is_refreshing)),
            setup: computed(move || client.with(|c| c.state.setup.clone())),
            setup_busy: computed(move || client.with(Client::setup_busy)),
            setup_error: computed(move || client.with(|c| c.setup_error.clone())),
            model_connected: computed(move || client.with(Client::model_connected)),
            model_setup: computed(move || client.with(|c| c.model_setup().cloned())),
            model_setup_busy: computed(move || client.with(Client::model_setup_busy)),
            model_setup_error: computed(move || {
                client.with(|c| c.model_setup_error().map(str::to_string))
            }),
            model_setup_forbidden: computed(move || client.with(Client::model_setup_forbidden)),
            system: computed(move || client.with(|c| c.system.clone())),
            automations: computed(move || client.with(|c| c.automations.clone())),
            run_view: computed(move || client.with(|c| c.run_view.clone())),
            run_view_of: computed(move || client.with(|c| c.open_run_id().map(str::to_string))),
            automation_busy: computed(move || client.with(|c| c.automation_busy.clone())),
            memories: computed(move || client.with(|c| c.memories.clone())),
            can_manage_memories: computed(move || client.with(Client::can_manage_memories)),
            can_triage_memories: computed(move || client.with(Client::can_triage_memories)),
            settings: computed(move || client.with(|c| c.settings.clone())),
            settings_busy: computed(move || client.with(Client::settings_busy)),
            settings_error: computed(move || client.with(|c| c.settings_error.clone())),
            settings_unsupported: computed(move || client.with(|c| c.settings_unsupported())),
            settings_waiting: computed(move || client.with(|c| c.settings_waiting.len())),
            can_finish_google_sign_in_from_address: computed(move || {
                client.with(Client::can_finish_google_sign_in_from_address)
            }),
            can_connect_google_workspace: computed(move || {
                client.with(Client::can_connect_google_workspace)
            }),
            search: computed(move || client.with(|c| c.search.clone())),
            changes: computed(move || client.with(|c| c.changes.clone())),
            settings_asking_here: computed(move || {
                client.with(|c| {
                    c.settings_waiting
                        .iter()
                        .filter(|(_, other_device)| !**other_device)
                        .map(|(id, _)| id.clone())
                        .collect()
                })
            }),
            folder: computed(move || client.with(|c| c.files_dir.clone())),
            folders: computed(move || client.with(|c| c.folders.clone())),
            file: computed(move || client.with(|c| c.files_file.clone())),
            draft_files: computed(move || client.with(|c| c.draft_files.clone())),
            starting: computed(move || client.with(Client::is_starting)),
            projects: computed(move || client.with(Client::projects)),
            project_error: computed(move || client.with(|c| c.project_error.clone())),
            project_missing_folder: computed(move || {
                client.with(|c| c.project_missing_folder.clone())
            }),
            // Where the conversations came from changes only with the list.
            sources: computed(move || {
                list_rev.get();
                client.with_untracked(Client::sources)
            }),
            bots: computed(move || client.with(Client::bots)),
            approvals: computed(move || client.with(Client::approvals)),
            running: computed(move || client.with(Client::running)),
            runs,
            runs_by_session: computed(move || {
                runs.with(|runs| {
                    let mut by: BTreeMap<String, Vec<RunSummary>> = BTreeMap::new();
                    for run in runs {
                        by.entry(run.session_id.clone())
                            .or_default()
                            .push(run.clone());
                    }
                    by
                })
            }),
            notice: computed(move || client.with(|c| c.state.notice.clone())),
            session_ids: computed(move || {
                list_rev.get();
                client.with_untracked(Client::session_ids)
            }),
            unread: computed(move || client.with(|c| c.unread.clone())),
            finished: computed(move || client.with(|c| c.finished.clone())),
            commands: computed(move || client.with(|c| c.commands.clone())),
            models: computed(move || client.with(|c| c.models.clone())),
            live_open: computed(move || client.with(|c| c.live.is_some())),
            rows: computed(move || {
                list_rev.get();
                client.with_untracked(|c| {
                    c.session_ids()
                        .into_iter()
                        .map(|id| {
                            let facts = RowFacts::of(c, &id);
                            (id, facts)
                        })
                        .collect()
                })
            }),
        }
    }
}

#[derive(Clone, Copy)]
pub struct Store {
    client: ClientCell,
    /// Bumped by every change of the client except a streamed word or
    /// status that changed no conversation's row: what the list reads
    /// track, so a reply streaming does not re-read every row.
    list_rev: Signal<u64>,
    reads: Reads,
    outbox: Stored<Option<Outbox>>,
    selected: Signal<Option<String>>,
    drafts: Signal<BTreeMap<String, String>>,
    /// The connect-a-model step is open as the page's content.
    connect_open: Signal<bool>,
    /// The side panes, which the owner and the agent's view moves open.
    /// Each is true only while its pane is in sight, whatever the window's
    /// room ([`Room`]): beside the page where there is room for it, a
    /// drawer over the page where there is not.
    sidebar: Signal<bool>,
    inspector: Signal<bool>,
    /// Whether the inspector shows on a wide window: what the platform
    /// starts with, restored when a narrow window widens again.
    inspector_default: Stored<bool>,
    /// The open run's view opened the details pane (it was closed): Back
    /// closes the pane again, not only the run.
    run_opened_details: Stored<bool>,
    /// The owner widened the right pane while reading a coding-agent thread.
    run_pane_expanded: Signal<bool>,
    /// A narrow window (a phone): the side panes open full-screen, one at a
    /// time, and picking a conversation closes them.
    compact: Signal<bool>,
    /// The window has room for the details beside the page (a wide one).
    /// With none they are a drawer over it, closed until asked for.
    beside: Signal<bool>,
    /// A view move the agent asked for while the owner was typing: offered,
    /// not taken.
    suggestion: Signal<Option<ViewRequest>>,
    /// The approval a view move brought into view, shown highlighted.
    spotlight: Signal<Option<String>>,
    /// Where each card about unlocking the Mac stands, by approval: a card
    /// is drawn again as others come and go, and must not lose its place.
    unlocks: Signal<BTreeMap<String, UnlockStage>>,
    /// The key this phone made to turn on using the locked Mac.
    unlock_key: Signal<Option<UnlockKey>>,
    /// What the app last told the owner.
    toast: Signal<Option<crate::ui::Note>>,
    /// What notes were about and is over (an approval answered), newest
    /// last: their notes leave.
    withdrawn: Signal<Vec<String>>,
    page: Signal<Page>,
    /// The project whose files the Files page shows.
    files_of: Signal<Option<String>>,
    /// The conversation a file went full screen from, to go back to.
    files_from: Signal<Option<String>>,
    /// The file the next files browser opens with.
    files_start: Signal<Option<(String, String)>>,
    /// The Settings tab the next view move asks for (the agent showing the
    /// paired devices); the Settings page takes it.
    settings_tab: Signal<Option<SettingsTab>>,
    /// The sidebar's search.
    filter: Signal<String>,
    /// Conversations kept at the top of the list (this device's storage).
    pins: Signal<BTreeSet<String>>,
    /// Projects kept at the top of the sidebar (this device's storage).
    project_pins: Signal<BTreeSet<String>>,
    /// The order the owner dragged the projects into (this device's
    /// storage); empty until they do, and the ones made since go after.
    project_order: Signal<Vec<String>>,
    /// Seconds, for elapsed times (advanced by the shell while work runs).
    tick: Signal<u64>,
    activity_mode: Signal<ActivityMode>,
    /// The gateway's HTTP origin, before a file's link; empty in the
    /// browser, where links are on the page's own origin.
    gateway_base: Stored<String>,
    /// The project a new conversation starts in (`None`: no project).
    new_project: Signal<Option<String>>,
    /// Code was chosen for the new conversation while no project exists.
    new_code: Signal<bool>,
    /// Terminal was chosen on the new screen: it starts a terminal, not a
    /// conversation.
    new_terminal: Signal<bool>,
    /// What a new terminal runs (`None`: the shell) and where (`None`:
    /// home), as chosen on the new screen.
    terminal_program: Signal<Option<String>>,
    terminal_folder: Signal<Option<String>>,
    /// The terminal page's terminal: the one it was opened on (`shells`).
    terminal_target: Stored<Option<shells::TerminalTarget>>,
    /// Each opening of the terminal page (a new view each time).
    terminal_view: Signal<u64>,
    /// The terminal the terminal page shows now, once the daemon named it.
    terminal_shown: Signal<Option<String>>,
    /// The folder the app was started in (the terminal's): new
    /// conversations start in the project of that folder.
    here: Stored<Option<String>>,
    /// Projects shown open in the sidebar.
    open_projects: Signal<BTreeSet<String>>,
    /// The New project form, and the project it edits (`None`: a new one).
    project_form: Signal<bool>,
    project_editing: Signal<Option<String>>,
    /// The details pane's open tab (an index of [`DETAIL_TABS`]).
    inspector_tab: Signal<usize>,
    /// A changed file the Changes tab is asked to open (its path), with
    /// the ask's number: each Changes view mounted (the side pane's, a
    /// medium window's drawer) acts on an ask once, so a hidden one cannot
    /// take it from the one on screen.
    change_to_open: Signal<Option<(u64, String)>>,
    /// The sidebar's source filter.
    source: Signal<Source>,
    /// The automation whose edit form is open: the page's timed refresh
    /// waits, so what the owner is typing stays.
    automation_editing: Signal<Option<String>>,
    /// Advanced when the keyboard should go back to the composer.
    composer_focus: Signal<u64>,
    /// Counts messages put back in the composer to change.
    composer_edit: Signal<u64>,
    /// Advanced when the owner starts a new conversation: the keyboard
    /// comes up, on a phone too (they asked to write).
    keyboard_ask: Signal<u64>,
    /// A [`Self::keyboard_ask`] no composer has answered yet: the new
    /// conversation's composer, built after it, raises the keyboard.
    keyboard_wanted: Stored<bool>,
    /// A new conversation was started from a drawer: the page under it
    /// takes no focus until it has gone, so the ask is made again then.
    keyboard_after_drawer: Stored<bool>,
    /// Where a choice in a narrow window's drawer goes, once the drawer
    /// has slid out ([`Self::leave_drawer`]).
    after_drawer: Stored<Option<Box<dyn FnOnce()>>>,
    /// The sidebar lists archived conversations instead of the others.
    show_archived: Signal<bool>,
    /// The conversation that was on screen when it was archived: Undo
    /// opens it again.
    archived_open: Signal<Option<String>>,
    /// While the agent works, Enter queues (sends after) and ⌘↩ tells it
    /// now, instead of the other way round (this device).
    enter_queues: Signal<bool>,
    /// When this device last sent a message: the composer's Stop, which
    /// takes Send's place the moment the box empties, ignores a press just
    /// after it (a second tap of Send stopped the work it had just joined,
    /// live 2026-11-18).
    sent_at: Signal<u64>,
    /// The reply being read aloud (its key), and the reading itself: one at
    /// a time, so starting another stops it.
    speaking: Signal<Option<u64>>,
    reading: Stored<Option<crate::link::Speaking>>,
    /// The conversation whose name is being edited in the sidebar.
    renaming: Signal<Option<String>>,
    /// The conversations whose project is being chosen (one from its
    /// menu, or the ones picked), and whether the project picker shows.
    moving: Signal<Vec<String>>,
    /// The sidebar's selection mode: `Some` while the owner picks
    /// conversations to act on together, holding the ones picked.
    picked: Signal<Option<std::collections::BTreeSet<String>>>,
    /// Where a Shift-click's range starts: the row last picked by itself.
    pick_anchor: Stored<Option<String>>,
    /// The conversations the sidebar's view lists, in the order it shows
    /// them: what Select all takes and a range runs through.
    pick_order: Stored<Vec<String>>,
    /// Conversations deleted whose delete has not gone out yet: they are
    /// out of every list, and Undo on their note brings them back. The
    /// delete goes out when the note's time is up, the app goes to the
    /// background, or another delete comes.
    deleting: Signal<std::collections::BTreeSet<String>>,
    delete_wait: Stored<Option<Spawned<()>>>,
    /// The app's own owner: a wait started from a row outlives the row.
    owner: Owner,
    moving_open: Signal<bool>,
    viewing: Signal<Option<crate::ui::Viewed>>,
    sidebar_view: Signal<SidebarView>,
    /// When the owner last looked at the automations (this device): runs
    /// after it are news.
    automations_seen: Signal<u64>,
    /// The look before this one, while the page is open: what it marks new.
    automations_seen_before: Signal<u64>,
    /// Group conversations the owner chose to post in from here.
    posting: Signal<BTreeSet<String>>,
    /// Starting the daemon on this computer or pairing with one elsewhere,
    /// before any link: what is happening, or why it stopped.
    starting_daemon: Signal<Option<(String, bool)>>,
    /// A pairing link opened on this device (a QR code, a tapped link) that
    /// the pairing screen has not used yet, and when the owner confirmed it.
    pairing_link: Signal<Option<(String, u64)>>,
    /// An e-ink reader's QR link opened in this app, until the e-ink
    /// pairing panel takes it, and when it was opened. Memory only: a link
    /// is offered right after it opens, never replayed later.
    eink_link: Signal<Option<(aidaemon_client_core::eink::PairLink, u64)>>,
    /// The live view's newest picture (beside the client: frames never
    /// enter its state).
    live_frame: Signal<Option<crate::ui::LiveFrame>>,
    /// Where the owner's typing goes on the live view, once the daemon
    /// said: `Some(None)` means nothing takes typing.
    live_focus: Signal<Option<Option<String>>>,
    /// The focused field's place on the live view, as frame fractions.
    live_focus_rect: Signal<Option<[f32; 4]>>,
    /// What typing does where the focus is (`None`: it takes none).
    live_typing: Signal<Option<aidaemon_client_protocol::media::FocusTyping>>,
    /// Characters sent with the last Type, until the next tap.
    live_typed: Signal<Option<usize>>,
    /// The room for the picture the daemon last heard (a touch screen's).
    live_room_sent: Stored<Option<(u32, u32)>>,
    /// The terminal's approval keys: when the card they answer came into
    /// view, and a first press of the key that allows for the session.
    key_arming: Stored<KeyArming>,
    /// The approval answers' arming: when each was first shown where it is
    /// answered, and when the view or transcript last moved (see
    /// [`Store::resolve_clicked`]).
    click_arming: Stored<ClickArming>,
    /// The live view's frame socket, and which opening it belongs to.
    media: Stored<Option<MediaLink>>,
    media_epoch: Stored<u64>,
    /// The terminal attached to a conversation's shell, its socket and the
    /// opening it belongs to (`shells`).
    shell: Stored<Option<shells::Attached>>,
    shell_epoch: Stored<u64>,
    /// A pull to refresh is under way: its indicator shows until the
    /// reads answer (a refresh on the app's return shows none).
    pulled: Signal<bool>,
}

impl Store {
    pub fn new() -> Self {
        let client = ClientCell::new();
        let list_rev = signal(0u64);
        Self {
            client,
            list_rev,
            reads: Reads::new(client, list_rev),
            outbox: stored(None),
            selected: signal(None),
            drafts: signal(BTreeMap::new()),
            sidebar: signal(true),
            inspector: signal(true),
            inspector_default: stored(true),
            run_opened_details: stored(false),
            run_pane_expanded: signal(false),
            compact: signal(false),
            beside: signal(true),
            suggestion: signal(None),
            spotlight: signal(None),
            unlocks: signal(BTreeMap::new()),
            unlock_key: signal(None),
            toast: signal(None),
            withdrawn: signal(Vec::new()),
            page: signal(Page::Conversation),
            connect_open: signal(false),
            files_of: signal(None),
            files_from: signal(None),
            files_start: signal(None),
            settings_tab: signal(None),
            filter: signal(String::new()),
            pins: signal(BTreeSet::new()),
            project_pins: signal(BTreeSet::new()),
            project_order: signal(Vec::new()),
            tick: signal(0),
            activity_mode: signal(ActivityMode::default()),
            gateway_base: stored(String::new()),
            new_project: signal(None),
            new_code: signal(false),
            new_terminal: signal(false),
            terminal_program: signal(
                nsh_core::storage::Storage::get_item(TERMINAL_PROGRAM_KEY)
                    .filter(|p| !p.is_empty()),
            ),
            terminal_folder: signal(
                nsh_core::storage::Storage::get_item(TERMINAL_FOLDER_KEY).filter(|f| !f.is_empty()),
            ),
            terminal_target: stored(None),
            terminal_view: signal(0),
            terminal_shown: signal(None),
            here: stored(None),
            open_projects: signal(BTreeSet::new()),
            project_form: signal(false),
            project_editing: signal(None),
            inspector_tab: signal(STEPS_TAB),
            change_to_open: signal(None),
            source: signal(Source::All),
            automation_editing: signal(None),
            composer_focus: signal(0),
            composer_edit: signal(0),
            keyboard_ask: signal(0),
            keyboard_wanted: stored(false),
            keyboard_after_drawer: stored(false),
            after_drawer: stored(None),
            show_archived: signal(false),
            archived_open: signal(None),
            sent_at: signal(0),
            speaking: signal(None),
            reading: stored(None),
            enter_queues: signal(
                nsh_core::storage::Storage::get_item(ENTER_QUEUES_KEY).as_deref() == Some("1"),
            ),
            renaming: signal(None),
            moving: signal(Vec::new()),
            picked: signal(None),
            pick_anchor: stored(None),
            pick_order: stored(Vec::new()),
            deleting: signal(Default::default()),
            delete_wait: stored(None),
            owner: Owner::current(),
            moving_open: signal(false),
            viewing: signal(None),
            sidebar_view: signal(SidebarView::Home),
            automations_seen: signal(
                nsh_core::storage::Storage::get_item(AUTOMATIONS_SEEN_KEY)
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(0),
            ),
            automations_seen_before: signal(0),
            posting: signal(BTreeSet::new()),
            starting_daemon: signal(None),
            pairing_link: signal(None),
            eink_link: signal(None),
            live_frame: signal(None),
            live_focus: signal(None),
            live_focus_rect: signal(None),
            live_typing: signal(None),
            live_typed: signal(None),
            live_room_sent: stored(None),
            key_arming: stored(KeyArming::default()),
            click_arming: stored(ClickArming::default()),
            media: stored(None),
            media_epoch: stored(0),
            shell: stored(None),
            shell_epoch: stored(0),
            pulled: signal(false),
        }
    }

    // ----- The client --------------------------------------------------------

    /// Read the client (tracked).
    fn read<R>(&self, f: impl FnOnce(&Client) -> R) -> R {
        self.client.with(f)
    }

    /// `f` of a listed conversation's row facts, through the rows read (so a
    /// change elsewhere in the client does not re-run the caller); one not
    /// listed reads the client.
    fn row<R>(&self, id: &str, f: impl FnOnce(&RowFacts) -> R) -> R {
        let mut f = Some(f);
        if let Some(found) = self
            .reads
            .rows
            .with(|rows| rows.get(id).map(|row| (f.take().unwrap())(row)))
        {
            return found;
        }
        let facts = self.read(|c| RowFacts::of(c, id));
        (f.take().unwrap())(&facts)
    }

    /// Change the client, then send what it queued once there is a link.
    fn act<R>(&self, f: impl FnOnce(&mut Client) -> R) -> R {
        self.act_quietly(false, f)
    }

    /// [`Self::act`]; `quiet`: the caller decides whether the list changed.
    fn act_quietly<R>(&self, quiet: bool, f: impl FnOnce(&mut Client) -> R) -> R {
        self.act_as(quiet, &Touched::Any, f)
    }

    /// [`Self::act_quietly`] of a change `touched` says the extent of
    /// ([`ClientCell::update`]).
    fn act_as<R>(&self, quiet: bool, touched: &Touched, f: impl FnOnce(&mut Client) -> R) -> R {
        // The client and the list's revision notify together.
        batch(|| {
            let mut result = None;
            let linked = self.outbox.with(|o| o.is_some());
            let mut outgoing = Vec::new();
            self.client.update(touched, |client| {
                result = Some(f(client));
                if linked {
                    outgoing = client.take_outgoing();
                }
            });
            if !quiet {
                self.list_rev.update(|r| *r += 1);
            }
            self.flush(outgoing);
            result.expect("ran")
        })
    }

    fn flush(&self, outgoing: Vec<(String, Command)>) {
        if outgoing.is_empty() {
            return;
        }
        self.outbox.with(|outbox| {
            if let Some(outbox) = outbox {
                for (id, command) in outgoing {
                    outbox(id, command);
                }
            }
        });
    }

    /// The link is up: commands go to `outbox` from now on.
    pub fn attach(&self, outbox: Outbox) {
        self.outbox.replace(Some(outbox));
        self.act(|_| ());
    }

    /// What only the screen knows, for the client.
    fn context(&self) -> Context {
        let selected = self.selected.get_untracked();
        let page = self.page.get_untracked();
        Context {
            now_ms: now_ms(),
            looking: page == Page::Conversation
                && nsh_core::element::lifecycle() == nsh_core::platform::Lifecycle::Active,
            changes_visible: self.inspector.get_untracked()
                && self.inspector_tab.get_untracked() == CHANGES_TAB
                && page == Page::Conversation,
            settings_open: page == Page::Settings,
            selected,
        }
    }

    // ----- Refresh ------------------------------------------------------------

    /// Pulled to refresh (or asked from the keyboard or palette): read
    /// everything on screen again.
    pub fn pull_refresh(&self) {
        if self.pulled.get_untracked() && self.reads.refreshing.get_untracked() {
            return;
        }
        let cx = self.context();
        let online = self.act(|client| client.refresh_all(&cx));
        if !online {
            self.say("Offline: it refreshes once the daemon is back");
        }
        self.pulled.set(online);
    }

    /// A pull's reads are still out (the indicator spins meanwhile).
    pub fn pull_refreshing(&self) -> bool {
        self.pulled.get() && self.reads.refreshing.get()
    }

    /// The app went out of sight, or came back: back after a while away,
    /// it reads everything again (a phone may have frozen the page).
    pub fn note_lifecycle(&self, lifecycle: nsh_core::platform::Lifecycle) {
        use nsh_core::platform::Lifecycle;
        match lifecycle {
            Lifecycle::Background => {
                // A delete waiting on its Undo goes out now: a page in the
                // background may never get its timer back.
                self.finish_deleting();
                let now = now_ms();
                self.act(|client| client.went_away(now));
            }
            Lifecycle::Active => {
                let cx = self.context();
                self.act(|client| client.came_back(&cx));
            }
            Lifecycle::Inactive => {}
        }
    }

    // ----- What the link reports -----------------------------------------

    /// One update from the link. Its writes (the client, the list's
    /// revision, drafts, effects) notify together, once.
    pub fn update(&self, update: Update) {
        batch(|| self.apply(update));
    }

    /// Updates that arrived together (a burst of streamed words read in one
    /// wake): what they change is drawn once, not once each.
    pub fn update_all(&self, updates: impl IntoIterator<Item = Update>) {
        batch(|| {
            for update in updates {
                self.apply(update);
            }
        });
    }

    fn apply(&self, update: Update) {
        let cx = self.context();
        // A streamed word grows its turn's text, a tool's output its status
        // and activity, and nothing else (the core says so, tested there):
        // only what shows those reads them again.
        let touched = self.client.with_untracked(|c| c.touches(&update));
        if touched != Touched::Any {
            let effects = self.act_as(true, &touched, |client| client.update(update, &cx));
            for effect in effects {
                self.effect(effect);
            }
            return;
        }
        // A run's record, read for its view, sets only that view
        // (`Client::run_view`), never a conversation or the list: an open
        // agent's view reads it again at each step it takes, which read
        // every conversation's row again (500 rows: most of a step's 7 ms).
        if matches!(
            &update,
            Update::Frame(aidaemon_client_protocol::ServerFrame::Ack {
                result: aidaemon_client_protocol::CommandResult::Run { .. },
                ..
            })
        ) {
            let effects = self.act_quietly(true, |client| client.update(update, &cx));
            for effect in effects {
                self.effect(effect);
            }
            return;
        }
        // An ephemeral event about one conversation (what the turn is
        // doing) changes the list only if that conversation's row changed.
        let quiet = match &update {
            Update::Frame(aidaemon_client_protocol::ServerFrame::Event {
                seq: None,
                session_id: Some(id),
                ..
            }) => Some(id.clone()),
            _ => None,
        };
        let row =
            |c: &Client, id: &str| (c.state.order.iter().any(|s| s == id), RowFacts::of(c, id));
        let before = quiet
            .as_ref()
            .map(|id| self.client.with_untracked(|c| row(c, id)));
        let effects = self.act_quietly(before.is_some(), |client| client.update(update, &cx));
        if let (Some(id), Some(before)) = (quiet, before)
            && self.client.with_untracked(|c| row(c, &id)) != before
        {
            self.list_rev.update(|r| *r += 1);
        }
        for effect in effects {
            self.effect(effect);
        }
        // A message the daemon refused for want of a model goes back to its
        // composer (unless the owner has already written another there).
        if let Some(refused) = self.take_refused_draft() {
            let key = refused.session.unwrap_or_else(|| NEW.to_owned());
            if self
                .drafts
                .with_untracked(|d| d.get(&key).is_none_or(|t| t.trim().is_empty()))
            {
                Self::keep_draft(&key, &refused.text);
                self.drafts.update(|d| {
                    d.insert(key, refused.text);
                });
            }
        }
        if self.pulled.get_untracked() && !self.reads.refreshing.get_untracked() {
            self.pulled.set(false);
        }
        self.settle_here();
    }

    fn effect(&self, effect: Effect) {
        match effect {
            Effect::Say(text) => self.say(text),
            // Erased while open (deleted elsewhere, or `/wipe` here): a new
            // conversation instead; the daemon's note says what happened.
            Effect::Gone(session) => {
                if self.selected.get_untracked().as_deref() == Some(session.as_str()) {
                    self.select(None);
                }
            }
            Effect::Started(session) => {
                // The draft was sent: the new conversation starts empty.
                Self::keep_draft(NEW, "");
                self.drafts.update(|d| {
                    d.remove(NEW);
                });
                // It is the open conversation, here after a reload too.
                let _ = nsh_core::storage::Storage::set_item(OPEN_KEY, session.clone());
                self.selected.set(Some(session));
            }
            Effect::OpenGreeting(session) => {
                let _ = nsh_core::storage::Storage::set_item(OPEN_KEY, session.clone());
                self.selected.set(Some(session));
                self.page.set(Page::Conversation);
            }
            Effect::OpenChanges(session) => {
                if self.selected.get_untracked().as_deref() == Some(session.as_str()) {
                    self.inspector_tab.set(CHANGES_TAB);
                }
            }
            Effect::ProjectSaved(project) => {
                self.project_form.set(false);
                if self.project_editing.get_untracked().is_some() {
                    self.project_editing.set(None);
                    self.say(format!("Project {} saved", project.name));
                    return;
                }
                let id = project.id.clone();
                self.open_projects.update(|open| {
                    open.insert(id.clone());
                });
                self.say(format!("Project {} created", project.name));
                // A new project opens on a new conversation in it.
                self.new_in_project(Some(id));
            }
            Effect::View(request) => self.view_request(request),
            Effect::OpenLive { transport, .. } => {
                self.close_media();
                let epoch = self.media_epoch.with(|e| *e) + 1;
                self.media_epoch.replace(epoch);
                let base = self.gateway_base.with(|b| b.clone());
                let url = aidaemon_client_core::surfaces::socket_url(&base, &transport);
                crate::link::open_live(*self, epoch, url, transport.ticket);
            }
            Effect::CloseLive => self.close_media(),
            Effect::OpenShell {
                session_id,
                shell_id,
                transport,
            } => self.connect_shell(&session_id, &shell_id, &transport),
        }
    }

    // ----- Live surfaces -------------------------------------------------

    fn close_media(&self) {
        if let Some(link) = self.media.replace(None) {
            (link.close)();
        }
        self.live_frame.set(None);
        self.live_focus.set(None);
        self.live_focus_rect.set(None);
        self.live_typing.set(None);
        self.live_typed.set(None);
    }

    /// The screens of `session` the owner can watch (tracked).
    pub fn surfaces_in(&self, session: &str) -> Vec<aidaemon_client_protocol::SurfaceInfo> {
        self.read(|c| c.surfaces_of(session))
    }

    pub fn refresh_devices(&self) {
        self.act(Client::refresh_devices);
    }

    /// The paired devices and whether this app may change them (tracked).
    pub fn devices(
        &self,
    ) -> aidaemon_client_core::Read<(Vec<aidaemon_client_protocol::DeviceInfo>, bool)> {
        self.read(|c| c.devices.clone())
    }

    pub fn devices_error(&self) -> Option<String> {
        self.read(|c| c.devices_error.clone())
    }

    pub fn set_device_control(&self, device_id: &str, on: bool) {
        self.act(|c| c.set_device_control(device_id, on));
    }

    /// Pair the e-ink reader showing `code` (as typed).
    pub fn pair_eink_device(&self, code: &str) -> bool {
        self.act(|c| c.pair_eink_device(code))
    }

    /// Where pairing an e-ink reader stands (tracked).
    pub fn eink_pairing(&self) -> aidaemon_client_core::eink::EinkPairing {
        self.read(|c| c.eink_pairing.clone())
    }

    pub fn clear_eink_pairing(&self) {
        self.act(|c| c.clear_eink_pairing());
    }

    /// Pair the VR headset whose screen shows `code` (false, with the
    /// reason in [`Self::headset_pairing`], when it is not one).
    pub fn pair_headset_code(&self, code: &str) -> bool {
        self.act(|c| c.pair_headset(code))
    }

    /// Where pairing a headset by its code stands (tracked).
    pub fn headset_pairing(&self) -> aidaemon_client_core::headset::HeadsetPairing {
        self.read(|c| c.headset_pairing.clone())
    }

    pub fn clear_headset_pairing(&self) {
        self.act(|c| c.clear_headset_pairing());
    }

    /// Set an e-ink reader's access level (a raise is approved first).
    pub fn set_eink_terminal(&self, device_id: &str, allowed: bool) {
        self.act(|c| c.set_eink_terminal(device_id, allowed));
    }

    pub fn set_eink_access(&self, device_id: &str, level: aidaemon_client_protocol::EinkAccess) {
        self.act(|c| c.set_eink_access(device_id, level));
    }

    /// Unpair a device: it loses access at once.
    pub fn revoke_device(&self, device_id: &str) {
        self.act(|c| c.revoke_device(device_id));
    }

    /// This app's own paired device id, as the device list says (tracked).
    pub fn this_device(&self) -> Option<String> {
        self.read(|c| c.this_device.clone())
    }

    /// What the owner should know about the last level change (tracked).
    pub fn eink_access_note(&self) -> Option<String> {
        self.read(|c| c.eink_access_note.clone())
    }

    /// The tab of `session` where a run waits for the owner (tracked).
    pub fn waiting_surface(&self, session: &str) -> Option<aidaemon_client_protocol::SurfaceInfo> {
        self.read(|c| c.waiting_surface(session))
    }

    /// Open the live view of `surface_id`; with `control`, take control.
    pub fn watch_surface(&self, surface_id: &str, control: bool) {
        // A mouse wants a quicker picture than a finger.
        let fps = if crate::ui::touch() { 10 } else { 20 };
        let fit = crate::ui::live_room();
        self.live_room_sent.replace(fit);
        let effects = self.act(|c| c.open_surface_at(surface_id, control, Some(fps), fit));
        for effect in effects {
            self.effect(effect);
        }
    }

    pub fn close_live(&self) {
        let effects = self.act(Client::close_surface);
        for effect in effects {
            self.effect(effect);
        }
    }

    /// Whether a live view is open (tracked).
    pub fn live_open(&self) -> bool {
        self.reads.live_open.get()
    }

    /// The focused field's place on the live view (tracked).
    pub fn live_focus_rect(&self) -> Option<[f32; 4]> {
        self.live_focus_rect.get()
    }

    /// Characters the last Type sent (tracked).
    pub fn live_typed(&self) -> Option<usize> {
        self.live_typed.get()
    }

    /// Where typing goes on the live view, in words (tracked).
    pub fn live_focus(&self) -> Option<Option<String>> {
        self.live_focus.get()
    }

    /// What typing does where the focus is (tracked).
    pub fn live_typing(&self) -> Option<aidaemon_client_protocol::media::FocusTyping> {
        self.live_typing.get()
    }

    pub fn live_frame(&self) -> Signal<Option<crate::ui::LiveFrame>> {
        self.live_frame
    }

    fn live_surface_id(&self) -> Option<String> {
        self.client
            .with_untracked(|c| c.live.as_ref().map(|l| l.surface_id.clone()))
    }

    /// The open view's surface, as the daemon last said (tracked).
    pub fn live_surface(&self) -> Option<aidaemon_client_protocol::SurfaceInfo> {
        self.read(|c| {
            let id = c.live.as_ref()?.surface_id.clone();
            c.surface(&id).cloned()
        })
    }

    /// Why the view could not open or control was refused (tracked).
    pub fn live_error(&self) -> Option<String> {
        self.read(|c| {
            c.live
                .as_ref()
                .and_then(|l| l.error.clone())
                .or_else(|| c.control_error.clone())
        })
    }

    pub fn live_controlling(&self) -> bool {
        self.read(|c| c.live.as_ref().is_some_and(|l| c.controls(&l.surface_id)))
    }

    pub fn live_take(&self) {
        if let Some(id) = self.live_surface_id() {
            self.act(|c| c.take_control(&id));
        }
    }

    pub fn live_give_back(&self) {
        if let Some(id) = self.live_surface_id() {
            self.act(|c| c.release_control(&id));
        }
    }

    /// Answer the take-over card of the open view (Done or Not now), then
    /// close the view.
    pub fn live_finish(&self, done: bool) {
        if let Some(id) = self.live_surface_id() {
            self.act(|c| c.finish_handoff(&id, done));
        }
        self.close_live();
        self.say(if done {
            "Handed back: the agent is carrying on"
        } else {
            "Told the agent not now: it goes on without this step"
        });
    }

    /// Hide the live view (its X). In control of a screen the agent did
    /// not ask for, control goes back first; a handoff keeps waiting, and
    /// says where to pick it up again.
    pub fn hide_live(&self) {
        let waiting = self.live_surface().is_some_and(|s| s.handoff_pending);
        if !waiting && self.live_controlling() {
            self.live_give_back();
        }
        self.close_live();
        if waiting {
            self.say("Still waiting for you: open the live view again from the card");
        }
    }

    fn media_send(&self, text: String) {
        self.media.with(|link| {
            if let Some(link) = link {
                (link.send)(text);
            }
        });
    }

    /// The room for the live picture is now `room` (the phone turned):
    /// the daemon lays the page out again when it changed enough.
    pub fn live_room_changed(&self, room: (u32, u32)) {
        let Some(sent) = self.live_room_sent.get() else {
            return;
        };
        if aidaemon_client_core::surfaces::room_turned(sent, room) {
            self.live_room_sent.replace(Some(room));
            self.media_send(aidaemon_client_core::surfaces::fit(room.0, room.1));
        }
    }

    fn live_input(&self, input: aidaemon_client_protocol::media::SurfaceInput) {
        self.media_send(aidaemon_client_core::surfaces::input(input));
    }

    /// Point the agent at a spot of the open view.
    pub fn live_point(&self, x: f32, y: f32) {
        if let Some(id) = self.live_surface_id() {
            self.act(|c| c.point_at(&id, x, y, None));
            self.say("Pointed the agent at it");
        }
    }

    pub fn live_pointer(&self, action: &'static str, x: f32, y: f32) {
        if action == "down" {
            self.live_typed.set(None);
        }
        self.live_input(aidaemon_client_core::surfaces::pointer(action, x, y));
    }

    /// A mouse press, move or release with its button.
    pub fn live_mouse(&self, action: &'static str, x: f32, y: f32, button: &'static str) {
        if action == "down" {
            self.live_typed.set(None);
        }
        self.live_input(aidaemon_client_core::surfaces::button_pointer(
            action, x, y, button,
        ));
    }

    /// A key straight from this device's keyboard (mouse mode).
    pub fn live_key_event(&self, down: bool, code: &str, key: &str, mods: &[&str]) {
        if !self.live_controlling() {
            return;
        }
        self.live_input(aidaemon_client_core::surfaces::key_event(
            down, code, key, mods,
        ));
    }

    pub fn live_wheel(&self, x: f32, y: f32, dx: f32, dy: f32) {
        self.live_input(aidaemon_client_protocol::media::SurfaceInput::Wheel {
            x: f64::from(x.clamp(0.0, 1.0)),
            y: f64::from(y.clamp(0.0, 1.0)),
            dx: f64::from(dx.clamp(-5000.0, 5000.0)),
            dy: f64::from(dy.clamp(-5000.0, 5000.0)),
        });
    }

    pub fn live_text(&self, text: String) {
        self.live_typed.set(Some(text.chars().count()));
        self.live_input(aidaemon_client_protocol::media::SurfaceInput::Text { text });
    }

    pub fn live_key(&self, code: &str, key: &str) {
        for input in aidaemon_client_core::surfaces::key_press(code, key) {
            self.live_input(input);
        }
    }

    /// The platform opened the frame socket of opening `epoch`.
    pub fn media_attached(&self, epoch: u64, link: MediaLink) {
        if self.media_epoch.with(|e| *e) != epoch {
            (link.close)();
            return;
        }
        if let Some(old) = self.media.replace(Some(link)) {
            (old.close)();
        }
    }

    /// Something came on the frame socket of opening `epoch`.
    pub fn media_event(&self, epoch: u64, event: aidaemon_client_core::surfaces::MediaEvent) {
        use aidaemon_client_core::surfaces::MediaEvent;
        if self.media_epoch.with(|e| *e) != epoch {
            return;
        }
        match event {
            MediaEvent::Frame { seq, w, h, uri } => {
                self.live_frame.set(Some(crate::ui::LiveFrame {
                    seq,
                    uri: uri.into(),
                    w,
                    h,
                }));
            }
            MediaEvent::Closed(why) => {
                self.media.replace(None);
                self.live_frame.set(None);
                if self.client.with_untracked(|c| c.live.is_some()) {
                    self.say(format!("The live view ended: {why}"));
                    self.close_live();
                }
            }
            MediaEvent::Focus {
                words,
                rect,
                typing,
            } => {
                self.live_focus_rect
                    .set(rect.map(|[x, y, w, h]| [x as f32, y as f32, w as f32, h as f32]));
                self.live_typing.set(typing);
                self.live_focus.set(Some(words));
            }
            MediaEvent::Ready | MediaEvent::Controller(_) => {}
        }
    }

    /// The queued commands not in `seen`, oldest first, as their id, type
    /// and JSON; each is added to `seen`.
    pub fn queued_new(
        &self,
        seen: &mut std::collections::HashSet<String>,
    ) -> Vec<(String, String, String)> {
        self.client.with_untracked(|client| {
            client
                .outgoing()
                .iter()
                .filter(|(id, _)| seen.insert(id.clone()))
                .filter_map(|(id, command)| {
                    let json = serde_json::to_value(command).ok()?;
                    let kind = json.get("type")?.as_str()?.to_owned();
                    Some((id.clone(), kind, json.to_string()))
                })
                .collect()
        })
    }

    // ----- First-run setup -------------------------------------------------

    /// Setup still to finish, as the daemon last said.
    pub fn setup(&self) -> Option<SetupState> {
        self.reads.setup.get()
    }

    pub fn setup_step(&self, action: SetupAction) {
        self.act(|c| c.setup_step(action));
    }

    /// A setup step taken from Settings, after first run.
    pub fn setup_step_later(&self, action: SetupAction) {
        self.act(|c| c.setup_step_later(action));
    }

    pub fn setup_busy(&self) -> bool {
        self.reads.setup_busy.get()
    }

    pub fn setup_error(&self) -> Option<String> {
        self.reads.setup_error.get()
    }

    // ----- Connecting a model (protocol 1.68) --------------------------------

    /// Whether a model of AIDaemon's own is connected (an older daemon
    /// always has one).
    pub fn model_connected(&self) -> bool {
        self.reads.model_connected.get()
    }

    /// Whether a message written in `session` (`None`: a new conversation)
    /// needs AIDaemon's model and none is connected.
    pub fn needs_model(&self, session: Option<&str>) -> bool {
        // Read through the memo, so a page redraws when it changes.
        if self.model_connected() {
            return false;
        }
        self.client.with(|c| c.needs_model(session))
    }

    /// With no model connected, a new code conversation on automatic
    /// starts on the first ready coding agent (the daemon's order).
    /// Reads which agents are ready when it does not know yet; the code
    /// screen applies it again as they arrive ([`Self::apply_code_default`]).
    pub fn default_new_code_to_agent(&self) {
        let moved = self.apply_code_default();
        if !moved && !untracked(|| self.model_connected()) {
            self.refresh_models();
        }
    }

    /// [`Self::default_new_code_to_agent`] with what is known now: `true`
    /// when the new conversation moved to an agent.
    pub fn apply_code_default(&self) -> bool {
        self.act(Client::default_new_code_to_agent)
    }

    /// Whether the connect-a-model step is open as the page's content
    /// (only while a model is needed: one connected closes it).
    pub fn connect_open(&self) -> bool {
        self.connect_open.get() && !self.model_connected()
    }

    /// Open (asking what this machine already has) or close the
    /// connect-a-model step.
    pub fn open_connect(&self, open: bool) {
        self.connect_open.set(open);
        if open {
            self.model_setup_step(SetupAction::Detect);
        }
    }

    /// The connect panel's state, as the daemon last answered.
    pub fn model_setup(&self) -> Option<SetupState> {
        self.reads.model_setup.get()
    }

    pub fn model_setup_step(&self, action: SetupAction) {
        self.act(|c| c.model_setup_step(action));
    }

    pub fn model_setup_busy(&self) -> bool {
        self.reads.model_setup_busy.get()
    }

    pub fn model_setup_error(&self) -> Option<String> {
        self.reads.model_setup_error.get()
    }

    /// This device may not connect a model (the daemon said so).
    pub fn model_setup_forbidden(&self) -> bool {
        self.reads.model_setup_forbidden.get()
    }

    /// The text of a message refused for want of a model, once, for its
    /// composer to take back.
    fn take_refused_draft(&self) -> Option<aidaemon_client_core::client::RefusedDraft> {
        self.act_quietly(true, |c| c.take_refused_draft())
    }

    /// No daemon to sign in to: show where the agent should run.
    pub fn needs_daemon(&self) {
        self.act(Client::needs_daemon);
    }

    /// A pairing link opened on this device, for the pairing screen.
    pub fn open_pairing_link(&self, link: String) {
        self.pairing_link.set(Some((link, now_ms())));
    }

    /// The pairing link waiting for the pairing screen, if any (tracked).
    pub fn pairing_link(&self) -> Option<String> {
        self.pairing_link.get().map(|(link, _)| link)
    }

    /// Takes the waiting pairing link, so it is used once. One confirmed
    /// more than [`PAIRING_LINK_KEEPS_MS`] ago is dropped: the owner agreed
    /// to pair then, not whenever the pairing screen comes up later.
    pub fn take_pairing_link(&self) -> Option<String> {
        let link = self.pairing_link.with_untracked(Clone::clone)?;
        self.pairing_link.set(None);
        let (link, at) = link;
        (now_ms().saturating_sub(at) <= PAIRING_LINK_KEEPS_MS).then_some(link)
    }

    /// An e-ink reader's QR link was opened: Settings → Connections offers
    /// to pair it once the app is online (`features::links`).
    pub fn open_eink_link(&self, link: aidaemon_client_core::eink::PairLink) {
        self.eink_link.set(Some((link, now_ms())));
    }

    /// Whether an e-ink link waits for the pairing panel (tracked).
    pub fn eink_link_waiting(&self) -> bool {
        self.eink_link.with(Option::is_some)
    }

    /// Takes the waiting e-ink link, so it is offered once, and only within
    /// [`PAIRING_LINK_KEEPS_MS`] of opening it.
    pub fn take_eink_link(&self) -> Option<aidaemon_client_core::eink::PairLink> {
        let (link, at) = self.eink_link.with_untracked(Clone::clone)?;
        self.eink_link.set(None);
        (now_ms().saturating_sub(at) <= PAIRING_LINK_KEEPS_MS).then_some(link)
    }

    /// Whether this app should offer to pair again now: refused, or not
    /// reached for long (`Connection::may_pair_again`). Reruns each second
    /// while down, like [`Self::felt`].
    pub fn may_pair_again(&self) -> bool {
        let connection = self.connection();
        if connection.is_offline() {
            self.tick();
        }
        connection.may_pair_again(now_ms())
    }

    /// Starting a daemon here or pairing with one: `(what, failed)`.
    pub fn starting_daemon(&self) -> Option<(String, bool)> {
        self.starting_daemon.get()
    }

    pub fn set_starting_daemon(&self, status: Option<(String, bool)>) {
        self.starting_daemon.set(status);
    }

    /// Prompts the daemon offered under the last reply of `session`.
    /// `session` shows nothing yet because its history has not come.
    pub fn history_pending(&self, session: &str) -> bool {
        self.read(|c| {
            c.state
                .sessions
                .get(session)
                .is_none_or(|v| !v.history_read && v.lines.is_empty() && v.live.is_none())
        })
    }

    pub fn suggestions(&self, session: &str) -> Vec<String> {
        self.read(|c| {
            c.state
                .sessions
                .get(session)
                .map(|v| v.suggestions.clone())
                .unwrap_or_default()
        })
    }

    /// Features the agent asked for in `session`.
    pub fn feature_requests(&self, session: &str) -> Vec<(Feature, String)> {
        self.read(|c| {
            c.state
                .feature_requests
                .iter()
                .filter(|r| r.session_id == session)
                .map(|r| (r.feature, r.reason.clone()))
                .collect()
        })
    }

    /// Turn `feature` on (saved, then a restart puts it in effect).
    pub fn enable_feature(&self, feature: Feature) {
        let key = match feature {
            Feature::Browser => "browser.enabled",
            Feature::ComputerUse => "computer_use.enabled",
            // Voice needs a local model set up: the agent does that.
            Feature::Voice | Feature::Unknown => {
                self.dismiss_feature(feature);
                return;
            }
        };
        self.act(|c| {
            c.change_settings(SettingsChange::Set {
                key: key.into(),
                value: Some("true".into()),
            });
            c.change_settings(SettingsChange::Apply {
                how: aidaemon_client_protocol::ApplyHow::Restart,
            });
            c.state.settle_feature(feature);
        });
    }

    pub fn dismiss_feature(&self, feature: Feature) {
        self.act(|c| c.state.settle_feature(feature));
    }

    /// Whether this device has yet to be told how approvals work.
    pub fn teach_approvals(&self) -> bool {
        nsh_core::storage::Storage::get_item(APPROVALS_TAUGHT_KEY).is_none()
    }

    pub fn approvals_taught(&self) {
        let _ = nsh_core::storage::Storage::set_item(APPROVALS_TAUGHT_KEY, "1");
    }

    // ----- This device's storage ------------------------------------------

    /// Put back what this device had: drafts, pins and the open conversation.
    pub fn restore(&self) {
        self.restore_drafts();
        let pins: BTreeSet<String> = nsh_core::storage::Storage::get_item(PINS_KEY)
            .unwrap_or_default()
            .lines()
            .filter(|l| !l.is_empty())
            .map(str::to_owned)
            .collect();
        self.pins.set(pins);
        self.project_pins
            .set(stored_lines(PROJECT_PINS_KEY).into_iter().collect());
        self.project_order.set(stored_lines(PROJECT_ORDER_KEY));
        if let Some(mode) = nsh_core::storage::Storage::get_item(ACTIVITY_KEY) {
            self.activity_mode.set(ActivityMode::from_key(&mode));
        }
        // Started in a folder (a terminal), the app starts on a new
        // conversation there, as a command-line tool would.
        if self.here.with(|h| h.is_some()) {
            return;
        }
        if let Some(open) =
            nsh_core::storage::Storage::get_item(OPEN_KEY).filter(|id| !id.is_empty())
        {
            // Its history loads once the link is up (Connected asks for it).
            self.selected.set(Some(open));
        }
    }

    pub fn is_pinned(&self, id: &str) -> bool {
        self.pins.with(|p| p.contains(id))
    }

    pub fn toggle_pin(&self, id: &str) {
        self.pins.update(|p| {
            if !p.remove(id) {
                p.insert(id.to_owned());
            }
            let text = p.iter().cloned().collect::<Vec<_>>().join("\n");
            let _ = nsh_core::storage::Storage::set_item(PINS_KEY, text);
        });
    }

    /// The selected conversation as Markdown, for Copy conversation.
    pub fn transcript_markdown(&self) -> Option<String> {
        let id = self.selected.get_untracked()?;
        let title = self.title(&id);
        let mut out = format!("# {title}\n");
        for line in self.lines(&id) {
            let (who, text, at) = match line {
                Line::User { text, at_ms, .. } => ("You", text, at_ms),
                Line::Assistant { text, at_ms, .. } => ("AIDaemon", text, at_ms),
                Line::Note { text, .. } => ("Note", text, 0),
                Line::FromConversation { text, from, .. } => {
                    out.push_str(&format!("\n**From {}:**\n\n{text}\n", from.label));
                    continue;
                }
                Line::ToConversation { text, to, .. } => {
                    out.push_str(&format!("\n**Sent to {}:**\n\n{text}\n", to.label));
                    continue;
                }
                Line::LeadChange { change, .. } => {
                    out.push_str(&format!(
                        "\n_{} leads from here; {} before_\n",
                        change.to, change.from
                    ));
                    continue;
                }
                Line::Activity { tools, .. } => {
                    out.push_str(&format!("\n_Used: {}_\n", tools.join(", ")));
                    continue;
                }
            };
            let when = if at > 0 {
                format!(
                    " · {} {}",
                    crate::ui::time::day_label(at, now_ms()),
                    crate::ui::time::clock(at)
                )
            } else {
                String::new()
            };
            out.push_str(&format!("\n**{who}**{when}\n\n{}\n", text.trim()));
        }
        Some(out)
    }

    /// Drafts left from the last run (this device's storage).
    fn restore_drafts(&self) {
        let mut drafts = BTreeMap::new();
        for key in nsh_core::storage::Storage::get_all_keys() {
            if let Some(session) = key.strip_prefix(DRAFT_KEY)
                && let Some(text) = nsh_core::storage::Storage::get_item(&key)
                && !text.trim().is_empty()
            {
                drafts.insert(session.to_owned(), text);
            }
        }
        if !drafts.is_empty() {
            self.drafts.update(|d| d.extend(drafts));
        }
    }

    fn keep_draft(key: &str, text: &str) {
        let key = format!("{DRAFT_KEY}{key}");
        if text.trim().is_empty() {
            nsh_core::storage::Storage::remove_item(&key);
        } else {
            let _ = nsh_core::storage::Storage::set_item(key, text);
        }
    }

    // ----- Pages -----------------------------------------------------------

    pub fn page(&self) -> Page {
        self.page.get()
    }

    fn open_page(&self, page: Page) {
        crate::ui::motion::next_layout();
        self.close_panes();
        self.page.set(page);
    }

    /// A project's files as a page of their own, from its sidebar page.
    pub fn open_project_files(&self, project: &str) {
        self.files_from.set(None);
        self.files_start.set(None);
        self.files_of.set(Some(project.to_owned()));
        self.open_page(Page::Files);
    }

    /// Whether the Files page shows this project's files.
    pub fn showing_files_of(&self, project: &str) -> bool {
        self.page.get() == Page::Files && self.files_of.get().as_deref() == Some(project)
    }

    pub fn open_system(&self) {
        self.open_page(Page::System);
        self.refresh_system();
    }

    pub fn refresh_system(&self) {
        self.act(Client::refresh_system);
    }

    pub fn system(&self) -> SystemRead {
        self.reads.system.get()
    }

    /// Tokens used today, when the System read has them.
    pub fn today_tokens(&self) -> Option<u64> {
        // Usage days are UTC dates.
        let today = crate::ui::time::utc_date(now_ms());
        self.read(|c| c.tokens_on(&today))
    }

    pub fn open_automations(&self) {
        self.open_page(Page::Automations);
        // What came since the last look shows as new while the page is
        // open; from now on it is seen.
        let now = now_ms();
        self.automations_seen_before
            .set(self.automations_seen.get_untracked());
        self.automations_seen.set(now);
        let _ = nsh_core::storage::Storage::set_item(AUTOMATIONS_SEEN_KEY, now.to_string());
        self.refresh_automations();
    }

    /// Runs with something to read since the owner last looked.
    pub fn automation_news(&self) -> usize {
        let seen = self.automations_seen.get();
        self.reads.automations.with(|_| ());
        self.client.with_untracked(|c| c.automation_news(seen))
    }

    /// Whether `run` is new to the owner on the page open now.
    pub fn run_is_new(&self, run: &aidaemon_client_protocol::AutomationRun) -> bool {
        aidaemon_client_core::client::run_is_news(run, self.automations_seen_before.get())
    }

    pub fn refresh_automations(&self) {
        self.act(Client::refresh_automations);
    }

    // ----- A conversation's model -------------------------------------------

    /// The providers and models a conversation can answer with.
    pub fn model_options(&self) -> Read<aidaemon_client_protocol::ModelOptions> {
        self.reads.models.get()
    }

    pub fn refresh_models(&self) {
        self.act(Client::refresh_models);
    }

    /// Read what `session` answers with, once.
    pub fn load_session_model(&self, session: &str) {
        self.act(|c| c.load_session_model(session));
    }

    pub fn can_pick_model(&self, session: Option<&str>) -> bool {
        self.read(|c| c.can_pick_model(session))
    }

    /// The model and effort `session` (`None`: a new conversation) answers
    /// with.
    pub fn model_of(
        &self,
        session: Option<&str>,
    ) -> (
        aidaemon_client_protocol::ModelChoice,
        aidaemon_client_protocol::Effort,
    ) {
        self.read(|c| c.model_of(session))
    }

    /// The efforts `model` takes besides automatic.
    pub fn efforts_of(
        &self,
        model: &aidaemon_client_protocol::ModelChoice,
    ) -> Vec<aidaemon_client_protocol::Effort> {
        self.read(|c| c.efforts_of(model))
    }

    pub fn set_session_model(
        &self,
        session: Option<&str>,
        model: Option<aidaemon_client_protocol::ModelChoice>,
        effort: Option<aidaemon_client_protocol::Effort>,
    ) {
        self.act(|c| c.set_session_model(session, model, effort));
    }

    /// The composer's sticky recipient for `session`.
    pub fn composer_target(&self, session: &str) -> aidaemon_client_core::ComposerTarget {
        self.read(|c| c.composer_target(session))
    }

    /// Set the composer's sticky recipient for `session`.
    pub fn set_composer_target(&self, session: &str, target: aidaemon_client_core::ComposerTarget) {
        self.act(|c| c.set_composer_target(session, target));
    }

    /// How the composer displays its current recipient and what sending will do.
    pub fn composer_target_view(
        &self,
        session: Option<&str>,
        is_code: bool,
    ) -> aidaemon_client_core::ComposerTargetView {
        self.read(|c| c.composer_target_view(session, is_code))
    }

    /// Point the main composer at the coding-agent session `thread` of
    /// `session` (e.g. from an agent card's "Reply" action) and focus it.
    pub fn reply_to_agent(&self, session: &str, thread: &str) {
        self.set_composer_target(
            session,
            aidaemon_client_core::ComposerTarget::Session {
                thread: thread.to_owned(),
            },
        );
        self.focus_composer();
        self.composer_edit.update(|n| *n += 1);
    }

    /// Remember who does the work in code conversations on this device
    /// (the owner's pick in a code conversation's picker).
    pub fn remember_code_worker(&self, model: &aidaemon_client_protocol::ModelChoice) {
        let value = match model {
            aidaemon_client_protocol::ModelChoice::Agent { agent } => agent.clone(),
            _ => "auto".to_owned(),
        };
        let _ = nsh_core::storage::Storage::set_item(LAST_WORKER_KEY, value);
    }

    /// The coding agent this device last picked in a code conversation,
    /// when it is still ready on the daemon's computer; `None`: AIDaemon.
    pub fn last_code_agent(&self) -> Option<String> {
        let last = nsh_core::storage::Storage::get_item(LAST_WORKER_KEY)?;
        match self.model_options() {
            Read::Ready(options) => options
                .agents
                .iter()
                .any(|agent| agent.id == last)
                .then_some(last),
            _ => None,
        }
    }

    pub fn automations(&self) -> AutomationsRead {
        self.reads.automations.get()
    }

    /// The automation a change was sent for and not answered yet.
    pub fn automation_busy(&self) -> Option<String> {
        self.reads.automation_busy.get()
    }

    pub fn change_automation(&self, id: &str, change: aidaemon_client_protocol::AutomationChange) {
        self.act(|c| c.change_automation(id, change));
    }

    pub fn edit_automation(
        &self,
        id: &str,
        name: Option<String>,
        when: Option<String>,
        instructions: Option<String>,
        notify: Option<aidaemon_client_protocol::AutomationNotify>,
    ) {
        if self.act(|c| c.edit_automation(id, name, when, instructions, notify)) {
            self.automation_editing.set(None);
        }
    }

    pub fn automation_editing(&self) -> Option<String> {
        self.automation_editing.get()
    }

    /// Open (`Some`) or close the edit form of one automation.
    pub fn set_automation_editing(&self, id: Option<String>) {
        self.automation_editing.set(id);
    }

    /// Change an automation by asking: a new conversation, started.
    pub fn change_automation_in_chat(&self, title: &str) {
        self.select(None);
        self.set_draft(format!("Change my automation \"{title}\": "));
    }

    pub fn open_memory(&self) {
        self.open_page(Page::Memory);
        self.refresh_memories();
    }

    pub fn refresh_memories(&self) {
        self.act(Client::refresh_memories);
    }

    pub fn memories(&self) -> MemoryRead {
        self.reads.memories.get()
    }

    pub fn forget_memory(&self, id: &str) {
        self.act(|c| c.forget_memory(id));
    }

    pub fn edit_memory(&self, id: &str, value: &str) {
        self.act(|c| c.edit_memory(id, value));
    }

    pub fn archive_memory(&self, id: &str) {
        self.act(|c| c.archive_memory(id));
    }

    pub fn restore_memory(&self, id: &str) {
        self.act(|c| c.restore_memory(id));
    }

    pub fn merge_memory(&self, fold_id: &str, keep_id: &str) {
        self.act(|c| c.merge_memory(fold_id, keep_id));
    }

    pub fn dismiss_memory_overlap(&self, memory_id: &str, other_id: &str) {
        self.act(|c| c.dismiss_memory_overlap(memory_id, other_id));
    }

    pub fn confirm_memory(&self, id: &str) {
        self.act(|c| c.confirm_memory(id));
    }

    pub fn open_settings(&self) {
        self.open_page(Page::Settings);
        self.refresh_settings();
    }

    /// Open Settings on `tab`, even when Settings is open already.
    pub fn open_settings_tab(&self, tab: SettingsTab) {
        self.settings_tab.set(Some(tab));
        if self.page.get_untracked() != Page::Settings {
            self.open_settings();
        }
    }

    /// The tab a view move asked Settings for, once (tracked, so an open
    /// Settings page follows it).
    pub fn take_settings_tab(&self) -> Option<SettingsTab> {
        let tab = self.settings_tab.get()?;
        // Clearing reruns the caller's effect once, which then finds None.
        self.settings_tab.set(None);
        Some(tab)
    }

    pub fn refresh_settings(&self) {
        self.act(Client::refresh_settings);
    }

    pub fn settings(&self) -> SettingsRead {
        self.reads.settings.get()
    }

    pub fn change_settings(&self, change: SettingsChange) {
        self.act(|c| c.change_settings(change));
    }

    /// Set a coding agent's permission mode; full access asks first.
    pub fn set_agent_mode(&self, agent: String, mode: AgentMode) {
        self.act(|c| c.set_agent_mode(&agent, mode));
    }

    /// Set AIDaemon's permission level.
    pub fn set_permission_level(&self, level: aidaemon_client_protocol::PermissionLevel) {
        self.act(|c| c.set_permission_level(level));
    }

    /// Have coding agent `agent` follow AIDaemon's permission level.
    pub fn set_agent_same(&self, agent: String) {
        self.act(|c| c.set_agent_same(&agent));
    }

    /// Set the model coding agent `agent` works with (`None`: its own).
    pub fn set_agent_model(&self, agent: String, model: Option<String>) {
        self.act(|c| c.set_agent_model(&agent, model));
    }

    /// Set the thinking level coding agent `agent` works at (`None`: its
    /// model's own default).
    pub fn set_agent_effort(&self, agent: String, effort: Option<String>) {
        self.act(|c| c.set_agent_effort(&agent, effort));
    }

    pub fn set_agent_sign_in(
        &self,
        agent: String,
        sign_in: aidaemon_client_protocol::AgentSignIn,
        key: Option<String>,
    ) {
        self.act(|c| c.set_agent_sign_in(&agent, sign_in, key));
    }

    /// Ask every coding agent again whether it can do work now.
    pub fn check_agents(&self) {
        self.act(|c| c.check_agents());
    }

    /// Check for a newer version of the daemon now.
    pub fn check_for_update(&self) {
        self.act(|c| c.check_for_update());
    }

    /// Install the newer version the daemon found; it asks first.
    pub fn install_update(&self) {
        self.act(|c| c.install_update());
    }

    /// Whether the connected daemon supports in-app Google Workspace connect,
    /// cancel and disconnect from Settings (protocol 1.86).
    pub fn can_connect_google_workspace(&self) -> bool {
        self.reads.can_connect_google_workspace.get()
    }

    /// Whether the daemon finishes a waiting Google sign-in from the address
    /// its browser ended on, pasted here.
    pub fn can_finish_google_sign_in_from_address(&self) -> bool {
        self.reads.can_finish_google_sign_in_from_address.get()
    }

    /// Finish the waiting Google sign-in with the pasted address.
    pub fn finish_google_workspace_sign_in(&self, address: String) {
        self.act(|c| c.finish_google_workspace_sign_in(&address));
    }

    /// Save Google Workspace Personal Mode OAuth client credentials (when
    /// supplied), start browser sign-in, and enable the 9 Workspace remote MCP
    /// servers once sign-in finishes.
    pub fn connect_google_workspace(
        &self,
        profile: String,
        scopes: Vec<String>,
        client_id: Option<String>,
        client_secret: Option<String>,
    ) {
        self.act(|c| c.connect_google_workspace(&profile, scopes, client_id, client_secret));
    }

    /// Cancel an in-progress Google Workspace sign-in.
    pub fn cancel_google_workspace_sign_in(&self) {
        self.act(Client::cancel_google_workspace_sign_in);
    }

    /// Disconnect a Google Workspace profile, purge its derived memory and
    /// remove its Workspace MCP servers.
    pub fn disconnect_google_workspace(&self, profile: String) {
        self.act(|c| c.disconnect_google_workspace(&profile));
    }

    pub fn settings_busy(&self) -> bool {
        self.reads.settings_busy.get()
    }

    /// The daemon is too old to answer a settings read.
    pub fn settings_unsupported(&self) -> bool {
        self.reads.settings_unsupported.get()
    }

    pub fn settings_error(&self) -> Option<String> {
        self.reads.settings_error.get()
    }

    pub fn dismiss_settings_error(&self) {
        self.act(|c| c.settings_error = None);
    }

    /// Settings changes waiting for an approval.
    pub fn settings_waiting(&self) -> usize {
        self.reads.settings_waiting.get()
    }

    /// The waiting settings approvals this device may answer itself (the
    /// daemon asks no other device for them): Settings asks them in place.
    pub fn settings_asking_here(&self) -> Vec<Approval> {
        let ids = self.reads.settings_asking_here.get();
        self.approvals()
            .into_iter()
            .filter(|a| ids.contains(&a.id))
            .collect()
    }

    // ----- Projects ----------------------------------------------------------

    pub fn projects(&self) -> Vec<ProjectSummary> {
        self.reads.projects.get()
    }

    /// The projects, the ones with the latest conversations first, then the
    /// rest by name.
    pub fn recent_projects(&self) -> Vec<String> {
        let mut projects = self.projects();
        projects.sort_by_key(|p| p.name.to_lowercase());
        let mut ids: Vec<String> = Vec::new();
        for session in self.session_ids() {
            if let Some(project) = self.session_project(&session)
                && !ids.contains(&project)
                && projects.iter().any(|p| p.id == project)
            {
                ids.push(project);
            }
        }
        for project in projects {
            if !ids.contains(&project.id) {
                ids.push(project.id);
            }
        }
        ids
    }

    /// Every project as the owner sorted them: the pinned first, each part
    /// in the order they dragged it into, the ones never placed by when
    /// they were used last.
    pub fn sorted_projects(&self) -> Vec<String> {
        let recent = self.recent_projects();
        let mut ids: Vec<String> = self.project_order.with(|order| {
            order
                .iter()
                .filter(|id| recent.contains(id))
                .cloned()
                .collect()
        });
        for id in recent {
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
        let (mut pinned, rest): (Vec<_>, Vec<_>) =
            ids.into_iter().partition(|id| self.is_project_pinned(id));
        pinned.extend(rest);
        pinned
    }

    /// Home's projects: the first `room` of [`Self::sorted_projects`], or
    /// every pinned one when more are pinned.
    pub fn home_projects(&self, room: usize) -> Vec<String> {
        let ids = self.sorted_projects();
        let pinned = ids.iter().filter(|id| self.is_project_pinned(id)).count();
        ids.into_iter().take(room.max(pinned)).collect()
    }

    pub fn is_project_pinned(&self, id: &str) -> bool {
        self.project_pins.with(|p| p.contains(id))
    }

    /// Keep a project at the top of the sidebar, or stop.
    pub fn toggle_project_pin(&self, id: &str) {
        self.project_pins.update(|p| {
            if !p.remove(id) {
                p.insert(id.to_owned());
            }
            store_lines(PROJECT_PINS_KEY, p.iter());
        });
    }

    /// Where `id` may go in [`Self::sorted_projects`]: among the pinned if
    /// it is pinned, after them if not.
    fn project_place(&self, id: &str) -> Option<(usize, usize, usize, Vec<String>)> {
        let ids = untracked(|| self.sorted_projects());
        let at = ids.iter().position(|p| p == id)?;
        let pinned = ids
            .iter()
            .filter(|p| untracked(|| self.is_project_pinned(p)))
            .count();
        let (low, high) = if at < pinned {
            (0, pinned - 1)
        } else {
            (pinned, ids.len() - 1)
        };
        Some((at, low, high, ids))
    }

    /// Whether `id` can go `by` places (up: negative) and stay in its part.
    pub fn can_move_project(&self, id: &str, by: isize) -> bool {
        self.project_place(id).is_some_and(|(at, low, high, _)| {
            let to = at as isize + by;
            to >= low as isize && to <= high as isize
        })
    }

    /// Move project `id` to place `to` in [`Self::sorted_projects`], kept
    /// among the pinned or the rest, whichever it is in.
    pub fn move_project(&self, id: &str, to: usize) {
        let Some((at, low, high, mut ids)) = self.project_place(id) else {
            return;
        };
        let to = to.clamp(low, high);
        if to == at {
            return;
        }
        let moved = ids.remove(at);
        ids.insert(to, moved);
        store_lines(PROJECT_ORDER_KEY, ids.iter());
        self.project_order.set(ids);
    }

    /// Move project `id` `by` places (up: negative).
    pub fn move_project_by(&self, id: &str, by: isize) {
        if let Some((at, ..)) = self.project_place(id) {
            self.move_project(id, (at as isize + by).max(0) as usize);
        }
    }

    /// Delete a project: its conversations go to no project, its folder
    /// stays. The daemon says when it is done.
    pub fn delete_project(&self, id: &str) {
        if self.sidebar_view.get_untracked() == SidebarView::Project(id.to_owned()) {
            self.show_sidebar_view(SidebarView::Home);
        }
        self.project_pins.update(|p| {
            if p.remove(id) {
                store_lines(PROJECT_PINS_KEY, p.iter());
            }
        });
        self.project_order.update(|o| {
            if let Some(at) = o.iter().position(|p| p == id) {
                o.remove(at);
                store_lines(PROJECT_ORDER_KEY, o.iter());
            }
        });
        self.act(|c| c.delete_project(id));
    }

    pub fn project(&self, id: &str) -> Option<ProjectSummary> {
        self.read(|c| c.state.projects.get(id).cloned())
    }

    pub fn session_project(&self, session: &str) -> Option<String> {
        self.row(session, |r| r.project.clone())
    }

    /// The name of the coding agent `session` is set to; `None`: AIDaemon
    /// answers it.
    pub fn session_agent(&self, session: &str) -> Option<String> {
        self.row(session, |r| r.agent.clone())
    }

    /// Who works in Code conversation `session`, by mark and name: first the
    /// one its messages go to (the coding agent it is set to, else AIDaemon
    /// in its folder), then each other agent that worked there. Empty: a
    /// chat, which names none.
    pub fn session_workers(&self, session: &str) -> Vec<(crate::ui::Glyph, String)> {
        self.row(session, |r| {
            r.workers
                .iter()
                .map(|w| {
                    let glyph = if w.aidaemon {
                        crate::ui::Glyph::Aidaemon
                    } else {
                        crate::ui::agent_glyph(w.mark.as_deref())
                    };
                    (glyph, w.name.clone())
                })
                .collect()
        })
    }

    /// Read the coding agents (their marks) once, when nothing has yet.
    pub fn want_agent_marks(&self) {
        if matches!(
            untracked(|| self.model_options()),
            aidaemon_client_core::client::Read::NotYet
        ) {
            self.refresh_models();
        }
    }

    /// The mark of the coding agent whose id is `agent` (a team member's
    /// [`TeamMember::agent`](aidaemon_client_protocol::TeamMember::agent)).
    pub fn agent_glyph_of(&self, agent: &str) -> crate::ui::Glyph {
        let mark = match self.model_options() {
            Read::Ready(options) => options
                .agents
                .iter()
                .find(|a| a.id == agent)
                .and_then(|a| a.mark.clone()),
            _ => None,
        };
        crate::ui::agent_glyph(mark.as_deref())
    }

    /// The mark of the coding agent whose id is `agent`, when it tells it
    /// apart: `None` for the generic agent mark, which tells no one apart
    /// (its name does).
    pub fn agent_mark_of(&self, agent: &str) -> Option<crate::ui::Glyph> {
        Some(self.agent_glyph_of(agent)).filter(|glyph| *glyph != crate::ui::Glyph::Agent)
    }

    /// The project of what is on screen: the selected conversation's, or
    /// the one a new conversation will start in.
    pub fn current_project(&self) -> Option<String> {
        match self.selected.get() {
            Some(id) => self.session_project(&id),
            None => self.new_project.get(),
        }
    }

    /// The app was started in `folder`: new conversations start in its
    /// project.
    pub fn set_here(&self, folder: String) {
        self.here.replace(Some(folder));
    }

    /// The project whose folder holds the folder the app was started in.
    pub fn here_project(&self) -> Option<String> {
        let here = self.here.with(|h| h.clone())?;
        self.client.with_untracked(|c| c.project_of_folder(&here))
    }

    /// Once the projects are known, a new conversation on screen starts in
    /// the project of the folder the app was started in.
    fn settle_here(&self) {
        if self.selected.get_untracked().is_none()
            && self.new_project.get_untracked().is_none()
            && let Some(project) = self.here_project()
        {
            self.new_project.set(Some(project));
        }
    }

    /// Start a new conversation in `project` (`None`: in no project).
    pub fn new_in_project(&self, project: Option<String>) {
        self.with_keyboard(|| {
            self.select(None);
            if let Some(id) = &project {
                let _ = nsh_core::storage::Storage::set_item(LAST_PROJECT_KEY, id.clone());
            }
            self.new_project.set(project);
        });
    }

    /// The owner starts a new conversation with `start`: its composer
    /// takes the keyboard on every device, a phone's included. Asked
    /// before `start`, so a composer it builds answers as it is built;
    /// told after, so one already on screen answers then (and the one
    /// going away, built for another conversation, does not).
    pub fn with_keyboard(&self, start: impl FnOnce()) {
        let drawer = self.compact.get_untracked()
            && (self.sidebar.get_untracked() || self.inspector.get_untracked());
        self.keyboard_wanted.replace(true);
        start();
        self.keyboard_ask.update(|n| *n += 1);
        self.keyboard_after_drawer.replace(drawer);
    }

    /// A choice in a narrow window's drawer that leaves it (a
    /// conversation, a new one, another page): the drawer slides out
    /// first and the page changes once it has gone, so building the page
    /// does not stall the slide. Anywhere else it goes at once.
    pub fn leave_drawer(&self, go: impl FnOnce() + 'static) {
        if self.compact.get_untracked() && self.sidebar.get_untracked() {
            self.after_drawer.replace(Some(Box::new(go)));
            self.close_panes();
        } else {
            go();
        }
    }

    /// A drawer (a narrow window's pane) has gone: the choice made in it
    /// ([`Self::leave_drawer`]) goes on, and a new conversation started
    /// from it asks for the keyboard again, now that the page under it
    /// takes the focus. Two frames on: the first shows the drawer gone,
    /// so building the page never holds its last sliver on screen.
    pub fn drawer_gone(&self) {
        let go = self.after_drawer.replace(None);
        let keyboard = self.keyboard_after_drawer.replace(false);
        if go.is_none() && !keyboard {
            return;
        }
        let store = *self;
        request_animation_frame(move |_| {
            request_animation_frame(move |_| {
                if let Some(go) = go {
                    go();
                }
                if keyboard
                    && store.selected.get_untracked().is_none()
                    && store.page.get_untracked() == Page::Conversation
                {
                    store.keyboard_wanted.replace(true);
                    store.keyboard_ask.update(|n| *n += 1);
                }
            });
        });
    }

    /// Changes when a new conversation asks for the keyboard.
    pub fn keyboard_ask(&self) -> u64 {
        self.keyboard_ask.get()
    }

    /// Whether a new conversation's keyboard is still to raise.
    pub fn keyboard_wanted(&self) -> bool {
        self.keyboard_wanted.get()
    }

    /// Whether a new conversation's keyboard is still to raise; answering
    /// it here clears it.
    pub fn take_keyboard(&self) -> bool {
        self.keyboard_wanted.replace(false)
    }

    /// Choose the project the new conversation on screen starts in; then
    /// typing goes on in the composer.
    pub fn set_new_project(&self, project: Option<String>) {
        if let Some(id) = &project {
            let _ = nsh_core::storage::Storage::set_item(LAST_PROJECT_KEY, id.clone());
        }
        // Another project has other branches: the new conversation starts
        // from its checkout until one is chosen.
        self.act(|c| c.set_start_from(None));
        if let Some(id) = &project {
            self.refresh_branches(id);
        }
        self.new_project.set(project);
        self.focus_composer();
    }

    /// Whether the new conversation on screen is for code but has no
    /// project yet: it cannot be sent until one is chosen.
    pub fn needs_project(&self) -> bool {
        self.selected.get().is_none() && self.new_code.get() && self.new_project.get().is_none()
    }

    /// Whether the new conversation on screen is for code: it works in a
    /// project (or waits for the first one to be made).
    pub fn new_is_code(&self) -> bool {
        self.new_project.get().is_some() || self.new_code.get()
    }

    /// Choose what the new conversation on screen is, a chat or work on
    /// code, leaving the keyboard where it is (a switch whose arrows
    /// choose). Code starts in the project this device last worked in,
    /// while it still exists; otherwise in none until one is chosen.
    pub fn place_new(&self, code: bool) {
        self.new_code.set(code);
        if code {
            self.default_new_code_to_agent();
        }
        if !code {
            self.new_project.set(None);
            // A coding agent works only in a project's folder: a chat
            // goes back to AIDaemon.
            if matches!(
                self.model_of(None).0,
                aidaemon_client_protocol::ModelChoice::Agent { .. }
            ) {
                self.set_session_model(
                    None,
                    Some(aidaemon_client_protocol::ModelChoice::Auto),
                    None,
                );
            }
        } else if self.new_project.get_untracked().is_none() {
            let last = nsh_core::storage::Storage::get_item(LAST_PROJECT_KEY).filter(|id| {
                self.reads
                    .projects
                    .with_untracked(|p| p.iter().any(|p| &p.id == id))
            });
            self.new_project.set(last);
        }
    }

    /// What the sidebar shows: every conversation, the projects, or one
    /// project's conversations.
    pub fn sidebar_view(&self) -> SidebarView {
        self.sidebar_view.get()
    }

    pub fn show_sidebar_view(&self, view: SidebarView) {
        // A form left open belongs to the view it was opened in.
        if self.project_form.get_untracked() {
            self.show_project_form(false);
        }
        // The archived are a page of the view they were asked for in.
        if self.show_archived.get_untracked() {
            self.show_archived.set(false);
        }
        self.sidebar_view.set(view);
    }

    pub fn project_form_open(&self) -> bool {
        self.project_form.get()
    }

    pub fn show_project_form(&self, show: bool) {
        crate::ui::motion::next_unfold();
        self.project_form.set(show);
        self.act(|c| c.clear_project_error());
        self.project_editing.set(None);
    }

    /// Open the project form on project `id`, to rename it or change its
    /// folder.
    pub fn edit_project(&self, id: &str) {
        crate::ui::motion::next_unfold();
        self.act(|c| c.clear_project_error());
        self.project_editing.set(Some(id.to_owned()));
        self.project_form.set(true);
    }

    pub fn project_editing(&self) -> Option<String> {
        self.project_editing.get()
    }

    /// Save the form: a new project, or the edited one's name and folder.
    /// With `create_folder`, the daemon makes a missing folder.
    pub fn save_project(&self, name: &str, path: &str, create_folder: bool) {
        let id = self.project_editing.get_untracked();
        self.act(|c| c.save_project(id, name, path, create_folder));
    }

    pub fn project_error(&self) -> Option<String> {
        self.reads.project_error.get()
    }

    /// The folder (as typed) the daemon can make for the form, after it
    /// refused the save only because that folder is missing.
    pub fn project_missing_folder(&self) -> Option<String> {
        self.reads.project_missing_folder.get()
    }

    pub fn create_project(&self, name: &str, path: &str) {
        self.act(|c| c.save_project(None, name, path, false));
    }

    /// Put a conversation in a project, or in none.
    pub fn move_to_project(&self, session: &str, project: Option<String>) {
        if let Some(id) = &project {
            self.open_projects.update(|open| {
                open.insert(id.clone());
            });
        }
        self.act(|c| c.move_to_project(session, project));
    }

    pub fn bots(&self) -> Vec<Bot> {
        self.reads.bots.get()
    }

    pub fn set_bot_project(&self, channel: &str, project: Option<String>) {
        self.act(|c| c.set_bot_project(channel, project));
    }

    // ----- The details pane: Changes and Steps ---------------------------------

    pub fn inspector_tab(&self) -> Signal<usize> {
        self.inspector_tab
    }

    pub fn is_coding(&self, id: &str) -> bool {
        self.read(|c| c.is_coding(id))
    }

    /// Whether the selected conversation works on code.
    pub fn coding_on_screen(&self) -> bool {
        match self.selected.get() {
            Some(id) => self.is_coding(&id),
            None => false,
        }
    }

    /// The Changes tab is the open one (and the conversation has it).
    pub fn changes_shown(&self) -> bool {
        self.coding_on_screen() && self.inspector_tab.get() == CHANGES_TAB
    }

    pub fn refresh_changes(&self) {
        let selected = self.selected.get_untracked();
        self.act(|c| c.refresh_changes(selected.as_deref()));
    }

    pub fn refresh_changes_if_stale(&self) {
        let selected = self.selected.get_untracked();
        self.act(|c| c.refresh_changes_if_stale(selected.as_deref()));
    }

    pub fn changes(&self) -> ChangesRead {
        self.reads.changes.get()
    }

    // ----- The details pane: Files ----------------------------------------------

    /// The project whose files show: on the Files page its own, else the
    /// open conversation's (the details pane's Files tab, which shows
    /// nothing while the page does, so each starts afresh on the way back).
    pub fn files_project(&self) -> Option<ProjectSummary> {
        let id = self.files_project_id()?;
        self.reads
            .projects
            .with(|all| all.iter().find(|p| p.id == id).cloned())
            .filter(|p| p.path.as_deref().is_some_and(|f| !f.trim().is_empty()))
    }

    /// The Files tab's project: the conversation's, while it is on screen.
    pub fn tab_files_project(&self) -> Option<ProjectSummary> {
        if self.page.get() != Page::Conversation {
            return None;
        }
        self.files_project()
    }

    fn files_project_id(&self) -> Option<String> {
        if self.page.get() == Page::Files {
            return self.files_of.get();
        }
        let selected = self.selected.get()?;
        self.read(|c| c.session_project(&selected))
    }

    /// The file a browser opens with (full screen and back): kept until
    /// the owner moves off it, as a pane may build its browser twice.
    pub fn files_start(&self, project: &str) -> Option<String> {
        self.files_start
            .get_untracked()
            .filter(|(p, _)| p == project)
            .map(|(_, path)| path)
    }

    /// The owner moved off the file a browser opened with.
    pub fn moved_off_files_start(&self, open: Option<&str>) {
        let start = self.files_start.get_untracked();
        if start.as_ref().map(|(_, path)| path.as_str()) != open {
            self.files_start.set(None);
        }
    }

    /// A file open in the details pane, full screen: the Files page with
    /// it open, remembering the conversation to go back to.
    pub fn files_full_screen(&self, project: &str, path: &str) {
        self.files_from.set(self.selected.get_untracked());
        self.files_start
            .set(Some((project.to_owned(), path.to_owned())));
        self.files_of.set(Some(project.to_owned()));
        self.open_page(Page::Files);
    }

    /// Whether the Files page came from a conversation's details pane.
    pub fn files_from_conversation(&self) -> bool {
        self.files_from.get().is_some()
    }

    /// Back from full screen: the conversation, its details on Files with
    /// the file (if one is open) still open.
    pub fn files_leave_full_screen(&self, path: Option<String>) {
        let Some(from) = self.files_from.get_untracked() else {
            return;
        };
        self.files_from.set(None);
        let project = self.files_of.get_untracked();
        self.files_start.set(project.zip(path));
        self.select(Some(from));
        self.inspector_tab.set(FILES_TAB);
        self.inspector.set(true);
    }

    pub fn folder(&self) -> FolderRead {
        self.reads.folder.get()
    }

    pub fn open_file(&self) -> FileRead {
        self.reads.file.get()
    }

    pub fn list_project_files(&self, project: &str, path: &str, ignored: bool) {
        let session = self.selected.get_untracked();
        self.act(|c| c.list_project_files(project, session.as_deref(), path, ignored));
    }

    /// The folder chooser's folder of the daemon's computer.
    pub fn folders(&self) -> FoldersRead {
        self.reads.folders.get()
    }

    /// Whether the daemon lists its folders, so any device can choose one.
    pub fn can_browse_folders(&self) -> bool {
        self.read(|c| c.can_browse_folders())
    }

    pub fn list_folders(&self, path: Option<&str>, hidden: bool) {
        self.act_quietly(true, |c| c.list_folders(path, hidden));
    }

    pub fn make_folder(&self, parent: &str, name: &str) {
        self.act_quietly(true, |c| c.make_folder(parent, name));
    }

    pub fn close_folders(&self) {
        self.act_quietly(true, |c| c.close_folders());
    }

    pub fn read_project_file(&self, project: &str, path: &str) {
        let session = self.selected.get_untracked();
        self.act(|c| c.read_project_file(project, session.as_deref(), path));
    }

    pub fn close_project_file(&self) {
        self.act(Client::close_project_file);
    }

    /// How many files the conversation on screen has changed, once read.
    pub fn changed_files(&self) -> Option<usize> {
        let selected = self.selected.get()?;
        self.read(|c| c.changed_files(&selected))
    }

    /// Show or hide the details beside the conversation, on a wide window
    /// of a platform that shows them by default (not the terminal). A
    /// drawer never opens by itself: it would cover the conversation.
    fn show_details(&self, show: bool) {
        if self.beside.get_untracked() && self.inspector_default.get() {
            self.inspector.set(show);
        }
    }

    // ----- Search of every conversation ------------------------------------

    pub fn search_messages(&self, query: &str) {
        self.act(|c| c.search_messages(query));
    }

    pub fn search(&self) -> SearchRead {
        self.reads.search.get()
    }

    // ----- How replies show their work --------------------------------------

    pub fn activity_mode(&self) -> ActivityMode {
        self.activity_mode.get()
    }

    pub fn cycle_activity_mode(&self) {
        let next = self.activity_mode.get_untracked().next();
        self.activity_mode.set(next);
        let _ = nsh_core::storage::Storage::set_item(ACTIVITY_KEY, next.key());
        self.say(format!("Tool activity: {}", next.label()));
    }

    // ----- Composer helpers -------------------------------------------------

    pub fn slash_matches(&self) -> Vec<SlashCommand> {
        let draft = self.draft();
        if !draft.starts_with('/') {
            return Vec::new();
        }
        self.reads.commands.with(|_| ());
        self.client.with_untracked(|c| c.slash_matches(&draft))
    }

    /// Put `/name ` in the composer.
    pub fn complete_slash(&self, name: &str) {
        self.set_draft(format!("/{name} "));
    }

    pub fn last_user_text(&self, session: &str) -> Option<String> {
        self.read(|c| c.last_user_text(session))
    }

    pub fn last_message(&self, session: &str) -> Option<(bool, String)> {
        self.read(|c| c.last_message(session))
    }

    /// With an empty composer, bring back the last message sent here.
    pub fn recall_last(&self) -> bool {
        if !self.draft().is_empty() {
            return false;
        }
        let Some(session) = self.selected.get_untracked() else {
            return false;
        };
        match self.last_user_text(&session) {
            Some(text) => {
                self.set_draft(text);
                true
            }
            None => false,
        }
    }

    pub fn can_retry(&self, session: &str) -> bool {
        self.read(|c| c.can_retry(session))
    }

    pub fn retry(&self, session: &str) {
        self.act(|c| c.retry(session));
    }

    /// Send a message of `session` again, with its files: a new message
    /// at the end, so the conversation keeps everything since.
    pub fn resend(
        &self,
        session: &str,
        text: &str,
        files: Vec<AttachmentRef>,
        thread: Option<String>,
    ) {
        if let Err(note) = self.act(|c| c.resend(session, text, files, thread.as_deref())) {
            self.say(note);
        }
    }

    /// Put a sent message, with its files, back in the composer to change
    /// before sending it again. What is being written is never replaced.
    pub fn edit_again(&self, text: String, files: Vec<AttachmentRef>) {
        let draft = self.draft_untracked();
        if !draft.trim().is_empty() && draft.trim() != text.trim() {
            self.say("Send or clear what you are writing first");
            return;
        }
        let key = DraftKey::Conversation(self.selected_untracked());
        self.act(|c| c.attach_sent(key, files));
        self.set_draft(text);
        self.composer_edit.update(|n| *n += 1);
    }

    /// Changes when a sent message was put in the composer: the keyboard
    /// goes there, on a phone too (the owner asked to write).
    pub fn composer_edit(&self) -> u64 {
        self.composer_edit.get()
    }

    /// Say `text` in `session`, as if typed (a suggested prompt pressed).
    pub fn ask(&self, session: &str, text: String) {
        self.act(|c| c.ask(session, text));
    }

    pub fn thread_shortcut(&self, session: &str, run: &str, text: &str) -> bool {
        match self.act(|c| c.thread_shortcut(session, run, text)) {
            Ok(sent) => sent,
            Err(note) => {
                self.say(note);
                false
            }
        }
    }

    /// Follow up on run `run` of `session`: `text` and any attached draft
    /// files go to its coding agent, which goes on in its own session.
    /// Returns `true` when the follow-up was queued/sent.
    pub fn follow_up(&self, session: &str, run: &str, text: &str) -> bool {
        match self.act(|c| c.follow_up(session, run, text)) {
            Ok(sent) => sent,
            Err(note) => {
                self.say(note);
                false
            }
        }
    }

    pub fn needs_you(&self, id: &str) -> bool {
        self.row(id, |r| r.needs_you)
    }

    // ----- Where conversations come from ----------------------------------------

    pub fn source(&self, id: &str) -> Source {
        self.row(id, |r| r.source)
    }

    pub fn is_group(&self, id: &str) -> bool {
        self.row(id, |r| r.group)
    }

    /// Whether the app may send to conversation `id` now: anywhere but a
    /// group the owner has not chosen to post in.
    pub fn may_post(&self, id: &str) -> bool {
        !self.is_group(id) || self.posting.with(|p| p.contains(id))
    }

    pub fn allow_posting(&self, id: &str) {
        self.posting.update(|p| {
            p.insert(id.to_owned());
        });
    }

    pub fn source_filter(&self) -> Source {
        self.source.get()
    }

    pub fn set_source_filter(&self, source: Source) {
        self.source.set(source);
    }

    pub fn sources(&self) -> Vec<Source> {
        self.reads.sources.get()
    }

    /// Where conversation `id` came from, in a word or two for a list:
    /// nothing for the app's own, else "Telegram" or "Telegram group".
    pub fn source_tag(&self, id: &str) -> String {
        self.row(id, |r| match r.source {
            Source::App | Source::All => String::new(),
            source if r.group => format!("{} group", source.label()),
            source => source.label().to_owned(),
        })
    }

    pub fn in_source(&self, id: &str) -> bool {
        // As `Client::in_source`, from the row: each Home row asks.
        match self.source.get() {
            Source::All => true,
            Source::Groups => self.row(id, |r| r.group),
            source => self.row(id, |r| r.source == source),
        }
    }

    // ----- Search, unread, stopping ------------------------------------------

    pub fn filter(&self) -> String {
        self.filter.get()
    }

    pub fn set_filter(&self, text: String) {
        self.filter.set(text);
    }

    /// Session ids matching the sidebar's search, pinned first, each part
    /// newest first. A search looks through the archived too (their rows
    /// say so): it is how a conversation put away is found again.
    pub fn visible_ids(&self) -> Vec<String> {
        let query = self.filter.get();
        let archived = self.show_archived.get();
        let everywhere = !query.trim().is_empty();
        let listed = |c: &Client| {
            c.session_ids()
                .into_iter()
                .filter(|id| (everywhere || c.is_archived(id) == archived) && c.matches(id, &query))
                .collect::<Vec<_>>()
        };
        // Read again when the list may have changed (`list_rev`), not on
        // every streamed word or open agent's step: the order, titles and
        // archiving move only then. A search also looks in the messages,
        // which a streamed reply grows: then on every change.
        let mut ids = if everywhere {
            self.read(listed)
        } else {
            self.list_rev.get();
            self.client.with_untracked(listed)
        };
        self.deleting
            .with(|gone| ids.retain(|id| !gone.contains(id)));
        ids.sort_by_key(|id| !self.is_pinned(id));
        ids
    }

    pub fn is_unread(&self, id: &str) -> bool {
        self.reads.unread.with(|u| u.contains(id))
    }

    pub fn is_stopping(&self, id: &str) -> bool {
        self.read(|c| c.is_stopping(id))
    }

    /// The latest finished turn: its session and when.
    pub fn finished(&self) -> Option<(String, u64)> {
        self.reads.finished.get()
    }

    pub fn last_activity(&self, id: &str) -> Option<u64> {
        self.row(id, |r| r.last_activity)
    }

    /// The selected conversation's last reply (Copy reply).
    pub fn last_reply(&self) -> Option<String> {
        let id = self.selected.get_untracked()?;
        self.client.with_untracked(|c| c.last_reply(&id))
    }

    // ----- The agent's view moves ------------------------------------------

    /// A move the agent asked for: taken now, or offered while the owner
    /// has a draft (a move never sends anything but the reads it needs).
    fn view_request(&self, request: ViewRequest) {
        if !self.draft_untracked().trim().is_empty() {
            self.suggestion.set(Some(request));
        } else {
            self.suggestion.set(None);
            self.move_view(request);
        }
    }

    /// The move offered, in words.
    pub fn suggestion(&self) -> Option<String> {
        let request = self.suggestion.get()?;
        let reason = if request.reason.trim().is_empty() {
            String::new()
        } else {
            format!(" ({})", request.reason.trim())
        };
        Some(format!(
            "The assistant suggests {}{reason}.",
            self.describe(&request.action)
        ))
    }

    pub fn take_suggestion(&self) {
        if let Some(request) = self.suggestion.get_untracked() {
            self.suggestion.set(None);
            self.move_view(request);
        }
    }

    pub fn dismiss_suggestion(&self) {
        self.suggestion.set(None);
    }

    fn describe(&self, action: &ViewAction) -> String {
        self.client.with_untracked(|c| match action {
            ViewAction::OpenSession { session_id } => format!("opening {}", c.title(session_id)),
            ViewAction::ShowApproval { approval_id } => match c.state.approvals.get(approval_id) {
                Some(a) => format!("looking at the approval \"{}\"", a.summary),
                None => "an approval that is no longer waiting".into(),
            },
            ViewAction::ShowTask { task_id } => match c.state.tasks.get(task_id) {
                Some(t) => format!("looking at work #{} {}", t.number, t.description),
                None => "work that is no longer running".into(),
            },
            ViewAction::FocusPane { pane } => format!("the {} pane", pane_name(*pane)),
            ViewAction::NewSession => "a new conversation".into(),
            ViewAction::ShowDevices => "your paired devices".into(),
            ViewAction::ShowSurface { .. } => "the agent's browser".into(),
            ViewAction::Unknown => "something this version cannot show".into(),
        })
    }

    fn move_view(&self, request: ViewRequest) {
        // A card the move brings up, or shifts, is not under a pointer the
        // owner aimed at it: its buttons arm again.
        let mut arming = self.click_arming.get();
        arming.view_moved_at = now_ms();
        self.click_arming.replace(arming);
        let what = self.describe(&request.action);
        let note = match request.action {
            ViewAction::OpenSession { session_id } => {
                self.select(Some(session_id));
                format!("Moved to {}", what.trim_start_matches("opening "))
            }
            ViewAction::ShowApproval { approval_id } => {
                let session = self.client.with_untracked(|c| {
                    c.state
                        .approvals
                        .get(&approval_id)
                        .map(|a| a.session_id.clone())
                });
                match session {
                    Some(session) => {
                        self.select(Some(session));
                        self.spotlight.set(Some(approval_id));
                        "Showing the approval: read it, then answer".into()
                    }
                    None => format!("Could not show {what}"),
                }
            }
            ViewAction::ShowTask { task_id } => {
                let session = self
                    .client
                    .with_untracked(|c| c.state.tasks.get(&task_id).map(|t| t.session_id.clone()));
                match session {
                    Some(session) => {
                        self.select(Some(session));
                        self.inspector.set(true);
                        format!("Showing {}", what.trim_start_matches("looking at "))
                    }
                    None => format!("Could not show {what}"),
                }
            }
            ViewAction::FocusPane { pane } => {
                match pane {
                    Pane::Sessions => self.sidebar.set(true),
                    Pane::Approvals | Pane::Tasks => self.inspector.set(true),
                    Pane::Chat | Pane::Unknown => {}
                }
                format!("Moved to {what}")
            }
            ViewAction::NewSession => {
                self.select(None);
                "Ready for a new conversation".into()
            }
            ViewAction::ShowDevices => {
                self.open_settings_tab(SettingsTab::Connections);
                "Paired devices are in Settings → Connections".into()
            }
            // A view move opens no stream: the conversation comes up with
            // its browser button, and the owner opens the live view.
            ViewAction::ShowSurface { surface_id } => {
                let session = self
                    .client
                    .with_untracked(|c| c.surface(&surface_id).and_then(|s| s.session_id.clone()));
                match session {
                    Some(session) => {
                        self.select(Some(session));
                        "The agent is waiting for you in its browser: open the live view from \
                         the card or the browser button"
                            .into()
                    }
                    None => format!("Could not show {what}"),
                }
            }
            ViewAction::Unknown => return,
        };
        let reason = request.reason.trim();
        // What moved, then why, its own line.
        self.toast.set(Some(crate::ui::Note {
            title: note,
            detail: (!reason.is_empty()).then(|| reason.to_owned()),
            ..Default::default()
        }));
    }

    /// Bring a waiting approval into view (a notification was pressed).
    pub fn show_approval(&self, approval_id: &str) {
        self.move_view(ViewRequest {
            action: ViewAction::ShowApproval {
                approval_id: approval_id.to_owned(),
            },
            reason: String::new(),
        });
    }

    pub fn toast(&self) -> Option<crate::ui::Note> {
        self.toast.get()
    }

    /// Read to rerun once a second while work runs or the link is down.
    pub fn tick(&self) -> u64 {
        self.tick.get()
    }

    /// The shell's second hand.
    pub fn advance_tick(&self) {
        if self.client.with_untracked(Self::ticks) {
            self.tick.update(|t| *t += 1);
        }
    }

    /// Whether the clock [`Self::advance_tick`] moves has a reader: work
    /// runs, or the link waits to try again.
    pub fn needs_tick(&self) -> bool {
        self.read(Self::ticks)
    }

    fn ticks(c: &Client) -> bool {
        !c.state.tasks.is_empty()
            || c.state.runs.values().any(|run| run.phase.is_running())
            || c.connection.is_offline()
    }

    /// A short note to the owner ("Copied the reply").
    pub fn say(&self, text: impl Into<String>) {
        self.toast.set(Some(crate::ui::Note::from(text.into())));
    }

    /// A conversation not on screen finished its turn: "Done", its title,
    /// and a press opens it.
    /// Tell the owner `text`, about `about`: the note leaves once
    /// [`Self::withdraw_note`] names it.
    pub fn say_about(&self, text: impl Into<String>, about: String) {
        self.withdrawn.update(|gone| gone.retain(|g| *g != about));
        self.toast.set(Some(crate::ui::Note {
            title: text.into(),
            about: Some(about),
            ..crate::ui::Note::default()
        }));
    }

    /// What a note was about is over: the note goes.
    pub fn withdraw_note(&self, about: String) {
        self.withdrawn.update(|gone| {
            gone.push(about);
            // The recent ones are enough: a note shows for seconds.
            let extra = gone.len().saturating_sub(32);
            gone.drain(..extra);
        });
    }

    pub fn withdrawn_notes(&self) -> Vec<String> {
        self.withdrawn.get()
    }

    pub fn dismiss_toast(&self) {
        self.toast.set(None);
    }

    pub fn spotlight(&self) -> Option<String> {
        self.spotlight.get()
    }

    // ----- Panes -----------------------------------------------------------

    pub fn sidebar_open(&self) -> bool {
        self.sidebar.get()
    }

    pub fn inspector_open(&self) -> bool {
        self.inspector.get()
    }

    /// A wide window's panes change at once: the resizable group keeps the
    /// widths it measures, and an animated close would leave it at none.
    pub fn toggle_sidebar(&self) {
        self.sidebar.update(|s| *s = !*s);
        if !self.sidebar.get_untracked() {
            self.focus_composer();
        }
    }

    pub fn toggle_inspector(&self) {
        self.inspector.update(|s| *s = !*s);
    }

    pub fn set_sidebar(&self, open: bool) {
        self.sidebar.set(open);
    }

    /// Changes when the keyboard should go back to the composer.
    pub fn composer_focus(&self) -> u64 {
        self.composer_focus.get()
    }

    /// Give the keyboard back to the composer (a palette command ran).
    pub fn refocus_composer(&self) {
        self.focus_composer();
    }

    fn focus_composer(&self) {
        self.composer_focus.update(|n| *n += 1);
    }

    /// Open the details on the Changes of the conversation on screen. A
    /// conversation away from code has no details: its steps are under
    /// each reply.
    pub fn show_changes(&self) {
        if !untracked(|| self.coding_on_screen()) {
            self.say(NO_DETAILS);
            return;
        }
        self.inspector_tab.set(CHANGES_TAB);
        if self.compact.get_untracked() {
            self.sidebar.set(false);
        }
        self.inspector.set(true);
        self.refresh_changes();
    }

    /// Whether the details show beside a coding conversation where the
    /// window has room for them there (not in the terminal).
    pub fn set_inspector(&self, open: bool) {
        self.inspector_default.replace(open);
        self.inspector
            .set(open && self.beside.get_untracked() && untracked(|| self.coding_on_screen()));
    }

    pub fn is_compact(&self) -> bool {
        self.compact.get()
    }

    pub fn is_compact_untracked(&self) -> bool {
        self.compact.get_untracked()
    }

    /// The details are beside the page (a wide window), not a drawer over
    /// it.
    pub fn details_beside(&self) -> bool {
        self.beside.get()
    }

    /// The window's room, as last set ([`Self::set_room`]).
    pub fn room(&self) -> Room {
        if self.compact.get() {
            Room::Narrow
        } else if self.beside.get() {
            Room::Wide
        } else {
            Room::Medium
        }
    }

    /// Whether a drawer (a pane with no room beside the page) is open over
    /// the page.
    pub fn drawer_open_untracked(&self) -> bool {
        untracked(|| {
            (self.compact.get() && self.sidebar_open())
                || (!self.beside.get() && self.details_open())
        })
    }

    /// The window's room changed (it was resized, a phone turned). A pane
    /// that becomes a drawer starts closed, on the conversation: nothing
    /// slides over the page unasked. A pane that gets room beside the page
    /// shows there: the list always, the details if they were open or the
    /// conversation is one that shows them.
    pub fn set_room(&self, room: Room) {
        let was = untracked(|| self.room());
        if was == room {
            return;
        }
        self.compact.set(!room.list_beside());
        self.beside.set(room.details_beside());
        if !room.list_beside() {
            self.sidebar.set(false);
        } else if !was.list_beside() {
            self.sidebar.set(true);
        }
        if room.details_beside() {
            // The same drawer, now with room: it stays in sight.
            let open = was.list_beside() && self.inspector.get_untracked();
            self.inspector.set(
                open || (self.inspector_default.get() && untracked(|| self.coding_on_screen())),
            );
        } else {
            self.inspector.set(false);
        }
    }

    /// Open one pane on a narrow window (the other closes); toggle it on a
    /// wide one.
    pub fn open_sidebar(&self) {
        if self.compact.get_untracked() {
            self.inspector.set(false);
            self.sidebar.set(true);
        } else {
            self.toggle_sidebar();
        }
    }

    /// Show the sidebar (closing the details on a narrow window).
    pub fn reveal_sidebar(&self) {
        if self.compact.get_untracked() {
            self.inspector.set(false);
        }
        self.sidebar.set(true);
    }

    /// The details pane, which only a coding conversation has.
    pub fn details_open(&self) -> bool {
        // A file full screen has the window: no details beside it.
        self.inspector.get() && self.selected.get().is_some() && self.page.get() != Page::Files
    }

    /// The details pane shows the agent's browser now: the live view goes
    /// there instead of over the window.
    pub fn live_docked(&self) -> bool {
        self.details_open() && self.inspector_tab.get() == BROWSER_TAB
    }

    /// Open the details on tab `tab` (an index of [`DETAIL_TABS`]), when
    /// the conversation on screen shows it.
    pub fn show_detail(&self, tab: usize) {
        let coding = untracked(|| self.coding_on_screen());
        let drawer = !self.beside.get_untracked();
        let agents = untracked(|| self.has_participants());
        if untracked(|| self.selected.get()).is_none()
            || !detail_tabs(coding, drawer, agents)
                .iter()
                .any(|(i, _)| *i == tab)
        {
            self.say(NO_DETAILS);
            return;
        }
        self.inspector_tab.set(tab);
        if self.compact.get_untracked() {
            self.sidebar.set(false);
        }
        // Beside the page, or (with no room there) sliding in over it.
        self.inspector.set(true);
    }

    /// Open conversation `session` on its agents (the work line under its
    /// row): the Agents tab once it shows one, else the conversation.
    pub fn open_agents(&self, session: String) {
        let store = *self;
        self.leave_drawer(move || {
            store.select(Some(session));
            if untracked(|| store.has_participants()) {
                store.show_detail(AGENTS_TAB);
            }
        });
    }

    /// The details' button and key: beside the page they fold and unfold;
    /// a drawer opens (a coding conversation's on its changes) and, open,
    /// closes back to the conversation.
    pub fn open_inspector(&self) {
        let drawer = !self.beside.get_untracked();
        if drawer && untracked(|| self.details_open()) {
            self.close_panes();
            return;
        }
        if !untracked(|| self.coding_on_screen()) {
            // Away from code the details are the terminal and the browser
            // (and, beside the page, the steps).
            if drawer {
                self.show_detail(TERMINAL_TAB);
            } else {
                if !matches!(
                    self.inspector_tab.get_untracked(),
                    STEPS_TAB | TERMINAL_TAB | BROWSER_TAB
                ) {
                    self.inspector_tab.set(STEPS_TAB);
                }
                self.toggle_inspector();
            }
            return;
        }
        if drawer {
            self.show_changes();
        } else {
            self.toggle_inspector();
        }
    }

    /// Back to the conversation: every drawer over it closes (a phone's
    /// list and details, a medium window's details). Panes beside the page
    /// stay.
    pub fn close_panes(&self) {
        if self.compact.get_untracked() {
            self.sidebar.set(false);
        }
        if !self.beside.get_untracked() {
            self.inspector.set(false);
        }
        self.focus_composer();
    }

    // ----- Reads ----------------------------------------------------------

    pub fn connection(&self) -> Connection {
        self.reads.connection.get()
    }

    /// The connection as the owner should feel it now: a drop of a few
    /// seconds reads as connected. Reruns each second while down.
    pub fn felt(&self) -> aidaemon_client_core::Felt {
        let connection = self.connection();
        if connection.is_offline() {
            self.tick();
        }
        connection.felt(now_ms())
    }

    /// The connection, read without subscribing (for the link's own loop).
    pub fn connection_untracked(&self) -> Connection {
        self.client.with_untracked(|c| c.connection.clone())
    }

    pub fn is_online(&self) -> bool {
        self.reads.connection.with(|c| *c == Connection::Online)
    }

    /// Conversations, the most recently active first.
    pub fn session_ids(&self) -> Vec<String> {
        self.reads.session_ids.get()
    }

    pub fn title(&self, id: &str) -> String {
        self.row(id, |r| r.title.clone())
    }

    pub fn place(&self, id: &str) -> String {
        self.row(id, |r| r.place.clone())
    }

    pub fn channel(&self, id: &str) -> Option<String> {
        self.read(|c| c.channel(id))
    }

    pub fn session(&self, id: &str) -> Option<SessionView> {
        self.read(|c| c.state.sessions.get(id).cloned())
    }

    pub fn lines(&self, id: &str) -> Vec<Line> {
        self.read(|c| c.lines(id).to_vec())
    }

    /// Messages sent in `id` that the daemon has not shown back yet.
    pub fn sending(&self, id: &str) -> Vec<aidaemon_client_core::client::Sending> {
        self.read(|c| c.sending(id).to_vec())
    }

    /// Conversation `id`'s running turn as of its last change but a
    /// streamed word: its status and tools. Its text so far is
    /// [`Self::streamed`].
    pub fn live(&self, id: &str) -> Option<LiveTurn> {
        self.client
            .with_turn(|c| c.state.sessions.get(id).and_then(|v| v.live.clone()))
    }

    /// Whether a turn runs in conversation `id` now (not following what it
    /// does, as [`Self::live`] does).
    pub fn is_live(&self, id: &str) -> bool {
        self.read(|c| c.state.sessions.get(id).is_some_and(|v| v.live.is_some()))
    }

    /// The text conversation `id`'s running turn has streamed so far,
    /// following each word.
    pub fn streamed(&self, id: &str) -> String {
        self.client.with_streamed(|c| {
            c.state
                .sessions
                .get(id)
                .and_then(|v| v.live.as_ref())
                .map(|l| l.streamed.clone())
                .unwrap_or_default()
        })
    }

    /// A turn runs, or work it handed to the background does.
    /// Its turn runs, work it handed off runs, or a run of its runs.
    pub fn is_working(&self, id: &str) -> bool {
        self.row(id, |r| r.running || r.background)
            || self.reads.runs_by_session.with(|by| {
                by.get(id)
                    .is_some_and(|runs| runs.iter().any(|run| run.phase.is_running()))
            })
    }

    /// Its work only waits to start: no turn runs, and every run of its
    /// that runs is lined up behind another run, its folder or a free slot.
    pub fn waits_to_start(&self, id: &str) -> bool {
        // As `Client::waits_to_start`, from the row and its own runs: a
        // sidebar row asks on each update.
        !self.row(id, |r| r.turn)
            && self.reads.runs_by_session.with(|by| {
                by.get(id)
                    .is_some_and(aidaemon_client_core::participants::lined_up)
            })
    }

    pub fn in_background(&self, id: &str) -> bool {
        self.read(|c| c.in_background(id))
    }

    pub fn is_running(&self, id: &str) -> bool {
        self.row(id, |r| r.running)
    }

    /// Questions agents asked the owner that are still open, in every
    /// conversation: (its conversation, `tree:seq`, asked while connected).
    pub fn open_questions(&self) -> Vec<(String, String, bool)> {
        self.client.with(|c| c.open_questions())
    }

    pub fn approvals(&self) -> Vec<Approval> {
        self.reads.approvals.get()
    }

    /// Conversation `session`'s approvals, read in place: each sidebar row
    /// asks, and copying every approval for each was O(rows x approvals).
    pub fn approvals_for(&self, session: &str) -> Vec<Approval> {
        self.reads.approvals.with(|all| {
            all.iter()
                .filter(|a| a.session_id == session)
                .cloned()
                .collect()
        })
    }

    pub fn running(&self) -> Vec<TaskSummary> {
        self.reads.running.get()
    }

    /// Conversation `session`'s helper runs, oldest first.
    pub fn runs_for(&self, session: &str) -> Vec<RunSummary> {
        // Its own, not filtered from every run for each caller (a sidebar
        // row, a kept page).
        self.reads
            .runs_by_session
            .with(|by| by.get(session).cloned().unwrap_or_default())
    }

    pub fn notice(&self) -> Option<String> {
        self.reads.notice.get()
    }

    pub fn selected(&self) -> Option<String> {
        self.selected.get()
    }

    pub fn selected_untracked(&self) -> Option<String> {
        self.selected.get_untracked()
    }

    fn draft_untracked(&self) -> String {
        let key = self.selected.get_untracked().unwrap_or_default();
        self.drafts
            .with_untracked(|d| d.get(&key).cloned().unwrap_or_default())
    }

    pub fn draft(&self) -> String {
        let key = self.selected.get().unwrap_or_default();
        self.drafts
            .with(|d| d.get(&key).cloned().unwrap_or_default())
    }

    /// The activity of the selected conversation's latest turn.
    pub fn inspected_turn(&self) -> Option<TurnLog> {
        let selected = self.selected.get()?;
        self.client.with_turn(|c| c.latest_turn(&selected).cloned())
    }

    // ----- What the owner does --------------------------------------------

    pub fn select(&self, id: Option<String>) {
        crate::ui::motion::next_layout();
        self.close_panes();
        self.page.set(Page::Conversation);
        if let Some(id) = &id {
            self.act(|c| {
                // A run view belongs to its conversation.
                c.close_run();
                c.seen(id);
                c.load_history(id);
            });
        }
        // A coding conversation opens on its changes, and on a wide window
        // shows its details beside it; any other gets the room (they are a
        // key away).
        let coding = id
            .as_deref()
            .is_some_and(|id| self.client.with_untracked(|c| c.is_coding(id)));
        // The terminal and the browser go with the conversation: one open
        // stays open on the next conversation's own.
        let tab = self.inspector_tab.get_untracked();
        let follows = self.inspector.get_untracked() && matches!(tab, TERMINAL_TAB | BROWSER_TAB);
        if id.is_some() && !follows {
            self.inspector_tab
                .set(if coding { CHANGES_TAB } else { STEPS_TAB });
        }
        if !follows {
            self.show_details(coding);
        }
        let _ = nsh_core::storage::Storage::set_item(OPEN_KEY, id.clone().unwrap_or_default());
        // A plain new conversation starts in no project (or the project of
        // the folder the app runs in); `new_in_project` places it after.
        self.new_project.set(if id.is_none() {
            self.here_project()
        } else {
            None
        });
        self.new_code.set(false);
        self.new_terminal.set(false);
        let picked = id.is_some();
        if picked {
            // Opening a conversation is reading it: no keyboard over it.
            self.keyboard_wanted.replace(false);
            self.keyboard_after_drawer.replace(false);
        }
        self.selected.set(id);
        // Its changes say whether it works on code (and are ready to show).
        if picked {
            self.refresh_changes();
        }
    }

    pub fn set_draft(&self, text: String) {
        let key = self.selected.get_untracked().unwrap_or_default();
        Self::keep_draft(&key, &text);
        self.drafts.update(|d| {
            d.insert(key, text);
        });
    }

    /// When this device last sent a message (ms; 0 before any), tracked.
    pub fn last_sent(&self) -> u64 {
        self.sent_at.get()
    }

    /// The reply being read aloud, by its key; tracked.
    pub fn speaking(&self) -> Option<u64> {
        self.speaking.get()
    }

    /// Read a reply aloud (its Markdown, as words), stopping any other
    /// reading; reading the same one again stops it.
    pub fn read_aloud(&self, key: u64, markdown: &str) {
        let again = self.speaking.get_untracked() == Some(key);
        self.stop_reading();
        if again {
            return;
        }
        let text = aidaemon_client_core::text::spoken_text(markdown);
        if text.is_empty() {
            return;
        }
        let store = *self;
        let started = crate::link::Speaking::start(&text, move || {
            // Only this reading's end clears it, not a later one's.
            if store.speaking.get_untracked() == Some(key) {
                store.speaking.set(None);
                store.reading.replace(None);
            }
        });
        match started {
            Some(reading) => {
                self.reading.replace(Some(reading));
                self.speaking.set(Some(key));
            }
            None => self.say("Can't read aloud on this device"),
        }
    }

    /// Stop reading aloud.
    pub fn stop_reading(&self) {
        self.speaking.set(None);
        // Dropping the reading stops it.
        drop(self.reading.replace(None));
    }

    /// Send the draft of the selected conversation (or start one).
    pub fn submit(&self) {
        self.submit_placed(None);
    }

    /// [`Self::submit`], putting a message sent while the conversation works
    /// where the owner chose: into the running work, or after it.
    pub fn submit_placed(&self, mid_run: Option<MidRun>) {
        let key = self.selected.get_untracked();
        let text = self
            .drafts
            .with_untracked(|d| d.get(key.as_deref().unwrap_or(NEW)).cloned())
            .unwrap_or_default();
        if untracked(|| self.needs_project()) {
            self.say("Choose a project first");
            return;
        }
        // No model to answer: the composer shows how to connect one, and
        // the draft stays.
        if untracked(|| self.needs_model(key.as_deref())) {
            return;
        }
        let project = self.new_project.get_untracked();
        match self.act(|c| c.submit(key.as_deref(), &text, mid_run, project)) {
            Ok(true) => {
                self.sent_at.set(now_ms());
                Self::keep_draft(key.as_deref().unwrap_or(NEW), "");
                self.drafts.update(|d| {
                    d.remove(key.as_deref().unwrap_or(NEW));
                });
            }
            Ok(false) => {}
            Err(note) => self.say(note),
        }
    }

    // ----- Files with messages -------------------------------------------

    /// Where the gateway is, for files' links (native apps).
    pub fn set_gateway_base(&self, base: String) {
        self.gateway_base
            .replace(base.trim_end_matches('/').to_owned());
    }

    /// Where to fetch `file`: on the gateway, under its own path. The
    /// daemon's `url` is appended to the gateway's address, so anything but
    /// a path there (`@other.host/…`, `.other.host/…`, `//…`) could name
    /// another host; such a link is no file of this daemon's.
    pub fn file_url(&self, file: &AttachmentRef) -> Option<String> {
        let url = gateway_file_path(file.url.as_deref()?)?;
        Some(format!("{}{url}", self.gateway_base.with(|b| b.clone())))
    }

    /// A file of the conversation on screen failed to load: its link may
    /// have expired (or every link stopped: a device was revoked), so the
    /// conversation is read again for new ones, once per batch of links.
    pub fn file_failed(&self) {
        if let Some(id) = self.selected_untracked() {
            self.act(|c| c.resign_files(&id, now_ms()));
        }
    }

    /// The open project file's picture failed to load: read the file
    /// again for a freshly signed link, once per batch of links.
    pub fn project_file_failed(&self) {
        self.act(|c| c.resign_project_file(now_ms()));
    }

    /// The picture in the viewer failed to load: it came from the
    /// conversation on screen or the open project file, so both are read
    /// again for new links (each once per batch).
    pub fn viewed_failed(&self) {
        self.file_failed();
        self.project_file_failed();
    }

    /// Keep the viewer's link current: when a read again brings its
    /// picture a freshly signed link (the conversation on screen, or the
    /// open project file), the viewer takes it. Mount once.
    pub fn keep_viewed_link_fresh(&self) {
        let store = *self;
        effect(move || {
            let Some(shown) = store.viewing.get() else {
                return;
            };
            let fresh = store.fresh_link(&shown.id);
            if let Some(url) = fresh
                && url != shown.url
            {
                store.viewing.set(Some(crate::ui::Viewed { url, ..shown }));
            }
        });
    }

    /// The current link of the file `id`: in the conversation on screen,
    /// else the open project file's.
    fn fresh_link(&self, id: &str) -> Option<String> {
        let session = self.selected.get();
        let file = self.read(|c| {
            let in_session = session
                .as_ref()
                .and_then(|s| c.state.sessions.get(s))
                .and_then(|view| {
                    view.lines.iter().find_map(|line| match line {
                        Line::User { attachments, .. } | Line::Assistant { attachments, .. } => {
                            attachments.iter().find(|a| a.id == id).cloned()
                        }
                        _ => None,
                    })
                });
            in_session.or_else(|| match &c.files_file {
                aidaemon_client_core::Read::Ready(file) => {
                    file.link.clone().filter(|link| link.id == id)
                }
                _ => None,
            })
        })?;
        self.file_url(&file)
    }

    /// Whether the message starting a new conversation waits for the
    /// daemon to accept it (the new conversation's Send waits too).
    pub fn is_starting(&self) -> bool {
        self.reads.starting.get()
    }

    pub fn draft_files(&self, draft: Memo<DraftKey>) -> Vec<DraftFile> {
        draft.with(|key| {
            self.reads
                .draft_files
                .with(|files| files.iter().filter(|f| &f.draft == key).cloned().collect())
        })
    }

    /// Whether files can go with a message here: the app's own
    /// conversations (or a new one).
    pub fn takes_files(&self) -> bool {
        self.selected.get().is_none_or(|id| id.starts_with("app:"))
    }

    /// Attach a file to the message being written: it uploads now.
    pub fn attach_file(&self, draft: DraftKey, name: String, mime: String, bytes: &[u8]) {
        if let Err(note) = self.act(|c| c.attach_file(draft, name, mime, bytes)) {
            self.say(note);
        }
    }

    /// Pick pictures to attach (scaled to fit 2048 px).
    pub fn pick_pictures(&self, draft: DraftKey) {
        let store = *self;
        spawn(async move {
            let mut request = nsh_core::picker::PickRequest::new(true, 4);
            request.max_dimension = Some(DevicePixels(2048));
            for file in pick_images(request).await {
                store.attach_file(draft.clone(), file.name, file.mime, file.data.bytes());
            }
        });
    }

    /// Pick files of any type to attach, as they are.
    pub fn pick_files(&self, draft: DraftKey) {
        let store = *self;
        spawn(async move {
            let request = nsh_core::picker::FilePickRequest::new(true, 4);
            for file in pick_files(request).await {
                store.attach_file(draft.clone(), file.name, file.mime, file.data.bytes());
            }
        });
    }

    /// Whether a picture can be taken here: a phone's or tablet's browser
    /// opens its camera when asked.
    pub fn takes_pictures(&self) -> bool {
        cfg!(target_arch = "wasm32") && crate::ui::touch()
    }

    /// Take a picture with the camera and attach it (scaled to fit 2048 px).
    pub fn take_picture(&self, draft: DraftKey) {
        #[cfg(not(target_arch = "wasm32"))]
        let _ = draft;
        #[cfg(target_arch = "wasm32")]
        {
            let store = *self;
            spawn(async move {
                if let Some(bytes) = crate::link::web::take_picture(2048).await {
                    store.attach_file(
                        draft,
                        "photo.jpg".to_owned(),
                        "image/jpeg".to_owned(),
                        &bytes,
                    );
                }
            });
        }
    }

    /// Put a picture with marks drawn over it on the message being written
    /// (the browser draws them; the name says it was marked).
    pub fn attach_marked(&self, shown: &crate::ui::Viewed, strokes: crate::ui::Strokes) {
        #[cfg(target_arch = "wasm32")]
        {
            let store = *self;
            let url = shown.url.clone();
            let draft = DraftKey::Conversation(self.selected_untracked());
            let original = shown.id.clone();
            let stem = shown
                .name
                .rsplit_once('.')
                .map_or(shown.name.as_str(), |(stem, _)| stem)
                .to_owned();
            let strokes = serde_json::to_string(&strokes).unwrap_or_default();
            spawn(async move {
                match crate::link::web::mark_up(
                    &url,
                    &strokes,
                    crate::ui::MARK_WIDTH,
                    crate::ui::MARK_COLOR,
                )
                .await
                {
                    Some(bytes) => {
                        let note = store.act(|c| {
                            c.attach_marked_up(
                                draft,
                                format!("{stem}-marked.jpg"),
                                "image/jpeg".to_owned(),
                                &bytes,
                                original,
                            )
                        });
                        if let Err(note) = note {
                            store.say(note);
                        }
                    }
                    None => store.say("Couldn't read that picture to mark it up".to_owned()),
                }
                store.viewing.set(None);
                // What comes next is saying what to do with it.
                store.focus_composer();
            });
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let _ = (shown, strokes);
            self.viewing.set(None);
        }
    }

    pub fn remove_draft_file(&self, number: u64) {
        self.act(|c| c.remove_draft_file(number));
    }

    pub fn stop(&self, session: &str) {
        self.act(|c| c.stop(session));
    }

    /// The composer's Stop: ignored within a second of a send from this
    /// device, where it is most likely Send pressed again.
    pub fn stop_from_composer(&self, session: &str) {
        if now_ms().saturating_sub(self.sent_at.get_untracked()) < SEND_THEN_STOP_GUARD_MS {
            return;
        }
        self.stop(session);
    }

    pub fn cancel(&self, task: &str) {
        self.act(|c| c.cancel(task));
    }

    /// Make coding agent `agent` the lead of `session` and send it `text`,
    /// the owner's last request: the lead could not go on
    /// ([`Client::continue_with`]). Whether it went.
    pub fn continue_with(&self, session: &str, agent: &str, text: &str) -> bool {
        match self.act(|c| c.continue_with(session, agent, text)) {
            Ok(sent) => {
                if sent {
                    self.sent_at.set(now_ms());
                }
                sent
            }
            Err(note) => {
                self.say(note);
                false
            }
        }
    }

    /// Stop helper run `run` from its row.
    pub fn stop_run(&self, run: &str) {
        self.act(|c| c.stop_run(run));
    }

    /// Open run `run`'s view in the details pane: what it did, step by
    /// step, from its record (a phone opens the pane over the chat).
    pub fn open_run(&self, run: &str) {
        // Opened from the page with the details closed (a phone, always):
        // Back goes back to the page, not to the details' tabs.
        if untracked(|| self.open_run_id()).is_none() {
            self.run_opened_details
                .replace(!self.inspector.get_untracked());
        }
        self.act(|c| c.open_run(run));
        if self.compact.get_untracked() {
            self.sidebar.set(false);
        }
        self.inspector.set(true);
    }

    /// Close the run view: back to where it was opened from (the page, or
    /// the details pane's tabs).
    pub fn close_run(&self) {
        self.act(Client::close_run);
        self.run_pane_expanded.set(false);
        if self.run_opened_details.replace(false) {
            self.inspector.set(false);
        }
    }

    /// Whether the right pane is widened for reading a coding-agent thread.
    pub fn run_pane_expanded(&self) -> bool {
        self.run_pane_expanded.get()
    }

    /// Toggle the right pane between its comfortable reading width and wide mode.
    pub fn toggle_run_pane_expanded(&self) {
        self.run_pane_expanded.update(|wide| *wide = !*wide);
    }

    /// Show file `path` (a full path) changed: the Changes tab, on its diff
    /// when it is among the changes, else on the list.
    pub fn show_change(&self, path: &str) {
        self.close_run();
        let number = untracked(|| self.change_to_open.get()).map_or(1, |(number, _)| number + 1);
        self.change_to_open.set(Some((number, path.to_string())));
        self.show_changes();
    }

    /// The changed file the Changes tab was last asked to open, and the
    /// ask's number (see `change_to_open`).
    pub fn change_to_open(&self) -> Option<(u64, String)> {
        self.change_to_open.get()
    }

    /// The run whose view is open.
    pub fn open_run_id(&self) -> Option<String> {
        self.reads.run_view_of.get()
    }

    pub fn run_view(&self) -> RunRead {
        self.reads.run_view.get()
    }

    /// Every run the app knows, oldest first.
    pub fn all_runs(&self) -> Vec<RunSummary> {
        self.reads.runs.get()
    }

    /// The conversation on screen's participants: each coding agent
    /// session that worked in it, working ones first.
    pub fn participants(&self) -> Vec<aidaemon_client_core::participants::Participant> {
        let Some(session) = self.selected.get() else {
            return Vec::new();
        };
        let runs = self.runs_for(&session);
        self.client.with(|c| {
            aidaemon_client_core::participants::participants(
                &runs,
                c.agent_names(),
                &c.asking_runs(),
            )
        })
    }

    /// Name the agent of conversation `session` whose thread is `thread`
    /// ("Designer"; blank: back to what it was started for).
    pub fn rename_agent(&self, session: &str, thread: &str, name: String) {
        self.act(|c| c.rename_agent(session, thread, Some(name)));
    }

    /// A coding agent worked in the conversation on screen.
    pub fn has_participants(&self) -> bool {
        self.selected.get().is_some_and(|session| {
            self.reads.runs_by_session.with(|by| {
                by.get(&session)
                    .is_some_and(|runs| runs.iter().any(|run| run.agent.is_some()))
            })
        })
    }

    /// Exchange `lead_run` of team `tree` in conversation `session`: its
    /// lanes, posts and counts.
    pub fn team_view(
        &self,
        session: &str,
        tree: &str,
        lead_run: &str,
    ) -> Option<aidaemon_client_core::teams::TeamView> {
        self.client.with(|c| c.team_view(session, tree, lead_run))
    }

    /// The conversation on screen's board: each exchange of its teams that
    /// took a post, oldest first.
    pub fn board(&self) -> Vec<aidaemon_client_core::teams::BoardExchange> {
        let Some(session) = self.selected.get() else {
            return Vec::new();
        };
        self.client.with(|c| c.board(&session))
    }

    /// When run `id` last reported progress.
    pub fn run_moved(&self, id: &str) -> Option<u64> {
        self.client.with(|c| c.run_moved(id))
    }

    /// Team `tree`'s roster, when known.
    pub fn team(&self, tree: &str) -> Option<aidaemon_client_protocol::TeamSummary> {
        self.client.with(|c| c.team(tree))
    }

    /// Conversation `session`'s agents at work, for its drawer row.
    pub fn agent_work(&self, session: &str) -> Option<AgentWork> {
        agent_work(&self.runs_for(session))
    }

    // ----- Naming, archiving, undoing, waiting messages ------------------

    pub fn renaming(&self) -> Option<String> {
        self.renaming.get()
    }

    /// Choose a project for conversation `id` (its menu's "Move to
    /// project…"): the picker opens over the page (a phone's list closes
    /// for it).
    pub fn start_moving(&self, id: &str) {
        self.start_moving_all(vec![id.to_owned()]);
    }

    /// Choose one project for conversations `ids` (the picked ones'
    /// Move…).
    pub fn start_moving_all(&self, ids: Vec<String>) {
        if ids.is_empty() {
            return;
        }
        self.moving.set(ids);
        if self.compact.get_untracked() {
            self.sidebar.set(false);
        }
        self.moving_open.set(true);
    }

    /// The conversations being moved (none when no move is asked).
    pub fn moving(&self) -> Vec<String> {
        self.moving.get()
    }

    /// Put the conversations being moved in `project` (or in none). More
    /// than one: a note says how many, and the selection they came from
    /// ends.
    pub fn finish_moving(&self, project: Option<String>) {
        let ids = self.moving.get_untracked();
        for id in &ids {
            self.move_to_project(id, project.clone());
        }
        if ids.len() > 1 {
            let place = match &project {
                Some(p) => self
                    .projects()
                    .into_iter()
                    .find(|x| &x.id == p)
                    .map_or_else(|| "the project".to_owned(), |x| x.name),
                None => "no project".to_owned(),
            };
            self.say(format!("Moved {} to {place}", conversations(ids.len())));
            self.stop_picking();
        }
        self.moving.set(Vec::new());
    }

    /// Whether the project picker for a move shows.
    pub fn moving_open(&self) -> Signal<bool> {
        self.moving_open
    }

    /// The picture shown over the page, if any (a press on a sent picture
    /// opens it; Close, Escape or the backdrop closes it).
    pub fn viewing(&self) -> Signal<Option<crate::ui::Viewed>> {
        self.viewing
    }

    pub fn view_picture(&self, picture: crate::ui::Viewed) {
        self.viewing.set(Some(picture));
    }

    /// Start (`Some`) or stop editing a conversation's name.
    pub fn set_renaming(&self, id: Option<String>) {
        self.renaming.set(id);
    }

    /// Name conversation `id` (blank: back to the name from what was said).
    pub fn rename_session(&self, id: &str, title: String) {
        self.renaming.set(None);
        self.act(|c| c.rename_session(id, Some(title)));
    }

    pub fn is_archived(&self, id: &str) -> bool {
        self.row(id, |r| r.archived)
    }

    /// Archive conversation `id` or bring it back; archiving the one on
    /// screen moves to a new conversation. The note that says it was
    /// archived takes it back (Undo).
    pub fn archive_session(&self, id: &str, archived: bool) {
        let title = untracked(|| self.title(id));
        self.act(|c| c.archive_session(id, archived));
        if !archived {
            self.say("Back in your conversations");
            return;
        }
        let open = self.selected.get_untracked().as_deref() == Some(id);
        self.archived_open.set(open.then(|| id.to_owned()));
        if open {
            self.select(None);
        }
        self.toast.set(Some(crate::ui::Note {
            title: "Archived".to_owned(),
            detail: Some(title),
            undo: Some(vec![id.to_owned()]),
            ..Default::default()
        }));
    }

    /// Delete conversation `id` for good (the owner confirmed): off the
    /// screen and out of the pins now; the daemon erases it, and its
    /// `session_deleted` drops it from every client.
    pub fn delete_session(&self, id: &str) {
        if self.selected.get_untracked().as_deref() == Some(id) {
            self.select(None);
        }
        self.pins.update(|p| {
            if p.remove(id) {
                let text = p.iter().cloned().collect::<Vec<_>>().join("\n");
                let _ = nsh_core::storage::Storage::set_item(PINS_KEY, text);
            }
        });
        // The daemon's reply ("Deleted", or why not) is the note.
        self.act(|c| c.delete_session(id));
    }

    /// Undo on a note: a delete still waiting is called off (its
    /// conversations come back as they were), else archiving is taken back.
    pub fn undo(&self, ids: &[String]) {
        if self
            .deleting
            .with_untracked(|gone| ids.iter().any(|id| gone.contains(id)))
        {
            if let Some(wait) = self.delete_wait.replace(None) {
                wait.cancel();
            }
            self.deleting.set(Default::default());
            return;
        }
        self.undo_archive(ids);
    }

    /// Delete conversations `ids` for good, after a while: they leave
    /// every list now, and a note says so with Undo, which calls it off
    /// while it shows. The delete goes out when the note's time is up
    /// ([`crate::ui::UNDO_SHOWN`]), the app goes to the background, or the
    /// next delete comes.
    pub fn delete_later(&self, ids: Vec<String>) {
        if ids.is_empty() {
            return;
        }
        self.finish_deleting();
        if self
            .selected
            .get_untracked()
            .is_some_and(|open| ids.contains(&open))
        {
            self.select(None);
        }
        let one = (ids.len() == 1).then(|| untracked(|| self.title(&ids[0])));
        self.deleting.set(ids.iter().cloned().collect());
        let store = *self;
        let wait = self.owner.run(|| {
            set_timeout(crate::ui::UNDO_SHOWN, move || {
                // Its own task: let it end rather than cancel it.
                drop(store.delete_wait.replace(None));
                store.send_deletes();
            })
        });
        self.delete_wait.replace(Some(wait));
        self.toast.set(Some(crate::ui::Note {
            title: match one {
                Some(_) => "Deleted".to_owned(),
                None => format!("Deleted {}", conversations(ids.len())),
            },
            detail: one,
            undo: Some(ids),
            ..Default::default()
        }));
    }

    /// Send a waiting delete now (another delete, the app going away).
    pub fn finish_deleting(&self) {
        if let Some(wait) = self.delete_wait.replace(None) {
            wait.cancel();
        }
        self.send_deletes();
    }

    fn send_deletes(&self) {
        let ids = self.deleting.get_untracked();
        if ids.is_empty() {
            return;
        }
        for id in &ids {
            self.delete_session(id);
        }
        self.deleting.set(Default::default());
    }

    /// Take back archiving conversations `ids`: they are in the list
    /// again, and the one on screen when they were archived is again.
    pub fn undo_archive(&self, ids: &[String]) {
        for id in ids {
            self.act(|c| c.archive_session(id, false));
        }
        if let Some(open) = self.archived_open.get_untracked()
            && ids.contains(&open)
        {
            self.archived_open.set(None);
            self.select(Some(open));
        }
    }

    // ----- Picking several conversations ------------------------------------

    /// Whether the sidebar is in selection mode.
    pub fn picking(&self) -> bool {
        self.picked.with(Option::is_some)
    }

    /// Start selection mode, with `first` picked (from a row's Select) or
    /// none (the header's Select).
    pub fn start_picking(&self, first: Option<&str>) {
        self.renaming.set(None);
        self.pick_anchor.replace(first.map(str::to_owned));
        self.picked
            .set(Some(first.map(str::to_owned).into_iter().collect()));
    }

    /// What the sidebar's view lists, in its order (Select all, ranges).
    pub fn set_pick_order(&self, ids: Vec<String>) {
        self.pick_order.replace(ids);
    }

    /// Every conversation the view lists.
    pub fn pick_all(&self) {
        self.pick_only(self.pick_order.get());
    }

    /// Cmd/Ctrl-click: pick or unpick `id`, starting selection mode.
    pub fn pick_toggle(&self, id: &str) {
        if untracked(|| self.picking()) {
            self.toggle_picked(id);
        } else {
            self.start_picking(Some(id));
        }
    }

    /// Shift-click: pick every row from the anchor (the row last picked by
    /// itself, else the open conversation) to `id`, as the view orders
    /// them; the anchor stays, so another Shift-click moves the range's end.
    pub fn pick_range(&self, id: &str) {
        let anchor = self
            .pick_anchor
            .get()
            .or_else(|| self.selected.get_untracked());
        let order = self.pick_order.get();
        let at = |x: &str| order.iter().position(|o| o == x);
        let range: Vec<String> = match (anchor.as_deref().and_then(at), at(id)) {
            (Some(a), Some(b)) => order[a.min(b)..=a.max(b)].to_vec(),
            _ => vec![id.to_owned()],
        };
        if !untracked(|| self.picking()) {
            self.renaming.set(None);
            self.picked.set(Some(Default::default()));
        }
        if self.pick_anchor.get().is_none() {
            self.pick_anchor
                .replace(anchor.or_else(|| Some(id.to_owned())));
        }
        self.picked.update(|p| {
            if let Some(p) = p {
                p.extend(range);
            }
        });
    }

    /// Leave selection mode; nothing stays picked.
    pub fn stop_picking(&self) {
        if self.picked.with_untracked(Option::is_some) {
            self.picked.set(None);
        }
    }

    pub fn is_picked(&self, id: &str) -> bool {
        self.picked
            .with(|p| p.as_ref().is_some_and(|p| p.contains(id)))
    }

    /// Pick conversation `id`, or unpick it.
    pub fn toggle_picked(&self, id: &str) {
        self.pick_anchor.replace(Some(id.to_owned()));
        self.picked.update(|p| {
            if let Some(p) = p
                && !p.remove(id)
            {
                p.insert(id.to_owned());
            }
        });
    }

    /// Pick exactly `ids` (Select all: every conversation the view lists),
    /// or none.
    pub fn pick_only(&self, ids: Vec<String>) {
        self.picked.set(Some(ids.into_iter().collect()));
    }

    /// The picked conversations that still exist, in the list's order: one
    /// deleted or gone elsewhere meanwhile drops out.
    pub fn picked(&self) -> Vec<String> {
        let Some(picked) = self.picked.get() else {
            return Vec::new();
        };
        self.session_ids()
            .into_iter()
            .filter(|id| picked.contains(id))
            .collect()
    }

    /// Archive the picked conversations (`archived`), or bring them back;
    /// one note says how many, and Undo takes archiving back.
    pub fn archive_picked(&self, archived: bool) {
        let ids = untracked(|| self.picked());
        if ids.is_empty() {
            return;
        }
        for id in &ids {
            self.act(|c| c.archive_session(id, archived));
        }
        self.stop_picking();
        if !archived {
            self.say(format!("Brought back {}", conversations(ids.len())));
            return;
        }
        let open = self.selected.get_untracked().filter(|id| ids.contains(id));
        self.archived_open.set(open.clone());
        if open.is_some() {
            self.select(None);
        }
        self.toast.set(Some(crate::ui::Note {
            title: format!("Archived {}", conversations(ids.len())),
            undo: Some(ids),
            ..Default::default()
        }));
    }

    /// Pin the picked conversations (`pin`) or unpin them, on this device.
    pub fn pin_picked(&self, pin: bool) {
        let ids = untracked(|| self.picked());
        if ids.is_empty() {
            return;
        }
        self.pins.update(|p| {
            for id in &ids {
                if pin {
                    p.insert(id.clone());
                } else {
                    p.remove(id);
                }
            }
            let text = p.iter().cloned().collect::<Vec<_>>().join("\n");
            let _ = nsh_core::storage::Storage::set_item(PINS_KEY, text);
        });
        self.stop_picking();
        let verb = if pin { "Pinned" } else { "Unpinned" };
        self.say(format!("{verb} {}", conversations(ids.len())));
    }

    /// Delete the picked conversations for good (the owner confirmed).
    pub fn delete_picked(&self) {
        let ids = untracked(|| self.picked());
        if ids.is_empty() {
            return;
        }
        self.stop_picking();
        self.delete_later(ids);
    }

    /// How many conversations are archived.
    pub fn archived_count(&self) -> usize {
        self.read(|c| c.state.order.iter().filter(|id| c.is_archived(id)).count())
    }

    /// While the agent works, whether Enter queues the message (sends it
    /// after) rather than telling the running work now.
    pub fn enter_queues(&self) -> bool {
        self.enter_queues.get()
    }

    pub fn set_enter_queues(&self, queues: bool) {
        self.enter_queues.set(queues);
        let _ =
            nsh_core::storage::Storage::set_item(ENTER_QUEUES_KEY, if queues { "1" } else { "0" });
    }

    pub fn showing_archived(&self) -> bool {
        self.show_archived.get()
    }

    pub fn show_archived(&self, show: bool) {
        crate::ui::motion::next_unfold();
        self.show_archived.set(show);
    }

    /// Undo the uncommitted changes to `path` in repository `root` of the
    /// conversation on screen.
    pub fn revert_file(&self, root: &str, path: &str) {
        if let Some(session) = self.selected.get_untracked() {
            self.act(|c| c.revert_file(&session, root, path));
        }
    }

    pub fn reverting(&self) -> bool {
        self.read(Client::reverting)
    }

    /// Merge the open conversation's own worktree `root` into its checkout's
    /// branch `into` (protocol 1.69).
    pub fn merge_worktree(&self, root: &str, into: &str) {
        if let Some(session) = self.selected.get_untracked() {
            self.act(|c| c.merge_worktree(&session, root, into));
        }
    }

    /// Take the open conversation's worktree `branch` into its checkout.
    pub fn check_out_worktree(&self, root: &str, branch: &str) {
        if let Some(session) = self.selected.get_untracked() {
            self.act(|c| c.check_out_worktree(&session, root, branch));
        }
    }

    /// A worktree merge or check-out is in flight.
    pub fn worktree_busy(&self) -> bool {
        self.read(Client::worktree_busy)
    }

    /// `project`'s branches as last read, the checked-out one first.
    pub fn branches(&self, project: &str) -> Vec<aidaemon_client_protocol::BranchInfo> {
        self.read(|c| c.branches(project).to_vec())
    }

    /// Read `project`'s branches again.
    pub fn refresh_branches(&self, project: &str) {
        self.act(|c| c.refresh_branches(project));
    }

    /// The branch the new conversation on screen starts from; `None`: the
    /// checkout's own.
    pub fn start_from(&self) -> Option<String> {
        self.read(|c| c.start_from().map(str::to_owned))
    }

    pub fn set_start_from(&self, branch: Option<String>) {
        self.act(|c| c.set_start_from(branch));
    }

    /// Whether the new Code conversation on screen works in a git worktree
    /// of its own (protocol 1.69): as chosen for it, else as last chosen on
    /// this device; the project's folder by default.
    pub fn new_worktree(&self) -> bool {
        self.read(|c| c.new_worktree()).unwrap_or_else(|| {
            nsh_core::storage::Storage::get_item(NEW_WORKTREE_KEY).as_deref() == Some("1")
        })
    }

    /// Choose where the new Code conversation on screen works; remembered
    /// for the next one. Its own worktree only can start from a branch.
    pub fn set_new_worktree(&self, worktree: bool) {
        let _ = nsh_core::storage::Storage::set_item(
            NEW_WORKTREE_KEY,
            if worktree { "1" } else { "0" }.to_owned(),
        );
        self.act(|c| {
            c.set_new_worktree(Some(worktree));
            if !worktree {
                c.set_start_from(None);
            }
        });
    }

    /// The messages waiting for `session`'s running work, oldest first.
    pub fn queued(&self, session: &str) -> Vec<aidaemon_client_protocol::QueuedMessage> {
        self.read(|c| c.queued_for(session))
    }

    /// Change a waiting message's text, or take it out (`None`).
    pub fn edit_queued(&self, session: &str, message_id: u64, text: Option<String>) {
        self.act(|c| c.edit_queued(session, message_id, text));
    }

    /// Whether a waiting message can be given to the running work now.
    /// Whether the daemon deletes conversations (protocol 1.59).
    pub fn can_delete_sessions(&self) -> bool {
        self.read(|c| c.can_delete_sessions())
    }

    /// Whether the daemon supports inline memory editing and archiving (protocol 1.61).
    pub fn can_manage_memories(&self) -> bool {
        self.reads.can_manage_memories.get()
    }

    /// Whether the daemon supports memory review triage (merge, keep both, confirm; protocol 1.74).
    pub fn can_triage_memories(&self) -> bool {
        self.reads.can_triage_memories.get()
    }

    pub fn can_send_queued_now(&self) -> bool {
        self.read(|c| c.can_send_queued_now())
    }

    /// Give a message waiting for its own turn to the running work.
    pub fn send_queued_now(&self, session: &str, message_id: u64) {
        self.act(|c| c.send_queued_now(session, message_id));
    }

    pub fn resolve(&self, approval: &str, decision: ApprovalDecision) {
        self.act(|c| c.resolve(approval, decision));
    }

    pub fn resolve_elicitation(&self, approval: &str, choice_id: &str) {
        self.act(|c| c.resolve_elicitation(approval, choice_id));
    }

    /// Where this device is with a card about unlocking the Mac.
    pub fn unlock_stage(&self, approval: &str) -> Option<UnlockStage> {
        self.unlocks.with(|stages| stages.get(approval).cloned())
    }

    /// How far this device is in making its key for unlocking the Mac.
    pub fn unlock_key(&self) -> Option<UnlockKey> {
        self.unlock_key.get()
    }

    /// Let this phone approve unlocking the Mac: the phone checks the owner
    /// and makes a key, then the Mac asks for its password.
    pub fn turn_on_locked_use(&self) {
        if self.unlock_key.get_untracked() == Some(UnlockKey::Checking) {
            return;
        }
        let store = *self;
        store.unlock_key.set(Some(UnlockKey::Checking));
        // Under the store: Settings may be drawn again while the phone asks.
        self.owner.run(|| {
            spawn(async move {
                match crate::link::unlock::make_key().await {
                    Ok([public_key, code]) => {
                        store.unlock_key.set(Some(UnlockKey::Made(code)));
                        store.change_settings(SettingsChange::TurnOnLockedUse { public_key });
                    }
                    Err(why) => store.unlock_key.set(Some(UnlockKey::Failed(why))),
                }
            });
        });
    }

    /// Bring the Mac's installed part up to date: the Mac asks for its
    /// password, and this phone or another keeps its key.
    pub fn update_locked_use(&self) {
        self.unlock_key.set(None);
        self.change_settings(SettingsChange::UpdateLockedUse);
    }

    /// Stop using the locked Mac, or close the password window that waits
    /// there.
    pub fn turn_off_locked_use(&self) {
        self.unlock_key.set(None);
        self.change_settings(SettingsChange::TurnOffLockedUse);
    }

    /// Allow a card about unlocking the Mac: sign the guard's `message`. The
    /// phone checks the owner first. Held like any allowing press ([`Self::resolve_clicked`]).
    pub fn allow_unlock(&self, approval: &str, message: String) {
        if self
            .unlocks
            .with_untracked(|stages| match stages.get(approval) {
                Some(UnlockStage::Checking) => true,
                Some(UnlockStage::Sent(sent)) => *sent == message,
                _ => false,
            })
            || !self.allowing_click_armed(AnswerSurface::Card, approval)
        {
            return;
        }
        let (store, approval) = (*self, approval.to_owned());
        let set = move |approval: &str, stage| {
            store.unlocks.update(|stages| {
                stages.insert(approval.to_owned(), stage);
            });
        };
        set(&approval, UnlockStage::Checking);
        // Under the store: the card may be drawn again while the phone asks.
        self.owner.run(|| {
            spawn(async move {
                match crate::link::unlock::sign(&message).await {
                    Ok(answer) => {
                        store.act(|c| c.answer_unlock(&approval, answer));
                        set(&approval, UnlockStage::Sent(message));
                    }
                    Err(why) => set(&approval, UnlockStage::Failed(why)),
                }
            });
        });
    }

    /// An approval is being drawn on `surface` (its card, its sidebar line,
    /// the settings dialog, the command palette): its allowing answers
    /// there arm [`KEYS_ARM_AFTER_MS`] after the first time.
    pub fn answer_shown(&self, surface: AnswerSurface, approval: &str) {
        let waiting: BTreeSet<String> = self
            .client
            .with_untracked(|c| c.state.approvals.keys().cloned().collect());
        let mut arming = self.click_arming.get();
        arming.shown.retain(|(_, id), _| waiting.contains(id));
        arming.card_refs.retain(|id, _| waiting.contains(id));
        arming.card_bounds.retain(|id, _| waiting.contains(id));
        arming.card_moved_at.retain(|id, _| waiting.contains(id));
        arming
            .shown
            .entry((surface, approval.to_owned()))
            .or_insert_with(now_ms);
        self.click_arming.replace(arming);
    }

    pub fn track_approval_card(&self, approval: &str, card: ElementRef) {
        let mut arming = self.click_arming.get();
        arming.card_refs.insert(approval.to_owned(), card);
        self.click_arming.replace(arming);
    }

    /// Layout callbacks are parent-relative. Measure mounted cards in root
    /// coordinates so movement inherited from ancestors counts as well.
    pub fn measure_approval_cards(&self) {
        // Issue all reads together so every card uses the same layout commit.
        let measurements: Vec<_> = self
            .click_arming
            .get()
            .card_refs
            .into_iter()
            .map(|(id, card)| (id, card.measure()))
            .collect();
        if measurements.is_empty() {
            return;
        }
        let store = *self;
        spawn(async move {
            for (id, measurement) in measurements {
                if let Some(measurement) = measurement.await {
                    store.approval_card_layout(
                        &id,
                        Bounds {
                            origin: measurement.page,
                            size: measurement.frame.size,
                        },
                    );
                }
            }
        });
    }

    /// Actual root frame of one transcript approval card. Initial layout establishes
    /// the baseline; unchanged layout notifications do not postpone answers.
    pub fn approval_card_layout(&self, approval: &str, bounds: Bounds<Points>) {
        let mut arming = self.click_arming.get();
        arming.card_layout(approval, bounds, now_ms());
        self.click_arming.replace(arming);
    }

    /// Scrolling moves all transcript cards, but not other answer surfaces.
    pub fn transcript_moved(&self) {
        let mut arming = self.click_arming.get();
        arming.transcript_moved_at = now_ms();
        self.click_arming.replace(arming);
    }

    /// Answer an approval from `surface`; whether it was answered. Allowing
    /// waits until the approval has been shown there, and the view still,
    /// for [`KEYS_ARM_AFTER_MS`]: an approval that appears, or that the
    /// agent's view move or the transcript moving shifts, under a click or
    /// key aimed at something else answers nothing. Denying is never held.
    pub fn resolve_clicked(
        &self,
        surface: AnswerSurface,
        approval: &str,
        decision: ApprovalDecision,
    ) -> bool {
        if decision != ApprovalDecision::Deny && !self.allowing_click_armed(surface, approval) {
            return false;
        }
        self.resolve(approval, decision);
        true
    }

    /// Whether a press that allows `approval` counts yet (see
    /// [`Self::resolve_clicked`]); says why when it does not.
    fn allowing_click_armed(&self, surface: AnswerSurface, approval: &str) -> bool {
        let mut arming = self.click_arming.get();
        let armed = click_armed(&mut arming, surface, approval, now_ms());
        self.click_arming.replace(arming);
        if !armed {
            self.say_about(
                "The approval just appeared or moved: read it, then answer it again",
                approval_note(approval),
            );
        }
        armed
    }

    /// Answer a dynamic multi-choice elicitation card from `surface`; whether
    /// it was answered. Non-deny choices enforce the same click-arming guard
    /// as [`Self::resolve_clicked`]; deny choices answer at once.
    pub fn resolve_elicitation_clicked(
        &self,
        surface: AnswerSurface,
        approval: &str,
        choice_id: &str,
    ) -> bool {
        if !aidaemon_client_protocol::is_deny_choice_id(choice_id)
            && !self.allowing_click_armed(surface, approval)
        {
            return false;
        }
        self.resolve_elicitation(approval, choice_id);
        true
    }

    /// The approval of the conversation on screen that single keys answer
    /// now (its oldest, while the composer is empty): its id.
    pub fn key_approval(&self) -> Option<String> {
        let session = self.selected()?;
        let draft = self.draft();
        self.read(|c| c.key_approval(&session, &draft).map(|a| a.id))
    }

    /// Whether `key` can answer the open conversation's approval now. It
    /// reruns when a card comes into view or the conversation on screen
    /// changes, which is when the keys' arming delay starts again.
    pub fn key_answer(&self, key: &str) -> bool {
        let Some(session) = self.selected() else {
            return false;
        };
        let draft = self.draft();
        let answer = self.read(|c| c.key_answer(&session, &draft, key));
        if let Some((id, _)) = &answer {
            let shown = (session.clone(), id.clone());
            let mut arming = self.key_arming.get();
            if arming.shown.as_ref().map(|(s, i, _)| (s, i)) != Some((&shown.0, &shown.1)) {
                arming.shown = Some((shown.0, shown.1, now_ms()));
                arming.session_key = None;
                self.key_arming.replace(arming);
            }
        }
        answer.is_some()
    }

    /// Answer the conversation on screen's waiting approval with `key`
    /// (`1`, `2`, `3`); whether it did. A key pressed within
    /// [`KEYS_ARM_AFTER_MS`] of the card coming into view answers nothing:
    /// the owner was typing for something else (or was asked to, by the
    /// agent, just before the card). Allowing for the whole conversation
    /// takes its key twice.
    pub fn answer_by_key(&self, key: &str) -> bool {
        let Some(session) = self.selected_untracked() else {
            return false;
        };
        let draft = self.draft_untracked();
        let Some((id, decision)) = self
            .client
            .with_untracked(|c| c.key_answer(&session, &draft, key))
        else {
            return false;
        };
        let now = now_ms();
        let mut arming = self.key_arming.get();
        match key_press(&mut arming, &session, &id, decision, now) {
            KeyPress::TooSoon => {
                self.key_arming.replace(arming);
                self.say("The approval just appeared: press its key again to answer it");
                false
            }
            KeyPress::Again => {
                self.key_arming.replace(arming);
                if let Some(key) = aidaemon_client_core::client::key_for_approval(decision) {
                    self.say(format!("Press {key} again to allow for this conversation"));
                }
                false
            }
            KeyPress::Answer => {
                arming.session_key = None;
                self.key_arming.replace(arming);
                self.act(|c| c.answer_by_key(&session, &draft, key))
            }
        }
    }

    /// The link found no paired key on this device.
    pub fn needs_pairing(&self) {
        self.act(Client::needs_pairing);
    }

    pub fn dismiss_notice(&self) {
        self.act(|c| c.state.notice = None);
    }
}

impl Default for Store {
    fn default() -> Self {
        Self::new()
    }
}

fn pane_name(pane: Pane) -> &'static str {
    match pane {
        Pane::Sessions => "conversations",
        Pane::Chat => "chat",
        Pane::Approvals => "approvals",
        Pane::Tasks => "running work",
        Pane::Unknown => "unknown",
    }
}

/// The wall clock in milliseconds.
pub fn now_ms() -> u64 {
    nsh_core::time::unix_ms().max(0.0) as u64
}

/// The store the root provides.
pub fn store() -> Store {
    use_context::<Store>().expect("the root provides the store")
}

/// One id a line, from this device's storage.
fn stored_lines(key: &str) -> Vec<String> {
    nsh_core::storage::Storage::get_item(key)
        .unwrap_or_default()
        .lines()
        .filter(|l| !l.is_empty())
        .map(str::to_owned)
        .collect()
}

fn store_lines<'a>(key: &str, ids: impl Iterator<Item = &'a String>) {
    let text = ids.cloned().collect::<Vec<_>>().join("\n");
    let _ = nsh_core::storage::Storage::set_item(key, text);
}

/// How long after an approval card comes into view (or the conversation on
/// screen changes) its keys start answering it.
const KEYS_ARM_AFTER_MS: u64 = 1_000;
/// How long a first press of the allow-for-the-session key waits for the
/// second.
const SESSION_KEY_AGAIN_MS: u64 = 3_000;

/// See [`Store::key_answer`] and [`Store::answer_by_key`].
#[derive(Clone, Default)]
struct KeyArming {
    /// The conversation and approval the keys answer, and when it was shown.
    shown: Option<(String, String, u64)>,
    /// A first press of the session key: for which approval, and when.
    session_key: Option<(String, u64)>,
}

/// How far this device is in answering a card about unlocking the Mac.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UnlockStage {
    /// The phone is checking the owner's fingerprint, face or PIN.
    Checking,
    /// The signature of this message is on its way. A card that then asks
    /// for another message was refused, and can be signed again.
    Sent(String),
    Failed(String),
}

/// How far this device is in making its key for unlocking the Mac.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UnlockKey {
    /// The phone is checking the owner's fingerprint, face or PIN.
    Checking,
    /// Made and sent: its code, to compare with the Mac's password window.
    Made(String),
    Failed(String),
}

/// Where an approval is answered by a click or a chosen command (see
/// [`Store::resolve_clicked`]): each place arms on its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum AnswerSurface {
    /// Its card in the transcript, which moves with the transcript.
    Card,
    /// Its line in the sidebar.
    Line,
    /// The settings page's dialog asking it.
    Dialog,
    /// Its entry in the command palette.
    Palette,
}

/// See [`Store::answer_shown`] and [`Store::resolve_clicked`].
#[derive(Clone, Default)]
struct ClickArming {
    /// Each waiting approval on each surface: when it was first shown.
    shown: BTreeMap<(AnswerSurface, String), u64>,
    /// When the agent last moved the view.
    view_moved_at: u64,
    /// When the transcript on screen last moved under its cards.
    transcript_moved_at: u64,
    card_refs: BTreeMap<String, ElementRef>,
    card_bounds: BTreeMap<String, Bounds<Points>>,
    card_moved_at: BTreeMap<String, u64>,
}

impl ClickArming {
    fn card_layout(&mut self, approval: &str, bounds: Bounds<Points>, now: u64) {
        if self
            .card_bounds
            .insert(approval.to_owned(), bounds)
            .is_some_and(|old| old != bounds)
        {
            self.card_moved_at.insert(approval.to_owned(), now);
        }
    }
}

/// Whether an allowing answer to `approval` from `surface` counts at `now`.
/// An approval not seen shown there yet is being shown now.
fn click_armed(arming: &mut ClickArming, surface: AnswerSurface, approval: &str, now: u64) -> bool {
    let shown = *arming
        .shown
        .entry((surface, approval.to_owned()))
        .or_insert(now);
    let mut since = shown.max(arming.view_moved_at);
    if surface == AnswerSurface::Card {
        since = since.max(arming.transcript_moved_at).max(
            arming
                .card_moved_at
                .get(approval)
                .copied()
                .unwrap_or_default(),
        );
    }
    now.saturating_sub(since) >= KEYS_ARM_AFTER_MS
}

#[derive(Debug, PartialEq, Eq)]
enum KeyPress {
    TooSoon,
    Again,
    Answer,
}

fn key_press(
    arming: &mut KeyArming,
    session: &str,
    id: &str,
    decision: aidaemon_client_protocol::ApprovalDecision,
    now: u64,
) -> KeyPress {
    let shown_at = match &arming.shown {
        Some((s, i, at)) if s == session && i == id => *at,
        // Not seen as shown yet: it is being shown now.
        _ => {
            arming.shown = Some((session.to_owned(), id.to_owned(), now));
            arming.session_key = None;
            now
        }
    };
    if now.saturating_sub(shown_at) < KEYS_ARM_AFTER_MS {
        return KeyPress::TooSoon;
    }
    if decision != aidaemon_client_protocol::ApprovalDecision::ApproveSession {
        return KeyPress::Answer;
    }
    match &arming.session_key {
        Some((i, at)) if i == id && now.saturating_sub(*at) <= SESSION_KEY_AGAIN_MS => {
            KeyPress::Answer
        }
        _ => {
            arming.session_key = Some((id.to_owned(), now));
            KeyPress::Again
        }
    }
}

/// How long a confirmed pairing link waits for the pairing screen.
const PAIRING_LINK_KEEPS_MS: u64 = 60_000;

/// A file's link as the gateway serves it: a path under `/client/v1/`
/// without `..`, a backslash or a second `//` (machine format: a URL path).
fn gateway_file_path(url: &str) -> Option<&str> {
    let path = url.strip_prefix("/client/v1/")?;
    let clean = !path.is_empty()
        && !path.starts_with('/')
        && !path.contains("//")
        && !path.contains('\\')
        && !path.split(['/', '?']).any(|part| part == "..")
        && !url.chars().any(|c| c.is_control() || c == '@');
    clean.then_some(url)
}

/// "1 conversation", "3 conversations".
pub fn conversations(n: usize) -> String {
    if n == 1 {
        "1 conversation".to_owned()
    } else {
        format!("{n} conversations")
    }
}

#[cfg(test)]
mod key_press_tests {
    use super::{KeyArming, KeyPress, key_press};
    use aidaemon_client_protocol::ApprovalDecision::{ApproveOnce, ApproveSession};

    #[test]
    fn approval_keys_wait_for_the_card_and_session_takes_two_presses() {
        let mut arming = KeyArming::default();
        // A key the moment the card appears answers nothing.
        assert_eq!(
            key_press(&mut arming, "app:s1", "a1", ApproveOnce, 10_000),
            KeyPress::TooSoon
        );
        assert_eq!(
            key_press(&mut arming, "app:s1", "a1", ApproveOnce, 10_500),
            KeyPress::TooSoon
        );
        assert_eq!(
            key_press(&mut arming, "app:s1", "a1", ApproveOnce, 11_000),
            KeyPress::Answer
        );
        // A new card (or another conversation) arms again.
        assert_eq!(
            key_press(&mut arming, "app:s2", "a1", ApproveOnce, 11_100),
            KeyPress::TooSoon
        );
        // Allowing for the session takes its key twice, close together.
        let mut arming = KeyArming::default();
        key_press(&mut arming, "app:s1", "a2", ApproveSession, 0);
        assert_eq!(
            key_press(&mut arming, "app:s1", "a2", ApproveSession, 2_000),
            KeyPress::Again
        );
        assert_eq!(
            key_press(&mut arming, "app:s1", "a2", ApproveSession, 2_500),
            KeyPress::Answer
        );
        assert_eq!(
            key_press(&mut arming, "app:s1", "a3", ApproveSession, 3_000),
            KeyPress::TooSoon
        );
        arming.session_key = Some(("a3".into(), 3_000));
        arming.shown = Some(("app:s1".into(), "a3".into(), 0));
        assert_eq!(
            key_press(&mut arming, "app:s1", "a3", ApproveSession, 9_000),
            KeyPress::Again
        );
    }
}

#[cfg(test)]
mod click_arming_tests {
    use super::{AnswerSurface, ClickArming, click_armed};

    const CARD: AnswerSurface = AnswerSurface::Card;

    #[test]
    fn approval_buttons_wait_for_the_card_and_the_view_to_settle() {
        let mut arming = ClickArming::default();
        arming.shown.insert((CARD, "a1".into()), 10_000);
        // A click the moment the card is drawn answers nothing.
        assert!(!click_armed(&mut arming, CARD, "a1", 10_400));
        assert!(click_armed(&mut arming, CARD, "a1", 11_000));
        // The agent moves the view: the card may now sit under the
        // pointer, so its buttons wait again.
        arming.view_moved_at = 20_000;
        assert!(!click_armed(&mut arming, CARD, "a1", 20_300));
        assert!(click_armed(&mut arming, CARD, "a1", 21_000));
        // A card never seen drawn is being drawn now.
        assert!(!click_armed(&mut arming, CARD, "a2", 30_000));
        assert!(click_armed(&mut arming, CARD, "a2", 31_000));
    }

    #[test]
    fn a_card_waits_again_when_the_transcript_moves_under_it() {
        let mut arming = ClickArming::default();
        arming.shown.insert((CARD, "a1".into()), 10_000);
        arming
            .shown
            .insert((AnswerSurface::Line, "a1".into()), 10_000);
        assert!(click_armed(&mut arming, CARD, "a1", 12_000));
        // New text above the card pushes it down (or the list scrolls).
        arming.transcript_moved_at = 15_000;
        assert!(!click_armed(&mut arming, CARD, "a1", 15_500));
        assert!(click_armed(&mut arming, CARD, "a1", 16_000));
        // The sidebar line does not move with the transcript.
        assert!(click_armed(&mut arming, AnswerSurface::Line, "a1", 15_500));
    }

    #[test]
    fn only_changed_cards_rearm_after_initial_layout() {
        use nsh_core::prelude::*;
        let mut arming = ClickArming::default();
        let bounds = Bounds {
            origin: Point::new(Points(10.0), Points(20.0)),
            size: nsh_core::Size::new(Points(200.0), Points(100.0)),
        };
        for id in ["a1", "a2"] {
            arming.shown.insert((CARD, id.into()), 10_000);
            arming.card_layout(id, bounds, 12_000);
            assert!(click_armed(&mut arming, CARD, id, 12_000));
        }
        arming.card_layout("a1", bounds, 15_000);
        assert!(click_armed(&mut arming, CARD, "a1", 15_000));
        let mut moved = bounds;
        moved.origin.y = Points(30.0);
        arming.card_layout("a2", moved, 15_000);
        assert!(!click_armed(&mut arming, CARD, "a2", 15_500));
        assert!(click_armed(&mut arming, CARD, "a1", 15_500));
        assert!(click_armed(&mut arming, CARD, "a2", 16_000));
        moved.size.height = Points(120.0);
        arming.card_layout("a2", moved, 17_000);
        assert!(!click_armed(&mut arming, CARD, "a2", 17_500));
        arming
            .shown
            .insert((AnswerSurface::Line, "a2".into()), 10_000);
        assert!(click_armed(&mut arming, AnswerSurface::Line, "a2", 17_500));
    }

    #[test]
    fn each_surface_arms_from_when_it_showed_the_approval() {
        let mut arming = ClickArming::default();
        arming.shown.insert((CARD, "a1".into()), 10_000);
        // Long seen as a card, it just appeared in the palette (or a
        // dialog): Enter there the same moment answers nothing.
        for surface in [AnswerSurface::Palette, AnswerSurface::Dialog] {
            assert!(!click_armed(&mut arming, surface, "a1", 20_000));
            assert!(click_armed(&mut arming, surface, "a1", 21_000));
        }
    }
}

#[cfg(test)]
mod file_link_tests {
    use super::gateway_file_path;

    #[test]
    fn a_file_link_stays_on_the_gateway() {
        assert!(gateway_file_path("/client/v1/files/f_1?sig=ab12").is_some());
        for url in [
            "@evil.example.invalid/x",
            ".evil.example.invalid/x",
            "//evil.example.invalid/x",
            "/client/v1//evil.example.invalid/x",
            "/client/v1/../../x",
            "/client/v1/files/a@evil.example.invalid",
            "https://evil.example.invalid/client/v1/files/x",
            "/client/v1/",
        ] {
            assert!(gateway_file_path(url).is_none(), "{url}");
        }
    }
}

/// What a note about approval `id` names, so it leaves once the approval
/// is answered ([`Store::withdraw_note`]).
pub fn approval_note(id: &str) -> String {
    format!("approval:{id}")
}

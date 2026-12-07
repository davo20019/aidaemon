//! The `cli_agent` tool: runs coding agents (Claude Code, Codex, ...) on
//! a prompt, in the foreground or background, and reports what they did.

use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock, Weak};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::sync::{Mutex, Semaphore, mpsc};
use tracing::{info, warn};
use uuid::Uuid;

use crate::background_run::BackgroundRun;
use crate::spawn::{ConversationRequest, ConversationRuntime};
use crate::tools::cli_agent_left_running as left_running;
use crate::tools::traits::{
    DynamicCliAgent, Message, Tool, ToolArgumentContractViolation, ToolCallAccessManifest,
    ToolCallContext, ToolCallMetadata, ToolCallOutcome, ToolCallSemantics, ToolCapabilities,
    ToolOutcomeStatus, ToolTargetHint, ToolTargetHintKind, ToolVerificationMode,
};
use crate::turn::execution_state::TargetScope;
use crate::turn::validation_state::{
    ExecutorHandoff, TaskValidationOutcome, derive_executor_step_result,
    persist_executor_handoff_context, persist_executor_result_context,
};
use aidaemon_channels::ports::OutboundRouter;
use aidaemon_core::card::Step;
use aidaemon_events::text::{truncate_str, truncate_with_note};
use aidaemon_tools::backend::SharedExecutionBackend;
use aidaemon_tools::permission_bypass::strip_permission_bypass_flags;
#[cfg(test)]
use aidaemon_tools::permission_bypass::without_permission_bypass;
use aidaemon_tools::semantics::UserRole;
use aidaemon_tools::status::StatusUpdate;
use aidaemon_tools::text::floor_char_boundary;
use aidaemon_tools::{BackendFileType, BackendPath, ExecutionRequest, ProcessHandle};

mod args;
mod background;
mod ceiling;
mod claims;
mod continuity;
mod conversation_messages;
mod conversation_worktree;
pub use conversation_worktree::{conversation_branch_prefix, is_conversation_branch};
mod delivery;
mod launch;
mod output;
mod peers;
mod prepare;
mod progress;
mod prompt;
mod queue;
mod receipts;
mod registry;
mod run;
mod shared_files;
mod state;
mod team;
#[cfg(test)]
mod tests;
mod tool_impl;
mod watch;

pub use crate::tools::cli_agent_left_running::{
    LeftRunning, LeftRunningProcess, OrphanCleanup, OrphanTimings, stop_tagged_orphan,
    stop_tagged_orphan_timed, tagged_alive,
};
pub use background::DrainReport;
pub use output::{DB_PROBE_WRITE_FLAGS, db_probe_writes};
pub use progress::{LEFT_RUNNING_AT_RESTART, RunProgress, STOPPED_BY_RESTART, why_unfinished};
pub use state::{cli_agent_task_id, is_cli_agent_run};

use args::*;
use claims::*;
use delivery::*;
use launch::*;
use output::*;
use receipts::*;
use run::*;
use state::*;
use watch::*;

pub use crate::stores::CliAgentStore;

/// `[cli_agents]`: the coding agents the daemon may run, and their limits.
#[derive(Debug, Deserialize, Clone)]
pub struct CliAgentsConfig {
    #[serde(default = "default_cli_agents_enabled")]
    pub enabled: bool,
    #[serde(default = "default_cli_agents_timeout_secs")]
    pub timeout_secs: u64,
    #[serde(default = "default_cli_agents_max_output_chars")]
    pub max_output_chars: usize,
    /// Max concurrent CLI agent processes across every conversation.
    #[serde(default = "default_cli_agents_max_concurrent")]
    pub max_concurrent: usize,
    /// An optional total-time cap for a CLI agent running in the background
    /// (paused while waiting on an owner approval card); 0, the default, is
    /// none: work that still makes output may run for hours, and
    /// `idle_timeout_secs` stops a stalled one.
    #[serde(default = "default_cli_agents_background_timeout_secs")]
    pub background_timeout_secs: u64,
    /// Maximum silent interval without stdout/stderr output before a
    /// background CLI agent is terminated as stalled (paused while waiting
    /// on an owner approval card).
    #[serde(default = "default_cli_agents_idle_timeout_secs")]
    pub idle_timeout_secs: u64,
    #[serde(default)]
    pub tools: HashMap<String, CliToolConfig>,
    /// `[cli_agents.permissions]`: the owner's mode per agent, by name
    /// (`same`, `checked`, `every_command`, `full_access`), read through
    /// [`crate::permissions`]; never more than AIDaemon's level allows.
    #[serde(default)]
    pub permissions: HashMap<String, String>,
    /// Whether a coding-agent conversation (the app's Code tab) that changes
    /// a git checkout works in a git worktree of its own, on a branch named
    /// for it, until that branch is merged, when it did not choose (each
    /// conversation may: `send_message` `worktree`). Off, the default: it
    /// works in the checkout, and gets a worktree only while another
    /// conversation's run holds the folder.
    #[serde(default = "default_conversation_worktrees")]
    pub conversation_worktrees: bool,
    /// How many conversations' worktrees are kept, the most recently used;
    /// beyond it the others are released (their work committed to their
    /// branch, which stays; the conversation's next message checks it out
    /// again). 0: none is released for this reason. As Codex keeps its 15
    /// most recent worktrees.
    #[serde(default = "default_conversation_worktree_limit")]
    pub conversation_worktree_limit: usize,
    /// The command each new conversation worktree of a project runs before
    /// its agent starts, by the project's folder (`pnpm install`,
    /// `./script/setup.sh`): the owner's, never one a repository supplies.
    /// It runs in the worktree, given `AIDAEMON_WORKTREE_PATH`,
    /// `AIDAEMON_ROOT_PATH` (the checkout) and `AIDAEMON_PORT`.
    #[serde(default)]
    pub worktree_setup: HashMap<String, String>,
}

impl Default for CliAgentsConfig {
    fn default() -> Self {
        Self {
            enabled: default_cli_agents_enabled(),
            timeout_secs: default_cli_agents_timeout_secs(),
            max_output_chars: default_cli_agents_max_output_chars(),
            max_concurrent: default_cli_agents_max_concurrent(),
            background_timeout_secs: default_cli_agents_background_timeout_secs(),
            idle_timeout_secs: default_cli_agents_idle_timeout_secs(),
            tools: HashMap::new(),
            permissions: HashMap::new(),
            conversation_worktrees: default_conversation_worktrees(),
            conversation_worktree_limit: default_conversation_worktree_limit(),
            worktree_setup: HashMap::new(),
        }
    }
}

fn default_conversation_worktrees() -> bool {
    false
}

fn default_conversation_worktree_limit() -> usize {
    15
}

fn default_cli_agents_enabled() -> bool {
    false
}

fn default_cli_agents_timeout_secs() -> u64 {
    600
}
fn default_cli_agents_max_output_chars() -> usize {
    16000
}
fn default_cli_agents_max_concurrent() -> usize {
    DEFAULT_MAX_CONCURRENT
}
fn default_cli_agents_background_timeout_secs() -> u64 {
    DEFAULT_BACKGROUND_TIMEOUT_SECS
}
fn default_cli_agents_idle_timeout_secs() -> u64 {
    DEFAULT_IDLE_TIMEOUT_SECS
}

/// One `[cli_agents.tools.<name>]` entry.
#[derive(Debug, Deserialize, Clone)]
pub struct CliToolConfig {
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub timeout_secs: Option<u64>,
    #[serde(default)]
    pub max_output_chars: Option<usize>,
    /// The protocol it speaks when it is not one the daemon already knows:
    /// `"acp"` (the Agent Client Protocol) hosts it, every action it takes
    /// asked first.
    #[serde(default)]
    pub protocol: Option<String>,
}

/// Interval for emitting progress updates (avoid spamming the channel).
#[cfg(test)]
const PROGRESS_INTERVAL: Duration = Duration::from_millis(25);
#[cfg(not(test))]
const PROGRESS_INTERVAL: Duration = Duration::from_secs(2);

/// How long `action="check"` waits for a running task to finish before it
/// reports "still running". A check that answers at once invites a model to
/// poll in a tight loop, each poll re-billing the whole context (live
/// 2026-11-11: ten checks in 36 s, ~685k input tokens, while Codex worked for
/// six minutes). Waiting turns each check into a long poll that returns the
/// moment the task ends.
#[cfg(test)]
const CHECK_WAIT: Duration = Duration::from_millis(600);
#[cfg(not(test))]
const CHECK_WAIT: Duration = Duration::from_secs(60);

/// How long a `check` waits: the call's `wait_s`, never shorter than the
/// default long poll ([`CHECK_WAIT`]: a shorter one would invite the tight
/// loop it prevents) nor longer than the terminal's call maximum. A run
/// that takes 20 minutes is then one check, not twenty, and never trips the
/// same-call guard (eight identical checks).
fn check_wait(wait_s: Option<u64>) -> Duration {
    wait_s.map_or(CHECK_WAIT, |secs| {
        Duration::from_secs(secs).clamp(CHECK_WAIT, crate::tools::terminal::MAX_CALL_WAIT)
    })
}

/// Loop detection: window size for tracking recent lines
const LOOP_DETECTION_WINDOW: usize = 100;

/// Loop detection: threshold - if same line appears this many times in window, it's a loop
const LOOP_DETECTION_THRESHOLD: usize = 50;

/// Max concurrent CLI agent processes, across every conversation: room for
/// each kind of agent in two conversations at once (as `spawn_agent` runs up
/// to six tasks).
const DEFAULT_MAX_CONCURRENT: usize = 6;

/// Default total-time cap for a background CLI agent: none (0). Its idle
/// limit is what stops it; an owner who wants a cap sets one.
const DEFAULT_BACKGROUND_TIMEOUT_SECS: u64 = 0;

/// The total-time cap on one background run: none unless the owner set
/// `background_timeout_secs`, and then never shorter than the call's own
/// timeout.
pub(super) fn background_cap(configured: Duration, call: Duration) -> Option<Duration> {
    (!configured.is_zero()).then(|| configured.max(call))
}

/// Default silent-idle limit for a background CLI agent (10 minutes).
const DEFAULT_IDLE_TIMEOUT_SECS: u64 = 600;

/// Max enriched prompt size (16 KB)
const MAX_PROMPT_SIZE: usize = 16384;

/// Max git diff size to append to results (4 KB)
const MAX_DIFF_SIZE: usize = 4096;

/// Typed pre-launch refusal reason, carried via task-local state so
/// `cli_agent_outcome` never guesses refusal classification from output text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PrelaunchRefusal {
    /// Policy, mode, permission, or dirty-worktree refusal (permanent).
    Policy,
    /// Temporary contention: overlapping working-dir claim or concurrency cap.
    Contention,
}

tokio::task_local! {
    /// Set by the call when it leaves its work running in the background
    /// (started async, moved to background, or a check of a task still
    /// running), so the outcome is typed from what the call did, never
    /// guessed from its text (a finished agent's output can say anything).
    static LEFT_IN_BACKGROUND: std::cell::Cell<bool>;
    /// Set by a call that observed a background task's end (a check that
    /// returned its finished result, or a cancel), so the run knows the job
    /// it launched is no longer running.
    static BACKGROUND_SETTLED: std::cell::Cell<bool>;
    /// Set by a run that finished in the call and whose change receipt
    /// shows it changed its write roots: its outcome carries those typed
    /// effects, so the dispatcher treats what it set up like any call's.
    static RUN_CHANGED_LOCALLY: std::cell::Cell<bool>;
    /// Set by a run that finished in the call after acting through its peer
    /// tree (launched a peer, posted to the board, sent a file): even a
    /// read-only run then took work on, not only looked.
    static RUN_ACTED_THROUGH_PEERS: std::cell::Cell<bool>;
    /// The name of the run this call left in the background, when it
    /// started or moved one there.
    static BACKGROUND_RUN_LABEL: std::cell::RefCell<Option<String>>;
    /// Set when no agent ever started: every configured agent failed to
    /// launch (a typed [`CliAgentUnavailableError`]), or the launcher exited
    /// 127 before the agent wrote anything ([`exited_before_agent_output`]).
    static NEVER_STARTED: std::cell::Cell<bool>;
    /// Set when `action="run"` refused to launch due to a policy/mode check
    /// or working-dir/concurrency contention.
    static REFUSED_BEFORE_LAUNCH: std::cell::Cell<Option<PrelaunchRefusal>>;
}

/// Record that `action="run"` was refused before launching a process.
fn mark_refused_before_launch(kind: PrelaunchRefusal) {
    let _ = REFUSED_BEFORE_LAUNCH.try_with(|slot| slot.set(Some(kind)));
}

/// Record that no agent started for this call.
fn mark_never_started() {
    let _ = NEVER_STARTED.try_with(|flag| flag.set(true));
}

/// Record the run this call left in the background, by its name.
fn mark_background_run(label: &str) {
    mark_left_in_background();
    let _ = BACKGROUND_RUN_LABEL.try_with(|slot| *slot.borrow_mut() = Some(label.to_string()));
}

/// Record that this call's finished run changed its write roots.
fn mark_run_changed_locally() {
    let _ = RUN_CHANGED_LOCALLY.try_with(|flag| flag.set(true));
}

/// Record that this call's finished run acted through its peer tree.
fn mark_run_acted_through_peers() {
    let _ = RUN_ACTED_THROUGH_PEERS.try_with(|flag| flag.set(true));
}

/// Record that this call left its work running in the background.
fn mark_left_in_background() {
    let _ = LEFT_IN_BACKGROUND.try_with(|flag| flag.set(true));
}

/// Record that this call observed a background task's end.
fn mark_background_settled() {
    let _ = BACKGROUND_SETTLED.try_with(|flag| flag.set(true));
}

/// What a delegated CLI agent's sandbox lets it do, as the adapters below
/// enforce it (`apply_read_only_cli_adapter`, `apply_scoped_cli_adapter`:
/// the network off, only `:minimal` plus the run's own paths reachable).
/// Why a run is refused while the daemon shuts down.
const SHUTTING_DOWN: &str = "The daemon is shutting down, so no coding agent starts now. \
     Try again once it is back up.";

/// How long a drained run's end gets to be recorded after its process was
/// told to stop ([`CliAgentTool::shutdown_drain`]).
const DRAIN_RECORD_WAIT: Duration = Duration::from_secs(3);

pub const CLI_SANDBOX: crate::helper_run::CliSandbox = crate::helper_run::DELEGATED_CLI_SANDBOX;

pub struct CliAgentTool {
    /// Stored facts handed to delegated agents, when the daemon's own memory
    /// keeps them.
    context_facts: Option<Arc<dyn crate::tools::traits::FactStore>>,
    /// Project memory, handed to delegated agents of a turn in a project.
    project_notes: Option<Arc<aidaemon_memory::project::ProjectNotes>>,
    backend: SharedExecutionBackend,
    // MUST be std::sync::RwLock because schema() is sync
    tools: Arc<std::sync::RwLock<HashMap<String, CliToolEntry>>>,
    tool_names: Arc<std::sync::RwLock<Vec<String>>>,
    running: Arc<Mutex<HashMap<String, RunningCliAgent>>>, // task_id -> RunningCliAgent
    completed: Arc<Mutex<HashMap<String, CompletedCliAgent>>>, // task_id -> finalized output
    working_dir_claims: Arc<WorkingDirClaims>, // normalized dir -> claim (std Mutex: see WorkingDirClaimGuard)
    /// Wakes folder waiters whenever a claim is released or a run finishes.
    claims_changed: Arc<tokio::sync::Notify>,
    state: Arc<dyn CliAgentStore>,
    default_timeout: Duration,
    background_timeout: Duration,
    idle_timeout: Duration,
    default_max_output: usize,
    max_concurrent: usize,
    /// [`CliAgentsConfig::conversation_worktrees`].
    conversation_worktrees: bool,
    /// [`CliAgentsConfig::conversation_worktree_limit`].
    conversation_worktree_limit: usize,
    /// [`CliAgentsConfig::worktree_setup`], by canonical project folder.
    worktree_setup: HashMap<String, String>,
    concurrency_limiter: Arc<Semaphore>,
    hub: OnceLock<Weak<dyn OutboundRouter>>,
    /// The runtime's run records: an agent left running in the background is
    /// a run there, shown on its turn's card. Wired via [`Self::set_runs`].
    runs: OnceLock<Arc<crate::run_state::RunStates>>,
    /// The session checklists a background run's turn waits on.
    plan_store: OnceLock<Arc<aidaemon_work::plans::PlanStore>>,
    /// Re-enter the root agent when background delegation completes so the
    /// delegated step advances the original user outcome instead of ending it.
    agent: OnceLock<Weak<dyn ConversationRuntime>>,
    reengagements: Arc<Mutex<HashMap<String, VecDeque<Instant>>>>,
    /// The coding agents it knows: how each is launched in each mode.
    coding_agents: aidaemon_coding_agents::CodingAgents,
    /// The owner's choice per agent and AIDaemon's level, which caps it:
    /// the daemon's shared value once [`Self::set_permissions`] wires it.
    permissions: Arc<OnceLock<crate::permissions::Permissions>>,
    /// Daemon-hosted MCP peer coordinator so CLI agents can delegate to and
    /// communicate with sibling CLIs (including in direct-agent mode).
    peer_coord: OnceLock<Arc<peers::PeerCoordinator>>,
    /// The daemon is shutting down ([`CliAgentTool::shutdown_drain`]): no
    /// run starts, and a run that ends cut off stays on record for the next
    /// boot.
    draining: Arc<AtomicBool>,
}

/// What the owner is told of their message to team member `name`
/// ([`aidaemon_coding_agents::peer::OwnerDelivery`]).
pub(super) fn owner_delivery_reply(
    name: &str,
    delivery: &aidaemon_coding_agents::peer::OwnerDelivery,
) -> String {
    use aidaemon_coding_agents::peer::OwnerDelivery;
    match delivery {
        OwnerDelivery::Resumed { .. } => {
            format!("{name} goes on with your message, with its team.")
        }
        OwnerDelivery::Held => format!(
            "{name} is working: your message is on its team's board, and it goes on with it once this work ends."
        ),
        OwnerDelivery::OnBoard => {
            format!("{name} has no session to go on in: your message is on its team's board.")
        }
    }
}

#[cfg(test)]
mod check_wait_tests {
    use super::*;

    #[test]
    fn a_check_waits_as_asked_within_the_long_poll_and_the_call_maximum() {
        assert_eq!(check_wait(None), CHECK_WAIT);
        // Shorter than the long poll would invite tight polling.
        assert_eq!(check_wait(Some(0)), CHECK_WAIT);
        assert_eq!(check_wait(Some(600)), Duration::from_secs(600));
        assert_eq!(
            check_wait(Some(24 * 3600)),
            crate::tools::terminal::MAX_CALL_WAIT
        );
    }
}

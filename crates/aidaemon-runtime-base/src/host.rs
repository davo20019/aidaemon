//! What the turn runtime asks of its host: a few cohesive traits the daemon's
//! agent implements, so the runtime's handlers run on any host that supplies
//! the same parts.
//!
//! - [`TurnStores`]: the conversation's durable state (dialogue state and the
//!   event log).
//! - [`TurnWorkspace`]: where the turn's file work happens (the execution
//!   backend and the configured project roots).
//! - [`DecisionRecorder`]: where the turn's decision points go.
//! - [`EngineContext`]: what the turn engine is handed with the agent (the
//!   daemon's paths, the engine settings, the run store, the approval chat
//!   and a child's links to its parent).
//! - [`TurnServices`]: the registries and per-run handles a turn uses (the
//!   task registry, plans, MCP tools, transcript writes, cancellation, the
//!   interactive slot and the turn's limits).
//! - [`EngineHostOps`]: what only the host can do for the engine (trace
//!   export, computer use).
//! - [`TurnHost`]: all of the above plus the agent's turn runtime and who
//!   the agent is; the turn's handlers in this crate run on it.

use aidaemon_events::EventStore;
use aidaemon_events::stores::{DialogueStateStore, MessageStore};
use aidaemon_tools::ExecutionBackend;

/// The conversation's durable state: per-session dialogue state and the
/// event log the turn records into and rebuilds from.
pub trait TurnStores: Send + Sync {
    /// Per-session dialogue state (open request, open question, last turns).
    fn dialogue_states(&self) -> &dyn DialogueStateStore;
    /// The conversation's messages and its durable context boundary.
    fn messages(&self) -> &dyn MessageStore;
    /// The rendered core prompts, by hash, for replaying past model calls.
    fn prompt_snapshots(&self) -> &dyn aidaemon_events::stores::PromptSnapshotStore;
    /// Tasks (a mandate executor's prompt reads the task it was claimed for).
    fn tasks(&self) -> &dyn aidaemon_work::stores::TaskStore;
    /// Mandates (a mandate worker's prompt reads its authority and history).
    fn mandates(&self) -> &dyn aidaemon_work::stores::MandateStore;
    /// The conversation's cumulative summaries.
    fn summaries(&self) -> &dyn aidaemon_events::stores::ConversationSummaryStore;
    /// Goals (a goal's bound workspace scopes its tasks' turns).
    fn goals(&self) -> &dyn aidaemon_work::stores::GoalStore;
    /// Projects (a conversation placed in a project with a folder works
    /// there).
    fn projects(&self) -> &dyn aidaemon_work::stores::WorkCoordinationStore;
    /// The work stores beyond the conversation: tasks and their activity
    /// log, goals' schedules and runs, a scheduled run's persisted budget
    /// state, and the notices delivered to the owner.
    fn work(&self) -> &dyn aidaemon_work::scheduler::SchedulerStore;
    /// Token usage, and the mandate runs' token leases.
    fn token_usage(&self) -> &dyn aidaemon_events::provider::TokenUsageStore;
    /// The bots added at runtime.
    fn dynamic_bots(&self) -> &dyn aidaemon_channels::hub::DynamicBotStore;
    /// The event log.
    fn events(&self) -> &EventStore;
    /// A shared handle to the event log, for emitters and spawned work.
    fn event_log(&self) -> std::sync::Arc<EventStore>;
}

/// Where the turn's file work happens.
pub trait TurnWorkspace: Send + Sync {
    /// The execution backend file and command work runs on.
    fn execution_backend(&self) -> &dyn ExecutionBackend;
    /// Configured project roots path references resolve against.
    fn project_roots(&self) -> &[String];
    /// Where a conversation placed in a project works when that is not the
    /// project's folder (its own git worktree); `None` on a host without
    /// conversation worktrees.
    fn conversation_workspaces(&self) -> Option<std::sync::Arc<dyn ConversationWorkspaces>> {
        None
    }
}

/// Where a conversation's own turns work instead of its project's folder:
/// the git worktree the owner chose for it (or the one it already works
/// in), the same one its coding agents use.
#[async_trait::async_trait]
pub trait ConversationWorkspaces: Send + Sync {
    /// Where conversation `session_id`, placed in a project whose folder is
    /// `folder`, works now; `None`: in `folder` itself. Making the worktree
    /// the first time is part of the answer.
    async fn place(&self, session_id: &str, folder: &str) -> Option<ConversationWorkPlace>;
}

/// A conversation's working folder other than its project's, and what the
/// model is told about it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConversationWorkPlace {
    /// The folder the turn works in.
    pub dir: String,
    /// What the model is told: whose worktree it is, its branch, and what
    /// a fresh checkout lacks.
    pub note: String,
}

pub use crate::decisions::DecisionRecorder;

/// What the turn engine is handed with the agent.
pub trait EngineContext: Send + Sync {
    /// The daemon's own paths (config, data, logs), which file policy and
    /// path classification read.
    fn daemon_paths(&self) -> &aidaemon_tools::path_class::DaemonPaths;
    /// The durable kernel run store, when runs are recorded.
    fn run_store(&self) -> Option<&std::sync::Arc<aidaemon_store_sqlite::SqliteStore>>;
    /// The chat whose approval grants a child's turns share; `None` for a
    /// root agent (its own session's grants apply).
    fn approval_session_id(&self) -> Option<&str>;
    /// A spawned child's progress clock, read by its parent's watchdog.
    fn child_progress(&self) -> Option<&aidaemon_channels::owner_wait::ProgressClock>;
    /// Set once this agent's turn read untrusted content; its parent reads it.
    fn untrusted_read_flag(&self) -> &std::sync::Arc<std::sync::atomic::AtomicBool>;
    /// The sub-agents running for the requests of this agent's tree.
    fn running_children(&self) -> &std::sync::Arc<crate::spawn::RunningChildren>;
    /// How the file tools treat the host's own and secret files.
    fn file_policy(&self) -> std::sync::Arc<dyn aidaemon_tools::FilePolicy>;
}

/// The limits one turn runs under.
#[derive(Debug, Clone, Copy, Default)]
pub struct TurnLimits {
    /// The configured per-call model timeout (`None`: the engine default).
    pub llm_call_timeout: Option<std::time::Duration>,
    /// The token budget of one task.
    pub task_token_budget: Option<u64>,
    /// How many sub-agents one request's tree may run.
    pub spawn_family: crate::authority::SpawnFamilyLimits,
    /// How deep a tree of sub-agents may grow (0 is the root agent).
    pub max_depth: usize,
    /// The most iterations a specialist may declare for a child.
    pub max_iterations_cap: usize,
    /// The longest timeout, in seconds, a specialist may declare for a child.
    pub timeout_cap_secs: u64,
    /// Where a child's reply is cut before its parent reads it
    /// (`[subagents] max_response_chars`): what the child is told.
    pub child_reply_chars: usize,
}

/// The registries and per-run handles a turn uses.
#[async_trait::async_trait]
pub trait TurnServices: Send + Sync {
    /// The running tasks of every chat (`/tasks`, cancel).
    fn task_registry(&self) -> Option<&std::sync::Arc<aidaemon_channels::tasks::TaskRegistry>>;
    /// The task plans, when plans are enabled.
    async fn plan_store(&self) -> Option<std::sync::Arc<aidaemon_work::plans::PlanStore>>;
    /// The available MCP tool named `name`, if a connected server offers it.
    async fn mcp_tool(&self, name: &str)
    -> Option<std::sync::Arc<dyn aidaemon_tools::OutcomeTool>>;
    /// The MCP tools `user_message` calls for (their servers' triggers).
    async fn mcp_tools_matching(
        &self,
        user_message: &str,
    ) -> Vec<std::sync::Arc<dyn aidaemon_tools::OutcomeTool>>;
    /// The names of every tool the MCP servers serve.
    async fn mcp_tool_names(&self) -> Vec<String>;
    /// Connector origin tag (e.g. `"google:personal"`) for the MCP server that
    /// owns `name`, when configured.
    async fn mcp_tool_origin(&self, _name: &str) -> Option<String> {
        None
    }
    /// Where a turn's memory side effects go (extraction, summaries,
    /// learning).
    fn transcript_writes(&self) -> std::sync::Arc<dyn crate::memory_port::MemoryWrites>;
    /// Cancels this agent's run (a child or a background task).
    fn cancel_token(&self) -> Option<&tokio_util::sync::CancellationToken>;
    /// The local model slot an interactive turn pins to keep its cache warm.
    fn interactive_slot(&self) -> Option<u32>;
    /// The limits this agent's turns run under.
    fn turn_limits(&self) -> TurnLimits;
}

/// What only the host can do for the turn engine.
#[async_trait::async_trait]
pub trait EngineHostOps: Send + Sync {
    /// Where kernel runs are traced (an OTLP export), if anywhere.
    fn trace_sink(&self) -> Option<std::sync::Arc<dyn aidaemon_core::EventSink>>;
    /// Report the messages actually sent for a model call of `run` to the
    /// trace export: only these show what the model received.
    fn observe_sent(&self, run: aidaemon_core::RunId, messages: &[serde_json::Value]);
    /// Computer use's per-task state, when the host runs computer use.
    fn computer_use(&self) -> Option<std::sync::Arc<dyn ComputerUseState>>;
}

/// What a computer-use GUI loop records per task, as the turn engine reads
/// it: the vision model the task is pinned to, and whether its last
/// coordinate click is still unconfirmed.
#[async_trait::async_trait]
pub trait ComputerUseState: Send + Sync {
    /// Consume a transient observation once, bound to its originating task and session.
    async fn take_frame(
        &self,
        _task_id: &str,
        _session_id: &str,
        _resource_id: &str,
    ) -> Option<Vec<u8>> {
        None
    }

    /// The model the task is pinned to, if a GUI loop pinned one.
    async fn pinned_model(&self, task_id: &str) -> Option<String>;
    /// A coordinate click of the task landed and no follow-up observation
    /// has confirmed it yet.
    async fn has_unverified_coordinate_click(&self, task_id: &str) -> bool;
    /// The owner's phone unlocked this Mac for a task, for the apps on its
    /// card only.
    fn screen_unlocked(&self) -> bool {
        false
    }
}

/// The host a turn runs on: its stores, workspace and decision record, the
/// agent's `TurnRuntime` and where the agent stands in its tree.
#[async_trait::async_trait]
pub trait TurnHost:
    TurnStores + TurnWorkspace + DecisionRecorder + EngineContext + TurnServices + EngineHostOps
{
    /// The agent's turn settings and caches.
    fn turn_runtime(&self) -> &crate::turn_runtime::TurnRuntime;
    /// Whether this agent works for another (a spawned child, or a mandate's
    /// worker): its transcript is an authority envelope, not a conversation
    /// with the user.
    fn is_worker(&self) -> bool;
    /// The mandate run this agent works in, if it is a mandate's worker.
    fn mandate_execution(&self) -> Option<&crate::turn_runtime::MandateExecutionFence>;
    /// Whether this agent is a mandate's worker (bound to one decision
    /// cycle's run).
    fn works_for_mandate(&self) -> bool {
        self.mandate_execution().is_some()
    }
    /// The configured persona: the base of the system prompt.
    fn persona(&self) -> &str;
    /// The specialists a parent may name, with their descriptions.
    fn specialist_kinds(&self) -> Vec<(String, String)>;
    /// The bundled specialists only (no user overrides), for a mandate
    /// worker's prompt.
    fn bundled_specialist_kinds(&self) -> Vec<(String, String)>;
    /// The memory system serving the agent's turns.
    fn memory_plugin(&self) -> &dyn crate::memory_port::MemoryPlugin;
    /// Whether the memory system is the daemon's own.
    fn memory_is_daemons_own(&self) -> bool {
        self.memory_plugin().is_daemons_own()
    }
    /// Whether the memory system serves the daemon tool `name` itself.
    fn memory_owns_daemon_tool(&self, name: &str) -> bool {
        self.memory_plugin().owned_daemon_tools().contains(&name)
    }
    /// A shared handle to the execution backend.
    fn execution_backend_handle(&self) -> aidaemon_tools::backend::SharedExecutionBackend;
    /// What a spawned child inherited from the turn that spawned it; `None`
    /// for a root agent.
    fn inherited_authority(&self) -> Option<&crate::authority::InheritedAuthority>;
    /// The agent's role in its tree.
    fn role(&self) -> aidaemon_events::traits::AgentRole;
    /// The goal a task lead works for.
    fn goal_id(&self) -> Option<&str>;
    /// The project scope a spawned child was handed.
    fn inherited_project_scope(&self) -> Option<&str>;
    /// Where received attachments are saved: daemon storage, never a project.
    fn inbox_dir(&self) -> Option<&std::path::Path>;
    /// How deep this agent is in its tree (0 is the root agent).
    fn depth(&self) -> usize;
    /// Settings: default alert sessions, goal budget overrides.
    fn settings(&self) -> &dyn aidaemon_tools::services::SettingsStore;
    /// The settings store, as a shared handle.
    fn settings_store(&self) -> std::sync::Arc<dyn aidaemon_tools::services::SettingsStore>;
    /// Goals' daily token counters.
    fn goal_budgets(&self) -> &dyn aidaemon_work::stores::GoalBudgetStore;
    /// The notification queue token alerts go through.
    fn notifications(&self) -> &dyn aidaemon_work::stores::NotificationStore;
    /// The goals' shared token budgets, when the agent tracks them.
    fn goal_tokens(&self) -> Option<&aidaemon_work::goal_tokens::GoalTokenRegistry>;
    /// The chat hub: notices to the owner and inline approval cards. Set
    /// after the agent is built, so it may be empty.
    fn hub(
        &self,
    ) -> &tokio::sync::RwLock<Option<std::sync::Weak<dyn aidaemon_channels::ports::OutboundRouter>>>;
    /// Record a scheduled run's budget state after an extension.
    async fn persist_scheduled_run_state(
        &self,
        goal_id: &str,
        status: &aidaemon_work::goal_tokens::GoalRunBudgetStatus,
    );
    /// The durable task this agent was started for (executors and run-bound
    /// task leads).
    fn task_id(&self) -> Option<&str>;
    /// The model runtime (primary, router, failover chain).
    fn llm_runtime(&self) -> &crate::llm::SharedLlmRuntime;
    /// The door for model calls made outside the agent loop.
    fn side_calls(&self) -> &crate::llm::gateway::SideCallGateway;
    /// The model this agent runs on.
    fn model_lock(&self) -> &tokio::sync::RwLock<String>;
    /// Set when the owner pinned the model (`/model`), so routing leaves it.
    fn model_override_lock(&self) -> &tokio::sync::RwLock<bool>;
    /// The stored fallback model, tried first when a call fails.
    fn fallback_model_lock(&self) -> &tokio::sync::RwLock<String>;
    /// Models that recently answered with a billing error, and when; shared
    /// across the agent tree.
    fn billing_failed_models(
        &self,
    ) -> &std::sync::Arc<tokio::sync::RwLock<std::collections::HashMap<String, std::time::Instant>>>;
    /// Record the configuration as last known good (a model call succeeded).
    async fn stamp_lastgood(&self);
    /// A shared handle to the message store, for spawned work.
    fn message_log(&self) -> std::sync::Arc<dyn MessageStore>;
    /// A shared handle to what conversation compaction reads and writes.
    fn compaction_store(&self) -> std::sync::Arc<dyn crate::memory_port::CompactionStore>;
    /// The skill library.
    fn skills(&self) -> &aidaemon_skills::SkillCache;
    /// The agent's tools (their task-end hooks run when a task ends).
    fn tools(&self) -> &[std::sync::Arc<dyn aidaemon_tools::OutcomeTool>];
    /// The dispatch facts the registered tool `name` states; the defaults
    /// for a name the agent did not register (an MCP tool).
    fn registered_tool_facts(&self, name: &str) -> aidaemon_tools::semantics::ToolDispatchFacts {
        self.tools()
            .iter()
            .find(|tool| tool.name() == name)
            .map(|tool| tool.dispatch_facts())
            .unwrap_or_default()
    }
    /// The root agent's full tool list, handed down so a task lead's
    /// executors get the working tools it lacks; `None` when the agent's own
    /// tools are the full list.
    fn root_tools(&self) -> Option<&[std::sync::Arc<dyn aidaemon_tools::OutcomeTool>]>;
    /// The task board tool of a task lead for `goal_id`, bound to the goal
    /// run `goal_run_id` when there is one.
    fn goal_tasks_tool(
        &self,
        goal_id: &str,
        goal_run_id: Option<String>,
    ) -> std::sync::Arc<dyn aidaemon_tools::OutcomeTool>;
    /// The tool a mandate review's task lead commits its decision with.
    fn mandate_review_tool(&self) -> std::sync::Arc<dyn aidaemon_tools::OutcomeTool>;
    /// The tool an executor of the claimed `attempt` of `task_id` reports a
    /// blocker with (`mandate`: the attempt works for a mandate).
    fn report_blocker_tool(
        &self,
        task_id: &str,
        attempt: aidaemon_work::traits::TaskAttempt,
        mandate: bool,
    ) -> std::sync::Arc<dyn aidaemon_tools::OutcomeTool>;
    /// The execution budget pinned for this agent's turns, if any (tests
    /// pin one; the daemon never does).
    fn execution_budget_override(&self) -> Option<crate::memory_port::ExecutionBudget> {
        None
    }
}

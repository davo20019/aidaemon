//! Tools that join several domains (memory with scheduled work, the
//! automation surfaces), so they live where those crates meet.

pub mod agent_mode;
pub mod cli_agent;
mod cli_agent_events;
mod cli_agent_left_running;
mod cli_agent_waiting;
pub mod command_patterns;
#[cfg(feature = "computer_use")]
pub mod computer_use;
pub mod config_manager;
pub mod diagnose;
pub mod escalate;
pub mod image_generation;
pub mod manage_api;
pub mod manage_automations;
pub mod manage_cli_agents;
pub mod manage_memories;
pub mod policy_metrics;
pub mod report_blocker;
pub mod schedule_task;
pub mod search_history;
mod semantic_command_risk;
pub use semantic_command_risk::command_clear_request;
pub mod set_reminder;
pub mod terminal;
mod terminal_confined;
pub mod unlocked_screen;
pub use crate::terminal_grants;

/// The domain types and tool vocabulary these tools name.
pub(crate) mod traits {
    pub use aidaemon_core::ChannelVisibility;
    pub use aidaemon_events::conversation::Message;
    pub use aidaemon_memory::records::{
        HistoryCoverage, HistoryMessage, HistoryScope, HistoryToolActivity, TaskBookends,
    };
    pub use aidaemon_memory::stores::{FactStore, HistorySearchStore};
    pub use aidaemon_tools::OutcomeTool as Tool;
    pub use aidaemon_tools::semantics::*;
    pub use aidaemon_tools::services::{DynamicCliAgent, DynamicCliAgentStore};
    pub use aidaemon_work::stores::{GoalStore, NotificationStore};
    pub use aidaemon_work::traits::*;
}

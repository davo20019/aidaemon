//! The boundary between a turn's kernel run and its host.
//!
//! A turn runs on the `aidaemon-core` kernel; whatever the host owns (tool
//! dispatch, the provider stack, budgets, the run ledger's closeout) the
//! kernel reaches through [`calls::HostCall`]s on the turn's channel, put
//! there by the kernel-side adapters in [`hooks`] and [`provider`]. The host
//! serves each call on the turn's own task.

use std::time::Duration;

pub mod budgets;
pub mod calls;
pub mod chat_work;
pub mod deferral;
pub mod dispatcher;
pub mod engine_host;
pub mod hooks;
pub mod loaded_tools;
pub mod mandate_run;
pub mod meter;
pub mod progress;
pub use crate::turn::run_outcome as outcome;
pub mod provider;
pub mod recovery;
pub mod scope;
pub mod settings;
pub use crate::turn::final_reply as stop;
pub mod tool_calls;
pub mod tool_exec;
pub mod tool_gate;
pub mod tool_result_fit;
pub use crate::turn::tool_roster;
pub mod turn_engine;
pub mod work_scope;

/// Stops a wedged call from holding the turn forever. Tools that bound their
/// own work by inactivity (`ToolDispatchFacts::manages_own_timeout`: CLI
/// agents, sub-agents) are not given it (`hooks::tool_timeout`).
pub const TOOL_TIMEOUT: Duration = Duration::from_secs(30 * 60);

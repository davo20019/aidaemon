//! Parts of one agent turn: the system directives and tool-result notices
//! the loop injects (their model-facing text), how a task's outcome is read
//! from its completion evidence, tool-failure classification, the ledger
//! closeout's admissibility, evidence routing, the replies built from tool
//! output, structural reply checks, the post-run learning context and the
//! project instructions found for a turn's scope.

pub mod bootstrap;
pub mod budget;
pub mod closeout;
pub mod compaction;
pub mod completion_checks;
pub mod completion_contract;
pub mod dialogue_state;
pub mod execution_state;
pub mod final_reply;
pub mod followup;
pub mod helpers;
pub mod inquiry;
pub mod llm_calls;
pub mod loop_utils;
pub mod memory;
pub mod memory_writer;
pub mod message_build;
pub mod notes;
pub mod opt_out;
pub mod owner_units;
pub mod post_task;
pub mod project_dir;
pub mod project_instructions;
pub mod project_scope;
pub mod reply_checks;
pub mod resume;
pub mod run_outcome;
pub mod sliding_window;
pub mod system_directives;
pub mod system_prompt;
pub mod task_end;
pub mod task_outcome;
pub mod task_planning;
pub mod tool_dispatch;
pub mod tool_facts;
pub mod tool_result_notices;
pub mod tool_roster;
pub mod tool_summary;
pub mod turn_context;
pub mod turn_eviction;
pub use crate::turn_project;
pub mod turn_render;
pub mod validation_state;

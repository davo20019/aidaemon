//! Specialist registry: loads per-kind expert profiles (system prompt, tools,
//! model, budgets) from bundled `.md` files plus optional user overrides.

use aidaemon_agents::specialist::SpecialistKind;
use std::path::PathBuf;
use std::sync::Arc;

pub mod compose;
mod parse;
mod registry;
pub mod render;
pub mod validation;

#[cfg(test)]
mod equivalence_tests;
#[cfg(test)]
mod override_tests;

// Re-exported for downstream consumers and tests. Internal callers (registry)
// use the `super::parse` / `super::render` paths directly, so these re-exports
// are currently unused outside the crate's test code.
#[allow(unused_imports)]
pub use parse::parse_specialist;
#[allow(unused_imports)]
pub use render::render_template;

#[derive(Debug, Default, Clone)]
pub struct SpecialistRenderContext {
    pub mission: String,
    pub task: String,
    pub depth: usize,
    pub max_depth: usize,
    pub max_iterations: usize,
    pub goal_id: String,
    pub working_dir: String,
    pub is_scheduled: bool,
    pub parent_session_id: String,
    /// Pre-rendered execution-mode paragraph used by `task_lead.md`. The
    /// task-lead prompt has two variants depending on `is_scheduled`; the
    /// caller picks the right paragraph and passes it here, so the template
    /// stays a flat string substitution.
    pub execution_mode: String,
    /// The spawn decision (`child_can_spawn`) that also decides whether the
    /// child gets `spawn_agent`; `{{delegation_rule}}` states it.
    pub can_spawn: bool,
    /// The child holds `report_blocker` (the executor of a claimed task
    /// attempt); `{{blocker_rule}}` says how to report a blocker either way.
    pub has_report_blocker: bool,
    /// Where the parent cuts the child's reply (0: not known);
    /// `{{reply_rule}}` states it.
    pub reply_chars: usize,
}

// Keep the parsed representation faithful to the on-disk schema. Some fields
// also feed discovery and durable worker-profile snapshots.
#[derive(Debug, Clone)]
pub struct SpecialistDef {
    pub kind: SpecialistKind,
    pub description: String,
    pub system_prompt_template: String,
    pub model: Option<String>,
    pub tools: Option<Vec<String>>,
    pub max_iterations: Option<usize>,
    pub tool_budget: Option<usize>,
    pub timeout_secs: Option<u64>,
    pub max_concurrency: Option<usize>,
    pub workspace_policy: Option<String>,
    pub memory_scope: Option<String>,
    pub source: SpecialistSource,
}

#[derive(Debug, Clone)]
pub enum SpecialistSource {
    Bundled,
    // `PathBuf` payload is recorded for diagnostics / future logging; current
    // production callers only discriminate on the variant tag.
    UserOverride(PathBuf),
}

#[derive(Debug, Default)]
pub struct SpecialistRegistry {
    by_kind: std::collections::HashMap<SpecialistKind, Arc<SpecialistDef>>,
}

impl SpecialistRegistry {
    /// Returns `(kind_as_str, description)` pairs for every registered kind
    /// EXCEPT `TaskLead`, sorted alphabetically by kind name.
    ///
    /// This is the canonical surface the parent LLM sees: the `spawn_agent`
    /// tool schema and the agent's system prompt both render their
    /// "Available Specialists" listing from this method, so a single user
    /// override at `~/.aidaemon/specialists/<kind>.md` automatically updates
    /// both surfaces on next start.
    ///
    /// `TaskLead` is excluded because it's role-typed (the agent assigns it
    /// internally for plan-and-delegate roles) — the parent LLM cannot pick
    /// it directly via the `specialist` argument.
    pub fn llm_visible_kinds(&self) -> Vec<(&'static str, String)> {
        let mut out: Vec<(&'static str, String)> = SpecialistKind::all()
            .iter()
            .filter(|k| **k != SpecialistKind::TaskLead)
            .filter_map(|k| {
                self.by_kind
                    .get(k)
                    .map(|def| (k.as_str(), def.description.clone()))
            })
            .collect();
        out.sort_by_key(|(name, _)| *name);
        out
    }
}

#[cfg(test)]
mod spawn_arg_tests;

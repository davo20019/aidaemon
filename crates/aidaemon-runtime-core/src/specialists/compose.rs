//! How a child's prompt and tools follow from its specialist: the kind a
//! spawn resolves to, the registry-rendered task-lead and executor prompts,
//! and the executor's handoff contract.

use std::sync::Arc;

use aidaemon_agents::specialist::SpecialistKind;
use aidaemon_events::traits::AgentRole;
use aidaemon_tools::OutcomeTool;
use serde_json::{Value, json};
use tracing::warn;
use uuid::Uuid;

use super::{SpecialistRegistry, SpecialistRenderContext};
use crate::prompt::rules::format_goal_context;
use crate::spawn::task_lead_execution_mode;
use crate::turn::validation_state::ExecutorHandoff;

pub use crate::prompt::rules::OWN_DURATION_RULE;

pub fn bounded_completed_task_results_context(
    ctx_json: &str,
    max_results: usize,
) -> Option<String> {
    let value: Value = serde_json::from_str(ctx_json).ok()?;
    let results = value.get("task_results")?.as_array()?;
    if results.is_empty() {
        return None;
    }
    let start = results.len().saturating_sub(max_results.max(1));
    let bounded = json!({ "task_results": results[start..].to_vec() });
    let formatted = format_goal_context(&bounded.to_string());
    (!formatted.trim().is_empty()).then_some(formatted)
}

pub fn select_specialist_kind(role: AgentRole, _mission: &str, _task: &str) -> SpecialistKind {
    match role {
        AgentRole::TaskLead => SpecialistKind::TaskLead,
        AgentRole::Orchestrator => SpecialistKind::Generic,
        // An omitted specialist is an explicit choice of the broad executor
        // profile. Mission prose is not a stable authority or capability
        // signal and must not silently narrow the child's tools or budget.
        AgentRole::Executor => SpecialistKind::Executor,
    }
}

pub fn build_specialist_session_id(kind: SpecialistKind, id: Uuid) -> String {
    format!("specialist:{}:{}", kind.as_str(), id)
}

/// The UUID a specialist session id was built from
/// ([`build_specialist_session_id`]; machine format the daemon writes).
pub fn specialist_session_uuid(session: &str) -> Option<Uuid> {
    let rest = session.strip_prefix("specialist:")?;
    let (_kind, id) = rest.rsplit_once(':')?;
    Uuid::parse_str(id).ok()
}

/// Resolve the effective `SpecialistKind` for a spawn given:
/// - explicit role (role-typed spawns normally ignore the arg),
/// - optional caller-supplied `arg_specialist` (from `spawn_agent`'s schema),
/// - broad executor fallback when no typed specialist is supplied.
///
/// "task_lead" is role-typed and rejected when passed as an arg (the
/// `AgentRole::TaskLead` spawn path produces it). Invalid arg values fall
/// through to the broad executor and produce a warn log.
pub fn resolve_specialist_kind(
    role: Option<AgentRole>,
    arg_specialist: Option<&str>,
    _mission: &str,
    _task: &str,
) -> SpecialistKind {
    if matches!(role, Some(AgentRole::TaskLead)) {
        return SpecialistKind::TaskLead;
    }
    if matches!(role, Some(AgentRole::Orchestrator)) {
        return SpecialistKind::Generic;
    }
    if let Some(s) = arg_specialist {
        match SpecialistKind::from_str(s) {
            Some(kind) if kind != SpecialistKind::TaskLead => return kind,
            Some(_) => {
                // Caller passed "task_lead" but that's role-typed only.
                warn!(arg = %s, "ignoring 'task_lead' specialist arg; role-typed only");
            }
            None => {
                warn!(
                    arg = %s,
                    "ignoring invalid specialist arg; using broad executor"
                );
            }
        }
    }
    SpecialistKind::Executor
}

/// Apply a specialist's declared tool allowlist to the in-flight tool set.
///
/// This function is intentionally a simple `declared ∩ available` intersection
/// (with the existing `intersect_tools` unknown-tool warning). The role
/// boundary (Executor vs. TaskLead vs. Orchestrator) is enforced upstream
/// by the caller's pre-filtering of `tools` — by the time we get here,
/// `tools` already reflects the role scope, so feeding `tools` as both the
/// working set and the `role_scope` parameter to `intersect_tools` is the
/// honest expression of that contract (no tautological double-check).
///
/// Tools declared by the specialist but not present in `tools` are dropped
/// with a warn. An empty `declared` allowlist also produces a warn so
/// operators notice that the specialist will have no tools.
pub fn apply_specialist_tool_allowlist(
    kind: SpecialistKind,
    declared: &[String],
    tools: &mut Vec<Arc<dyn OutcomeTool>>,
) {
    if declared.is_empty() {
        warn!(
            kind = %kind.as_str(),
            "specialist declared an empty tool allowlist — child will have no tools"
        );
    }
    let known_owned: Vec<String> = tools.iter().map(|t| t.name().to_string()).collect();
    let known: Vec<&str> = known_owned.iter().map(|s| s.as_str()).collect();
    // Role boundary is enforced upstream by the caller's pre-filtering of
    // `tools`. Here `role_scope == known`: real enforcement is upstream;
    // this call only retains declared tools that are still in-flight.
    let permitted = super::validation::intersect_tools(kind, declared, &known, &known);
    tools.retain(|t| permitted.iter().any(|p| p == t.name()));
}

/// Put back into `scoped` the tools of `before` declared for a claimed task
/// attempt (`tool_manifest::ToolContext::TaskAttempt`: `report_blocker`)
/// that a specialist's allowlist removed. They are how the attempt's run
/// reports its blocker, and the executor's prompt names them from the
/// spawn's own decision, so no profile may drop them.
pub fn keep_task_attempt_tools(
    before: &[Arc<dyn OutcomeTool>],
    scoped: &mut Vec<Arc<dyn OutcomeTool>>,
) {
    for tool in before {
        if crate::tool_manifest::is_declared(
            tool.name(),
            crate::tool_manifest::ToolContext::TaskAttempt,
        ) && !scoped.iter().any(|kept| kept.name() == tool.name())
        {
            scoped.push(tool.clone());
        }
    }
}

/// Render the task-lead system prompt from the registry's `task_lead.md`,
/// then append the dynamic sections (Prior Knowledge, CLI Agent
/// Delegation). `working_tools` are the action tools the lead itself holds
/// (`task_lead_execution_mode` names them).
#[allow(clippy::too_many_arguments)]
pub fn compose_task_lead_prompt_from_registry(
    registry: &SpecialistRegistry,
    goal_id: &str,
    goal_description: &str,
    goal_context: Option<&str>,
    depth: usize,
    max_depth: usize,
    has_cli_agent: bool,
    is_scheduled: bool,
    working_tools: &[&str],
) -> String {
    let execution_mode = task_lead_execution_mode(is_scheduled, working_tools);
    let ctx = SpecialistRenderContext {
        mission: goal_description.to_string(),
        task: String::new(),
        depth,
        max_depth,
        max_iterations: 0,
        goal_id: goal_id.to_string(),
        working_dir: String::new(),
        is_scheduled,
        parent_session_id: String::new(),
        execution_mode,
        can_spawn: depth < max_depth,
        has_report_blocker: false,
        reply_chars: 0,
    };
    let mut prompt = registry.render(SpecialistKind::TaskLead, &ctx);
    // Markdown templates conventionally end in a newline. Normalize before
    // appending dynamic sections so `\n\n## ...` produces exactly one blank
    // line; a single final newline is restored below.
    while prompt.ends_with('\n') {
        prompt.pop();
    }

    if let Some(ctx_text) = goal_context {
        prompt.push_str(&format!(
            "\n\n## Prior Knowledge\n\
             The following knowledge was gathered from previous tasks and may be relevant:\n{}",
            format_goal_context(ctx_text)
        ));
    }

    if has_cli_agent {
        prompt.push_str(&format!(
            "{}\n\
                 If the work should stay tied to a claimed task with executor results or \
                 blocker handling, claim the task and use `spawn_agent`.\n\
                 When calling `cli_agent`, use `action=\"run\"` with a non-empty `prompt` \
                 describing the work.",
            crate::helper_run::DELEGATED_CLI_SANDBOX.delegation_section()
        ));
    }

    if !prompt.ends_with('\n') {
        prompt.push('\n');
    }
    prompt
}

/// What an executor's run actually holds, for the parts of its prompt that
/// depend on it: each rule is rendered from these, never assumed.
#[derive(Debug, Clone, Copy, Default)]
pub struct ExecutorFacts {
    /// [`crate::spawn::child_can_spawn`]'s decision (`{{delegation_rule}}`).
    pub can_spawn: bool,
    /// The child's tools hold `report_blocker` (`{{blocker_rule}}`).
    pub has_report_blocker: bool,
    /// Where the parent cuts the child's reply (`{{reply_rule}}`).
    pub reply_chars: usize,
    /// A claimed attempt's workspace is added to the prompt after this
    /// (`spawn_child_inner`'s "Attempt Workspace"): that, not a path the
    /// task's words name, is where the child works.
    pub attempt_workspace: bool,
}

/// Render an executor-flavored system prompt from the registry (each kind's
/// `.md` with the shared `{{executor_base}}`), then splice in the dynamic
/// sections (working directory, task contract) before "## Original User
/// Request" and append the delegation-mode note.
#[allow(clippy::too_many_arguments)]
pub fn compose_executor_prompt_from_registry(
    registry: &SpecialistRegistry,
    specialist_kind: SpecialistKind,
    task_description: &str,
    parent_mission: &str,
    depth: usize,
    max_depth: usize,
    has_cli_agent: bool,
    task_id: Option<&str>,
    project_scope: Option<&str>,
    facts: ExecutorFacts,
) -> String {
    let ctx = SpecialistRenderContext {
        mission: parent_mission.to_string(),
        task: task_description.to_string(),
        depth,
        max_depth,
        max_iterations: 0,
        goal_id: String::new(),
        working_dir: String::new(),
        is_scheduled: false,
        parent_session_id: String::new(),
        execution_mode: String::new(),
        can_spawn: facts.can_spawn,
        has_report_blocker: facts.has_report_blocker,
        reply_chars: facts.reply_chars,
    };
    // Markdown source files conventionally end with a newline, while the
    // dynamic suffix below owns its leading separator. Normalize that
    // boundary so prompt output does not depend on editor EOF settings.
    let base = registry
        .render(specialist_kind, &ctx)
        .trim_end_matches('\n')
        .to_string();

    // The dynamic mid-section (working directory + task contract), inserted
    // between the sub-agent header and "## Original User Request".
    let mut middle = working_directory_section(
        project_scope,
        task_description,
        parent_mission,
        facts.attempt_workspace,
    );

    if let Some(task_id) = task_id {
        let handoff = build_executor_handoff(
            task_id,
            parent_mission,
            task_description,
            &[],
            project_scope,
        );
        middle.push_str(&handoff.render_prompt_section());
        middle.push_str("\n\n");
    }

    let marker = "## Original User Request";
    let mut prompt = if middle.is_empty() {
        base.clone()
    } else if let Some(idx) = base.find(marker) {
        let (head, tail) = base.split_at(idx);
        let mut out = String::with_capacity(base.len() + middle.len());
        out.push_str(head);
        out.push_str(&middle);
        out.push_str(tail);
        out
    } else {
        // Defensive: marker should always be present in the bundled
        // executor template; if it isn't, fall back to base + middle.
        warn!(
            "executor template missing '## Original User Request' marker; appending dynamic content"
        );
        let mut out = base.clone();
        out.push_str(&middle);
        out
    };

    if has_cli_agent {
        prompt.push_str(&delegation_mode_note(
            &crate::helper_run::DELEGATED_CLI_SANDBOX,
        ));
    }

    prompt
}

/// Where the executor works. A typed project scope is its working
/// directory; absolute paths the mission and task merely name (a machine
/// format, read as such) are listed as that, never as a boundary, and when
/// a claimed attempt's workspace follows, it wins over them.
fn working_directory_section(
    project_scope: Option<&str>,
    task_description: &str,
    parent_mission: &str,
    attempt_workspace: bool,
) -> String {
    let scope = project_scope
        .map(str::trim)
        .filter(|scope| !scope.is_empty());
    let mut named: Vec<String> = Vec::new();
    for dir in extract_directory_paths(parent_mission)
        .into_iter()
        .chain(extract_directory_paths(task_description))
    {
        if Some(dir.as_str()) != scope && !named.contains(&dir) {
            named.push(dir);
        }
    }
    let mut out = String::new();
    if let Some(dir) = scope {
        out.push_str("## WORKING DIRECTORY (CRITICAL)\n");
        out.push_str("All files for this task are in: ");
        out.push_str(dir);
        out.push_str("\n\nYou MUST use absolute paths when calling read_file, edit_file, write_file, search_files.\n");
        out.push_str(&format!(
            "Examples:\n\
             - read_file: path=\"{dir}/filename.py\"\n\
             - edit_file: path=\"{dir}/filename.py\"\n\
             - search_files: path=\"{dir}\"\n"
        ));
        if !named.is_empty() {
            out.push_str(&format!(
                "Other paths the task names: {}\n",
                named.join(", ")
            ));
        }
        out.push_str(
            "Do NOT use relative paths. Do NOT search in the default project directory.\n\n",
        );
    } else if !named.is_empty() {
        out.push_str("## Paths The Task Names\n");
        out.push_str(&named.join(", "));
        out.push_str(
            "\n\nUse absolute paths when calling read_file, edit_file, write_file, search_files.",
        );
        if attempt_workspace {
            out.push_str(
                " These are where the task's words point; you work in the attempt workspace \
                 given below, and where the two differ, the attempt workspace wins.",
            );
        }
        out.push_str("\n\n");
    }
    out
}

/// What an executor in delegation mode is told: `terminal` and `browser`
/// are withheld (`recall_guardrails::is_delegation_blocked_tool`), and
/// `cli_agent` can do only what its sandbox allows, rendered from `sandbox`.
pub fn delegation_mode_note(sandbox: &crate::helper_run::CliSandbox) -> String {
    let cannot = sandbox.cannot();
    let limits = if cannot.is_empty() {
        String::new()
    } else {
        format!(
            " Its sandbox cannot {}: work that needs those cannot be done here, so report it \
             as a blocker naming what it needs.",
            cannot.join(", or ")
        )
    };
    let curl = if sandbox.network {
        " or ask `cli_agent` to run curl"
    } else {
        ""
    };
    format!(
        "\n- Delegation mode is active: `terminal` and `browser` are not in your tools.\n\
         Use direct file tools (`read_file`, `edit_file`, `write_file`, `search_files`) for narrow file work.\n\
         Use `cli_agent` for local shell/test flows or multi-step coding work in a repository it is given.{limits}\n\
         For public URL reachability or returned text, use an available HTTP read tool{curl}; do not require browser access unless the task is visual or interactive.\n\
         When you use `cli_agent`, always provide `action=\"run\"`, a concrete `prompt`, and `working_dir` when you know the repo path."
    )
}

pub fn collect_executor_expected_targets(
    mission: &str,
    task_description: &str,
    project_scope: Option<&str>,
) -> Vec<aidaemon_tools::semantics::ToolTargetHint> {
    let mut targets = Vec::new();

    if let Some(scope) = project_scope
        && let Some(target) = aidaemon_tools::semantics::ToolTargetHint::new(
            aidaemon_tools::semantics::ToolTargetHintKind::ProjectScope,
            scope,
        )
    {
        targets.push(target);
    }

    let mut add_dir = |dir: String| {
        if let Some(target) = aidaemon_tools::semantics::ToolTargetHint::new(
            aidaemon_tools::semantics::ToolTargetHintKind::Path,
            dir,
        ) && !targets.iter().any(|existing| existing == &target)
        {
            targets.push(target);
        }
    };

    for dir in extract_directory_paths(mission) {
        add_dir(dir);
    }
    for dir in extract_directory_paths(task_description) {
        add_dir(dir);
    }

    targets
}

pub fn build_executor_handoff(
    task_id: &str,
    mission: &str,
    task_description: &str,
    tools: &[Arc<dyn OutcomeTool>],
    project_scope: Option<&str>,
) -> ExecutorHandoff {
    let expected_targets =
        collect_executor_expected_targets(mission, task_description, project_scope);
    let allowed_targets = if let Some(scope) = project_scope {
        aidaemon_tools::semantics::ToolTargetHint::new(
            aidaemon_tools::semantics::ToolTargetHintKind::ProjectScope,
            scope,
        )
        .into_iter()
        .collect()
    } else {
        expected_targets.clone()
    };

    ExecutorHandoff {
        task_id: task_id.to_string(),
        mission: mission.to_string(),
        task_description: task_description.to_string(),
        target_scope: crate::turn::execution_state::TargetScope { allowed_targets },
        expected_targets,
        allowed_tools: Some(
            tools
                .iter()
                .map(|tool| tool.name().to_string())
                .collect::<Vec<_>>(),
        ),
    }
}

/// Extract absolute directory paths from text (e.g. /tmp/debugme3/, /home/user/project/).
/// Returns deduplicated list of directory paths found.
pub fn extract_directory_paths(text: &str) -> Vec<String> {
    let mut dirs = Vec::new();
    // Match absolute paths: /word/word... optionally ending with /
    for word in text.split_whitespace() {
        // Strip trailing punctuation
        let clean = word.trim_end_matches(|c: char| {
            c == '.' || c == ',' || c == ':' || c == ';' || c == ')' || c == '\''
        });
        if aidaemon_tools::BackendPath::is_absolute(clean)
            && clean.len() > 2
            && !clean.starts_with("//")
            // Must have at least 2 path components
            && clean.matches('/').count() >= 2
            // Skip common non-directory paths
            && !clean.ends_with(".rs")
            && !clean.ends_with(".toml")
        {
            // Normalize to directory (remove trailing filename if it has an extension)
            let path = std::path::Path::new(clean);
            let dir = if path.extension().is_some() {
                // Looks like a file path — take parent directory
                path.parent()
                    .map(|p| p.to_string_lossy().to_string())
                    .unwrap_or_else(|| clean.to_string())
            } else {
                clean.trim_end_matches('/').to_string()
            };
            if !dirs.contains(&dir) {
                dirs.push(dir);
            }
        }
    }
    dirs
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The executor prompt as a claimed task's spawn renders it: a task id
    /// means a claimed attempt, which holds `report_blocker`.
    fn exec_prompt(
        task_description: &str,
        parent_mission: &str,
        depth: usize,
        max_depth: usize,
        has_cli_agent: bool,
        task_id: Option<&str>,
        project_scope: Option<&str>,
    ) -> String {
        compose_executor_prompt_from_registry(
            &SpecialistRegistry::load(None),
            SpecialistKind::Executor,
            task_description,
            parent_mission,
            depth,
            max_depth,
            has_cli_agent,
            task_id,
            project_scope,
            ExecutorFacts {
                has_report_blocker: task_id.is_some(),
                reply_chars: 8000,
                ..ExecutorFacts::default()
            },
        )
    }

    /// The task-lead prompt of a lead holding the usual working tools.
    fn lead_prompt(
        goal_id: &str,
        goal_description: &str,
        goal_context: Option<&str>,
        depth: usize,
        max_depth: usize,
        has_cli_agent: bool,
        is_scheduled: bool,
    ) -> String {
        compose_task_lead_prompt_from_registry(
            &SpecialistRegistry::load(None),
            goal_id,
            goal_description,
            goal_context,
            depth,
            max_depth,
            has_cli_agent,
            is_scheduled,
            &["read_file", "terminal"],
        )
    }

    #[test]
    fn executor_goal_context_gets_bounded_recent_results() {
        let ctx = serde_json::json!({
            "task_results": (0..12).map(|i| format!("result-{i}")).collect::<Vec<_>>()
        });
        let formatted = bounded_completed_task_results_context(&ctx.to_string(), 3).unwrap();
        assert!(formatted.contains("### Completed Task Results"));
        assert!(!formatted.contains("result-8"));
        assert!(formatted.contains("result-9"));
        assert!(formatted.contains("result-11"));
    }

    #[test]
    fn specialist_arg_wins_over_heuristic() {
        let kind = resolve_specialist_kind(
            None,
            Some("research"),
            "Implement the sorting algorithm in src/sort.rs",
            "Add a test for the edge case",
        );
        assert_eq!(kind, SpecialistKind::Research);
    }

    #[test]
    fn invalid_specialist_arg_falls_back_to_broad_executor() {
        let kind = resolve_specialist_kind(
            None,
            Some("not_a_real_kind"),
            "Implement the sorting algorithm in src/sort.rs",
            "Add a unit test",
        );
        assert_eq!(kind, SpecialistKind::Executor);
    }

    #[test]
    fn role_typed_spawn_ignores_specialist_arg() {
        let kind = resolve_specialist_kind(
            Some(AgentRole::TaskLead),
            Some("code"),
            "any mission",
            "any task",
        );
        assert_eq!(kind, SpecialistKind::TaskLead);
    }

    #[test]
    fn executor_role_accepts_generic_recovery_override() {
        let kind = resolve_specialist_kind(
            Some(AgentRole::Executor),
            Some("executor"),
            "Recover a website deployment",
            "Verify https://example.com in a browser and finish every unmet requirement",
        );
        assert_eq!(kind, SpecialistKind::Executor);
    }

    #[test]
    fn executor_role_honors_explicit_typed_specialist() {
        let kind = resolve_specialist_kind(
            Some(AgentRole::Executor),
            Some("research"),
            "Mission wording is deliberately irrelevant",
            "Task wording is deliberately irrelevant",
        );
        assert_eq!(kind, SpecialistKind::Research);
    }

    #[test]
    fn task_lead_arg_is_rejected_falling_back_to_broad_executor() {
        // "task_lead" is role-typed only — when passed as an arg (without
        // explicit role) it must be ignored and the broad executor should run.
        let kind = resolve_specialist_kind(
            None,
            Some("task_lead"),
            "Implement the sorting algorithm in src/sort.rs",
            "Add a unit test",
        );
        assert_eq!(kind, SpecialistKind::Executor);
    }

    #[test]
    fn omitted_specialist_never_depends_on_mission_wording() {
        for (mission, task) in [
            (
                "Compile and format a report",
                "Create a markdown report in /tmp/report.md",
            ),
            (
                "Smoke-check the landing page",
                "Open the homepage in a browser and run the smoke test",
            ),
            (
                "Fix the broken assertion",
                "Run cargo test until src/math.rs passes",
            ),
        ] {
            assert_eq!(
                select_specialist_kind(AgentRole::Executor, mission, task),
                SpecialistKind::Executor
            );
        }
    }

    #[test]
    fn specialist_session_id_uses_kind_prefix() {
        let id = Uuid::parse_str("344ee9c6-a93f-48ef-84bf-ae3f4d68fc5b").unwrap();
        let session_id = build_specialist_session_id(SpecialistKind::Research, id);
        assert_eq!(
            session_id,
            "specialist:research:344ee9c6-a93f-48ef-84bf-ae3f4d68fc5b"
        );
    }

    #[test]
    fn specialist_session_id_format_holds_for_every_kind() {
        let id = Uuid::parse_str("344ee9c6-a93f-48ef-84bf-ae3f4d68fc5b").unwrap();
        let kinds = [
            SpecialistKind::TaskLead,
            SpecialistKind::Executor,
            SpecialistKind::Research,
            SpecialistKind::ArtifactWriter,
            SpecialistKind::Code,
            SpecialistKind::BrowserVerifier,
            SpecialistKind::Review,
            SpecialistKind::CommsDraft,
            SpecialistKind::Generic,
        ];
        for kind in kinds {
            let session_id = build_specialist_session_id(kind, id);
            assert!(
                session_id.starts_with("specialist:"),
                "{:?}: missing prefix in {}",
                kind,
                session_id
            );
            let expected_segment = format!(":{}:", kind.as_str());
            assert!(
                session_id.contains(&expected_segment),
                "{:?}: missing kind segment in {}",
                kind,
                session_id
            );
            assert!(
                session_id.ends_with(&id.to_string()),
                "{:?}: missing uuid suffix in {}",
                kind,
                session_id
            );
        }
    }

    #[test]
    fn specialist_session_ids_are_unique_per_invocation() {
        let a = build_specialist_session_id(SpecialistKind::Code, Uuid::new_v4());
        let b = build_specialist_session_id(SpecialistKind::Code, Uuid::new_v4());
        assert_ne!(a, b, "fresh uuids must produce unique session ids");
    }

    #[test]
    fn executor_prompt_includes_search_files_preference() {
        let prompt = exec_prompt("find async fns", "user request", 2, 4, false, None, None);
        assert!(prompt.contains("search_files"));
        assert!(prompt.contains("edit_file"));
        assert!(prompt.contains("avoid scanning `target`, `node_modules`, and `.git`"));
    }

    #[test]
    fn executor_prompt_extracts_directory_paths_from_mission() {
        let prompt = exec_prompt(
            "Fix the bug in task_scheduler.py",
            "There are 5 bugs in /tmp/debugme3/. Fix them all.",
            2,
            4,
            false,
            None,
            Some("/tmp/debugme3"),
        );
        assert!(
            prompt.contains("WORKING DIRECTORY"),
            "Should have WORKING DIRECTORY section"
        );
        assert!(
            prompt.contains("/tmp/debugme3"),
            "Should extract /tmp/debugme3 path"
        );
        assert!(
            prompt.contains("read_file: path=\"/tmp/debugme3/filename.py\""),
            "Should show read_file example"
        );
    }

    #[test]
    fn extract_directory_paths_basic() {
        let dirs = extract_directory_paths("Fix bugs in /tmp/debugme3/ and run tests");
        assert_eq!(dirs, vec!["/tmp/debugme3"]);

        let dirs = extract_directory_paths("Edit /home/user/project/foo.py");
        assert_eq!(dirs, vec!["/home/user/project"]);

        let dirs = extract_directory_paths("No paths here");
        assert!(dirs.is_empty());
    }

    #[test]
    fn task_lead_prompt_requires_concrete_final_results() {
        let prompt = lead_prompt("goal_1", "audit disk usage", None, 1, 3, false, false);
        assert!(prompt.contains("final reply MUST include concrete executor results"));
        assert!(prompt.contains("not just \"goal completed\""));
    }

    #[test]
    fn task_lead_keeps_cohesive_delivery_and_verification_with_one_worker() {
        let prompt = lead_prompt("goal_1", "deploy the site", None, 1, 3, false, false);
        assert!(prompt.contains(
            "Keep readiness checks, the mutation, and immediate verification in the same task"
        ));
        assert!(prompt.contains("real ownership boundary"));
        assert!(!prompt.contains("ALWAYS create a verification task"));
    }

    #[test]
    fn executor_prompt_mentions_cli_delegate_mode_when_cli_present() {
        let prompt = exec_prompt("refactor auth", "user request", 2, 4, true, None, None);
        assert!(prompt.contains("Delegation mode is active"));
        assert!(prompt.contains("`terminal` and `browser` are not in your tools"));
        assert!(!prompt.contains("prefer `terminal` directly"));
        assert!(prompt.contains("action=\"run\""));
        assert!(prompt.contains("working_dir"));
        assert!(prompt.contains("public URL reachability"));
        assert!(prompt.contains("do not require browser access"));
    }

    #[test]
    fn executor_prompt_includes_task_contract_when_task_id_present() {
        let prompt = exec_prompt(
            "patch /tmp/demo/src/main.rs",
            "fix the scoped regression in /tmp/demo",
            2,
            4,
            false,
            Some("task-123"),
            Some("/tmp/demo"),
        );
        assert!(prompt.contains("## Task Contract"));
        assert!(prompt.contains("task_id: task-123"));
        assert!(prompt.contains("- project scope: /tmp/demo"));
        assert!(!prompt.contains("hard boundary"));
        assert!(prompt.contains("report_blocker"));
    }

    /// Paths only named in the mission are said as that: no project scope,
    /// no "stop outside it" rule built on a scope nobody gave.
    #[test]
    fn a_task_without_a_project_scope_names_its_paths_as_hints() {
        let prompt = exec_prompt(
            "patch /tmp/demo/src/main.rs",
            "fix the regression in /tmp/demo",
            2,
            4,
            false,
            Some("task-123"),
            None,
        );
        assert!(
            prompt.contains("- paths the task names: /tmp/demo"),
            "{prompt}"
        );
        assert!(!prompt.contains("project scope"));
        assert!(!prompt.contains("outside the project scope"));
    }

    /// The typed project scope leads the working directory, even when the
    /// mission names no path.
    #[test]
    fn the_project_scope_leads_the_working_directory() {
        let prompt = exec_prompt(
            "tidy the notes",
            "tidy them",
            1,
            4,
            false,
            None,
            Some("/w/synthetic"),
        );
        assert!(
            prompt.contains("All files for this task are in: /w/synthetic"),
            "{prompt}"
        );
    }

    #[test]
    fn task_lead_prompt_mentions_cli_agent_when_available() {
        let prompt = lead_prompt("goal_2", "build release", None, 1, 3, true, false);
        assert!(prompt.contains("## CLI Agent Delegation"));
        assert!(prompt.contains("Its sandbox cannot reach the network"));
        assert!(prompt.contains("goes to spawn_agent"));
        assert!(prompt.contains("claim the task and use `spawn_agent`"));
        assert!(prompt.contains("action=\"run\""));
        assert!(prompt.contains("working_dir"));
        assert!(prompt.contains("do not retry it unchanged"));
    }

    /// The lead's tools paragraph names the tools it holds, whatever the
    /// schedule, and its one retry rule is step 5.
    #[test]
    fn task_lead_is_told_its_actual_tools_and_one_retry_rule() {
        for scheduled in [false, true] {
            let prompt = lead_prompt("goal_3", "deploy blog", None, 1, 3, false, scheduled);
            assert!(
                prompt.contains("you hold these working tools yourself: `read_file`, `terminal`"),
                "{prompt}"
            );
            assert!(!prompt.contains("full tool access"), "{prompt}");
            assert!(
                !prompt.contains("working tools you do not have"),
                "{prompt}"
            );
            assert!(!prompt.contains("retrying broken delegation"), "{prompt}");
            assert!(
                prompt.contains("do not retry the same path unchanged"),
                "{prompt}"
            );
        }
        let bare = compose_task_lead_prompt_from_registry(
            &SpecialistRegistry::load(None),
            "goal_4",
            "deploy blog",
            None,
            1,
            3,
            false,
            false,
            &[],
        );
        assert!(bare.contains("planning and tracking only"), "{bare}");
    }

    /// "Could not check" and "checked and saw it missing" lead different
    /// ways, and neither ends the goal early.
    #[test]
    fn task_lead_separates_could_not_check_from_saw_it_missing() {
        let prompt = lead_prompt("goal_5", "post the update", None, 1, 3, false, false);
        assert!(prompt.contains("It could not check"), "{prompt}");
        assert!(
            prompt.contains(
                "It checked and saw the change missing or wrong: the task is not complete"
            ),
            "{prompt}"
        );
        assert!(
            prompt.contains("go on with the rest of the goal"),
            "{prompt}"
        );
        assert!(!prompt.contains("and stop"), "{prompt}");
    }

    /// The blocker guidance names `report_blocker` only to a child that
    /// holds it; any other child reports a blocker in its final reply.
    #[test]
    fn blocker_rule_follows_the_childs_tools() {
        let registry = SpecialistRegistry::load(None);
        for kind in [
            SpecialistKind::Executor,
            SpecialistKind::Review,
            SpecialistKind::CommsDraft,
            SpecialistKind::ArtifactWriter,
        ] {
            for has_report_blocker in [false, true] {
                let prompt = compose_executor_prompt_from_registry(
                    &registry,
                    kind,
                    "t",
                    "m",
                    1,
                    3,
                    false,
                    None,
                    None,
                    ExecutorFacts {
                        has_report_blocker,
                        ..ExecutorFacts::default()
                    },
                );
                assert!(
                    prompt.contains(super::super::render::blocker_rule(has_report_blocker)),
                    "{kind:?}: {prompt}"
                );
                assert_eq!(
                    prompt.contains("Use report_blocker"),
                    has_report_blocker,
                    "{kind:?}: {prompt}"
                );
                assert!(
                    !prompt.contains("use `report_blocker`"),
                    "{kind:?}: {prompt}"
                );
                assert!(!prompt.contains("{{blocker_rule}}"));
            }
        }
    }

    /// The child is told where its reply is cut, from the configured cut.
    #[test]
    fn executor_is_told_its_reply_cut() {
        let prompt = exec_prompt("t", "m", 1, 3, false, None, None);
        assert!(prompt.contains("first 8000 bytes"), "{prompt}");
        assert!(!prompt.contains("Return the FULL content"), "{prompt}");
        assert!(!prompt.contains("{{reply_rule}}"));
    }

    /// A claimed attempt's workspace wins over paths the task's words name:
    /// they are listed as named paths, never as the working directory.
    #[test]
    fn attempt_workspace_wins_over_named_paths() {
        let prompt = compose_executor_prompt_from_registry(
            &SpecialistRegistry::load(None),
            SpecialistKind::Code,
            "patch /srv/synthetic-app/src/main.py",
            "fix the bug in /srv/synthetic-app",
            1,
            3,
            false,
            Some("task-9"),
            None,
            ExecutorFacts {
                has_report_blocker: true,
                attempt_workspace: true,
                ..ExecutorFacts::default()
            },
        );
        assert!(!prompt.contains("WORKING DIRECTORY (CRITICAL)"), "{prompt}");
        assert!(
            !prompt.contains("Do NOT search in the default project directory"),
            "{prompt}"
        );
        assert!(
            prompt.contains("## Paths The Task Names\n/srv/synthetic-app"),
            "{prompt}"
        );
        assert!(prompt.contains("the attempt workspace wins"), "{prompt}");

        // Without a workspace to follow, named paths stay hints.
        let hinted = exec_prompt(
            "patch /srv/synthetic-app/src/main.py",
            "m",
            1,
            3,
            false,
            None,
            None,
        );
        assert!(hinted.contains("## Paths The Task Names"), "{hinted}");
        assert!(!hinted.contains("attempt workspace"), "{hinted}");
        assert!(!hinted.contains("Do NOT search in the default"), "{hinted}");
    }

    /// The typed project scope is the working directory; other named paths
    /// are listed beside it, not as more working directories.
    #[test]
    fn project_scope_is_the_working_directory_and_named_paths_are_listed() {
        let prompt = exec_prompt(
            "compare with /srv/other-copy",
            "tidy",
            1,
            3,
            false,
            None,
            Some("/w/synthetic"),
        );
        assert!(
            prompt.contains("All files for this task are in: /w/synthetic\n"),
            "{prompt}"
        );
        assert!(
            prompt.contains("Other paths the task names: /srv/other-copy"),
            "{prompt}"
        );
        assert!(
            !prompt.contains("path=\"/srv/other-copy/filename.py\""),
            "{prompt}"
        );
    }

    /// Delegation mode states what the CLI agent's sandbox withholds, from
    /// the sandbox itself.
    #[test]
    fn delegation_mode_states_the_cli_sandbox() {
        let prompt = exec_prompt("refactor auth", "user request", 2, 4, true, None, None);
        for cannot in crate::helper_run::DELEGATED_CLI_SANDBOX.cannot() {
            assert!(prompt.contains(cannot), "{prompt}");
        }
        assert!(!prompt.contains("ask `cli_agent` to run curl"), "{prompt}");
        let open = delegation_mode_note(&crate::helper_run::CliSandbox {
            network: true,
            programs_outside_its_paths: true,
        });
        assert!(open.contains("ask `cli_agent` to run curl"), "{open}");
        assert!(!open.contains("Its sandbox cannot"), "{open}");
    }

    struct Named(&'static str);

    impl aidaemon_tools::semantics::ToolSemantics for Named {}

    #[async_trait::async_trait]
    impl OutcomeTool for Named {
        fn name(&self) -> &str {
            self.0
        }
        fn description(&self) -> &str {
            self.0
        }
        fn schema(&self) -> Value {
            json!({"name": self.0, "description": "", "parameters": {"type": "object"}})
        }
        async fn execute(
            &self,
            _arguments: &str,
            _facts: &aidaemon_tools::semantics::ToolCallContext,
        ) -> anyhow::Result<aidaemon_tools::semantics::ToolCallOutcome> {
            anyhow::bail!("not run in these tests")
        }
    }

    /// A profile's allowlist (review's has no `report_blocker`) never takes
    /// a claimed attempt's own tool away; other tools stay narrowed.
    #[test]
    fn task_attempt_tools_survive_a_specialist_allowlist() {
        let before: Vec<Arc<dyn OutcomeTool>> = vec![
            Arc::new(Named("read_file")),
            Arc::new(Named("terminal")),
            Arc::new(Named("report_blocker")),
        ];
        let mut scoped = before.clone();
        apply_specialist_tool_allowlist(
            SpecialistKind::Review,
            &["read_file".to_string()],
            &mut scoped,
        );
        keep_task_attempt_tools(&before, &mut scoped);
        let names: Vec<&str> = scoped.iter().map(|tool| tool.name()).collect();
        assert_eq!(names, ["read_file", "report_blocker"]);
    }
}

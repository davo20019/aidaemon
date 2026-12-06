//! The `Tool` and `ToolSemantics` impls and the call's typed outcome.

use super::*;

#[async_trait]
impl Tool for CliAgentTool {
    fn name(&self) -> &str {
        "cli_agent"
    }

    fn description(&self) -> &str {
        "Delegate a task to a CLI-based AI coding agent running on this machine"
    }

    fn schema(&self) -> Value {
        let tool_names = self.tool_names.read().unwrap();

        let tools_help = tool_names.join(", ");
        let names_vec: Vec<Value> = tool_names.iter().map(|n| json!(n)).collect();

        json!({
            "name": "cli_agent",
            "description": format!(
                "Delegate coding or research to an installed CLI agent. Available agents: {}. \
                 Hand it the task directly: it reads the folder itself, so don't look around \
                 first unless what you ask depends on something you must find out before. \
                 Runs can be checked or cancelled. The owner sees a run's reply as the agent's \
                 own message, its report checked against the run's record (the files it \
                 changed, the commands it ran); the result says whether the record bears out \
                 every claim. That check is the verification: don't plan your own step to \
                 verify what the agent changes, and when the record bears it out, don't \
                 re-read or restate its work. If nothing else in the request remains, end your \
                 turn with no reply. {}",
                tools_help,
                CLI_SANDBOX.describe()
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["run", "check", "cancel", "list"],
                        "description": "run, check, cancel, or list"
                    },
                    "tool": {
                        "type": "string",
                        "enum": names_vec,
                        "description": "Agent name"
                    },
                    "title": {
                        "type": "string",
                        "description": "For run: what the work is in a few plain words, e.g. 'Refactor the parser'. The owner sees it on the run's card."
                    },
                    "prompt": {
                        "type": "string",
                        "description": "Task prompt"
                    },
                    "continue_run": {
                        "type": "string",
                        "description": "For run: an earlier run's id in this conversation to follow up on. Its agent goes on in its own session, in its folder, knowing what it did; give it the access the follow-up needs as for any run."
                    },
                    "new_folders": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Absolute folders that don't exist yet, created empty for this run to work in (a new project)."
                    },
                    "scope": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Files or directories this run will change."
                    },
                    "working_dir": {
                        "type": "string",
                        "description": "Absolute execution directory; readable but not implicitly writable."
                    },
                    "read_paths": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Additional exact readable files/directories for run."
                    },
                    "write_paths": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Exact writable files/directories for read_write run. Required and non-empty for read_write; working_dir never implies write authority."
                    },
                    "files": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "For run: files the agent needs to see (the owner's screenshot, a report, a log). Named in its prompt, and copied into its working folder when its sandbox can't reach them. Use this rather than only naming their paths."
                    },
                    "workspace_mode": {
                        "type": "string",
                        "enum": ["read_only", "read_write"],
                        "description": "Run authority: enforced read_only or mutation-capable read_write."
                    },
                    "task_id": {
                        "type": "string",
                        "description": "Task ID"
                    },
                    "system_instruction": {
                        "type": "string",
                        "description": "Optional system instruction shaping the agent into a specialist (e.g. 'You are a security auditor')"
                    },
                    "async_mode": {
                        "type": "boolean",
                        "description": "Run in background; use true to dispatch independent sub-tasks in parallel"
                    },
                    "checklist_items": {
                        "type": "array",
                        "items": { "type": "integer", "minimum": 0 },
                        "uniqueItems": true,
                        "description": "The indices of your checklist items this run carries out, so a change it makes settles them."
                    }
                },
                "required": ["action"],
                "additionalProperties": false
            }
        })
    }

    /// In a run its device capped, the agent is launched checked
    /// (`ceiling`), so the launch is no card of its own.
    fn holds_to_medium_ceiling(&self, arguments: &str) -> bool {
        self.holds_launch_to_ceiling(arguments)
    }

    async fn execute(
        &self,
        arguments: &str,
        facts: &crate::tools::traits::ToolCallContext,
    ) -> anyhow::Result<crate::tools::traits::ToolCallOutcome> {
        let status_tx = aidaemon_tools::status::status_sender(facts);
        let exec_ctx = facts.clone();

        self.outcome_with_facts(arguments, status_tx, true, &exec_ctx)
            .await
    }
}

/// An earlier run a follow-up goes on from ([`CliAgentArgs::continue_run`]).
pub(super) struct EarlierRun {
    /// Its agent's configured name.
    pub(super) agent: String,
    pub(super) working_dir: Option<String>,
    pub(super) continues: crate::helper_run::Continues,
    /// For a run that ended before it finished (a restart stopped it, it
    /// failed part way): what it had done, by the events kept as it ran,
    /// for the follow-up's agent ([`super::RunProgress::note`]).
    pub(super) progress: Option<String>,
}

impl CliAgentTool {
    /// Run `run` of conversation `session_id`, when a follow-up can go on
    /// from it: it ended, and its agent kept its session. `Err`: why not,
    /// in plain words.
    pub(super) async fn earlier_run(
        &self,
        run: &str,
        session_id: &str,
    ) -> Result<EarlierRun, String> {
        let found = self
            .state
            .cli_agent_run(run)
            .await
            .map_err(|error| format!("run `{run}` could not be read: {error}"))?
            .filter(|found| found.session_id == session_id)
            .ok_or_else(|| format!("this conversation has no coding agent run `{run}`"))?;
        if self
            .run_handles()
            .runs
            .get(run)
            .is_some_and(|state| state.ended_at.is_none())
            && found.output_summary.is_none()
        {
            let finished_in_table = if let Some(id) = cli_agent_task_id(run) {
                self.running
                    .lock()
                    .await
                    .get(id)
                    .is_some_and(|agent| agent.finished.load(Ordering::Acquire))
            } else {
                false
            };
            if !finished_in_table {
                return Err(format!(
                    "run `{run}` is still working: wait for it to end, or stop it, before following up"
                ));
            }
        }
        // A marker the daemon itself writes: the run's processes outlived
        // the last restart. Two agents in one session (and folder) must
        // never race, so a follow-up waits until a scan finds none left.
        if found.output_summary.as_deref() == Some(super::LEFT_RUNNING_AT_RESTART)
            && let Some(tag) = found.run_tag.clone()
            && let Some(left) = super::tagged_alive(tag).await
            && !left.is_empty()
        {
            let pids: Vec<String> = left
                .processes
                .iter()
                .map(|process| process.pid.to_string())
                .collect();
            return Err(format!(
                "run `{run}`'s agent is still running from before the daemon restarted (pid {}); \
                 it must stop (or be stopped with `kill <pid>`) before a follow-up goes on \
                 from its session",
                pids.join(", ")
            ));
        }
        let Some(agent_session) = found.agent_session.filter(|_| found.keeps_session) else {
            return Err(format!(
                "{} didn't keep run `{run}`'s session, so nothing can go on from it; start a new \
                 run instead",
                found.agent_name
            ));
        };
        let progress = match found.success {
            Some(false) => {
                let events = self
                    .state
                    .get_cli_agent_events(found.invocation)
                    .await
                    .unwrap_or_default();
                Some(
                    super::RunProgress::of(&events)
                        .note(run, super::why_unfinished(found.output_summary.as_deref())),
                )
            }
            _ => None,
        };
        Ok(EarlierRun {
            progress,
            agent: found.agent_name,
            working_dir: found.working_dir,
            continues: crate::helper_run::Continues {
                run: run.to_string(),
                agent_session,
                thread: found.thread.unwrap_or_else(|| run.to_string()),
            },
        })
    }
}

impl CliAgentTool {
    /// The run of `agent` that conversation `session_id`'s next message to
    /// it goes on from: its latest run there that kept its session. When
    /// that run is a team member's (a peer some lead of the conversation
    /// started; typed: the kept teams' records), its session is the
    /// member's, not the conversation's own with that agent: then the
    /// agent's own lead run there, if it has one.
    pub(super) async fn conversation_session_run(
        &self,
        session_id: &str,
        agent: &str,
    ) -> anyhow::Result<Option<String>> {
        let Some(run) = self
            .state
            .latest_kept_cli_agent_run(session_id, agent)
            .await?
        else {
            return Ok(None);
        };
        // A session from before the owner cleared the conversation holds
        // what was cleared: none goes on.
        if self.started_before_clear(session_id, &run).await {
            return Ok(None);
        }
        if !self.run_is_team_member(session_id, &[run.as_str()]).await {
            return Ok(Some(run));
        }
        let Some(coord) = self.peer_coord.get() else {
            return Ok(None);
        };
        let lead = super::peers::ConversationLead {
            session_id: session_id.to_string(),
            agent: agent.to_string(),
        };
        let own = coord.lead_run(&lead).await;
        info!(%session_id, %agent, member_run = %run, own_run = ?own, "Coding agent conversation: its agent's latest session here is a team member's, not its own");
        Ok(own)
    }

    /// The run of `agent` in conversation `session_id` that still works
    /// (queued, or running), when its latest run there does and is the
    /// conversation's own (not a member of one of its teams): a message to
    /// the agent goes on after it, in its session.
    pub(super) async fn conversation_working_run(
        &self,
        session_id: &str,
        agent: &str,
    ) -> Option<String> {
        // Only an agent that goes on in a session it started can take the
        // message after its run (typed: its kind's `resumes`); any other
        // starts each run anew, so its message starts beside it.
        if !self
            .agent_named(agent)
            .is_some_and(|coding_agent| coding_agent.resumes())
        {
            return None;
        }
        let run = self
            .state
            .latest_cli_agent_run_by(session_id, agent)
            .await
            .ok()
            .flatten()?;
        let working = self
            .run_handles()
            .runs
            .get(&run)
            .is_some_and(|state| state.ended_at.is_none())
            && self
                .state
                .cli_agent_run(&run)
                .await
                .ok()
                .flatten()
                .is_some_and(|found| found.output_summary.is_none());
        if !working || self.started_before_clear(session_id, &run).await {
            return None;
        }
        if self.run_is_team_member(session_id, &[run.as_str()]).await {
            return None;
        }
        Some(run)
    }

    /// Whether run `run` of conversation `session_id` started before the
    /// owner last cleared the conversation (`/clear`).
    async fn started_before_clear(&self, session_id: &str, run: &str) -> bool {
        let cleared_at = crate::session_model::get(self.state.as_ref(), session_id)
            .await
            .cleared_at;
        if cleared_at.is_none() {
            return false;
        }
        let started_at = self
            .state
            .cli_agent_run(run)
            .await
            .ok()
            .flatten()
            .and_then(|found| found.started_at);
        crate::session_model::started_before_clear(cleared_at.as_deref(), started_at.as_deref())
    }

    /// Whether one of `runs` is a member's run in one of conversation
    /// `session_id`'s teams (typed: the teams kept in memory, and every team
    /// the conversation kept on record, whichever lead and however old):
    /// the one test of "a member's, not the conversation's own agent's".
    pub(super) async fn run_is_team_member(&self, session_id: &str, runs: &[&str]) -> bool {
        if let Some(coord) = self.peer_coord.get() {
            let agents: Vec<String> = self
                .tool_names
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            if coord
                .member_in_conversation(session_id, &agents, runs)
                .await
                .is_some()
            {
                return true;
            }
        }
        self.state
            .is_team_member_run(session_id, runs)
            .await
            .unwrap_or_else(|error| {
                warn!(%session_id, %error, "Could not read whether a run is a team member's");
                false
            })
    }

    /// Whether `continues` goes on in a member of one of conversation
    /// `session_id`'s teams (typed: the kept teams' records, read back after
    /// a restart), by the lookup the owner's follow-up is routed with
    /// ([`super::peers::PeerCoordinator::member_in_conversation`]).
    pub(super) async fn continues_team_member(
        &self,
        session_id: &str,
        continues: &crate::helper_run::Continues,
    ) -> bool {
        self.run_is_team_member(
            session_id,
            &[continues.run.as_str(), continues.thread.as_str()],
        )
        .await
    }
}

/// Direct calls from tests, without the dispatcher's native-access checks.
#[cfg(test)]
impl CliAgentTool {
    pub(super) async fn call(&self, arguments: &str) -> anyhow::Result<String> {
        self.call_with_status(arguments, None).await
    }

    pub(super) async fn call_with_status(
        &self,
        arguments: &str,
        status_tx: Option<mpsc::Sender<StatusUpdate>>,
    ) -> anyhow::Result<String> {
        self.call_with_status_under_contract(
            arguments,
            status_tx,
            false,
            false,
            &ToolCallContext::default(),
        )
        .await
    }

    pub(super) async fn call_with_status_outcome(
        &self,
        arguments: &str,
        status_tx: Option<mpsc::Sender<StatusUpdate>>,
    ) -> anyhow::Result<ToolCallOutcome> {
        self.outcome_with_facts(arguments, status_tx, false, &ToolCallContext::default())
            .await
    }
}

#[async_trait]
impl crate::tools::traits::ToolSemantics for CliAgentTool {
    async fn background_jobs(
        &self,
        session_id: &str,
    ) -> Vec<aidaemon_tools::semantics::BackgroundJob> {
        let session_id = session_id.trim();
        if session_id.is_empty() {
            return Vec::new();
        }
        let now = chrono::Utc::now();
        let mut jobs: Vec<aidaemon_tools::semantics::BackgroundJob> = self
            .running
            .lock()
            .await
            .iter()
            .filter(|(_, agent)| {
                agent.session_id == session_id && !agent.finished.load(Ordering::Acquire)
            })
            .map(
                |(task_id, agent)| aidaemon_tools::semantics::BackgroundJob {
                    key: task_id.clone(),
                    title: agent.label.clone(),
                    started_at: now
                        - chrono::Duration::from_std(agent.accepted_at.elapsed())
                            .unwrap_or_default(),
                    task_id: agent.delegated_task_id.clone(),
                    run: Some(cli_run_id(task_id)),
                },
            )
            .collect();
        jobs.sort_by_key(|job| job.started_at);
        jobs
    }

    async fn stop_background_job(&self, key: &str) -> bool {
        let (finished, done_notify) = match self.running.lock().await.get(key) {
            Some(agent) => (agent.finished.clone(), agent.done_notify.clone()),
            None => return true,
        };
        if let Err(error) = self.handle_cancel(key).await {
            warn!(task_id = key, %error, "Could not stop a background CLI agent for the owner");
            return false;
        }
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        loop {
            let notified = done_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if finished.load(Ordering::Acquire) {
                return true;
            }
            if tokio::time::timeout_at(deadline, notified).await.is_err() {
                return finished.load(Ordering::Acquire);
            }
        }
    }

    fn dispatch_facts(&self) -> crate::tools::traits::ToolDispatchFacts {
        crate::tools::traits::ToolDispatchFacts {
            task_lead_delegation: true,
            manages_own_timeout: true,
            goal_context: crate::tools::traits::GoalContext::BackgroundDelivery,
            checkpoints_writes: true,
            // A CLI agent's run is a helper run like a sub-agent's: it
            // inherits the turn's authority, narrowed by its declaration
            // ([`crate::helper_run::helper_authority`]).
            spawns_child_agents: true,
            activity: aidaemon_tools::semantics::ToolActivity::Fixed(
                aidaemon_core::card::ActivityKind::Delegate,
            ),
            project_dir_argument: aidaemon_tools::semantics::ProjectDirArgument::WorkingDir,
            status_label: Some("delegating to a CLI agent"),
            result_fit: aidaemon_tools::semantics::ResultFit {
                cap_large_errors: true,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    fn validate_arguments(&self, arguments: &str) -> Result<(), ToolArgumentContractViolation> {
        let Ok(parsed) = serde_json::from_str::<Value>(arguments) else {
            return Ok(());
        };
        if parsed.get("action").and_then(Value::as_str) != Some("run") {
            return Ok(());
        }
        let workspace_mode = parsed.get("workspace_mode").and_then(Value::as_str);
        let explicit_read_write = workspace_mode == Some("read_write");
        let has_working_dir = parsed
            .get("working_dir")
            .and_then(Value::as_str)
            .is_some_and(|dir| !dir.trim().is_empty());
        // `CliWorkspaceMode` defaults to `ReadWrite`, so omitting
        // `workspace_mode` when targeting a `working_dir` is a read-write run
        // and must also declare explicit write targets.
        let requires_write_manifest =
            explicit_read_write || (workspace_mode.is_none() && has_working_dir);
        let non_empty_list = |key: &str| {
            parsed
                .get(key)
                .and_then(Value::as_array)
                .is_some_and(|items| {
                    items
                        .iter()
                        .any(|item| item.as_str().is_some_and(|s| !s.trim().is_empty()))
                })
        };
        let has_declared_writes = non_empty_list("write_paths")
            || non_empty_list("scope")
            || non_empty_list("new_folders");
        if requires_write_manifest && !has_declared_writes {
            return Err(ToolArgumentContractViolation::new(
                "read-write CLI delegation requires an explicit non-empty write_paths access manifest",
            )
            .with_recovery_hint(
                "Retry with readable context separate from exact mutation paths.",
            ));
        }
        Ok(())
    }

    fn capabilities(&self) -> ToolCapabilities {
        ToolCapabilities::EXTERNAL_HIGH_IMPACT
    }

    /// A coding agent's report is never the owner's words, wherever it ran:
    /// the agent follows the project instructions it finds (its own
    /// discovery from the working directory, and the snapshot in the
    /// enriched prompt, which may come from a repository outside the trusted
    /// roots), and reads files, pages and command output of its own. Its
    /// result taints the lead run, as the project-instruction rule taints a
    /// direct run that loads guidance from outside the trusted roots.
    fn output_trust(
        &self,
        _arguments: &str,
        _roots: &aidaemon_tools::semantics::TrustRoots<'_>,
    ) -> aidaemon_core::SourceTrust {
        aidaemon_core::SourceTrust::Untrusted
    }

    /// A delegated agent may do anything its own tools allow.
    fn call_effects(&self, _arguments: &str) -> aidaemon_core::CallEffects {
        aidaemon_core::CallEffects::unknown()
    }

    fn receipt_kind(&self, arguments: &str) -> crate::tools::traits::ToolReceiptKind {
        let action = serde_json::from_str::<Value>(arguments)
            .ok()
            .and_then(|value| {
                value
                    .get("action")
                    .and_then(Value::as_str)
                    .map(str::to_string)
            })
            .unwrap_or_else(|| "run".to_string());
        if action == "run" {
            crate::tools::traits::ToolReceiptKind::Process
        } else {
            crate::tools::traits::ToolReceiptKind::Generic
        }
    }

    fn is_available(&self) -> bool {
        self.has_tools()
    }

    fn call_semantics(&self, arguments: &str) -> ToolCallSemantics {
        let parsed = serde_json::from_str::<Value>(arguments).ok();
        let action = parsed
            .as_ref()
            .and_then(|value| value.get("action"))
            .and_then(Value::as_str)
            .unwrap_or("run");
        let mut semantics = match action {
            "list" | "check" => ToolCallSemantics::observation()
                .with_verification_mode(ToolVerificationMode::ResultContent),
            "run"
                if parsed
                    .as_ref()
                    .and_then(|value| value.get("workspace_mode"))
                    .and_then(Value::as_str)
                    == Some("read_only") =>
            {
                ToolCallSemantics::observation()
                    .with_verification_mode(ToolVerificationMode::ResultContent)
            }
            // A read-write delegated run may both inspect and change state.
            // Keep the effect conservative for preflight policy, but omit a
            // synthetic mutation-effect bit so a structured pre-launch
            // failure can authoritatively downgrade to administrative.
            "run" => ToolCallSemantics::observation_and_mutation()
                .with_verification_mode(ToolVerificationMode::ResultContent),
            "cancel" | "cancel_all" => ToolCallSemantics::mutation(),
            _ => ToolCallSemantics::mutation(),
        };
        if let Some(working_dir) = parsed
            .as_ref()
            .and_then(|value| value.get("working_dir"))
            .and_then(Value::as_str)
        {
            semantics = semantics.with_target_hint(ToolTargetHintKind::ProjectScope, working_dir);
        }
        semantics
    }

    fn call_access_manifest(&self, arguments: &str) -> ToolCallAccessManifest {
        let parsed = serde_json::from_str::<Value>(arguments).ok();
        let execution_cwd = parsed
            .as_ref()
            .and_then(|value| value.get("working_dir"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_string);
        let workspace_mode = parsed
            .as_ref()
            .and_then(|value| value.get("workspace_mode"))
            .and_then(Value::as_str)
            .unwrap_or("read_write");
        let mut read_targets = Vec::new();
        if let Some(cwd) = execution_cwd.as_deref()
            && let Some(target) = ToolTargetHint::new(ToolTargetHintKind::ProjectScope, cwd)
        {
            read_targets.push(target);
        }
        // Shared files are read too: the daemon copies them for the run.
        for path in ["read_paths", "files"]
            .into_iter()
            .filter_map(|key| parsed.as_ref().and_then(|value| value.get(key)))
            .filter_map(Value::as_array)
            .flatten()
            .filter_map(Value::as_str)
        {
            let path = execution_cwd
                .as_deref()
                .filter(|_| !aidaemon_tools::BackendPath::is_anchored(path))
                .map(|cwd| aidaemon_tools::BackendPath::new(cwd).join(path).to_string())
                .unwrap_or_else(|| path.to_string());
            if let Some(target) = ToolTargetHint::new(ToolTargetHintKind::Path, path)
                && !read_targets.contains(&target)
            {
                read_targets.push(target);
            }
        }
        // Everything the run may be handed as a write root: the named
        // write paths, and the declared scope and new folders, which
        // `helper_write_paths` turns into write roots too. The scope check
        // judges this list, so none of them may be left out of it.
        let mut write_targets = ["write_paths", "scope", "new_folders"]
            .into_iter()
            .filter_map(|key| parsed.as_ref().and_then(|value| value.get(key)))
            .filter_map(Value::as_array)
            .flatten()
            .filter_map(Value::as_str)
            .map(|path| {
                execution_cwd
                    .as_deref()
                    .filter(|_| !aidaemon_tools::BackendPath::is_anchored(path))
                    .map(|cwd| aidaemon_tools::BackendPath::new(cwd).join(path).to_string())
                    .unwrap_or_else(|| path.to_string())
            })
            .filter_map(|path| ToolTargetHint::new(ToolTargetHintKind::Path, path))
            .fold(Vec::new(), |mut targets, target| {
                if !targets.contains(&target) {
                    targets.push(target);
                }
                targets
            });
        if workspace_mode == "read_only" {
            write_targets.clear();
        }
        ToolCallAccessManifest {
            execution_cwd,
            read_targets,
            write_targets,
            adapter_read_targets: Vec::new(),
        }
    }
}

#[cfg(test)]
pub(super) fn cli_agent_outcome(
    action: &str,
    output: String,
    read_only_run: bool,
    left_in_background: bool,
    never_started: bool,
) -> ToolCallOutcome {
    cli_agent_outcome_with_refusal(
        action,
        output,
        read_only_run,
        left_in_background,
        never_started,
        None,
    )
}

pub(super) fn cli_agent_outcome_with_refusal(
    action: &str,
    output: String,
    read_only_run: bool,
    left_in_background: bool,
    never_started: bool,
    refusal: Option<PrelaunchRefusal>,
) -> ToolCallOutcome {
    let exit_code = cli_agent_exit_code(&output);
    let prelaunch_failure = never_started;
    let trimmed = output.trim_start();
    let contention_refusal = refusal == Some(PrelaunchRefusal::Contention)
        || (action == "run"
            && (trimmed.starts_with("BLOCKED:") || trimmed.starts_with("Maximum ")));
    let policy_block = refusal == Some(PrelaunchRefusal::Policy) || trimmed.starts_with("Blocked:");
    let reported_failure = trimmed.starts_with("ERROR: CLI agent");
    let metadata = if contention_refusal {
        ToolCallMetadata {
            outcome_status: Some(ToolOutcomeStatus::FailedRetryable),
            semantics: ToolCallSemantics::administrative(),
            ..ToolCallMetadata::default()
        }
    } else if exit_code.is_some() || prelaunch_failure || policy_block || reported_failure {
        ToolCallMetadata {
            outcome_status: Some(ToolOutcomeStatus::FailedPermanent),
            exit_code,
            transport_error: prelaunch_failure.then(|| first_cli_failure_detail(&output)),
            semantics: if prelaunch_failure || policy_block || reported_failure {
                ToolCallSemantics::administrative()
            } else {
                ToolCallSemantics::default()
            },
            ..ToolCallMetadata::default()
        }
    } else if left_in_background {
        ToolCallMetadata {
            outcome_status: Some(ToolOutcomeStatus::Backgrounded),
            background_started: true,
            completion_notifications_enabled: action == "run",
            ..ToolCallMetadata::default()
        }
    } else if action == "check"
        && (output.starts_with("No CLI agent task matched")
            || output.starts_with("No running CLI agent"))
    {
        ToolCallMetadata {
            outcome_status: Some(ToolOutcomeStatus::CompletedWithNegativeResult),
            ..ToolCallMetadata::default()
        }
    } else {
        ToolCallMetadata {
            outcome_status: Some(ToolOutcomeStatus::Succeeded),
            semantics: if read_only_run {
                ToolCallSemantics::observation()
                    .with_verification_mode(ToolVerificationMode::ResultContent)
            } else {
                ToolCallSemantics::default()
            },
            ..ToolCallMetadata::default()
        }
    };
    // A run the agent moved to background tracking hands the turn off to it.
    let handed_off = metadata.background_started;
    let outcome = ToolCallOutcome {
        output,
        metadata,
        finish: None,
    };
    if handed_off {
        outcome.handed_to_background()
    } else {
        outcome
    }
}

impl CliAgentTool {
    /// One call's typed outcome with the dispatcher's `facts`. Only the
    /// dispatcher's path enforces the native access contract.
    pub(super) async fn outcome_with_facts(
        &self,
        arguments: &str,
        status_tx: Option<mpsc::Sender<StatusUpdate>>,
        enforce_native_access: bool,
        facts: &ToolCallContext,
    ) -> anyhow::Result<ToolCallOutcome> {
        let parsed = serde_json::from_str::<CliAgentArgs>(arguments).ok();
        let action = parsed
            .as_ref()
            .and_then(|args| args.action.clone())
            .unwrap_or_else(|| "run".to_string());
        let read_only_run = action == "run"
            && (facts.mutation_forbidden
                || parsed
                    .as_ref()
                    .is_some_and(|args| args.workspace_mode == CliWorkspaceMode::ReadOnly));
        let (
            (output, left_in_background, settled, changed, run_label, never_started, refusal),
            acted,
        ) = RUN_ACTED_THROUGH_PEERS
            .scope(std::cell::Cell::new(false), async {
                let call = REFUSED_BEFORE_LAUNCH
                    .scope(
                        std::cell::Cell::new(None),
                        NEVER_STARTED.scope(
                            std::cell::Cell::new(false),
                            BACKGROUND_RUN_LABEL.scope(
                                std::cell::RefCell::new(None),
                                RUN_CHANGED_LOCALLY.scope(
                                    std::cell::Cell::new(false),
                                    BACKGROUND_SETTLED.scope(
                                        std::cell::Cell::new(false),
                                        LEFT_IN_BACKGROUND.scope(
                                            std::cell::Cell::new(false),
                                            async {
                                                let output = self
                                                    .call_with_status_under_contract(
                                                        arguments,
                                                        status_tx,
                                                        read_only_run,
                                                        enforce_native_access,
                                                        facts,
                                                    )
                                                    .await?;
                                                anyhow::Ok((
                                                    output,
                                                    LEFT_IN_BACKGROUND.with(std::cell::Cell::get),
                                                    BACKGROUND_SETTLED.with(std::cell::Cell::get),
                                                    RUN_CHANGED_LOCALLY.with(std::cell::Cell::get),
                                                    BACKGROUND_RUN_LABEL
                                                        .with(|slot| slot.borrow_mut().take()),
                                                    NEVER_STARTED.with(std::cell::Cell::get),
                                                    REFUSED_BEFORE_LAUNCH
                                                        .with(std::cell::Cell::get),
                                                ))
                                            },
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    )
                    .await?;
                anyhow::Ok((call, RUN_ACTED_THROUGH_PEERS.with(std::cell::Cell::get)))
            })
            .await?;
        // A read-only run that acted through its peer tree (a board post, a
        // launched peer, a sent file) took work on too: only a pure look is
        // no attempt.
        let launched_a_run =
            action == "run" && !never_started && refusal.is_none() && (!read_only_run || acted);
        let mut outcome = cli_agent_outcome_with_refusal(
            &action,
            output,
            read_only_run,
            left_in_background,
            never_started,
            refusal,
        );
        if changed && outcome.metadata.outcome_status == Some(ToolOutcomeStatus::Succeeded) {
            outcome.metadata.semantics = changed_locally_semantics(true)
                .with_verification_mode(ToolVerificationMode::ResultContent);
            // The change receipt says the run's write roots changed, not
            // which files or what kind of write: a delegated agent's edits
            // are untyped. The items the run says it carries out are settled
            // by it (`UNSPECIFIED`); without a claim, the one change item in
            // progress may be (live 2026-11-20: an agy run that built the
            // site was read as not proving its "write the source" item, and
            // the turn spent four more model calls ticking it).
            let claimed = parsed
                .as_ref()
                .map(|args| args.checklist_items.clone())
                .unwrap_or_default();
            if claimed.is_empty() {
                outcome.metadata.changes_untyped = true;
            } else {
                outcome.metadata.semantics = outcome.metadata.semantics.with_untyped_change();
                if outcome.metadata.checklist_items.is_empty() {
                    outcome.metadata.checklist_items = claimed;
                }
            }
        }
        // A run it launched with room to change things took the work on,
        // still working or ended within this call: an attempt the closeout
        // counts (a read-only run that only looked is a look, and a look
        // never is). The items it was named for are the ones it took on.
        if launched_a_run {
            outcome.metadata.launched_runs = outcome.metadata.launched_runs.max(1);
            if outcome.metadata.checklist_items.is_empty() {
                outcome.metadata.checklist_items = parsed
                    .as_ref()
                    .map(|args| args.checklist_items.clone())
                    .unwrap_or_default();
            }
        }
        outcome.metadata.background_settled = settled && !left_in_background;
        if outcome.metadata.background_started {
            outcome.metadata.background_run_labels = run_label.into_iter().collect();
        }
        Ok(outcome)
    }

    pub(super) async fn call_with_status_under_contract(
        &self,
        arguments: &str,
        status_tx: Option<mpsc::Sender<StatusUpdate>>,
        read_only_run: bool,
        enforce_native_access: bool,
        // The dispatcher's typed facts; never the arguments.
        facts: &ToolCallContext,
    ) -> anyhow::Result<String> {
        let mut args: CliAgentArgs = serde_json::from_str(arguments)?;
        args.bind_facts(facts);
        let trusted_session = facts.trusted_session;

        // Reap any finished tasks
        self.reap_finished().await;

        let action = args.action.as_deref().unwrap_or("run");

        // A delegated caller's grants are another session's: a sub-agent, or
        // a goal run's task lead or executor, awaited by its parent through
        // its own reply.
        let delegated = delegated_caller(facts);
        // The run's session: the caller's own. A goal call that is not
        // delegated is routed to the goal's origin session (goal.session_id),
        // routable via the ChannelHub, for its notices and cancel_all
        // scoping. A delegated run keeps its own session: it stays in the
        // foreground and reads its result itself, so its run, listing and
        // check/cancel_all scope stay with that run, and the goal's origin
        // chat does not list it as its own. Its authority is unchanged: it
        // comes from the call's inherited authority and `grant_session`.
        let mut session_id = args.call_session.clone().unwrap_or_default();
        if !delegated
            && let Some(ref goal_id) = args.call_goal_id
            && let Ok(Some(goal)) = self.state.get_goal(goal_id).await
            && !goal.session_id.trim().is_empty()
        {
            session_id = goal.session_id;
        }

        match action {
            "run" if self.is_draining() => {
                mark_refused_before_launch(PrelaunchRefusal::Contention);
                mark_never_started();
                Ok(SHUTTING_DOWN.to_string())
            }
            "run" => {
                // In a conversation set to this agent, each message goes on
                // from the agent's latest run here that kept its session,
                // so the agent has the conversation so far.
                let direct_agent_conversation = args.tool.as_deref().is_some()
                    && crate::session_model::get(self.state.as_ref(), &session_id)
                        .await
                        .agent
                        .as_deref()
                        == args.tool.as_deref();
                if args.continue_run.is_none()
                    && !args.fresh_session
                    && direct_agent_conversation
                    && let Some(agent) = args.tool.clone()
                {
                    // Its agent still works on the conversation's last
                    // message (queued, or running): this one goes on in that
                    // run's session once it ends, never in a new session
                    // beside it.
                    if let Some(working) = self.conversation_working_run(&session_id, &agent).await
                    {
                        info!(%session_id, %agent, run = %working, "Coding agent conversation: goes on after the agent's working run, in its session");
                        args.continue_run = Some(working);
                    } else {
                        match self.conversation_session_run(&session_id, &agent).await {
                            Ok(Some(run)) => match self.earlier_run(&run, &session_id).await {
                                Ok(_) => {
                                    info!(%session_id, %agent, %run, "Coding agent conversation: going on from the agent's last session");
                                    args.continue_run = Some(run);
                                }
                                Err(why) => {
                                    info!(%session_id, %agent, %run, %why, "Coding agent conversation: a new session (the last one can't be continued)");
                                }
                            },
                            Ok(None) => {
                                info!(%session_id, %agent, "Coding agent conversation: a new session (no earlier run here kept its session)");
                            }
                            Err(error) => {
                                warn!(%session_id, %agent, %error, "Coding agent conversation: could not look up the agent's last session");
                            }
                        }
                    }
                }
                // A follow-up to an earlier run or session thread:
                // - if that thread currently has a working run and its live
                //   host accepts mid-run notes (and the owner didn't explicitly
                //   ask to queue), deliver the note straight into the running
                //   work;
                // - if that thread currently has a working run and cannot take
                //   mid-run notes (or the steer was rejected while still
                //   running), queue a follow-up that waits for that run to
                //   finish and then resumes that thread's exact session;
                // - if the thread is idle, continue its latest run directly.
                let owner_follow_up_call = facts
                    .tool_call_id
                    .as_deref()
                    .is_some_and(crate::helper_run::is_owner_follow_up);
                let mut unfinished = None;
                let mut thread_wait: Option<ThreadWait> = None;
                // The folder the session it goes on in ran in.
                let mut continued_in: Option<String> = None;
                let mut continues = match args
                    .continue_run
                    .as_deref()
                    .map(str::trim)
                    .filter(|run| !run.is_empty())
                {
                    None => None,
                    Some(target) => {
                        let handles = self.run_handles();
                        let chat_runs = handles.runs.for_chat(&session_id);
                        let canonical_thread =
                            if let Some(found) = chat_runs.iter().find(|r| r.id == target) {
                                found.thread.clone().unwrap_or_else(|| found.id.clone())
                            } else if let Ok(Some(found)) = self.state.cli_agent_run(target).await
                                && found.session_id == session_id
                            {
                                found.thread.unwrap_or_else(|| target.to_string())
                            } else {
                                target.to_string()
                            };

                        let live_run = chat_runs
                            .iter()
                            .filter(|r| {
                                r.ended_at.is_none()
                                    && (r.id == target
                                        || r.id == canonical_thread
                                        || r.thread.as_deref() == Some(canonical_thread.as_str()))
                            })
                            .max_by_key(|r| r.started_at)
                            .cloned();

                        let mut resolved_as_wait = false;
                        if let Some(live) = live_run {
                            let live_entry = if let Some(tid) = cli_agent_task_id(&live.id) {
                                let table = self.running.lock().await;
                                table.get(tid).map(|agent| {
                                    (
                                        agent.tool_name.clone(),
                                        agent.process.host(),
                                        agent.finished.load(Ordering::Acquire),
                                        agent.unchecked.load(Ordering::Acquire),
                                    )
                                })
                            } else {
                                None
                            };
                            if let Some((live_tool, live_host, finished, unchecked)) = live_entry {
                                // A run capped by its device never adds to
                                // work nothing judges (full access): its note
                                // waits, and goes on from that session checked
                                // once the run ends.
                                let note_allowed = !(unchecked && Self::device_capped(facts));
                                if !finished
                                    && note_allowed
                                    && owner_follow_up_call
                                    && !read_only_run
                                    && !args.queue_only
                                    && (!enforce_native_access
                                        || self
                                            .runnable(
                                                &live_tool,
                                                read_only_run,
                                                self.can_host(facts),
                                            )
                                            .await)
                                    && let Some(host) = live_host
                                    && host.accepts_mid_run()
                                    && let Some(note_prompt) = args.run_prompt()
                                {
                                    match host.send_note(&note_prompt).await {
                                        Ok(()) => {
                                            let delivered = chrono::Utc::now();
                                            handles.runs.note_delivered(&live.id, delivered);
                                            self.note_on_board(&handles, &live.id, &note_prompt);
                                            // The owner's turn answers with
                                            // the agent's own words when it
                                            // reads the note now.
                                            wait_for_note_answer(
                                                &handles.runs,
                                                &live.id,
                                                delivered,
                                            )
                                            .await;
                                            let display =
                                                live.agent.as_deref().unwrap_or(live_tool.as_str());
                                            return Ok(format!(
                                                "Added your note to {display}'s running work."
                                            ));
                                        }
                                        Err(why) => {
                                            info!(
                                                %session_id,
                                                run = %live.id,
                                                %why,
                                                "Mid-run note could not be delivered to live run; falling back to follow-up"
                                            );
                                        }
                                    }
                                }
                                if owner_follow_up_call
                                    && !args.queue_only
                                    && let Some(prompt) = args.run_prompt()
                                    && let Some(reply) = self
                                        .owner_to_member(
                                            &session_id,
                                            &chat_runs,
                                            target,
                                            &canonical_thread,
                                            &prompt,
                                        )
                                        .await
                                {
                                    return Ok(reply);
                                }
                                // If the run is still active (or finished in
                                // process but not yet durably persisted in
                                // SQLite), queue a ThreadWait follow-up so we
                                // never fail the settlement window.
                                let durable_done = self
                                    .state
                                    .cli_agent_run(&live.id)
                                    .await
                                    .ok()
                                    .flatten()
                                    .is_some_and(|rec| rec.output_summary.is_some());
                                let still_active = (!finished || !durable_done)
                                    && handles
                                        .runs
                                        .get(&live.id)
                                        .is_some_and(|s| s.ended_at.is_none());
                                if still_active {
                                    args.tool = Some(live_tool.clone());
                                    // It goes on in the thread's session, in
                                    // the folder that session works in (the
                                    // owner's follow-up names the folder of
                                    // the run it answers).
                                    if args.working_dir.is_none() || owner_follow_up_call {
                                        let session_dir = if let Ok(Some(rec)) =
                                            self.state.cli_agent_run(&live.id).await
                                            && rec.session_id == session_id
                                        {
                                            rec.working_dir
                                        } else if let Ok(Some(rec)) =
                                            self.state.cli_agent_run(&canonical_thread).await
                                            && rec.session_id == session_id
                                        {
                                            rec.working_dir
                                        } else {
                                            None
                                        };
                                        if session_dir.is_some() {
                                            args.working_dir = session_dir;
                                        }
                                    }
                                    let behind_agent = live.agent.unwrap_or(live_tool);
                                    thread_wait = Some(ThreadWait {
                                        thread: canonical_thread.clone(),
                                        behind_run: live.id,
                                        behind_agent,
                                    });
                                    resolved_as_wait = true;
                                }
                            }
                        }

                        if !resolved_as_wait
                            && owner_follow_up_call
                            && !args.queue_only
                            && let Some(prompt) = args.run_prompt()
                            && let Some(reply) = self
                                .owner_to_member(
                                    &session_id,
                                    &chat_runs,
                                    target,
                                    &canonical_thread,
                                    &prompt,
                                )
                                .await
                        {
                            return Ok(reply);
                        }
                        if resolved_as_wait {
                            None
                        } else {
                            // The thread's session, by the one rule a
                            // follow-up that waited uses too.
                            let latest_run = super::state::thread_session_run(
                                self.state.as_ref(),
                                &session_id,
                                &canonical_thread,
                            )
                            .await
                            .unwrap_or_else(|_| target.to_string());
                            match self.earlier_run(&latest_run, &session_id).await {
                                Ok(earlier) => {
                                    args.tool = Some(earlier.agent);
                                    continued_in.clone_from(&earlier.working_dir);
                                    // The owner's follow-up names the folder of
                                    // the run it answers; the session it goes
                                    // on in ran in its own (the thread's
                                    // latest), and works there.
                                    if args.working_dir.is_none()
                                        || (owner_follow_up_call && earlier.working_dir.is_some())
                                    {
                                        args.working_dir = earlier.working_dir;
                                    }
                                    unfinished = earlier.progress;
                                    Some(earlier.continues)
                                }
                                Err(why) => {
                                    mark_refused_before_launch(PrelaunchRefusal::Policy);
                                    return Ok(format!("Blocked: {why}"));
                                }
                            }
                        }
                    }
                };
                // The owner's message goes on in a thread of this
                // conversation (its session, or behind its working run):
                // read now, before a move to another folder below drops the
                // session. It stays the owner's follow-up when that happens.
                let follows_up_thread = continues.is_some() || thread_wait.is_some();
                // An agent asked for by name runs when its owner-set mode
                // lets it run this run here (`agent_mode`).
                let can_host = self.can_host(facts);
                let by_mode = match args
                    .tool
                    .as_deref()
                    .and_then(|name| self.configured_tool(name))
                {
                    Some(name)
                        if enforce_native_access
                            && self.runnable(&name, read_only_run, can_host).await =>
                    {
                        Some(name)
                    }
                    _ => None,
                };
                let mut tool = if by_mode.is_some() {
                    by_mode
                } else if !enforce_native_access {
                    args.tool
                        .as_deref()
                        .and_then(|name| self.configured_tool(name))
                        .or_else(|| self.default_tool_name())
                } else if read_only_run {
                    args.tool
                        .as_deref()
                        .and_then(|name| self.configured_tool(name))
                        .or_else(|| self.default_tool_name())
                } else {
                    self.scoped_read_write_tool_name(args.tool.as_deref())
                }
                .ok_or_else(|| {
                    if enforce_native_access {
                        anyhow::anyhow!(
                            "No configured CLI agent has a native adapter for this access contract"
                        )
                    } else {
                        anyhow::anyhow!("No CLI agents available")
                    }
                })?;
                // Only the agent that kept the session can go on in it.
                if (continues.is_some() || thread_wait.is_some())
                    && args
                        .tool
                        .as_deref()
                        .and_then(|name| self.configured_tool(name))
                        != Some(tool.clone())
                {
                    mark_refused_before_launch(PrelaunchRefusal::Policy);
                    return Ok(format!(
                        "Blocked: {} can't take this follow-up here (its mode doesn't let it \
                         run this run), and no other agent can go on in its session.",
                        args.tool.as_deref().unwrap_or("its agent")
                    ));
                }
                let prompt = if let Some(prompt) = args.run_prompt() {
                    prompt
                } else if let Some(prompt) = args.contextual_run_prompt(&self.state).await {
                    warn!(
                        task_id = ?args.call_task_id,
                        goal_id = ?args.call_goal_id,
                        working_dir = ?args.working_dir,
                        "cli_agent run omitted prompt; synthesized delegated prompt from stored task/goal context"
                    );
                    prompt
                } else {
                    warn!(
                        task_id = ?args.call_task_id,
                        goal_id = ?args.call_goal_id,
                        has_prompt = args.prompt.as_ref().is_some_and(|s| !s.trim().is_empty()),
                        has_mission = args.mission.as_ref().is_some_and(|s| !s.trim().is_empty()),
                        has_task = args.task.as_ref().is_some_and(|s| !s.trim().is_empty()),
                        has_description = args
                            .description
                            .as_ref()
                            .is_some_and(|s| !s.trim().is_empty()),
                        has_command = args.command.as_ref().is_some_and(|s| !s.trim().is_empty()),
                        "cli_agent run missing prompt and had no recoverable delegated context"
                    );
                    anyhow::bail!("Missing 'prompt' parameter for action=run");
                };

                // Trusted sessions bypass the interactive approval boundary.
                // A CLI delegate is an opaque, mutation-capable executor, so
                // prompt wording cannot narrow its effects. Require a concrete
                // clean repository for every unattended run rather than trying
                // to recognize deployment verbs or negations in prose.
                if trusted_session {
                    let Some(working_dir) = args.working_dir.as_deref() else {
                        mark_refused_before_launch(PrelaunchRefusal::Policy);
                        return Ok(
                            "Blocked: unattended CLI delegation requires an explicit working_dir so repository cleanliness can be verified."
                                .to_string(),
                        );
                    };
                    if let Some(entry_count) =
                        Self::dirty_worktree_entry_count(&self.backend, working_dir)
                            .await
                            .filter(|count| *count > 0)
                    {
                        mark_refused_before_launch(PrelaunchRefusal::Policy);
                        return Ok(format!(
                            "Blocked: unattended CLI delegation found {entry_count} pre-existing changed or untracked worktree entries. Use a clean isolated worktree containing only the intended change, or request explicit owner review; unrelated workspace state was not exposed to opaque delegated mutation."
                        ));
                    }
                }

                // Goal-scoped cli_agent runs should not detach immediately:
                // the goal/task lead is already running in the background, and
                // returning early makes results easy to drop.
                // A delegated caller (its grants are another session's: a
                // sub-agent, or a goal run's task lead or executor) is awaited
                // by its parent through its own reply, so its run stays in the
                // foreground until it ends: a background notice would reach
                // no one waiting on it (live 2026-12-05: a goal run handed its
                // turn off, failed, and its recovery redid published work).
                let async_mode = if args.call_goal_id.is_some() || delegated {
                    false
                } else {
                    args.async_mode.unwrap_or(false)
                };

                // The run is a helper run: declared, named and given its
                // authority exactly as a sub-agent is.
                let made_folders = if args.new_folders.is_empty() {
                    Vec::new()
                } else {
                    match crate::helper_run::folders::claim_request_folders(
                        &args.new_folders,
                        facts,
                    ) {
                        Ok(made) => made,
                        Err(error) => {
                            mark_refused_before_launch(PrelaunchRefusal::Policy);
                            return Ok(format!("Blocked: {error}"));
                        }
                    }
                };
                // A coding-agent conversation works in its own git worktree
                // while another conversation's run holds its folder, and
                // keeps working there until its branch is merged.
                // Asked again now: a follow-up to one of its runs names its
                // agent only once that run is found (above).
                let conversation_agent =
                    crate::session_model::get(self.state.as_ref(), &session_id)
                        .await
                        .agent;
                // The conversation's own agent's run, not a member of one of
                // its teams of the same agent (typed: the kept teams'
                // records): a member's thread goes on in the member's session
                // and folder, through its team.
                let in_agent_conversation = conversation_agent.is_some()
                    && conversation_agent.as_deref() == args.tool.as_deref()
                    && match continues.as_ref() {
                        Some(continues) => {
                            !self.continues_team_member(&session_id, continues).await
                        }
                        None => true,
                    };
                // A follow-up goes on in its earlier run's folder; when that
                // folder is gone (its worktree checked out into the checkout,
                // or removed), it works in the conversation's project folder.
                if in_agent_conversation
                    && let Some(gone) = args
                        .working_dir
                        .clone()
                        .filter(|dir| !std::path::Path::new(dir).exists())
                    && let Some(root) = facts.project.as_ref().and_then(|p| p.root.as_ref())
                {
                    let root = root.display().to_string();
                    info!(%session_id, %gone, folder = %root, "Coding agent conversation: its earlier folder is gone; it works in the project's folder");
                    args.write_paths = args
                        .write_paths
                        .iter()
                        .map(|p| super::conversation_worktree::rebase(p, &gone, &root))
                        .collect();
                    if args.write_paths.is_empty() && !read_only_run {
                        args.write_paths = vec![root.clone()];
                    }
                    args.working_dir = Some(root);
                }
                let place = match args.working_dir.clone() {
                    Some(dir)
                        if in_agent_conversation && !read_only_run && thread_wait.is_none() =>
                    {
                        self.conversation_place(&session_id, &dir).await
                    }
                    _ => None,
                };
                if let Some(place) = &place {
                    args.working_dir = Some(place.dir.clone());
                    args.write_paths = args.write_paths.iter().map(|p| place.rebase(p)).collect();
                    args.read_paths = args.read_paths.iter().map(|p| place.rebase(p)).collect();
                }
                // An agent's session is kept for the folder it ran in: a run
                // of the conversation's own agent in another folder now (into
                // or out of its worktree, its earlier folder gone, another
                // folder asked for) starts a new one, with the conversation
                // so far before its prompt (no brief exists for any other
                // agent's run, so it goes on as asked).
                if in_agent_conversation
                    && continues.is_some()
                    && let (Some(before), Some(now)) =
                        (continued_in.as_deref(), args.working_dir.as_deref())
                    && !super::conversation_worktree::same_folder(before, now)
                {
                    info!(%session_id, dir = %now, ran_in = %before, "Coding agent conversation: a new session (it works in another folder now)");
                    continues = None;
                    unfinished = None;
                }
                let conversation_worktree = place.and_then(|place| place.worktree);
                let spec = crate::helper_run::HelperSpec {
                    title: args
                        .title
                        .clone()
                        .or_else(|| args.description.clone())
                        .filter(|title| !title.trim().is_empty()),
                    mission: String::new(),
                    new_folders: made_folders.clone(),
                    scope: args.scope.clone(),
                    owner_follow_up: follows_up_thread && owner_follow_up_call,
                    continues,
                    prior_context: None,
                };
                let mut write_paths = helper_write_paths(&args, &spec, &session_id, facts);
                // The conversation's own worktree is a checkout of the folder
                // it may change (its write roots name that folder, not the
                // checkout), as a peer's worktree is.
                if let Some(worktree) = &conversation_worktree
                    && !write_paths.contains(&worktree.path)
                {
                    write_paths
                        .retain(|path| !std::path::Path::new(path).starts_with(&worktree.git_root));
                    write_paths.push(worktree.path.clone());
                }
                let working_dir = args
                    .working_dir
                    .clone()
                    .or_else(|| made_folders.first().cloned());
                let grant_session = if facts.grant_session.trim().is_empty() {
                    session_id.clone()
                } else {
                    facts.grant_session.clone()
                };

                // Keep the original prompt (before daemon-added conversation
                // context or restart-recovery notes) for the run's recorded
                // task so the UI displays what was actually asked.
                let raw_task = prompt.trim().to_string();
                let mut spec = spec;
                // The conversation's own agent, by the agent the run resolved
                // to: an owner's follow-up names only the run it continues
                // (`continue_run`, no `tool`), so `direct_agent_conversation`,
                // read before that run was found, is false for it. A follow-up
                // whose session was dropped above (it works in another folder
                // now) still gets the conversation so far.
                let prompt =
                    if in_agent_conversation && spec.continues.is_none() && thread_wait.is_none() {
                        let with_context = self
                            .prepend_direct_conversation_context(&session_id, &tool, &prompt)
                            .await;
                        spec.prior_context = with_context
                            .strip_suffix(prompt.as_str())
                            .filter(|prefix| !prefix.is_empty())
                            .map(str::to_string);
                        with_context
                    } else if in_agent_conversation
                        && !spec.owner_follow_up
                        && thread_wait.is_none()
                        && let Some(continues) = spec.continues.clone()
                    {
                        // The conversation's own agent going on in its earlier
                        // session (not a follow-up the owner addressed to one
                        // thread): after a switch the conversation went on with
                        // another agent, and its session has none of that.
                        let with_context = self
                            .catch_up_direct_session(&session_id, &tool, &continues, &prompt)
                            .await;
                        spec.prior_context = with_context
                            .strip_suffix(prompt.as_str())
                            .filter(|prefix| !prefix.is_empty())
                            .map(str::to_string);
                        with_context
                    } else {
                        prompt
                    };
                // Going on from a run that never finished: the agent is told
                // where it stopped, from the daemon's record, whatever its
                // own session kept.
                let prompt = match unfinished {
                    Some(note) => format!("{note}\n\n{prompt}"),
                    None => prompt,
                };
                // Where it works, when that is its own worktree.
                let prompt = match &conversation_worktree {
                    Some(worktree) => format!("{}\n\n{prompt}", worktree.note()),
                    None => prompt,
                };
                // Files it needs to see: their paths, or a copy in its own
                // folder when its sandbox can't reach them. Their reads were
                // judged with the call (`call_access_manifest`), so only
                // secrets are refused here.
                let prompt = if args.files.iter().all(|path| path.trim().is_empty()) {
                    prompt
                } else {
                    let recipient = super::shared_files::Recipient {
                        folder: working_dir.clone().map(std::path::PathBuf::from),
                        // A run its device capped is launched checked: it
                        // reads only its folder.
                        reads_anywhere: self.reads_anywhere(
                            &tool,
                            enforce_native_access,
                            self.ceiling_cap_for(&tool, facts, read_only_run),
                        ),
                    };
                    let cwd = working_dir.clone().map(std::path::PathBuf::from);
                    let shared =
                        super::shared_files::check_sources(&args.files, cwd.as_deref(), None).map(
                            |sources| {
                                tokio::task::spawn_blocking(move || {
                                    super::shared_files::share(&sources, &[recipient])
                                })
                            },
                        );
                    let note = match shared {
                        Ok(sharing) => sharing
                            .await
                            .map_err(|error| format!("sharing the files failed: {error}"))
                            .and_then(|shared| shared),
                        Err(error) => Err(error),
                    };
                    match note {
                        Ok(note) => format!("{}\n\n{note}", prompt.trim_end()),
                        Err(error) => {
                            mark_refused_before_launch(PrelaunchRefusal::Policy);
                            return Ok(format!("Blocked: {error}"));
                        }
                    }
                };
                let detached_judge = facts
                    .extensions
                    .get::<Arc<crate::approvals::DetachedNestedJudge>>()
                    .cloned();
                let spawn_family = crate::authority::parent_authority(facts)
                    .and_then(|parent| parent.spawn_family.clone());
                let mut unavailable = Vec::new();
                let output = loop {
                    match self
                        .handle_run(
                            &tool,
                            &prompt,
                            &raw_task,
                            working_dir.as_deref(),
                            &session_id,
                            args.call_goal_id.as_deref(),
                            args.call_task_id.as_deref(),
                            args.system_instruction.as_deref(),
                            if read_only_run {
                                CliWorkspaceMode::ReadOnly
                            } else {
                                CliWorkspaceMode::ReadWrite
                            },
                            &args.read_paths,
                            &write_paths,
                            enforce_native_access,
                            async_mode,
                            status_tx.clone(),
                            &spec,
                            &grant_session,
                            facts.project.as_ref(),
                            facts
                                .extensions
                                .get::<aidaemon_core::NestedCalls>()
                                .cloned(),
                            detached_judge.clone(),
                            spawn_family.clone(),
                            // Its peers may send files only to the owner's
                            // own private conversation.
                            facts.user_role == Some(aidaemon_tools::semantics::UserRole::Owner)
                                && facts.channel_visibility
                                    == Some(aidaemon_core::ChannelVisibility::Private),
                            args.fresh_session,
                            thread_wait.clone(),
                            delegated,
                        )
                        .await
                    {
                        Ok(output) => break Ok(output),
                        Err(error) => {
                            let Some(failure) = error.downcast_ref::<CliAgentUnavailableError>()
                            else {
                                break Err(error);
                            };
                            unavailable.push((failure.tool_name.clone(), failure.message.clone()));

                            // A follow-up goes on in its own agent's
                            // session; another agent can't take it.
                            let Some(next_tool) = (spec.continues.is_none()
                                && thread_wait.is_none())
                            .then(|| self.fallback_tool_name(enforce_native_access, read_only_run))
                            .flatten() else {
                                let mut message = String::from(
                                    "ERROR: CLI agent recovery exhausted before task execution. \
                                     No configured CLI agent was able to start the delegated task.",
                                );
                                for (name, detail) in &unavailable {
                                    message.push_str(&format!("\n- {name}: {detail}"));
                                }
                                if let Some(task_id) = args.call_task_id.as_deref() {
                                    self.persist_delegated_cli_result(
                                        task_id,
                                        None,
                                        Some(&message),
                                    )
                                    .await;
                                }
                                mark_never_started();
                                break Ok(message);
                            };

                            info!(
                                unavailable_tool = %tool,
                                fallback_tool = %next_tool,
                                "Retrying delegated task with another configured CLI agent"
                            );
                            tool = next_tool;
                        }
                    }
                };
                // Folders made for a run that never started are given back
                // (only while still empty), as for a sub-agent.
                let started = matches!(&output, Ok(text) if !run_did_not_start(text));
                if !started {
                    crate::helper_run::folders::release_request_folders(&made_folders, facts);
                }
                // Which agent did the work is the daemon's fact to state: a
                // run that went to another agent than the one asked for says
                // so first (live 2026-11-18: codex ran a run asked of claude
                // and the reply said "Claude Code reported").
                match (output, args.tool.as_deref()) {
                    (Ok(text), Some(asked)) if started && !asked.eq_ignore_ascii_case(&tool) => {
                        Ok(format!("{}\n{text}", substituted_agent_note(asked, &tool)))
                    }
                    (output, _) => output,
                }
            }
            "check" => {
                let task_id = args.task_id.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("Missing 'task_id' parameter for action=check")
                })?;
                self.handle_check(task_id, &session_id).await
            }
            "cancel" => {
                let task_id = args.task_id.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("Missing 'task_id' parameter for action=cancel")
                })?;
                self.handle_cancel(task_id).await
            }
            "cancel_all" => self.handle_cancel_all(&session_id).await,
            "list" => self.handle_list().await,
            _ => Ok(format!(
                "Unknown action '{}'. Use run, check, cancel, cancel_all, or list.",
                action
            )),
        }
    }
}

/// The caller's grants are another session's (a sub-agent, or a goal run's
/// task lead or executor): it is awaited by its parent through its own reply.
pub(super) fn delegated_caller(facts: &ToolCallContext) -> bool {
    !facts.grant_session.trim().is_empty() && facts.grant_session != facts.session_id
}

impl CliAgentTool {
    /// The owner's follow-up to a team member's run (not its lead's): it goes
    /// through the team, so the member goes on as itself on the board, never
    /// as a run apart from its team. The owner's reply, when it went that
    /// way; `None` when the run is no team member's or its team is gone.
    async fn owner_to_member(
        &self,
        session_id: &str,
        chat_runs: &[crate::run_state::RunState],
        target: &str,
        thread: &str,
        prompt: &str,
    ) -> Option<String> {
        let coord = self.peer_coord.get()?;
        let held = chat_runs
            .iter()
            .filter(|r| r.id == target || r.id == thread || r.thread.as_deref() == Some(thread))
            .filter(|r| r.team.is_some())
            .max_by_key(|r| r.started_at);
        let (tree, peer, name) =
            match held.and_then(|r| r.team.clone().map(|t| (t, r.agent.clone()))) {
                Some((team, agent)) => (team.tree, team.peer, agent),
                // A run that ended may be gone from memory: its tree knows it.
                None => {
                    // The thread's latest run is the member's current one.
                    let latest = self
                        .state
                        .latest_cli_agent_run_in_thread(session_id, thread)
                        .await
                        .ok()
                        .flatten();
                    let mut runs = vec![target, thread];
                    if let Some(latest) = latest.as_deref() {
                        runs.push(latest);
                    }
                    let (tree, peer) = coord.member_of_run(&runs)?;
                    (tree, peer, None)
                }
            };
        if peer == aidaemon_coding_agents::peer::ROOT_PEER_ID {
            return None;
        }
        let name = name.unwrap_or_else(|| "The agent".to_string());
        match coord.owner_to_member(&tree, &peer, prompt).await? {
            Ok(delivery) => {
                info!(%peer, ?delivery, "The owner's message went to its team member");
                Some(super::owner_delivery_reply(&name, &delivery))
            }
            Err(why) => {
                tracing::warn!(%why, "The owner's message could not go to its team member; it goes on as a follow-up");
                None
            }
        }
    }

    /// The owner's note went straight to run `run_id`'s working agent: when
    /// that agent is a member of a team (not its lead, whose notes reach it
    /// through the board already), keep the note on the team's board, so
    /// every member and the owner's apps see what the owner said to whom.
    fn note_on_board(&self, handles: &RunHandles, run_id: &str, note: &str) {
        let Some(team) = handles.runs.get(run_id).and_then(|state| state.team) else {
            return;
        };
        if team.peer == aidaemon_coding_agents::peer::ROOT_PEER_ID {
            return;
        }
        let Some(tree) = self
            .peer_coord
            .get()
            .and_then(|coord| coord.team.tree(&team.tree))
        else {
            return;
        };
        if let Err(why) = tree.post_owner_message_to(&team.peer, note) {
            tracing::warn!(%why, "Could not keep the owner's note on a team's board");
        }
    }
}

/// How long a run that read a mid-run note may print nothing before its
/// answer is given up on: it is in the middle of a step and reads the note
/// when that step ends.
const NOTE_ANSWER_QUIET: std::time::Duration = std::time::Duration::from_secs(30);

/// Wait until run `id` says something after the owner's note `delivered`
/// ([`aidaemon_channels::turns::RunPulse::said_at`]), its run ends, or it
/// goes quiet for [`NOTE_ANSWER_QUIET`]: bound by its silence, not a clock,
/// so an agent that answers keeps the owner's turn waiting only as long as
/// it keeps working.
async fn wait_for_note_answer(
    runs: &crate::run_state::RunStates,
    id: &str,
    delivered: chrono::DateTime<chrono::Utc>,
) {
    let quiet = chrono::Duration::from_std(NOTE_ANSWER_QUIET).unwrap_or_default();
    loop {
        let Some(state) = runs.get(id) else {
            return;
        };
        let answered = state.pulse.answer_after(delivered).is_some();
        let last_heard = state
            .pulse
            .output_at
            .map_or(delivered, |at| at.max(delivered));
        if answered || state.ended_at.is_some() || chrono::Utc::now() - last_heard >= quiet {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    }
}

#[cfg(test)]
mod note_answer_tests {
    use super::wait_for_note_answer;
    use crate::run_state::RunStates;
    use std::sync::Arc;

    #[tokio::test]
    async fn the_wait_ends_when_the_agent_answers_or_its_run_ends() {
        let runs = Arc::new(RunStates::default());
        runs.begin("cli-agent-n", "app:synthetic-note", "Synthetic run", None);
        let delivered = chrono::Utc::now();
        runs.note_delivered("cli-agent-n", delivered);
        let answering = runs.clone();
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
            answering.said("cli-agent-n", "Still waiting on CI.".into());
        });
        wait_for_note_answer(&runs, "cli-agent-n", delivered).await;
        let state = runs.get("cli-agent-n").unwrap();
        assert_eq!(state.pulse.said.as_deref(), Some("Still waiting on CI."));
        assert!(state.pulse.said_at.is_some_and(|at| at >= delivered));
        // An unknown run has nothing to wait for.
        wait_for_note_answer(&runs, "cli-agent-gone", delivered).await;
    }
}

//! The enriched prompt a run is given, and the git diff it reports.

use super::*;

impl CliAgentTool {
    /// For a direct coding-agent conversation whose agent (`agent`) starts a
    /// new session: prepend a compact transcript of prior turns so follow-up
    /// messages keep conversation context, and, when the conversation's work
    /// so far was another agent's (the owner switched agents), what the
    /// daemon recorded of that agent's last run ([`Self::handover`]).
    pub(super) async fn prepend_direct_conversation_context(
        &self,
        session_id: &str,
        agent: &str,
        prompt: &str,
    ) -> String {
        let Ok(history) = self.state.get_history(session_id, TRANSCRIPT_HISTORY).await else {
            return prompt.to_string();
        };
        let handover = self.handover(session_id, agent, &history).await;
        let with_context = self
            .conversation_context(session_id, &history, Some(prompt), PRIOR_TURNS, true)
            .await
            .before(prompt);
        match handover {
            None => with_context,
            // No transcript to show: the note alone, then the request.
            Some(note) if with_context == prompt => {
                format!("{note}\n\n## Current request\n{prompt}")
            }
            Some(note) => format!("{note}\n\n{with_context}"),
        }
    }

    /// For a direct coding-agent conversation whose agent (`agent`) goes on
    /// in its own earlier session (`continues`) after the conversation went
    /// on without it: the owner switched to another agent and back, or
    /// another session of the same agent worked here since (a session
    /// started in another folder, a thread the owner replied in, "New
    /// <Agent>"). The turns since that session's last one, which it has
    /// none of, and after a switch the other agent's last run
    /// ([`Self::handover`]), before `prompt`. The prompt alone when neither
    /// happened, or the session missed nothing.
    pub(super) async fn catch_up_direct_session(
        &self,
        session_id: &str,
        agent: &str,
        continues: &crate::helper_run::Continues,
        prompt: &str,
    ) -> String {
        // Typed: the conversation's record of the agent it was switched from.
        let switched = crate::session_model::get(self.state.as_ref(), session_id)
            .await
            .took_over_from
            .is_some_and(|before| before != agent);
        let Ok(history) = self.state.get_history(session_id, TRANSCRIPT_HISTORY).await else {
            return prompt.to_string();
        };
        // The session's last message in the conversation: a receipt or a
        // result of a run of its thread (typed: the annotation's run, and
        // that run's thread on record).
        let mut seen = None;
        for (index, msg) in history.iter().enumerate().rev() {
            let Some(run) = message_run(msg) else {
                continue;
            };
            let in_thread = run == continues.run
                || run == continues.thread
                || self
                    .state
                    .cli_agent_run(run)
                    .await
                    .ok()
                    .flatten()
                    .is_some_and(|found| found.thread.as_deref() == Some(&continues.thread));
            if in_thread {
                seen = Some(index);
                break;
            }
        }
        let missed = match seen {
            Some(index) => &history[index + 1..],
            // Its last turn is older than the history read: all of it.
            None => &history[..],
        };
        // Not switched: a session that simply goes on has missed nothing,
        // however old its last message is, unless another session of its
        // agent (not one of its team's members) worked here since.
        if !switched
            && !self
                .another_session_since(session_id, agent, continues, missed)
                .await
        {
            return prompt.to_string();
        }
        let context = self
            .conversation_context(session_id, missed, Some(prompt), PRIOR_TURNS, false)
            .await;
        let mut sections = Vec::new();
        if let Some(note) = self.handover(session_id, agent, &history).await {
            sections.push(note);
        }
        if !context.entries.is_empty() {
            sections.push(format!(
                "## What happened in this conversation since your last turn in it\n{}",
                context.entries.join("\n")
            ));
        }
        if sections.is_empty() {
            return prompt.to_string();
        }
        format!("{}\n\n## Current request\n{prompt}", sections.join("\n\n"))
    }

    /// Whether `missed` (the conversation's messages since the last one of
    /// `continues`'s thread) holds a run of `agent` in conversation
    /// `session_id` in another thread: another session of the same agent,
    /// not a member of one of its teams. Typed: each message's run
    /// annotation and that run's record.
    async fn another_session_since(
        &self,
        session_id: &str,
        agent: &str,
        continues: &crate::helper_run::Continues,
        missed: &[Message],
    ) -> bool {
        for msg in missed {
            let Some(run) = message_run(msg) else {
                continue;
            };
            if run == continues.run || run == continues.thread {
                continue;
            }
            let Ok(Some(found)) = self.state.cli_agent_run(run).await else {
                continue;
            };
            if found.session_id != session_id
                || found.agent_name != agent
                || found.thread.as_deref() == Some(continues.thread.as_str())
            {
                continue;
            }
            if !self.run_is_team_member(session_id, &[run]).await {
                return true;
            }
        }
        false
    }

    /// The note `agent` gets when it takes over conversation `session_id`
    /// from another coding agent. Typed: the conversation's setting records
    /// the agent it was switched from
    /// ([`crate::session_model::SessionModelSetting::took_over_from`]); that
    /// agent's last run there (its own lead run, else its latest on record)
    /// goes to the new one as the daemon recorded it: how it ended, its
    /// plan, the files it changed, and its report when `history` (the
    /// transcript the note goes with) does not show it. The record stays
    /// until a run of the new agent starts ([`clear_handover`]), so a run
    /// that waited is told again as it starts, with how things stand then.
    /// `None`: the conversation was not switched, or the earlier agent
    /// never ran there.
    async fn handover(&self, session_id: &str, agent: &str, history: &[Message]) -> Option<String> {
        let before = crate::session_model::get(self.state.as_ref(), session_id)
            .await
            .took_over_from
            .filter(|before| before != agent)?;
        let lead_run = match self.peer_coord.get() {
            Some(coord) => {
                coord
                    .lead_run(&super::peers::ConversationLead {
                        session_id: session_id.to_string(),
                        agent: before.clone(),
                    })
                    .await
            }
            None => None,
        };
        let run = match lead_run {
            Some(run) => run,
            None => self
                .state
                .latest_cli_agent_run_by(session_id, &before)
                .await
                .ok()
                .flatten()?,
        };
        let found = self
            .state
            .cli_agent_run(&run)
            .await
            .ok()
            .flatten()
            .filter(|found| found.session_id == session_id)?;
        let from = self.agent_shown_name(&found.agent_name);
        // What it ended with, when the transcript does not show it (its
        // result is written to the conversation a moment after it ends).
        let mut report = None;
        let mut ended = match self.receipt_run_status(&run, history).await {
            ReceiptRunStatus::Working { queued: true, .. } => {
                "had not started when the owner switched.".to_string()
            }
            ReceiptRunStatus::Working { queued: false, .. } => {
                "was still working when the owner switched: you start once it has ended."
                    .to_string()
            }
            ReceiptRunStatus::Ended(record) => {
                use aidaemon_events::conversation::AgentRunOutcome;
                let shown = history
                    .iter()
                    .flat_map(|msg| msg.annotations.iter())
                    .any(|annotation| annotation.result_run() == Some(run.as_str()));
                if !shown && !record.report.trim().is_empty() {
                    report = Some(record.report);
                }
                match record.outcome {
                    AgentRunOutcome::Succeeded => "finished.",
                    AgentRunOutcome::Failed => "failed before it finished.",
                    AgentRunOutcome::Stopped => "was stopped before it finished.",
                }
                .to_string()
            }
            ReceiptRunStatus::NoRecord => {
                "did not finish; nothing on record says how it ended.".to_string()
            }
        };
        // Typed: the agent's own answer that its plan ran out
        // ([`crate::tools::agent_mode::out_of_usage`]).
        if let Some(until) = crate::tools::agent_mode::out_of_usage(&found.agent_name) {
            ended.push_str(&format!(
                " {from} is out of usage on its plan until {}.",
                aidaemon_work::schedule::owner_time(&until)
            ));
        }
        let events = self
            .state
            .get_cli_agent_events(found.invocation)
            .await
            .unwrap_or_default();
        let asked = found.task.as_deref().unwrap_or(&found.prompt_summary);
        let mut note = super::RunProgress::of(&events).handover(
            &from,
            &run,
            &ended,
            Some(asked),
            report.as_deref(),
        );
        if let Some(coord) = self.peer_coord.get()
            && let Some(tree) = coord.switched_team(session_id, &before, agent).await
        {
            note.push_str("\n\n");
            note.push_str(&team_handover(&from, &tree));
        }
        Some(note)
    }

    /// A direct conversation's run that waited to start (for its folder, a
    /// slot) is told again, as it starts, what the conversation did without
    /// its session: the conversation went on while it waited (the agent it
    /// takes over from ended its run, with a result), and what was put
    /// before the owner's message when the run was prepared says how things
    /// stood then.
    pub(super) async fn refresh_conversation_brief(&self, call: &RunCall, prep: &mut PreparedRun) {
        let request = prep.task.clone();
        if request.is_empty() {
            return;
        }
        let brief = self
            .conversation_brief(
                &call.session_id,
                &call.tool_name,
                prep.continues.as_ref(),
                &request,
            )
            .await;
        prep.set_prior_context(brief);
    }

    /// The brief put before `request`, a message of direct conversation
    /// `session_id` to its own agent `agent`: the conversation so far for a
    /// new session ([`Self::prepend_direct_conversation_context`]), what an
    /// earlier session it goes on in (`continues`) missed
    /// ([`Self::catch_up_direct_session`]); `None` when nothing is due. Who
    /// is briefed is [`super::continuity::is_briefed`].
    pub(super) async fn conversation_brief(
        &self,
        session_id: &str,
        agent: &str,
        continues: Option<&crate::helper_run::Continues>,
        request: &str,
    ) -> Option<String> {
        let with_context = match continues {
            None => {
                self.prepend_direct_conversation_context(session_id, agent, request)
                    .await
            }
            Some(continues) => {
                self.catch_up_direct_session(session_id, agent, continues, request)
                    .await
            }
        };
        with_context
            .strip_suffix(request)
            .filter(|prefix| !prefix.is_empty())
            .map(str::to_string)
    }

    /// The name the owner reads for the agent configured as `tool_name`.
    fn agent_shown_name(&self, tool_name: &str) -> String {
        self.tools
            .read()
            .ok()
            .and_then(|tools| {
                tools
                    .get(tool_name)
                    .map(|entry| self.entry_agent(entry).name().to_string())
            })
            .unwrap_or_else(|| tool_name.to_string())
    }

    /// Build an enriched prompt with context from memory and conversation
    /// history. A known coding agent (`native_agent`) explores its folder
    /// itself, so it is given no file listing. A run that starts a new
    /// agent session (`new_session`) is also shown the conversation's
    /// earlier agent results.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn build_enriched_prompt(
        &self,
        session_id: &str,
        system_instruction: &str,
        task_prompt: &str,
        working_dir: Option<&str>,
        project: Option<&aidaemon_core::ProjectRef>,
        native_agent: bool,
        new_session: bool,
    ) -> String {
        let mut parts: Vec<String> = Vec::new();

        // System instruction (never truncated)
        if !system_instruction.trim().is_empty() {
            parts.push(system_instruction.to_string());
        }

        // Task prompt (never truncated)
        parts.push(format!("## Task\n{}", task_prompt));

        let budget = MAX_PROMPT_SIZE.saturating_sub(
            parts.iter().map(|p| p.len()).sum::<usize>() + 200, // headroom for section headers
        );

        let history = self
            .state
            .get_history(session_id, TRANSCRIPT_HISTORY)
            .await
            .unwrap_or_default();

        // Conversation context, oldest first: the owner's and the
        // assistant's turns only (tool output is not context for this run),
        // through the same projection a direct agent's new session gets.
        let ConversationContext {
            entries: mut context_entries,
            earlier: mut earlier_text,
        } = self
            .conversation_context(session_id, &history, None, usize::MAX, new_session)
            .await;

        // Relevant facts (query both task prompt and recent user message).
        // Facts about the owner and the people around them stay out: this
        // prompt goes to an outside agent, and they are not about the task.
        let mut facts_text = String::new();
        if let Some(store) = &self.context_facts {
            let mut seen = HashSet::new();
            let mut facts_accum = Vec::new();
            let mut take = |facts: Vec<aidaemon_memory::records::Fact>, accum: &mut Vec<_>| {
                for fact in facts {
                    if !aidaemon_memory::project::category_is_personal_only(&fact.category)
                        && seen.insert((fact.category.clone(), fact.key.clone()))
                    {
                        accum.push(fact);
                    }
                }
            };

            if let Ok(facts) = store.get_relevant_facts(task_prompt, 15).await {
                take(facts, &mut facts_accum);
            }

            if let Some(content) = history
                .iter()
                .rev()
                .find(|m| m.role == "user")
                .and_then(|m| m.content.as_deref())
            {
                let user_text: String = content.chars().take(500).collect();
                if user_text != task_prompt
                    && let Ok(facts) = store.get_relevant_facts(&user_text, 10).await
                {
                    take(facts, &mut facts_accum);
                }
            }

            facts_accum.truncate(20);
            let recalled: Vec<i64> = facts_accum.iter().map(|fact| fact.id).collect();
            let _ = store.record_memory_recall(&recalled, &[]).await;
            if !facts_accum.is_empty() {
                let fact_lines: Vec<String> = facts_accum
                    .iter()
                    .map(|f| {
                        format!(
                            "- {}: {} (recorded {})",
                            f.key,
                            f.value,
                            f.updated_at.format("%Y-%m-%d")
                        )
                    })
                    .collect();
                facts_text = fact_lines.join("\n");
            }
        }

        // No session goal is added: the session's first active goal is not
        // bound to this run, and a run bound to a goal (the call's
        // `goal_id`) already carries that goal in the task its caller wrote
        // or composed (`contextual_run_prompt`).

        // Scoped repository instructions. Native coding CLIs also perform
        // their own discovery from cwd; this shared snapshot keeps enriched
        // specialist prompts and non-native/custom CLI agents consistent with
        // AIDaemon's direct-agent behavior.
        let mut project_instructions_text = String::new();
        if let Some(dir) = working_dir {
            match crate::turn::project_instructions::load_project_instructions(
                self.backend.clone(),
                dir,
            )
            .await
            {
                Ok(Some(instructions)) => {
                    project_instructions_text = instructions.render_for_prompt();
                }
                Ok(None) => {}
                Err(error) => {
                    warn!(working_dir = dir, %error, "Could not load CLI project instructions");
                }
            }
        }

        // File listing from the working directory (up to 3 levels), for an
        // agent that does not explore its folder itself.
        let mut files_text = String::new();
        if let Some(dir) = working_dir.filter(|_| !native_agent) {
            let skip: HashSet<&str> = [
                ".git",
                "node_modules",
                "target",
                "__pycache__",
                ".venv",
                "dist",
                "build",
            ]
            .into_iter()
            .collect();
            let mut file_paths =
                list_backend_files(self.backend.clone(), BackendPath::new(dir), &skip, 3, 200)
                    .await;

            if !file_paths.is_empty() {
                file_paths.sort();
                files_text = file_paths.join("\n");
            }
        }

        // Fit within budget by truncating lower-priority sections first.
        let total = project_instructions_text.len()
            + facts_text.len()
            + files_text.len()
            + context_entries
                .iter()
                .map(|entry| entry.len() + 1)
                .sum::<usize>()
            + earlier_text.as_ref().map_or(0, String::len);
        if total > budget {
            let docs_budget = budget * 3 / 10;
            let facts_budget = budget * 2 / 10;
            let files_budget = budget * 2 / 10;
            let context_budget = budget.saturating_sub(docs_budget + facts_budget + files_budget);

            if project_instructions_text.len() > docs_budget {
                project_instructions_text = project_instructions_text
                    .chars()
                    .take(docs_budget)
                    .collect();
                project_instructions_text.push_str("...[truncated]");
            }
            if facts_text.len() > facts_budget {
                facts_text = facts_text.chars().take(facts_budget).collect();
                facts_text.push_str("...[truncated]");
            }
            if files_text.len() > files_budget {
                files_text = files_text.chars().take(files_budget).collect();
                files_text.push_str("...[truncated]");
            }
            // Keep the newest turns: earlier results go first, then whole
            // entries from the start, so no wrapped report is cut open.
            let context_len = |entries: &[String], earlier: &Option<String>| {
                entries.iter().map(|entry| entry.len() + 1).sum::<usize>()
                    + earlier.as_ref().map_or(0, String::len)
            };
            if context_len(&context_entries, &earlier_text) > context_budget {
                earlier_text = None;
            }
            if context_len(&context_entries, &earlier_text) > context_budget {
                // Room for the cut's marker too; every entry may go.
                const CUT: &str = "[earlier turns cut]";
                let room = context_budget.saturating_sub(CUT.len() + 1);
                while !context_entries.is_empty()
                    && context_len(&context_entries, &earlier_text) > room
                {
                    context_entries.remove(0);
                }
                if room > 0 {
                    context_entries.insert(0, CUT.to_string());
                }
            }
        }

        if !project_instructions_text.is_empty() {
            parts.push(format!(
                "## Project Instructions\n{}",
                project_instructions_text
            ));
        }
        // The project's memory index, after its instructions.
        if let (Some(notes), Some(project)) = (self.project_notes.clone(), project.cloned())
            && let Ok(Some(section)) =
                tokio::task::spawn_blocking(move || notes.section(&project)).await
        {
            parts.push(section);
        }
        if !facts_text.is_empty() {
            parts.push(format!(
                "## Known Facts\nStored facts from earlier sessions, each dated when it was \
                 recorded: what was true then, not necessarily now. Check one before relying \
                 on it for the current state.\n{}",
                facts_text
            ));
        }
        if !files_text.is_empty() {
            parts.push(format!("## Project Files\n{}", files_text));
        }
        if let Some(earlier) = earlier_text {
            parts.push(earlier);
        }
        if !context_entries.is_empty() {
            parts.push(format!(
                "## Conversation Context (oldest first)\n{}",
                context_entries.join("\n")
            ));
        }

        parts.push(
            "## Instructions\n\
             - Focus exclusively on the task above\n\
             - Do NOT attempt to directly inspect or modify aidaemon's state database (SQLite/SQLCipher). Do not run sqlite3/sqlcipher, do not install sqlcipher, and do not look for encryption keys. Use aidaemon tools/APIs instead.\n\
             - Do NOT install packages system-wide or globally (brew, apt, dnf, pacman, `pip install` outside a virtual environment, `npm install -g`). A dependency the task needs goes into a project-local environment inside the working directory (a virtual environment, `node_modules`); if that is not possible, say what is missing\n\
             - Report what you did and what changed when done"
                .to_string(),
        );

        parts.join("\n\n")
    }

    /// The commit `working_dir`'s checkout is at, when it is a repository
    /// with one.
    pub(super) async fn git_head(
        backend: &SharedExecutionBackend,
        working_dir: &str,
    ) -> Option<String> {
        let head = aidaemon_tools::fs_utils::run_cmd_backend(
            backend.as_ref(),
            "git rev-parse HEAD",
            Some(&BackendPath::new(working_dir)),
            5,
        )
        .await
        .ok()?;
        let sha = head.stdout.trim();
        // A commit id is hexadecimal (machine format): anything else is not one.
        (head.exit_code == 0 && !sha.is_empty() && sha.chars().all(|c| c.is_ascii_hexdigit()))
            .then(|| sha.to_string())
    }

    /// Capture git diff after CLI agent completes (for any exit code): what
    /// changed since `base` was taken, uncommitted or committed by the run.
    /// A commit made before the run started is never its own.
    pub(super) async fn capture_git_diff(
        backend: &SharedExecutionBackend,
        base: &DiffBase,
    ) -> Option<String> {
        let working_dir = base.dir.as_str();
        let directory = BackendPath::new(working_dir);
        let git_check = aidaemon_tools::fs_utils::run_cmd_backend(
            backend.as_ref(),
            "git rev-parse --git-dir",
            Some(&directory),
            5,
        )
        .await
        .ok()?;
        if git_check.exit_code != 0 {
            return None;
        }

        // Check for uncommitted changes first
        let diff_stat = Self::guarded_git(
            backend,
            &directory,
            &["diff".into(), "--no-ext-diff".into(), "--stat".into()],
            10,
        )
        .await?;
        let stat_output = diff_stat.stdout;

        if !stat_output.trim().is_empty() {
            // There are uncommitted changes — capture them
            let diff = Self::guarded_git(
                backend,
                &directory,
                &["diff".into(), "--no-ext-diff".into()],
                10,
            )
            .await?;
            let diff_text = diff.stdout;
            if !diff_text.trim().is_empty() {
                return Some(truncate_with_note(&diff_text, MAX_DIFF_SIZE));
            }
        }

        // No uncommitted changes: what the run committed, when HEAD moved
        // since it started.
        let start = base.head.as_deref()?;
        let now = Self::git_head(backend, working_dir).await?;
        if now == start {
            return None;
        }
        let log = Self::guarded_git(
            backend,
            &directory,
            &["log".into(), "--format=%s".into(), format!("{start}..HEAD")],
            10,
        )
        .await?;
        let log_output = log.stdout;

        if !log_output.trim().is_empty() {
            let committed_diff = Self::guarded_git(
                backend,
                &directory,
                &[
                    "diff".into(),
                    "--no-ext-diff".into(),
                    format!("{start}..HEAD"),
                ],
                10,
            )
            .await?;
            let committed_text = committed_diff.stdout;
            if !committed_text.trim().is_empty() {
                return Some(format!(
                    "Committed: {}\n{}",
                    log_output.lines().next().unwrap_or(""),
                    truncate_with_note(&committed_text, MAX_DIFF_SIZE)
                ));
            }
        }

        None
    }

    /// Run git in `directory` (argv, no shell) with the overrides that keep
    /// the repository's own hooks and drivers from running
    /// (`aidaemon_tools::git_guard`): the agent wrote to this repository.
    /// `None` when git could not run, or a driver cannot be turned off.
    async fn guarded_git(
        backend: &SharedExecutionBackend,
        directory: &BackendPath,
        args: &[String],
        timeout_secs: u64,
    ) -> Option<aidaemon_tools::fs_utils::CommandOutput> {
        let run = |argv: Vec<String>| {
            let mut request = ExecutionRequest::argv("git", argv);
            request.cwd = Some(directory.clone());
            backend.execute(request, Duration::from_secs(timeout_secs))
        };
        let listing = run(aidaemon_tools::git_guard::DRIVER_LISTING_ARGS
            .iter()
            .map(|arg| arg.to_string())
            .collect())
        .await
        .map(|output| output.stdout)
        .unwrap_or_default();
        let mut argv = aidaemon_tools::git_guard::untrusted_repo_config_args(&listing).ok()?;
        argv.extend(args.iter().cloned());
        let output = run(argv).await.ok()?;
        if output.timed_out {
            return None;
        }
        Some(aidaemon_tools::fs_utils::CommandOutput {
            exit_code: output.exit_code,
            stdout: output.stdout_lossy(),
            stderr: output.stderr_lossy(),
            duration_ms: output.duration_ms,
        })
    }

    /// Return the number of tracked or untracked entries in an existing Git
    /// worktree. A non-repository (or an unavailable backend) is not classified
    /// as dirty here; normal CLI-agent approval and execution policy still apply.
    pub(super) async fn dirty_worktree_entry_count(
        backend: &SharedExecutionBackend,
        working_dir: &str,
    ) -> Option<usize> {
        let directory = BackendPath::new(working_dir);
        let status = Self::guarded_git(
            backend,
            &directory,
            &[
                "status".into(),
                "--porcelain=v1".into(),
                "--untracked-files=all".into(),
            ],
            10,
        )
        .await?;
        if status.exit_code != 0 {
            return None;
        }
        Some(
            status
                .stdout
                .lines()
                .filter(|line| !line.trim().is_empty())
                .count(),
        )
    }
}

/// A run of `agent` in conversation `session_id` started: the record of the
/// agent the conversation was switched from
/// ([`crate::session_model::SessionModelSetting::took_over_from`]) has been
/// told, or no longer applies (the conversation's agent has run since the
/// switch), and goes. Kept for a run of any other agent (a team member).
/// The most members of an inherited team a handover lists.
const HANDOVER_MEMBERS: usize = 12;
/// How much of each inherited member's title a handover shows.
const HANDOVER_MEMBER_TITLE_CHARS: usize = 120;

/// The group `from` led, which goes on under the conversation's new lead
/// ([`super::peers::PeerCoordinator::switched_team`]): how to reach it, and
/// its members (their titles are the earlier lead's words: data).
pub(super) fn team_handover(from: &str, tree: &aidaemon_coding_agents::peer::PeerTree) -> String {
    use aidaemon_coding_agents::peer::{PeerState, ROOT_PEER_ID};
    let members: Vec<_> = tree
        .peers()
        .into_iter()
        .filter(|peer| peer.peer_id != ROOT_PEER_ID)
        .collect();
    let mut list = String::new();
    for peer in members.iter().rev().take(HANDOVER_MEMBERS).rev() {
        let title: String = peer
            .title
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .chars()
            .take(HANDOVER_MEMBER_TITLE_CHARS)
            .collect();
        list.push_str(&format!(
            "- `{}` ({}, {}): {title}\n",
            peer.peer_id,
            peer.agent,
            match peer.state {
                PeerState::Queued => "queued",
                PeerState::Running => "working",
                PeerState::Completed => "done",
                PeerState::Failed => "failed",
                PeerState::Cancelled => "stopped",
            }
        ));
    }
    let more = members.len().saturating_sub(HANDOVER_MEMBERS);
    if more > 0 {
        list.push_str(&format!("- and {more} earlier (`list_peers` shows all)\n"));
    }
    let open = tree.questions().iter().filter(|q| !q.answered).count();
    let open = if open > 0 {
        format!(
            " It has {open} question(s) to the owner still open; the owner's next message answers them."
        )
    } else {
        String::new()
    };
    format!(
        "The rest of the group {from} led stays too, now led by you: its members keep their \
         sessions (reach them with `message_peer`, `resume=true` to go on with one, \
         `check_peer`), and its board stays (`read_board` with `since_seq` 0 shows what was \
         posted before you).{open} Those members:\n{}",
        aidaemon_tools::sanitize::wrap_untrusted_output("cli_agent", list.trim_end())
    )
}

/// Whether a run starting was told whose work its conversation's agent
/// took over, so the record of it may go ([`clear_handover`]): the
/// conversation's own agent's run (never a team member's, `is_peer_run`),
/// briefed when it starts a new session and caught up when it goes on in
/// its earlier one. Not the owner's follow-up in one thread going on in
/// that thread's session (`owner_follow_up` with `continues`): it is not
/// caught up, so the record stays for the conversation's next message.
pub(super) fn told_handover(is_peer_run: bool, owner_follow_up: bool, continues: bool) -> bool {
    !is_peer_run && !(owner_follow_up && continues)
}

pub(super) async fn clear_handover(state: &dyn CliAgentStore, session_id: &str, agent: &str) {
    if session_id.trim().is_empty() {
        return;
    }
    let mut setting = crate::session_model::get(state, session_id).await;
    if setting.took_over_from.is_none() || setting.agent.as_deref() != Some(agent) {
        return;
    }
    setting.took_over_from = None;
    if let Err(error) = crate::session_model::set(state, session_id, &setting).await {
        warn!(%session_id, %error, "Could not clear a conversation's handover record");
    }
}

/// Where a run's diff is taken and from what: its folder (clean when it
/// started) and the commit it was at then.
#[derive(Debug, Clone)]
pub(super) struct DiffBase {
    pub(super) dir: String,
    pub(super) head: Option<String>,
}

/// How many history messages a new session's transcript is read from.
const TRANSCRIPT_HISTORY: usize = 10;
/// How many of those turns a direct agent's new session is shown.
const PRIOR_TURNS: usize = 8;
/// An ordinary turn's cut in a transcript.
const TURN_CAP: usize = 400;
/// A run result's report cut in a transcript: a result is the answer to a
/// question shown above it, so it gets more room than a turn.
const RESULT_CAP: usize = 800;
/// The stored history page read for earlier results, how many of them a new
/// session is shown, and each one's report cut.
const EARLIER_RESULTS_PAGE: usize = 120;
const EARLIER_RESULTS: usize = 3;
const EARLIER_RESULT_CAP: usize = 600;

/// What typed state says of a run a receipt in the transcript names when no
/// result for it is in the transcript.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum ReceiptRunStatus {
    /// It is still running, or queued for a free slot.
    Working { agent: Option<String>, queued: bool },
    /// It ended: its result, from the chat's stored record or its
    /// invocation's.
    Ended(crate::spawn::RunResultRecord),
    /// Nothing on record says how it ended.
    NoRecord,
}

/// The typed facts a transcript is rendered with, looked up before the
/// (pure) rendering: each unanswered receipt's run, and the earlier results
/// a new session is shown.
#[derive(Debug, Clone, Default)]
pub(super) struct TranscriptRuns {
    pub(super) receipts: HashMap<String, ReceiptRunStatus>,
    /// Oldest first.
    pub(super) earlier: Vec<crate::spawn::RunResultRecord>,
}

/// A transcript as a run is given it: its entries, oldest first, and the
/// earlier results section, when there is one.
#[derive(Debug, Clone, Default)]
pub(super) struct ConversationContext {
    pub(super) entries: Vec<String>,
    pub(super) earlier: Option<String>,
}

impl ConversationContext {
    /// `prompt` after it, for an agent that starts a new session and so has
    /// none of the conversation.
    pub(super) fn before(&self, prompt: &str) -> String {
        let mut sections = Vec::new();
        if let Some(earlier) = &self.earlier {
            sections.push(earlier.clone());
        }
        if !self.entries.is_empty() {
            sections.push(format!(
                "## Prior conversation\n{}",
                self.entries.join("\n")
            ));
        }
        if sections.is_empty() {
            return prompt.to_string();
        }
        format!("{}\n\n## Current request\n{prompt}", sections.join("\n\n"))
    }
}

impl CliAgentTool {
    /// The conversation's transcript for a run, from `history` (the chat's
    /// last messages, oldest first): the turns `transcript_window` keeps,
    /// each receipt whose answer is not among them given its run's status
    /// from typed state, and, for a new session (`fresh`), the conversation's
    /// earlier agent results outside it. One projection for every handoff.
    pub(super) async fn conversation_context(
        &self,
        session_id: &str,
        history: &[Message],
        current: Option<&str>,
        max_turns: usize,
        fresh: bool,
    ) -> ConversationContext {
        let window = transcript_window(history, current, max_turns);
        let page = if fresh || has_unpaired_owner_turn(&window) {
            self.state
                .get_stored_history(session_id, EARLIER_RESULTS_PAGE)
                .await
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let window = with_cut_receipts(window, &page);
        let pending = unanswered_receipt_runs(&window);
        let mut runs = TranscriptRuns::default();
        for run in pending {
            let status = self.receipt_run_status(&run, &page).await;
            runs.receipts.insert(run, status);
        }
        if fresh {
            runs.earlier = earlier_results(&page, &window, &runs);
        }
        render_conversation(&window, &runs)
    }

    /// `run`'s status, for a receipt whose answer the transcript lacks:
    /// live in this daemon (running or queued), else its stored result
    /// (the chat's record in `page`, else its invocation's), else none.
    async fn receipt_run_status(&self, run: &str, page: &[Message]) -> ReceiptRunStatus {
        use aidaemon_events::conversation::AgentRunOutcome;
        let tracked = self.runs.get().and_then(|runs| runs.get(run));
        let tracked_agent = tracked.as_ref().and_then(|state| state.agent.clone());
        // How its settled state says it ended: terminal evidence wins over
        // a running slot not yet marked finished (its end is recorded
        // before the slot settles).
        let settled = tracked
            .as_ref()
            .map(|state| state.phase)
            .filter(|phase| phase.is_terminal())
            .map(|phase| match phase {
                crate::run_state::RunPhase::Succeeded => AgentRunOutcome::Succeeded,
                crate::run_state::RunPhase::Stopped => AgentRunOutcome::Stopped,
                _ => AgentRunOutcome::Failed,
            });
        if settled.is_none() {
            let live = match cli_agent_task_id(run) {
                Some(task_id) => self
                    .running
                    .lock()
                    .await
                    .get(task_id)
                    .filter(|agent| !agent.finished.load(std::sync::atomic::Ordering::SeqCst))
                    .map(|agent| (agent.label.clone(), agent.process.is_queued())),
                None => None,
            };
            if let Some((label, queued)) = live {
                return ReceiptRunStatus::Working {
                    agent: tracked_agent.or(Some(label)),
                    queued,
                };
            }
            if tracked.is_some() {
                return ReceiptRunStatus::Working {
                    agent: tracked_agent,
                    queued: false,
                };
            }
        }
        if let Some(record) = page
            .iter()
            .rev()
            .filter_map(stored_result)
            .find(|record| record.run == run)
        {
            return ReceiptRunStatus::Ended(record);
        }
        let invocation = self.state.cli_agent_run(run).await.ok().flatten();
        let outcome = settled.or_else(|| {
            invocation
                .as_ref()
                .and_then(|invocation| invocation.success)
                .map(|success| {
                    if success {
                        AgentRunOutcome::Succeeded
                    } else {
                        AgentRunOutcome::Failed
                    }
                })
        });
        match outcome {
            Some(outcome) => ReceiptRunStatus::Ended(crate::spawn::RunResultRecord {
                run: run.to_string(),
                agent: tracked_agent.or_else(|| {
                    invocation
                        .as_ref()
                        .map(|invocation| invocation.agent_name.clone())
                }),
                outcome,
                report: invocation
                    .and_then(|invocation| invocation.output_summary)
                    .unwrap_or_default(),
            }),
            // Logged but never ended (a restart cut it off), or unknown.
            None => ReceiptRunStatus::NoRecord,
        }
    }
}

/// `prompt` after a compact transcript of the conversation's last turns
/// (`history`, oldest first; the current message itself left out), for an
/// agent that starts a new session and so has none of it: the pure half
/// of [`CliAgentTool::prepend_direct_conversation_context`], given the run
/// facts it looked up.
#[cfg(test)]
pub(super) fn with_prior_conversation(
    history: &[Message],
    runs: &TranscriptRuns,
    prompt: &str,
) -> String {
    render_conversation(&transcript_window(history, Some(prompt), PRIOR_TURNS), runs).before(prompt)
}

/// The turns of `history` a transcript shows, oldest first: at most
/// `max_turns` shown turns, without the `current` message when it is the
/// owner's latest (judged on the whole message; a snippet of a long one
/// never matches), and without a leading receipt whose message to an agent
/// was cut off.
pub(super) fn transcript_window<'a>(
    history: &'a [Message],
    current: Option<&str>,
    max_turns: usize,
) -> Vec<&'a Message> {
    let mut shown: Vec<&Message> = history
        .iter()
        .filter(|msg| shown_turn(msg).is_some())
        .collect();
    // The current message is the owner's latest: usually last, but another
    // run's result may have landed after it (a run that waited to start).
    if let Some(current) = current
        && let Some(latest) = shown.iter().rposition(|msg| msg.role == "user")
        && shown_turn(shown[latest]) == Some(current.trim())
    {
        shown.remove(latest);
    }
    let mut window = shown.split_off(shown.len().saturating_sub(max_turns));
    while window.first().is_some_and(|msg| receipt_run(msg).is_some()) {
        window.remove(0);
    }
    window
}

/// Whether an owner message in `window` has nothing of its own turn after
/// it there: its receipt (or reply) may have been cut from the history
/// read (`get_history` keeps the conversation's first message as an
/// anchor across a gap).
fn has_unpaired_owner_turn(window: &[&Message]) -> bool {
    window
        .iter()
        .any(|msg| msg.role == "user" && !turn_has_reply(window, msg))
}

/// Whether a message of `msg`'s turn other than it is in `window`.
fn turn_has_reply(window: &[&Message], msg: &Message) -> bool {
    msg.turn_id.as_deref().is_none_or(|turn| {
        window
            .iter()
            .any(|other| other.id != msg.id && other.turn_id.as_deref() == Some(turn))
    })
}

/// `window` with each owner message whose turn lost its receipt in the
/// history read followed by that receipt again, found in `page` by the
/// turn they share (typed: the turn id and the receipt annotation), so a
/// question the owner sent to an agent never reads as open.
pub(super) fn with_cut_receipts<'a>(
    window: Vec<&'a Message>,
    page: &'a [Message],
) -> Vec<&'a Message> {
    let mut out = Vec::with_capacity(window.len());
    for msg in &window {
        out.push(*msg);
        if msg.role != "user" || turn_has_reply(&window, msg) {
            continue;
        }
        if let Some(receipt) = page.iter().find(|stored| {
            stored.role == "assistant"
                && stored.turn_id == msg.turn_id
                && receipt_run(stored).is_some()
        }) {
            out.push(receipt);
        }
    }
    out
}

/// The runs receipts in `window` name with no result in it, in order, once
/// each.
pub(super) fn unanswered_receipt_runs(window: &[&Message]) -> Vec<String> {
    let answered = window_results(window);
    let mut pending: Vec<String> = Vec::new();
    for run in window.iter().filter_map(|msg| receipt_run(msg).flatten()) {
        if !answered.contains(run) && !pending.iter().any(|seen| seen == run) {
            pending.push(run.to_string());
        }
    }
    pending
}

/// The runs whose results are in `window`.
fn window_results<'a>(window: &[&'a Message]) -> HashSet<&'a str> {
    window
        .iter()
        .flat_map(|msg| msg.annotations.iter())
        .filter_map(|annotation| annotation.result_run())
        .collect()
}

/// The run a receipt names: `Some(None)` for a receipt written before
/// receipts named one, `None` for a message that is no receipt.
fn receipt_run(msg: &Message) -> Option<Option<&str>> {
    msg.annotations
        .iter()
        .find_map(|annotation| annotation.receipt_run())
}

/// The run a message is a receipt for or a result of, when it is either.
fn message_run(msg: &Message) -> Option<&str> {
    msg.annotations.iter().find_map(|annotation| {
        annotation
            .receipt_run()
            .flatten()
            .or(annotation.result_run())
    })
}

/// A stored run result as its record: the typed fields, and the report
/// taken back out of the daemon's wrapper.
pub(super) fn stored_result(msg: &Message) -> Option<crate::spawn::RunResultRecord> {
    let (run, agent, outcome) = msg
        .annotations
        .iter()
        .find_map(|annotation| match annotation {
            aidaemon_events::conversation::MessageAnnotation::AgentRunResult {
                run,
                agent,
                outcome,
            } => Some((run, agent, *outcome)),
            _ => None,
        })?;
    // The daemon's own text (`agent_run_result_text`): its one-line header,
    // then the wrapped report; a header alone when it reported nothing.
    let body = msg
        .content
        .as_deref()
        .and_then(|content| content.trim().split_once('\n'))
        .map(|(_, body)| body)
        .unwrap_or_default();
    let report = match aidaemon_policies::unwrap_untrusted(body) {
        Some((_, report)) => report,
        // Not the daemon's block: all of it is the agent's.
        None => body,
    };
    Some(crate::spawn::RunResultRecord {
        run: run.clone(),
        agent: agent.clone(),
        outcome,
        report: report.to_string(),
    })
}

/// A result as a transcript shows it: the daemon's header, then the report
/// cut to `cap` and wrapped again, so a cut never leaves the block open.
fn result_text(record: &crate::spawn::RunResultRecord, cap: usize) -> String {
    crate::turn::notes::agent_run_result_text(&crate::spawn::RunResultRecord {
        report: aidaemon_tools::text::truncate_with_note(record.report.trim(), cap),
        ..record.clone()
    })
}

/// What a receipt whose answer is not in the transcript says instead, from
/// its run's typed status. Each says the message went to another agent, so
/// it never reads as a request still open for this one.
fn receipt_status_text(run: Option<&str>, status: Option<&ReceiptRunStatus>) -> String {
    let Some(run) = run else {
        return "[The owner's message above went straight to another coding agent in its own \
                thread; its answer is not on record here. It is not a request for you.]"
            .to_string();
    };
    match status {
        Some(ReceiptRunStatus::Working { agent, queued }) => format!(
            "[The owner's message above went to {} in its own thread (run {run}), which is \
             still {}; its answer is not in yet. It is not a request for you.]",
            agent.as_deref().unwrap_or("another coding agent"),
            if *queued {
                "queued to start"
            } else {
                "working on it"
            }
        ),
        Some(ReceiptRunStatus::Ended(record)) => result_text(record, RESULT_CAP),
        Some(ReceiptRunStatus::NoRecord) | None => format!(
            "[The owner's message above went straight to another coding agent in its own \
             thread (run {run}); no answer to it is on record. It is not a request for you.]"
        ),
    }
}

/// `window` rendered with `runs`: each turn a `role: text` entry (cut to
/// 400 characters), each result its header and wrapped report, each
/// receipt whose answer is missing its run's status.
pub(super) fn render_conversation(
    window: &[&Message],
    runs: &TranscriptRuns,
) -> ConversationContext {
    let answered = window_results(window);
    let entries = window
        .iter()
        .filter_map(|msg| {
            if let Some(record) = stored_result(msg) {
                return Some(format!(
                    "{}: {}",
                    msg.role,
                    result_text(&record, RESULT_CAP)
                ));
            }
            if let Some(run) = receipt_run(msg)
                && !run.is_some_and(|run| answered.contains(run))
            {
                let status = run.and_then(|run| runs.receipts.get(run));
                return Some(format!(
                    "{}: {}",
                    msg.role,
                    receipt_status_text(run, status)
                ));
            }
            let content = shown_turn(msg)?;
            let snippet: String = content.chars().take(TURN_CAP).collect();
            Some(format!("{}: {snippet}", msg.role))
        })
        .collect();
    let earlier = (!runs.earlier.is_empty()).then(|| {
        let results: Vec<String> = runs
            .earlier
            .iter()
            .map(|record| result_text(record, EARLIER_RESULT_CAP))
            .collect();
        format!(
            "## Earlier coding agent results in this conversation (oldest first)\n{}",
            results.join("\n\n")
        )
    });
    ConversationContext { entries, earlier }
}

/// The conversation's last results in `page` (its stored history, oldest
/// first) that the transcript does not show: none already in `window` or
/// shown for a receipt, the newest of each run, at most
/// [`EARLIER_RESULTS`], oldest first.
pub(super) fn earlier_results(
    page: &[Message],
    window: &[&Message],
    runs: &TranscriptRuns,
) -> Vec<crate::spawn::RunResultRecord> {
    let mut shown: HashSet<String> = window_results(window)
        .into_iter()
        .map(str::to_string)
        .collect();
    shown.extend(
        runs.receipts
            .iter()
            .filter(|(_, status)| matches!(status, ReceiptRunStatus::Ended(_)))
            .map(|(run, _)| run.clone()),
    );
    let mut picked: Vec<crate::spawn::RunResultRecord> = Vec::new();
    for record in page.iter().rev().filter_map(stored_result) {
        if picked.len() == EARLIER_RESULTS {
            break;
        }
        if shown.insert(record.run.clone()) {
            picked.push(record);
        }
    }
    picked.reverse();
    picked
}

/// A history entry's text when it is a turn worth showing an agent: the
/// owner's or the assistant's, not empty, not a background-launch notice.
fn shown_turn(msg: &Message) -> Option<&str> {
    if !matches!(msg.role.as_str(), "user" | "assistant") {
        return None;
    }
    let content = msg.content.as_deref().map(str::trim)?;
    if content.is_empty()
        || (msg.role == "assistant" && crate::background_run::is_launch_line(content))
    {
        return None;
    }
    Some(content)
}

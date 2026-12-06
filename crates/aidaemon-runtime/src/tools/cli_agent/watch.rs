//! Watching a started CLI agent process to completion: output streaming,
//! guardrails, loop & timeout enforcement, single-pass change receipts,
//! coordination commit, durable completion persistence, and settlement.

use super::*;

/// How many prohibited steps a run is refused and goes on after; the next
/// one stops it (an agent that keeps reaching for the database is not
/// working around the refusal).
const MAX_REFUSED_STEPS: usize = 2;

/// What an agent is told when a step of its is refused mid-run.
fn refused_step_note(command: &str, reason: &str) -> String {
    format!(
        "aidaemon stopped your command `{}` before it finished: {} Don't run it again in any \
         form. Go on with the task without it.",
        command.replace('`', "'"),
        reason.trim()
    )
}

/// Watch a started run to its end: stream its output (emitting progress
/// and its background step), judge how it ended by the rule every helper
/// run is judged by, record it, deliver a background run's end to its chat
/// ([`deliver_end`]) and signal `completion_tx`.
#[allow(clippy::too_many_arguments)]
pub(super) async fn watch_run(
    handles: RunHandles,
    call: RunCall,
    shared: RunShared,
    started: StartedRun,
    coding_agent: Arc<dyn aidaemon_coding_agents::CodingAgent>,
    max_output: usize,
    background_timeout: Option<Duration>,
    idle_timeout: Duration,
    keep_alive: Option<Box<dyn std::any::Any + Send>>,
    permit_slot: peers::PermitSlot,
    completion_tx: tokio::sync::oneshot::Sender<(Option<i32>, bool, Option<usize>)>,
) {
    if let Some(binding) = call.peer_binding.as_ref() {
        binding.register_permit(permit_slot.clone());
    }
    // What the agent's launch needs until the run is over.
    let _keep_alive = keep_alive;
    let StartedRun {
        mut child,
        stdout,
        stderr,
        handle: process_handle_for_task,
        host: agent_host_for_task,
        events: mut agent_events,
        run_tag: run_tag_for_task,
        invocation_id,
        started_at: invocation_started_at,
        watched: watched_for_task,
        sent_to_write,
        snapshot_before,
        diff_dir: notify_working_dir,
        coordination,
    } = started;
    let pid_for_kill = process_handle_for_task.display_id();
    let backend_for_task = handles.backend.clone();
    let backend_for_receipt = handles.backend.clone();
    let stdout_buf_writer = shared.stdout_buf.clone();
    let display_buf_writer = shared.display_buf.clone();
    let status_tx_clone = call.status_tx.clone();
    let tool_name_owned = call.tool_name.clone();
    let run_for_task = shared.run_slot.clone();
    let task_id_for_notify = call.task_id.clone();
    let left_running_for_task = shared.left_running.clone();
    // A run given paths to write was sent to change them, so ending with
    // nothing changed is ending short. The owner's own follow-up and
    // direct-agent conversations are given their folder as leave to write,
    // not as a requirement to change files: the owner may only ask a question.
    // So is a run continuing its agent's session (a peer answering another
    // peer's message): the message may be a question too.
    let expects_change =
        sent_to_write && !call.owner_follow_up && !call.direct_agent && !call.continues_session;
    let auth_failed_for_task = shared.auth_failed.clone();
    let task_context = call.label.clone();
    let coding_agent_for_task = coding_agent;
    let end_record_for_task = shared.end_record.clone();
    let grant_session_for_task = call.grant_session.clone();
    let folders_for_task = call.new_folders.clone();
    let state_for_completion = handles.state.clone();
    let max_output_for_log = max_output;
    let delegated_task_id_for_completion = call.delegated_task_id.clone();
    let finished_for_task = shared.finished.clone();

    let mut stdout_reader = BufReader::new(stdout).lines();
    let mut stderr_reader = BufReader::new(stderr).lines();
    let mut last_progress = Instant::now();
    let mut last_output_at = Instant::now();
    let mut last_tick_at = Instant::now();
    let mut active_elapsed = Duration::ZERO;
    let mut status_tick = tokio::time::interval(PROGRESS_INTERVAL);
    status_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    status_tick.tick().await; // consume the immediate first tick
    let started_at = Instant::now();
    let mut pending_lines: Vec<String> = Vec::new();
    let mut pending_typed_progress: Vec<String> = Vec::new();
    let mut stdout_done = false;
    let mut stderr_done = false;
    let mut last_parsed_action: Option<String> = None;
    let mut printed_lines: u64 = 0;
    let mut loop_detector = LoopDetector::new();
    let mut loop_detected = false;
    let mut loop_pattern_count: Option<usize> = None;
    let mut timed_out_reason: Option<String> = None;
    let mut stalled_error_reason: Option<String> = None;
    // A command a guard stopped it for: its end says so.
    let mut blocked_command: Option<crate::run_state::BlockedCommand> = None;
    // Steps a guard refused while the run went on.
    let mut refused_steps = 0usize;

    loop {
        if stdout_done && stderr_done {
            break;
        }

        if loop_detected {
            info!(
                pid = pid_for_kill,
                pattern_count = ?loop_pattern_count,
                "Infinite loop detected in CLI agent output, killing process"
            );
            kill_process(&backend_for_task, &process_handle_for_task).await;
            break;
        }

        tokio::select! {
            line = stdout_reader.next_line(), if !stdout_done => {
                match line {
                    Ok(Some(text)) => {
                        last_output_at = Instant::now();
                        // Guardrail: kill external coding agents if they attempt to
                        // manipulate aidaemon's state DB (covers Claude, Codex, ACP, generic).
                        if looks_like_json(&text) {
                            let mut blocked: Option<(String, &'static str)> = None;
                            for cmd in extract_terminal_commands_from_json(&text) {
                                if let Some(reason) = prohibited_cli_agent_command_reason(&cmd) {
                                    blocked = Some((cmd, reason));
                                    break;
                                }
                            }

                            // The step is refused and the run goes on, when its
                            // agent can be stopped mid-step and told why (its
                            // commands run before the guard reads them): only a
                            // run that keeps reaching for it is stopped.
                            let refused = match (&blocked, agent_host_for_task.as_ref()) {
                                (Some((cmd, reason)), Some(host))
                                    if refused_steps < MAX_REFUSED_STEPS =>
                                {
                                    host.refuse_running_step(&refused_step_note(cmd, reason))
                                        .await
                                        .inspect_err(|error| {
                                            info!(
                                                pid = pid_for_kill,
                                                error = %error,
                                                "Could not refuse a prohibited CLI agent step mid-run"
                                            )
                                        })
                                        .is_ok()
                                }
                                _ => false,
                            };
                            if refused && let Some((cmd, reason)) = blocked.take() {
                                refused_steps += 1;
                                info!(
                                    pid = pid_for_kill,
                                    cmd = %cmd,
                                    refused_steps,
                                    "Prohibited CLI agent command refused; its run goes on"
                                );
                                let mut buf = display_buf_writer.lock().await;
                                append_bounded_line(
                                    &mut buf,
                                    "[refused] Prohibited CLI agent command: ",
                                    &format!("{cmd}\nReason: {reason}"),
                                    BUFFER_CAP,
                                );
                            }

                            if let Some((cmd, reason)) = blocked {
                                info!(
                                    pid = pid_for_kill,
                                    cmd = %cmd,
                                    "Prohibited CLI agent command detected; killing process"
                                );
                                {
                                    let mut buf = display_buf_writer.lock().await;
                                    append_bounded_line(
                                        &mut buf,
                                        "[killed] Prohibited CLI agent command: ",
                                        &format!("{cmd}\nReason: {reason}"),
                                        BUFFER_CAP,
                                    );
                                }
                                blocked_command = Some(crate::run_state::BlockedCommand {
                                    command: cmd,
                                    why: reason.to_string(),
                                });
                                kill_process(
                                    &backend_for_task,
                                    &process_handle_for_task,
                                )
                                .await;
                                break;
                            }
                        }

                        if loop_detector.add_line(&text) && !loop_detected {
                            loop_detected = true;
                            loop_pattern_count = loop_detector.get_loop_pattern();
                        }

                        let typed_progress = agent_events.read(&text).await;
                        let had_typed = !typed_progress.is_empty();
                        pending_typed_progress.extend(typed_progress);
                        {
                            let mut buf = stdout_buf_writer.lock().await;
                            append_bounded_line(&mut buf, "", &text, BUFFER_CAP);
                        }
                        {
                            let mut buf = display_buf_writer.lock().await;
                            append_bounded_line(&mut buf, "", &text, BUFFER_CAP);
                        }
                        if !had_typed {
                            pending_lines.push(text);
                        } else {
                            printed_lines += 1;
                        }
                    }
                    _ => stdout_done = true,
                }
            }
            line = stderr_reader.next_line(), if !stderr_done => {
                match line {
                    Ok(Some(text)) => {
                        last_output_at = Instant::now();
                        if let Some(host) = agent_host_for_task.as_ref() {
                            host.on_stderr_line(&text);
                        }
                        if loop_detector.add_line(&text) && !loop_detected {
                            loop_detected = true;
                            loop_pattern_count = loop_detector.get_loop_pattern();
                        }

                        let mut buf = display_buf_writer.lock().await;
                        append_bounded_line(&mut buf, "[stderr] ", &text, BUFFER_CAP);
                        pending_lines.push(format!("[stderr] {}", text));
                    }
                    _ => stderr_done = true,
                }
            }
            _ = status_tick.tick() => {
                let now = Instant::now();
                let tick_delta = now.saturating_duration_since(last_tick_at);
                last_tick_at = now;
                let awaiting_approval = shared.in_flight_approvals.load(Ordering::Acquire) > 0;
                if awaiting_approval {
                    // Do not penalize a run while the owner is deciding on an
                    // approval card.
                    last_output_at = now;
                } else {
                    // Waiting on work it started (a step still running, or
                    // work it left running in the background: a CI watch, a
                    // long build) prints nothing: that silence is not a
                    // stall, for any agent whose events say so. Its work
                    // still counts toward any total cap.
                    if agent_events.waiting_on_its_work() {
                        last_output_at = now;
                    }
                    active_elapsed = active_elapsed.saturating_add(tick_delta);
                    if let Some(error) = agent_host_for_task
                        .as_ref()
                        .and_then(|host| host.stalled_error())
                    {
                        warn!(
                            task_id = %task_id_for_notify,
                            pid = pid_for_kill,
                            tool = %tool_name_owned,
                            %error,
                            "CLI agent reported a fatal stream error and made no further protocol progress; stopping process"
                        );
                        {
                            let mut buf = display_buf_writer.lock().await;
                            append_bounded_line(&mut buf, "[killed] ", &error, BUFFER_CAP);
                        }
                        if let Some(host) = agent_host_for_task.as_ref() {
                            host.interrupt().await;
                            tokio::time::sleep(Duration::from_millis(250)).await;
                        }
                        kill_process(&backend_for_task, &process_handle_for_task).await;
                        stalled_error_reason = Some(error);
                        break;
                    }
                    let reason = if let Some(cap) =
                        background_timeout.filter(|cap| active_elapsed >= *cap)
                    {
                        Some(format!(
                            "CLI agent '{}' exceeded its {}s background execution limit and was stopped.",
                            tool_name_owned,
                            cap.as_secs()
                        ))
                    } else if now.saturating_duration_since(last_output_at) >= idle_timeout {
                        Some(format!(
                            "CLI agent '{}' produced no output for {}s and was stopped.",
                            tool_name_owned,
                            idle_timeout.as_secs()
                        ))
                    } else {
                        None
                    };
                    if let Some(reason) = reason {
                        warn!(
                            task_id = %task_id_for_notify,
                            pid = pid_for_kill,
                            tool = %tool_name_owned,
                            %reason,
                            "Background CLI agent timed out; stopping process"
                        );
                        {
                            let mut buf = display_buf_writer.lock().await;
                            append_bounded_line(&mut buf, "[killed] ", &reason, BUFFER_CAP);
                        }
                        if let Some(host) = agent_host_for_task.as_ref() {
                            host.interrupt().await;
                            tokio::time::sleep(Duration::from_millis(250)).await;
                        }
                        kill_process(&backend_for_task, &process_handle_for_task).await;
                        timed_out_reason = Some(reason);
                        break;
                    }
                }
            }
        }

        if last_progress.elapsed() >= PROGRESS_INTERVAL {
            let mut progress_items: Vec<String> = std::mem::take(&mut pending_typed_progress);
            if let Some(last) = progress_items.last() {
                last_parsed_action = Some(last.clone());
            }
            for line in &pending_lines {
                if looks_like_json(line) {
                    if let Some(progress) = extract_progress_from_json(line) {
                        progress_items.push(progress.clone());
                        last_parsed_action = Some(progress);
                    }
                } else {
                    progress_items.push(line.clone());
                }
            }

            let elapsed_secs = started_at.elapsed().as_secs();
            printed_lines += pending_lines.len() as u64;
            let chunk = if !progress_items.is_empty() {
                progress_items.dedup();
                progress_items.join("\n")
            } else if let Some(ref action) = last_parsed_action {
                format!("⏳ {} ({}s)", action, elapsed_secs)
            } else {
                format!("⏳ Working... ({}s)", elapsed_secs)
            };

            if let Some(ref tx) = status_tx_clone {
                let _ = tx.try_send(StatusUpdate::ToolProgress {
                    name: tool_name_owned.clone(),
                    chunk: truncate_with_note(&chunk, 500),
                });
            }

            if let Some(run) = run_for_task
                .get()
                .cloned()
                .filter(|_| printed_lines > 0 && !agent_events.structured())
            {
                let lines = printed_lines;
                tokio::spawn(async move { run.step(Step::Output { lines }).await });
            }

            pending_lines.clear();
            last_progress = Instant::now();
        }
    }

    // Send any remaining progress lines
    if (!pending_lines.is_empty() || !pending_typed_progress.is_empty())
        && let Some(ref tx) = status_tx_clone
    {
        let mut progress_items: Vec<String> = std::mem::take(&mut pending_typed_progress);
        for line in &pending_lines {
            if looks_like_json(line) {
                if let Some(progress) = extract_progress_from_json(line) {
                    progress_items.push(progress);
                }
            } else {
                progress_items.push(line.clone());
            }
        }
        if !progress_items.is_empty() {
            progress_items.dedup();
            let chunk = progress_items.join("\n");
            let _ = tx.try_send(StatusUpdate::ToolProgress {
                name: tool_name_owned.clone(),
                chunk: truncate_with_note(&chunk, 500),
            });
        }
    }

    let timed_out = timed_out_reason.is_some();
    let stalled = stalled_error_reason.is_some();
    let blocked = blocked_command.is_some();
    let exit_code = if loop_detected || timed_out || stalled || blocked {
        None
    } else {
        match child.wait().await {
            Ok(status) => status.code(),
            Err(_) => None,
        }
    };
    let exit_code = match (exit_code, agent_host_for_task.as_ref()) {
        (Some(0), Some(host)) if host.unfinished() => Some(1),
        (code, _) => code,
    };
    let left = match process_handle_for_task.local_pid() {
        Some(agent_pid) => {
            left_running::find_left_running(run_tag_for_task.clone(), Some(agent_pid)).await
        }
        None => left_running::LeftRunning::default(),
    };
    if !left.is_empty() {
        info!(
            task_id = %task_id_for_notify,
            run_tag = %run_tag_for_task,
            count = left.total,
            pids = ?left.processes.iter().map(|p| p.pid).collect::<Vec<_>>(),
            "CLI agent left processes running after its run ended"
        );
    }
    let _ = left_running_for_task.set(left.clone());

    // Single-pass post-run snapshot for both aggregate change receipt and
    // per-file changed paths.
    let snapshot_after = snapshot_roots(&backend_for_receipt, &watched_for_task).await;
    let changed_something = snapshot_after.receipt != snapshot_before.receipt;
    let changed_files = changed_files_from(&snapshot_before.marks, &snapshot_after.marks);
    for path in &changed_files {
        handles.runs.edited(&cli_run_id(&call.task_id), path);
    }
    // What it wrote, beyond its own edit steps: the changed files its
    // repository tracks (a write through the shell), never what a build or
    // test it ran left behind (caches git does not track).
    for path in super::team::tracked(&changed_files).await {
        handles.runs.wrote(&cli_run_id(&call.task_id), &path);
    }
    if let Some(coordination) = coordination {
        coordination
            .finish(&backend_for_receipt, &changed_files)
            .await;
    }

    {
        let run_id = cli_run_id(&call.task_id);
        let edited = handles
            .runs
            .get(&run_id)
            .map(|state| state.edited)
            .unwrap_or_default();
        let fallback = extract_meaningful_output(&stdout_buf_writer.lock().await, 4_000);
        handles.runs.result(
            &run_id,
            agent_events.result(&edited, &watched_for_task, &fallback),
        );
    }
    let auth_failed = cli_auth_failed(
        &stdout_buf_writer.lock().await,
        &display_buf_writer.lock().await,
        exit_code,
    );
    auth_failed_for_task.store(auth_failed, Ordering::Release);
    if auth_failed {
        crate::tools::agent_mode::mark_not_usable(
            &tool_name_owned,
            "It couldn't sign in on its last run.",
            None,
        );
    } else if exit_code == Some(0) && !loop_detected && !timed_out && !stalled && !blocked {
        crate::tools::agent_mode::mark_ready_after_run(&tool_name_owned);
    }
    // A run that failed on its own (not stopped by the runtime): its
    // agent, when it can be asked, says whether its plan ran out.
    let out_of_usage = if exit_code.is_some_and(|code| code != 0)
        && !loop_detected
        && !timed_out
        && !stalled
        && !blocked
        && !auth_failed
    {
        crate::tools::agent_mode::check_usage(&tool_name_owned).await
    } else {
        None
    };
    if let Some((agent, resets_at)) = &out_of_usage {
        info!(
            task_id = %task_id_for_notify,
            agent = %agent,
            resets_at = ?resets_at,
            "A coding agent's run stopped: its account is out of usage"
        );
    }
    let (run_phase, run_evidence) =
        crate::helper_run::program_phase(&crate::helper_run::ProgramEnd {
            out_of_usage,
            exit_code,
            stopped: loop_detected || auth_failed || blocked,
            blocked: blocked_command.clone(),
            looped: loop_detected,
            turn_completed: agent_host_for_task
                .as_ref()
                .is_some_and(|host| host.completed()),
            protocol_error: stalled_error_reason.clone().or_else(|| {
                agent_host_for_task
                    .as_ref()
                    .and_then(|host| host.protocol_error())
            }),
            timed_out,
            expects_change,
            changed_something,
            step: task_context.clone(),
            refused: coding_agent_for_task.refused_actions(&stdout_buf_writer.lock().await),
            host_refused: agent_host_for_task
                .as_ref()
                .map(|host| host.answers().refused)
                .unwrap_or_default(),
            declined: agent_host_for_task
                .as_ref()
                .map(|host| host.answers().declined)
                .unwrap_or_default(),
        });
    let _ = end_record_for_task.set(CliRunEnd {
        end: run_phase.clone(),
        evidence: run_evidence.clone(),
        changed_something,
    });
    {
        let status = if loop_detected
            || timed_out
            || stalled
            || blocked
            || auth_failed
            || exit_code.is_none()
        {
            aidaemon_tools::semantics::ToolOutcomeStatus::FailedPermanent
        } else if exit_code == Some(0) {
            aidaemon_tools::semantics::ToolOutcomeStatus::Succeeded
        } else {
            aidaemon_tools::semantics::ToolOutcomeStatus::CompletedWithNegativeResult
        };
        if aidaemon_tools::local_sites::set_up_locally(
            status,
            &changed_locally_semantics(changed_something),
        ) {
            let said = format!(
                "{}\n{}",
                stdout_buf_writer.lock().await,
                display_buf_writer.lock().await
            );
            aidaemon_tools::local_sites::note_work_owned_sites_in(&grant_session_for_task, &said)
                .await;
        }
    }
    if run_phase.phase() != crate::run_state::RunPhase::Succeeded {
        crate::helper_run::folders::release_new_folders(&folders_for_task);
    }
    // Ended while the daemon shuts down: the drain interrupted it, so its
    // background record stays for the next boot to resume or report,
    // unless it finished anyway (below).
    let drained = handles.draining.load(Ordering::SeqCst);
    if !drained {
        forget_background(&handles.state, &call).await;
    }
    {
        let duration = invocation_started_at.elapsed().as_secs_f64();
        let completion = if loop_detected {
            CliCompletionResult {
                success: false,
                authentication_failed: false,
                persisted_output: "Killed - infinite loop detected".to_string(),
                response: None,
                error: Some("Killed - infinite loop detected".to_string()),
            }
        } else if let Some(failure) = blocked_command
            .clone()
            .map(crate::run_state::RunFailure::Blocked)
        {
            let reason = failure.reason();
            CliCompletionResult {
                success: false,
                authentication_failed: false,
                persisted_output: reason.clone(),
                response: None,
                error: Some(reason),
            }
        } else if let Some(ref error) = stalled_error_reason {
            CliCompletionResult {
                success: false,
                authentication_failed: false,
                persisted_output: error.clone(),
                response: None,
                error: Some(error.clone()),
            }
        } else if let Some(ref reason) = timed_out_reason {
            CliCompletionResult {
                success: false,
                authentication_failed: false,
                persisted_output: reason.clone(),
                response: None,
                error: Some(reason.clone()),
            }
        } else {
            let stdout_text = stdout_buf_writer.lock().await.clone();
            let display_text = display_buf_writer.lock().await.clone();
            let mut completion = CliAgentTool::classify_completion_result(
                &tool_name_owned,
                exit_code,
                &stdout_text,
                &display_text,
                max_output_for_log,
            );
            if completion.success
                && let Some(reported) = agent_events.reported_text()
            {
                let reported = bounded_report(&reported, max_output_for_log, &call.task_id);
                completion.persisted_output = reported.clone();
                completion.response = Some(reported);
            } else if !completion.success && !completion.authentication_failed {
                // A failed run keeps its last message and the end of its
                // output (where the cause is), not its whole event stream.
                let bounded = bounded_failure_output(
                    agent_events.reported_text().as_deref(),
                    &display_text,
                    max_output_for_log,
                    &call.task_id,
                );
                completion.persisted_output = bounded.clone();
                completion.error = Some(bounded);
            }
            completion
        };
        let success =
            completion.success && run_phase.phase() == crate::run_state::RunPhase::Succeeded;
        if completion.authentication_failed {
            CliAgentTool::quarantine_unavailable_tool(
                &handles.tools,
                &handles.tool_names,
                &tool_name_owned,
                "authentication failed",
            );
        }
        let agent_report = completion.persisted_output;
        let mut persisted_output = match left.result_section() {
            Some(section) => format!("{agent_report}\n\n{section}"),
            None => agent_report.clone(),
        };
        // A lead CLI's own report summarizes its peers; the tree's record
        // (every peer and board post) is what the caller can quote.
        if let Some(record) = call
            .peer_binding
            .as_ref()
            .and_then(peers::ActivePeerBinding::lead_record)
        {
            persisted_output.push_str("\n\n");
            persisted_output.push_str(&record);
        }
        let (structured_response, structured_error) = if success {
            (completion.response, completion.error)
        } else {
            let why = run_phase.line(&run_evidence).unwrap_or_default();
            (
                None,
                Some(
                    completion
                        .error
                        .unwrap_or_else(|| format!("{why}\n\n{persisted_output}")),
                ),
            )
        };

        if invocation_id != 0 {
            let _ = state_for_completion
                .log_cli_agent_complete(
                    invocation_id,
                    exit_code,
                    &persisted_output,
                    success,
                    duration,
                )
                .await;
        }
        if drained && success {
            forget_background(&handles.state, &call).await;
        }
        super::continuity::settle_run_session(
            &*state_for_completion,
            &call,
            auth_failed_for_task.load(Ordering::Acquire),
        )
        .await;

        if let Some(ref delegated_task_id) = delegated_task_id_for_completion {
            CliAgentTool::persist_delegated_cli_result_with_state(
                state_for_completion.clone(),
                delegated_task_id,
                structured_response.as_deref(),
                structured_error.as_deref(),
            )
            .await;
        }

        let _ = shared.verdict.set(RunVerdict {
            success,
            text: match &structured_error {
                Some(error) => error.clone(),
                None => persisted_output.clone(),
            },
        });

        // Durable state is authoritative for completion. Publish the
        // finished flag and wake waiters before optional chat delivery.
        finished_for_task.store(true, Ordering::Release);
        if let Some(binding) = call.peer_binding.as_ref() {
            binding.unregister_permit();
            let peer_state = if success {
                aidaemon_coding_agents::peer::PeerState::Completed
            } else {
                aidaemon_coding_agents::peer::PeerState::Failed
            };
            let resumable = state_for_completion
                .cli_agent_run(&cli_run_id(&call.task_id))
                .await
                .ok()
                .flatten()
                .is_some_and(|r| r.kept_session().is_some());
            binding.tree.update_peer(
                &binding.peer_id,
                aidaemon_coding_agents::peer::PeerUpdate {
                    state: peer_state,
                    run_id: Some(cli_run_id(&call.task_id)),
                    working_dir: None,
                    branch: binding.branch.clone(),
                    output: Some(match &structured_error {
                        Some(error) => error.clone(),
                        None => persisted_output.clone(),
                    }),
                    resumable: Some(resumable),
                },
            );
            // The owner wrote to it while it worked: it goes on with that.
            if !binding.is_root
                && let Some(coord) = binding.coord.as_ref().and_then(std::sync::Weak::upgrade)
            {
                coord.deliver_held(binding.tree.id(), &binding.peer_id);
            }
            // Two members of the exchange wrote the same file: said on the
            // board, where the others read it.
            super::team::note_overlaps(
                &handles.runs,
                &binding.tree,
                &binding.peer_id,
                &cli_run_id(&call.task_id),
            );
            // A member stopped (by the owner or its delegator) stops the
            // members it delegated to: its branch of the team.
            if !binding.is_root && shared.process.was_stopped() {
                binding.tree.cancel_subtree(&binding.peer_id);
            }
            // Saved before the cleanup too: a tree whose lead ended is
            // always on record ([`PeerCoordinator::load_conversation_tree`]).
            binding.save_conversation_tree().await;
            binding.cleanup_children(&cli_run_id(&call.task_id)).await;
            binding.save_conversation_tree().await;
        }
        permit_slot.release();
        shared.done_notify.notify_waiters();
        handles.claims_changed.notify_waiters();

        let ends_by = shared.ends_by();
        // Cut off by the shutdown: its chat hears of it from the next boot
        // (`resume_turns`), not from a turn started while the daemon stops.
        let held_for_boot = drained && !success;
        if ends_by == EndsBy::Moved && !held_for_boot {
            shared.moved.notified().await;
        }
        if ends_by != EndsBy::Caller && !held_for_boot {
            deliver_end(
                &handles,
                &call,
                &shared,
                EndDelivery {
                    phase: &run_phase,
                    evidence: &run_evidence,
                    success,
                    report: &agent_report,
                    persisted_output: &persisted_output,
                    left: &left,
                    diff_dir: notify_working_dir.as_ref(),
                    max_output: max_output_for_log,
                    answer_alone: !call.is_peer_run,
                },
            )
            .await;
        }
    }
    settle_run(&handles, &call, &shared, run_phase, run_evidence);
    let _ = completion_tx.send((exit_code, loop_detected, loop_pattern_count));
}

/// However a run ended, its record ends with it (a second end is a no-op),
/// and it reads as finished to `check`, the reaper and a stop waiting on it.
pub(super) fn settle_run(
    handles: &RunHandles,
    call: &RunCall,
    shared: &RunShared,
    phase: crate::run_state::RunEnd,
    evidence: crate::run_state::RunEvidence,
) {
    if let Some(run) = shared.run_slot.get().cloned() {
        let claims_changed = handles.claims_changed.clone();
        tokio::spawn(async move {
            run.finish(phase, evidence).await;
            claims_changed.notify_waiters();
        });
    } else {
        handles.runs.finish(
            &cli_run_id(&call.task_id),
            phase,
            crate::run_state::RunMeasure {
                ended_at: chrono::Utc::now(),
                work_began: None,
                waited: std::time::Duration::ZERO,
            },
            evidence,
            crate::run_state::RunReport {
                text: String::new(),
                untrusted: false,
            },
        );
    }
    shared.finished.store(true, Ordering::Release);
    shared.done_notify.notify_waiters();
    handles.claims_changed.notify_waiters();
}

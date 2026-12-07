//! The reply and task outcome of a run that did not end with a final answer.

use aidaemon_core as sdk;
use aidaemon_events::{TaskOutcome, TaskStatus};

use super::final_reply::finalize_reply;
use crate::budget_policy::{GOAL_BUDGET_EXHAUSTED, MANDATE_BUDGET_EXHAUSTED};
pub use crate::memory_port::TurnVerdict;

/// How the kernel writes a used-up quota into `RunStatus::ProviderFailed`
/// (the `Display` of `ProviderError::QuotaExhausted`).
const QUOTA_EXHAUSTED_PREFIX: &str = "quota exhausted: ";

/// The user-facing reply for a run that did not end with a final answer.
pub fn reply_for(outcome: &sdk::RunOutcome) -> (String, TaskStatus, TaskOutcome) {
    let text = outcome
        .final_text
        .as_deref()
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(str::to_string);
    match &outcome.status {
        // Completed means the model stopped and every stop hook let it;
        // it is a success only when no hook reported the objective unmet
        // and the owner declined nothing (`RunOutcome::is_succeeded`).
        // The ledger reconciles further at task end.
        sdk::RunStatus::Completed => (
            text.unwrap_or_default(),
            TaskStatus::Completed,
            if outcome.is_succeeded() {
                TaskOutcome::Succeeded
            } else {
                TaskOutcome::Partial
            },
        ),
        sdk::RunStatus::LimitReached { limit } => (
            text.unwrap_or_else(|| {
                let what = match limit {
                    sdk::LimitKind::Turns => "the number of steps",
                    sdk::LimitKind::Tokens => "the token budget",
                    sdk::LimitKind::ToolCalls => "the number of tool calls",
                    sdk::LimitKind::WallClock => "the time",
                };
                format!(
                    "I stopped before finishing: I reached the limit on {what} for one request. \
                     Ask me to continue and I'll pick up from here."
                )
            }),
            TaskStatus::Completed,
            TaskOutcome::Partial,
        ),
        sdk::RunStatus::Stuck { signal } => (
            text.unwrap_or_else(|| {
                let _ = signal;
                "I stopped because I kept repeating the same step without making progress. \
                 Tell me how you'd like to proceed, or ask me to try a different approach."
                    .to_string()
            }),
            TaskStatus::Completed,
            TaskOutcome::Partial,
        ),
        sdk::RunStatus::Stopped { reason } => (
            text.unwrap_or_else(|| format!("I stopped: {reason}")),
            TaskStatus::Completed,
            TaskOutcome::Partial,
        ),
        sdk::RunStatus::Interrupted { interruption } => (
            format!(
                "I paused before running `{}` and could not ask for approval here.",
                interruption.call.name
            ),
            TaskStatus::Interrupted,
            TaskOutcome::Partial,
        ),
        // A tool ended the run with its own typed finish: the run completed,
        // and its outcome is the tool's. Work left for someone else (a
        // blocker, a background job) is partial. A finish that carried no
        // reply ships the finishing call's own output.
        sdk::RunStatus::Finished {
            outcome: finish,
            tool,
        } => (
            text.or_else(|| finishing_call_output(outcome, tool))
                .unwrap_or_else(|| format!("`{tool}` ended the run.")),
            TaskStatus::Completed,
            match finish {
                sdk::FinishOutcome::Succeeded => TaskOutcome::Succeeded,
                _ => TaskOutcome::Partial,
            },
        ),
        sdk::RunStatus::Cancelled => (
            "Cancelled.".to_string(),
            TaskStatus::Cancelled,
            TaskOutcome::Failed,
        ),
        sdk::RunStatus::ProviderFailed { error } => (
            // Provider errors can carry paths and credentials: the user gets
            // the key line, redacted. A used-up quota's line already says
            // what happened and when it ends.
            match error.strip_prefix(QUOTA_EXHAUSTED_PREFIX) {
                Some(quota) => format!(
                    "I couldn't finish: {}",
                    crate::turn::post_task::redact_error_line_for_summary(&error_summary(quota))
                ),
                None => format!(
                    "I couldn't finish because the model provider returned an error: {}",
                    crate::turn::post_task::redact_error_line_for_summary(&error_summary(error))
                ),
            },
            TaskStatus::Failed,
            TaskOutcome::Failed,
        ),
        other => (
            text.unwrap_or_else(|| format!("The run ended without an answer ({other:?}).")),
            TaskStatus::Failed,
            TaskOutcome::Failed,
        ),
    }
}

/// A provider error in one line for the owner: a failover chain's
/// message lists each model's failure on its own line ("No model could
/// answer:" then "- model: reason"), so the lines are joined rather than
/// cut at the first, and the kernel's own wording for a retried error is
/// left out. Bounded, so a long provider body does not fill the reply.
fn error_summary(error: &str) -> String {
    // A marker the daemon's kernel writes itself (`aidaemon_core::ProviderError::Transient`'s Display).
    let error = error
        .strip_prefix("transient provider error: ")
        .unwrap_or(error);
    let joined = error
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    match joined.char_indices().nth(600) {
        Some((at, _)) => format!("{}…", &joined[..at]),
        None => joined,
    }
}

/// The model-visible output of the latest dispatched call of `tool`, the
/// untrusted-data wrapper removed.
fn finishing_call_output(outcome: &sdk::RunOutcome, tool: &str) -> Option<String> {
    let receipt = outcome.state.receipts.iter().rev().find(|receipt| {
        receipt.tool == tool && receipt.stage == sdk::InvocationStage::Dispatched
    })?;
    outcome
        .state
        .messages
        .iter()
        .rev()
        .find(|message| message.tool_call_id.as_deref() == Some(receipt.call_id.as_str()))
        .map(|message| {
            crate::turn::completion_checks::strip_untrusted_wrapper(&message.content).to_string()
        })
        .filter(|text| !text.trim().is_empty())
}

/// The run's last dispatched call launched a coding agent, but for reads
/// of files that agent changed (`edited`, its record's): nothing the model
/// did after the agent's answer was work of its own. Read from the calls'
/// receipts, whose tool is the dispatched tool's own name.
fn agent_run_was_last(outcome: &sdk::RunOutcome, edited: &[String]) -> bool {
    outcome
        .state
        .receipts
        .iter()
        .rev()
        .filter(|receipt| receipt.stage == sdk::InvocationStage::Dispatched)
        .find(|receipt| !reads_an_edited_file(receipt, edited))
        .is_some_and(|receipt| receipt.tool == CLI_AGENT_TOOL)
}

/// A read-only call whose `path` argument names one of `edited`.
fn reads_an_edited_file(receipt: &sdk::Receipt, edited: &[String]) -> bool {
    // Machine format: the call's JSON `path` argument, a file path, matched
    // as a path (whole trailing components), never as prose.
    let Some(path) = receipt
        .read_only
        .then(|| receipt.arguments.get("path"))
        .flatten()
    else {
        return false;
    };
    let Some(path) = path.as_str() else {
        return false;
    };
    let path = path.trim_start_matches("~/").trim_start_matches("./");
    !path.is_empty()
        && edited
            .iter()
            .any(|file| file == path || file.ends_with(&format!("/{path}")))
}

/// The coding-agent launcher's tool name, as its receipts carry it.
const CLI_AGENT_TOOL: &str = "cli_agent";

/// How the turn resolves its run into the reply the user gets. The record is
/// [`TurnVerdict`] (in the memory port, below the engine); resolving it reads
/// the engine's reply checks.
pub trait TurnVerdictReply {
    /// The reply the user gets, with its status and outcome: [`Self::resolve`],
    /// then for a completed run the interrupted-answer fallback and the final
    /// reply checks (reply sanitization alone for a stopped run), and for
    /// every run secret redaction on public channels.
    fn final_reply(
        &self,
        outcome: &sdk::RunOutcome,
        tool_calls: &[crate::turn::post_task::LearnedCall],
        visibility: aidaemon_core::ChannelVisibility,
    ) -> (String, TaskStatus, TaskOutcome);

    /// The turn's reply, status and outcome for a finished run.
    fn resolve(&self, outcome: &sdk::RunOutcome) -> (String, TaskStatus, TaskOutcome);
}

impl TurnVerdictReply for TurnVerdict {
    fn final_reply(
        &self,
        outcome: &sdk::RunOutcome,
        tool_calls: &[crate::turn::post_task::LearnedCall],
        visibility: aidaemon_core::ChannelVisibility,
    ) -> (String, TaskStatus, TaskOutcome) {
        let (reply, status, task_outcome) = self.resolve(outcome);
        let handoff = self
            .handoff_reply
            .lock()
            .ok()
            .and_then(|reply| reply.clone());
        // A handed-off run stopped with its work still running: partial work,
        // whatever the kernel's completed status would otherwise credit. A
        // run ended by a launch's own finish is handed off too: the kernel
        // keeps a batch's first finish, so its reply named only the first
        // launch, while the recorded handoff names every run the turn left
        // running (live 2026-11-14: two helpers started, the reply named one).
        let handed_off = matches!(
            outcome.status,
            sdk::RunStatus::Completed | sdk::RunStatus::Finished { .. }
        ) && handoff.is_some();
        let task_outcome = if handed_off && task_outcome == TaskOutcome::Succeeded {
            TaskOutcome::Partial
        } else {
            task_outcome
        };
        let reply = if let (true, Some(handoff)) = (handed_off, handoff) {
            handoff
        } else if self.direct_agent.load(std::sync::atomic::Ordering::Relaxed)
            && !reply.trim().is_empty()
        {
            aidaemon_tools::sanitize::sanitize_user_facing_reply(&reply)
        } else if matches!(outcome.status, sdk::RunStatus::Completed) {
            let note = self.response_note.lock().ok().and_then(|note| note.clone());
            let interrupted = self
                .interrupted_answer
                .lock()
                .ok()
                .and_then(|answer| answer.clone());
            let reply = match interrupted {
                Some(answer) if reply.trim().is_empty() => answer,
                _ => reply,
            };
            if self
                .answered_by_agents
                .load(std::sync::atomic::Ordering::Relaxed)
                && (reply.trim().is_empty() || {
                    let edited = self
                        .agents_edited
                        .lock()
                        .map(|edited| edited.clone())
                        .unwrap_or_default();
                    agent_run_was_last(outcome, &edited)
                })
            {
                String::new()
            } else {
                finalize_reply(&reply, tool_calls, note.as_deref())
            }
        } else {
            // A stopped run's text (the model's partial answer, or the
            // daemon's own explanation) gets the same reply sanitization; a
            // partial answer that was mostly scaffolding is not shipped.
            let sanitized = aidaemon_tools::sanitize::sanitize_user_facing_reply(&reply);
            if aidaemon_tools::sanitize::reply_gutted_by_sanitization(
                reply.trim().chars().count(),
                &sanitized,
            ) {
                "I stopped before finishing and couldn't put together a clean summary of where \
                 I got to. Ask me to continue and I'll pick up from here."
                    .to_string()
            } else {
                sanitized
            }
        };
        let reply = match visibility {
            aidaemon_core::ChannelVisibility::Public
            | aidaemon_core::ChannelVisibility::PublicExternal => {
                let (sanitized, redacted) = aidaemon_tools::sanitize::sanitize_output(&reply);
                if redacted && visibility == aidaemon_core::ChannelVisibility::PublicExternal {
                    format!("{sanitized}\n\n(Some content was filtered for security)")
                } else {
                    sanitized
                }
            }
            _ => reply,
        };
        (reply, status, task_outcome)
    }

    fn resolve(&self, outcome: &sdk::RunOutcome) -> (String, TaskStatus, TaskOutcome) {
        let (reply, status, task_outcome) = reply_for(outcome);
        let external_ack = self
            .external_action_ack
            .lock()
            .ok()
            .and_then(|ack| ack.clone());
        let budget_stop = self.budget_stop.lock().ok().and_then(|stop| stop.clone());
        let (reply, status, task_outcome) = match (&outcome.status, budget_stop) {
            // The budget hook stopped the run, or the mandate's balance
            // could not cover the next call.
            (sdk::RunStatus::Stopped { reason }, Some((reply, outcome)))
                if reason == GOAL_BUDGET_EXHAUSTED =>
            {
                (reply, TaskStatus::Completed, outcome)
            }
            (sdk::RunStatus::ProviderFailed { error }, Some((reply, outcome)))
                if error.contains(MANDATE_BUDGET_EXHAUSTED) =>
            {
                (reply, TaskStatus::Completed, outcome)
            }
            _ => (reply, status, task_outcome),
        };
        let (reply, status, task_outcome) = match (&outcome.status, external_ack) {
            (
                sdk::RunStatus::ProviderFailed { .. } | sdk::RunStatus::LimitReached { .. },
                Some(ack),
            )
            | (sdk::RunStatus::Stopped { .. }, Some(ack)) => (
                crate::turn::tool_dispatch::user_facing_external_action_ack(&ack),
                TaskStatus::Completed,
                TaskOutcome::Succeeded,
            ),
            _ => (reply, status, task_outcome),
        };
        // The owner declined part of what the run set out to do. However the
        // run ended, and whatever acknowledged it (a tool's finish, or an
        // external action's ack on a limit or provider stop), it never
        // succeeds over that decline.
        let task_outcome = match task_outcome {
            TaskOutcome::Succeeded if !outcome.state.declined.is_empty() => TaskOutcome::Partial,
            task_outcome => task_outcome,
        };
        if self.run_failure().is_some() {
            (reply, TaskStatus::Failed, TaskOutcome::Failed)
        } else {
            (reply, status, task_outcome)
        }
    }
}

#[cfg(test)]
mod agent_answer_tests {
    use super::*;

    fn receipt(tool: &str) -> sdk::Receipt {
        read(tool, serde_json::json!({}), false)
    }

    fn read(tool: &str, arguments: serde_json::Value, read_only: bool) -> sdk::Receipt {
        serde_json::from_value(serde_json::json!({
            "run_id": "00000000-0000-0000-0000-000000000001",
            "call_id": format!("call-{tool}"), "tool": tool,
            "arguments": arguments, "turn": 1, "stage": "dispatched", "status": "succeeded",
            "read_only": read_only, "duration_ms": 1,
        }))
        .expect("a receipt")
    }

    fn outcome(tools: &[&str]) -> sdk::RunOutcome {
        let mut state = sdk::RunState::new("aidaemon", "s", "make the note");
        state
            .receipts
            .extend(tools.iter().map(|tool| receipt(tool)));
        sdk::RunOutcome {
            status: sdk::RunStatus::Completed,
            final_text: Some("Codex created the note.".into()),
            state,
        }
    }

    /// A failover chain's error reaches the owner whole, on one line,
    /// without the kernel's retry wording (live 2026-12-07: the reply was
    /// cut to "No model could answer:").
    #[test]
    fn a_chain_error_is_summarized_whole() {
        let error = "transient provider error: No model could answer:\n\
                     - synthetic-main: no answer in time\n\
                     - synthetic-fallback: out of credits\n";
        assert_eq!(
            error_summary(error),
            "No model could answer: - synthetic-main: no answer in time - \
             synthetic-fallback: out of credits"
        );
        assert!(error_summary(&"x".repeat(2_000)).chars().count() <= 601);
    }

    /// A turn its agents answered ships no closing words when the agent's
    /// run was the last thing it did; work after the agent keeps them, and
    /// so does a turn whose agents' records don't bear them out.
    #[test]
    fn a_turn_its_agents_answered_ships_no_restatement() {
        let private = aidaemon_core::ChannelVisibility::Private;
        let answered = TurnVerdict::default();
        answered
            .answered_by_agents
            .store(true, std::sync::atomic::Ordering::Relaxed);
        let (reply, ..) = answered.final_reply(&outcome(&["terminal", "cli_agent"]), &[], private);
        assert_eq!(reply, "");
        let (reply, ..) = answered.final_reply(&outcome(&["cli_agent", "terminal"]), &[], private);
        assert_eq!(reply, "Codex created the note.");
        let (reply, ..) =
            TurnVerdict::default().final_reply(&outcome(&["cli_agent"]), &[], private);
        assert_eq!(reply, "Codex created the note.");

        // Reading back the file the agent changed is no work of its own.
        *answered.agents_edited.lock().unwrap() = vec!["/home/synthetic/notes/robin.md".into()];
        let mut read_back = outcome(&["cli_agent"]);
        read_back.state.receipts.push(read(
            "read_file",
            serde_json::json!({"path": "~/notes/robin.md"}),
            true,
        ));
        let (reply, ..) = answered.final_reply(&read_back, &[], private);
        assert_eq!(reply, "", "a read-back of the agent's file");
        let mut other = outcome(&["cli_agent"]);
        other.state.receipts.push(read(
            "read_file",
            serde_json::json!({"path": "~/notes/other.md"}),
            true,
        ));
        let (reply, ..) = answered.final_reply(&other, &[], private);
        assert_eq!(
            reply, "Codex created the note.",
            "a read of another file is work"
        );
    }
}

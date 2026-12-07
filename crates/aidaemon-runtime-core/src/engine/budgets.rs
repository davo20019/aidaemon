//! Token budget limits and the pure checks the host's budget gate reads.

pub use crate::budget_policy::*;

// ---- Charging a model call to the run's budgets ----

use std::sync::atomic::Ordering;

use aidaemon_core as sdk;
use aidaemon_events::TaskOutcome;
use aidaemon_events::conversation::Message;
use aidaemon_tools::semantics::UserRole;
use tracing::{info, warn};
use uuid::Uuid;

use crate::engine::calls::BudgetCheck;
use crate::engine::scope::{BudgetGoal, TurnScope};
use crate::host::TurnHost;
use crate::turn::turn_context::TurnHistory;

/// Charge the latest response to the budgets, and record its tool calls
/// only if the run will act on them: a stopped response must leave no
/// call without a result in the history.
pub async fn serve_sdk_budget(host: &dyn TurnHost, scope: &TurnScope<'_>, check: BudgetCheck) {
    let usage = scope
        .pending_charge
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .take();
    let iteration = scope.model_calls.load(Ordering::Relaxed) as usize;
    let mut decision = sdk::ModelDecision::Accept;
    if let Some(usage) = usage
        && let Some(stop) = sdk_charge_budgets(host, scope, &usage, iteration).await
    {
        // Closeout grace: a final answer on the first call, or after
        // real progress, still ships; otherwise the budget reply
        // replaces it and no further work runs.
        let grace = check.response.tool_calls.is_empty()
            && (iteration == 1 || scope.succeeded_calls.load(Ordering::Relaxed) > 0);
        if !grace {
            scope.verdict.record_budget_stop(stop, TaskOutcome::Failed);
            decision = sdk::ModelDecision::Stop {
                reason: GOAL_BUDGET_EXHAUSTED.to_string(),
            };
        }
    }
    if decision == sdk::ModelDecision::Accept && !check.response.tool_calls.is_empty() {
        persist_sdk_tool_call_message(host, scope, &check.response).await;
    }
    let _ = check.reply.send(decision);
}

/// Charge a model call to the task, goal-daily and scheduled-run
/// budgets. When one is used up, it extends once more if receipts show
/// progress since the last extension (or the owner approves); otherwise
/// the owner is alerted and the
/// honest budget reply is returned.
pub async fn sdk_charge_budgets(
    host: &dyn TurnHost,
    scope: &TurnScope<'_>,
    usage: &aidaemon_events::provider::TokenUsage,
    iteration: usize,
) -> Option<String> {
    // A cache miss, the provider's or a context cut's, is not new work:
    // the call is charged by the work rule (`TokenUsage::work_tokens`).
    let (delta, used) = scope
        .spawn_family
        .budget()
        .charge_call(scope.session_id, usage);
    let successes = scope.succeeded_calls.load(Ordering::Relaxed);
    let learning = scope
        .learning
        .lock()
        .map(|learning| learning.clone())
        .unwrap_or_else(|poisoned| poisoned.into_inner().clone());
    let mut directives = Vec::new();
    let stop = if let Some(stop) = sdk_task_budget(
        host,
        scope,
        used,
        successes,
        iteration,
        &learning,
        &mut directives,
    )
    .await
    {
        Some(stop)
    } else if let Some(goal) = &scope.budget_goal {
        sdk_goal_budget(
            host,
            scope,
            goal,
            delta as i64,
            successes,
            iteration,
            &learning,
            &mut directives,
        )
        .await
    } else {
        None
    };
    // One warning at 80% of the request's task budget, to the member that
    // crossed it (scheduled runs warn on their own per-run budget instead).
    let tree = scope.spawn_family.budget();
    let budget = tree.limit();
    let scheduled = scope
        .budget_goal
        .as_ref()
        .is_some_and(|goal| goal.scheduled);
    if stop.is_none() && !scheduled && tree.take_warning() {
        let hint: String = scope.user_text.chars().take(150).collect();
        let task_anchor = if hint.trim().is_empty() {
            String::new()
        } else {
            format!(" Current task: {}", hint.trim())
        };
        let pct = used.saturating_mul(100) / budget;
        // The warning states what the limit will do (`TreeBudget::outlook`),
        // rather than telling a run to wrap up short of a limit that would
        // have been raised or put to the owner (live 2026-12-07: a 24-file
        // read stopped at 7 files at 80%).
        directives.push(match tree.outlook(scope.user_role == UserRole::Owner) {
            BudgetOutlook::Extendable { to } => {
                crate::turn::system_directives::SystemDirective::TaskTokenBudgetWarning {
                    used,
                    budget,
                    pct,
                    extendable_to: Some(to),
                    task_anchor,
                }
            }
            BudgetOutlook::OwnerDecides => {
                crate::turn::system_directives::SystemDirective::TaskTokenBudgetOwnerDecides {
                    used,
                    budget,
                    pct,
                    task_anchor,
                }
            }
            BudgetOutlook::Stops => {
                crate::turn::system_directives::SystemDirective::TaskTokenBudgetWarning {
                    used,
                    budget,
                    pct,
                    extendable_to: None,
                    task_anchor,
                }
            }
        });
    }
    if let Ok(mut extra) = scope.extra_system.lock() {
        extra.extend(directives.iter().map(|directive| directive.render()));
    }
    stop
}

/// The tree's task budget after a charge: within it, nothing; used up,
/// the policy's step ([`task_budget_step`]). One member decides at a time,
/// so a limit two helpers hit together is extended (or asked about) once.
#[allow(clippy::too_many_arguments)]
pub async fn sdk_task_budget(
    host: &dyn TurnHost,
    scope: &TurnScope<'_>,
    used: u64,
    _successes: usize,
    iteration: usize,
    learning: &crate::turn::post_task::LearningContext,
    directives: &mut Vec<crate::turn::system_directives::SystemDirective>,
) -> Option<String> {
    let tree = scope.spawn_family.budget();
    if tree.limit() == 0 || used < tree.limit() {
        return None;
    }
    let mut extensions = tree.deciding().await;
    // Another member may have extended it meanwhile.
    let (used, budget) = (tree.used(), tree.limit());
    if budget == 0 || used < budget {
        return None;
    }
    let step = task_budget_step(
        used,
        budget,
        *extensions,
        tree.progressed(&extensions),
        scope.user_role == UserRole::Owner,
    );
    let extended_to = match step {
        BudgetStep::Extend { to } => Some(to),
        BudgetStep::Ask { to, why } => crate::turn::budget::request_budget_continue_approval(
            host,
            scope.emitter,
            scope.task_id,
            iteration,
            scope.session_id,
            scope.user_role,
            crate::turn::budget::BudgetAsk {
                scope_label: "task",
                work: crate::turn::budget::work_words(scope.user_text),
                used: used as i64,
                current: budget as i64,
                proposed: to as i64,
                why: why.words(),
            },
        )
        .await
        .then_some(to),
        BudgetStep::Stop => None,
    };
    if let Some(proposed) = extended_to {
        tree.extend(proposed, &mut extensions);
        let extension = extensions.count;
        host.turn_runtime()
            .with_harness_eval(|eval| eval.record_budget_extension())
            .await;
        directives.push(
            crate::turn::system_directives::SystemDirective::TaskBudgetAutoExtended {
                old_budget: budget as i64,
                new_budget: proposed as i64,
                extension,
                max_extensions: TASK_MAX_BUDGET_EXTENSIONS,
            },
        );
        info!(
            task_id = scope.task_id,
            old_budget = budget,
            new_budget = proposed,
            extension,
            "SDK engine: extended the task token budget"
        );
        return None;
    }
    drop(extensions);
    let alert = format!(
        "Token alert: execution in session '{}' hit task token budget (used {} / limit {}). \
         The run was stopped to prevent overspending.",
        scope.session_id, used, budget
    );
    crate::turn::budget::fanout_token_alert(
        host,
        None,
        scope.session_id,
        &alert,
        Some(scope.session_id),
    )
    .await;
    Some(crate::turn::post_task::graceful_budget_response(
        learning, used,
    ))
}

#[allow(clippy::too_many_arguments)]
pub async fn sdk_goal_budget(
    host: &dyn TurnHost,
    scope: &TurnScope<'_>,
    goal: &BudgetGoal,
    delta: i64,
    successes: usize,
    iteration: usize,
    learning: &crate::turn::post_task::LearningContext,
    directives: &mut Vec<crate::turn::system_directives::SystemDirective>,
) -> Option<String> {
    let status = match host
        .goal_budgets()
        .add_goal_tokens_and_get_budget_status(&goal.goal_id, delta)
        .await
    {
        Ok(Some(status)) => status,
        Ok(None) => return None,
        Err(error) => {
            warn!(goal_id = %goal.goal_id, %error, "SDK engine: goal token accounting failed");
            return None;
        }
    };
    let metrics = || crate::turn::budget::ScheduledRunActivityMetrics {
        evidence_gain_count: successes,
        stall_count: usize::from(scope.repeating.load(Ordering::Relaxed)),
        consecutive_same_tool_count: 0,
        consecutive_same_tool_unique_args: 0,
        total_successful_tool_calls: successes,
    };
    if goal.scheduled {
        let registry = host.goal_tokens()?;
        registry.add_run_tokens(&goal.goal_id, delta).await;
        let progress = scope
            .progress
            .lock()
            .ok()
            .map(|progress| progress.clone())?;
        let run_status = registry
            .update_run_health(
                &goal.goal_id,
                crate::turn::budget::scheduled_run_health_snapshot(
                    learning,
                    metrics(),
                    scope.contract,
                    &progress,
                ),
            )
            .await?;
        host.persist_scheduled_run_state(&goal.goal_id, &run_status)
            .await;
        // One warning at 80% of the per-run budget, so the run can wrap
        // up before it is stopped.
        if let Some(pct) = crate::turn::budget::scheduled_run_budget_pressure_pct(
            &run_status,
            scope.budget_warning_sent.load(Ordering::Relaxed),
        ) {
            scope.budget_warning_sent.store(true, Ordering::Relaxed);
            directives.push(
                crate::turn::system_directives::SystemDirective::ScheduledRunBudgetPressure {
                    used: run_status.tokens_used,
                    budget: run_status.effective_budget_per_check,
                    pct,
                },
            );
            crate::turn::task_end::emit_warning_decision_point(
                host,
                scope.emitter,
                scope.task_id,
                iteration,
                aidaemon_events::DecisionType::StoppingCondition,
                "Scheduled run resource-pressure threshold reached".to_string(),
                serde_json::json!({
                    "condition": "scheduled_run_budget_pressure",
                    "goal_id": goal.goal_id,
                    "budget": run_status.effective_budget_per_check,
                    "tokens_used": run_status.tokens_used,
                    "pct": pct,
                    "engine": "sdk",
                }),
            )
            .await;
        }
        let mut ctx = crate::turn::budget::ScheduledRunBudgetControlCtx {
            emitter: scope.emitter,
            task_id: scope.task_id,
            session_id: scope.session_id,
            iteration,
            goal_id: &goal.goal_id,
            status: &run_status,
            pending_system_messages: directives,
            max_budget_extensions: SCHEDULED_MAX_BUDGET_EXTENSIONS,
            hard_token_cap: SCHEDULED_HARD_TOKEN_CAP,
        };
        if let crate::turn::budget::ScheduledRunBudgetControlOutcome::Exhausted {
            tokens_used,
            budget_per_check,
        } = crate::turn::budget::enforce_scheduled_run_budget_control(host, &mut ctx).await
        {
            let alert = format!(
                "Token alert: scheduled run for goal '{}' hit its per-run budget (used {} / \
                 limit {}). The run stopped safely before completion.",
                goal.goal_id, tokens_used, budget_per_check
            );
            crate::turn::budget::fanout_token_alert(
                host,
                Some(goal.goal_id.as_str()),
                scope.session_id,
                &alert,
                Some(scope.session_id),
            )
            .await;
            return Some(
                crate::turn::post_task::graceful_scheduled_run_budget_response(
                    learning,
                    tokens_used,
                    budget_per_check,
                ),
            );
        }
        return None;
    }
    let mut effective_daily = scope
        .goal_daily_budget
        .lock()
        .map(|budget| *budget)
        .unwrap_or(None);
    let mut extensions = scope.goal_budget_extensions.load(Ordering::Relaxed) as usize;
    let outcome = {
        let mut ctx = crate::turn::budget::GoalBudgetControlCtx {
            emitter: scope.emitter,
            task_id: scope.task_id,
            session_id: scope.session_id,
            iteration,
            goal_id: &goal.goal_id,
            status: &status,
            user_role: scope.user_role,
            learning_ctx: learning,
            evidence_gain_count: successes,
            stall_count: usize::from(scope.repeating.load(Ordering::Relaxed)),
            consecutive_same_tool_count: 0,
            consecutive_same_tool_unique_args: 0,
            total_successful_tool_calls: successes,
            pending_system_messages: directives,
            status_tx: &scope.status_tx,
            is_scheduled_goal: false,
            effective_goal_daily_budget: &mut effective_daily,
            budget_extensions_count: &mut extensions,
            max_budget_extensions: TASK_MAX_BUDGET_EXTENSIONS,
            hard_token_cap: TASK_HARD_TOKEN_CAP as i64,
            source: crate::turn::budget::GoalBudgetCheckSource::PostLlm,
        };
        crate::turn::budget::enforce_goal_daily_budget_control(host, &mut ctx).await
    };
    if let Ok(mut budget) = scope.goal_daily_budget.lock() {
        *budget = effective_daily;
    }
    scope
        .goal_budget_extensions
        .store(extensions as u32, Ordering::Relaxed);
    if let crate::turn::budget::GoalBudgetControlOutcome::Exhausted {
        tokens_used_today,
        budget_daily,
    } = outcome
    {
        let alert = format!(
            "Token alert: goal '{}' hit daily token budget (used {} / limit {}). Execution \
             was stopped to prevent overspending.",
            goal.goal_id, tokens_used_today, budget_daily
        );
        crate::turn::budget::fanout_token_alert(
            host,
            Some(goal.goal_id.as_str()),
            scope.session_id,
            &alert,
            Some(scope.session_id),
        )
        .await;
        return Some(crate::turn::post_task::graceful_goal_daily_budget_response(
            learning,
            tokens_used_today,
            budget_daily,
            false,
        ));
    }
    None
}

/// Record the tool calls of a response the run will act on.
pub async fn persist_sdk_tool_call_message(
    host: &dyn TurnHost,
    scope: &TurnScope<'_>,
    response: &sdk::ModelResponse,
) {
    let calls: Vec<aidaemon_events::conversation::ToolCall> = response
        .tool_calls
        .iter()
        .map(|call| aidaemon_events::conversation::ToolCall {
            id: call.id.clone(),
            name: call.name.clone(),
            arguments: call.arguments.to_string(),
            extra_content: None,
        })
        .collect();
    let mut assistant =
        Message::new_runtime(Uuid::new_v4().to_string(), scope.session_id, "assistant");
    let text = response.text.trim();
    assistant.content = (!text.is_empty()).then(|| text.to_string());
    assistant.tool_calls_json = serde_json::to_string(&calls).ok();
    assistant.turn_id = Some(scope.turn_id.to_string());
    if let Err(error) = host
        .append_assistant_message_with_event(scope.emitter, &assistant, scope.model, None, None)
        .await
    {
        warn!(task_id = scope.task_id, %error, "SDK engine: could not record a tool-call message");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Live 2026-11-13: a turn's two helpers charged the request's one
    /// token counter, but each compared it with a limit of its own and
    /// extended its own. The tree has one limit and one extension count:
    /// the first member over it decides, and the second finds it extended.
    #[tokio::test]
    async fn a_request_and_its_helpers_have_one_budget() {
        let family = crate::authority::SpawnFamily::new(Default::default());
        let root = family.clone();
        let helper = family.clone();
        root.budget().start(500_000);
        // A helper's own turn does not reset the request's budget.
        helper.budget().start(500_000);
        helper.budget().start(123);
        assert_eq!(family.budget().limit(), 500_000);

        root.budget().charge(96_599);
        // WordPress works; Drupal checks on its running `ddev start`.
        helper.budget().note_success();
        helper.budget().note_success();
        let used = helper.budget().charge(416_792);
        assert_eq!(used, 513_391);
        assert_eq!(
            family.tokens().load(std::sync::atomic::Ordering::Relaxed),
            513_391
        );

        // Drupal, repeating its check, hits the limit first: the tree did
        // new work, so it is progressing.
        let tree = helper.budget();
        let mut extensions = tree.deciding().await;
        assert!(tree.progressed(&extensions));
        let step = task_budget_step(used, tree.limit(), *extensions, true, true);
        assert_eq!(step, BudgetStep::Extend { to: 1_000_000 });
        tree.extend(1_000_000, &mut extensions);
        drop(extensions);
        // The other helper, over the old limit too, finds it extended.
        assert!(root.budget().used() < root.budget().limit());
        assert_eq!(root.budget().deciding().await.count, 1);
        // Nothing new since that extension: no progress.
        assert!(!tree.progressed(&*tree.deciding().await));
    }

    /// Progress is the receipts since the last budget decision: a new
    /// distinct successful operation anywhere in the tree. Whether the
    /// latest call repeated an earlier one does not enter it, so a re-read
    /// of a result the context window cut to a stub is neutral: the run
    /// that read 24 files and re-read two of them is still progressing.
    #[tokio::test]
    async fn progress_is_new_distinct_work_since_the_last_decision() {
        let tree = TreeBudget::default();
        tree.start(500_000);
        let fresh = Extensions::default();
        assert!(!tree.progressed(&fresh), "nothing done yet");
        tree.note_success();
        assert!(tree.progressed(&fresh));

        let mut extensions = tree.deciding().await;
        tree.extend(1_000_000, &mut extensions);
        // Since then, only repeats (re-reads of stubbed results): no new
        // work, so the next limit is put to the owner.
        assert!(!tree.progressed(&extensions));
        assert_eq!(
            task_budget_step(1_000_001, 1_000_000, *extensions, false, true),
            BudgetStep::Ask {
                to: 2_000_000,
                why: AskWhy::NoProgress
            }
        );
        // One new distinct read after them is progress again, by any member.
        tree.note_success();
        assert!(tree.progressed(&extensions));
    }

    /// The tree's budget judges the tree's progress: a helper repeating its
    /// check on a running command hits the limit while its sibling has done
    /// new work since the last extension (live 2026-11-14: "Nothing new has
    /// succeeded since the budget last grew" at 500,044 of 500,000 tokens
    /// while two helpers were installing a site each).
    #[tokio::test]
    async fn a_siblings_new_work_is_the_trees_progress() {
        let family = crate::authority::SpawnFamily::new(Default::default());
        let (wordpress, drupal) = (family.clone(), family.clone());
        family.budget().start(500_000);
        let extensions = drupal.budget().deciding().await;
        wordpress.budget().note_success();
        assert!(drupal.budget().progressed(&extensions));
    }

    /// The 80% warning's form follows the typed outlook at the limit: the
    /// facts when it would extend, the owner's decision when it would ask
    /// the owner, a wrap-up only when it stops. A member deciding meanwhile
    /// changes none of them.
    #[tokio::test]
    async fn the_warning_states_what_the_limit_will_do() {
        use crate::turn::system_directives::SystemDirective;
        let render = |outlook: BudgetOutlook| {
            match outlook {
                BudgetOutlook::Extendable { to } => SystemDirective::TaskTokenBudgetWarning {
                    used: 400_000,
                    budget: 500_000,
                    pct: 80,
                    extendable_to: Some(to),
                    task_anchor: String::new(),
                },
                BudgetOutlook::OwnerDecides => SystemDirective::TaskTokenBudgetOwnerDecides {
                    used: 400_000,
                    budget: 500_000,
                    pct: 80,
                    task_anchor: String::new(),
                },
                BudgetOutlook::Stops => SystemDirective::TaskTokenBudgetWarning {
                    used: 400_000,
                    budget: 500_000,
                    pct: 80,
                    extendable_to: None,
                    task_anchor: String::new(),
                },
            }
            .render()
        };
        let tree = TreeBudget::default();
        tree.start(500_000);
        let mut extensions = tree.deciding().await;
        let deciding = render(tree.outlook(true));
        assert!(!deciding.contains("immediately"), "{deciding}");
        for _ in 0..TASK_MAX_BUDGET_EXTENSIONS {
            tree.extend(1_000_000, &mut extensions);
        }
        drop(extensions);
        let asks = render(tree.outlook(true));
        assert!(!asks.contains("immediately"), "{asks}");
        assert!(asks.contains("owner"), "{asks}");
        let stops = render(tree.outlook(false));
        assert!(stops.contains("immediately"), "{stops}");
    }

    /// The owner is asked only past the configured policy: its extensions
    /// used up, or nothing new done since the last one, or not the owner's
    /// request. The hard cap stops without asking.
    #[test]
    fn the_owner_is_asked_only_past_the_auto_extension_policy() {
        let fresh = Extensions::default();
        assert_eq!(
            task_budget_step(513_391, 500_000, fresh, true, true),
            BudgetStep::Extend { to: 1_000_000 }
        );
        let spent = Extensions {
            count: TASK_MAX_BUDGET_EXTENSIONS,
            successes_at_last: 2,
        };
        assert_eq!(
            task_budget_step(1_000_001, 1_000_000, spent, true, true),
            BudgetStep::Ask {
                to: 2_000_000,
                why: AskWhy::ExtensionsUsed(TASK_MAX_BUDGET_EXTENSIONS)
            }
        );
        let stalled = Extensions {
            count: 1,
            successes_at_last: 4,
        };
        assert_eq!(
            task_budget_step(1_000_001, 1_000_000, stalled, false, true),
            BudgetStep::Ask {
                to: 2_000_000,
                why: AskWhy::NoProgress
            }
        );
        assert!(matches!(
            task_budget_step(513_391, 500_000, fresh, true, false),
            BudgetStep::Ask {
                why: AskWhy::NotOwners,
                ..
            }
        ));
        assert_eq!(
            task_budget_step(2_000_001, TASK_HARD_TOKEN_CAP, fresh, true, true),
            BudgetStep::Stop
        );
    }

    /// When the owner is asked, the card says what the spending is for,
    /// what it cost so far and why it is asked, in plain words.
    #[test]
    fn a_budget_question_says_what_it_is_for_and_what_it_cost() {
        let ask = crate::turn::budget::BudgetAsk {
            scope_label: "task",
            work: crate::turn::budget::work_words(
                "Install a Drupal demo site in ~/projects/claude-drupal-2026-11-13-demo-4\nUse DDEV.",
            ),
            used: 513_391,
            current: 500_000,
            proposed: 1_000_000,
            why: AskWhy::NoProgress.words(),
        };
        assert_eq!(
            ask.action(),
            "let \u{201c}Install a Drupal demo site in ~/projects/claude-drupal-2026-11-13-demo-4\u{201d} \
             keep going past its token budget, up to 1,000,000 tokens"
        );
        assert_eq!(
            ask.cost(),
            "This request and the helpers it started have used 513,391 tokens, past its budget \
             of 500,000."
        );
        assert!(!ask.action().contains("500000") && !ask.cost().contains("execution"));
    }
}

//! Model calls: the kernel's provider requests, served through the daemon's
//! router, fallbacks, telemetry and the mandate token lease.

use super::*;
#[cfg(any(test, feature = "testing"))]
pub use crate::engine::hooks::{
    MAX_RAISED_OUTPUT_TOKENS, raised_output_ceiling, thinking_cutoff_effort,
};

/// Per-call ceilings: the default, a foreground turn's, a mandate run's.
pub const DEFAULT_MODEL_CALL_TIMEOUT: Duration = Duration::from_secs(360);
pub const FOREGROUND_MAX_MODEL_CALL: Duration = Duration::from_secs(90);
pub const MANDATE_MAX_MODEL_CALL: Duration = Duration::from_secs(840);
/// Total time a call may take while its stream keeps delivering chunks; the
/// per-call ceiling above bounds silence, not progress.
pub const STREAMING_MAX_MODEL_CALL: Duration = Duration::from_secs(600);
/// A timed-out call is retried: the ceiling bounds a call so the turn
/// regains control, not so it ends.
pub const MAX_MODEL_CALL_TIMEOUT_RETRIES: u32 = 2;

/// Retries after a context-overflow rejection, each with a smaller budget.
pub const MAX_CONTEXT_OVERFLOW_RETRIES: u32 = 2;

/// Heads a user message taken into a running turn. It joins the request
/// the turn serves rather than replacing it: several questions sent back to
/// back all arrive this way, and each still needs its answer.
pub const STEERING_MARKER: &str = "[The user sent this while you were working. It adds to the current request: \
     still answer or finish everything they asked before it, unless this message \
     changes or cancels that.]";

/// Follows [`STEERING_MARKER`] once the run has declared a checklist. Only
/// the model can tell whether a message changes the work, and the checklist
/// is its own statement of that work, so this asks and nothing enforces it.
pub const STEERING_CHECKLIST_NOTE: &str = "[You declared a checklist for this request. If this message adds, changes or cancels \
     work, call track_requirements with the full revised list before continuing. If it only \
     clarifies or grants permission, leave the list as it is.]";

/// The first provider attempt's own deadline under an idle watchdog of
/// `idle`: a little shorter, so a hung primary hands over to the fallback
/// chain (whose switch event counts as progress) instead of the watchdog
/// cancelling the whole call.
pub fn first_attempt_deadline(idle: Duration) -> Duration {
    idle.saturating_sub(Duration::from_secs(2))
        .max(Duration::from_secs(10))
}

/// Run `call`, failing once it has been silent for `idle` or has run for
/// `hard` in all. Silence is measured from the latest sign of work
/// ([`aidaemon_core::liveness`]), so a call that keeps producing (text, a tool
/// call, reasoning) is not cut off at `idle`; a
/// provider that does not stream reports nothing and gets `idle` in all.
/// The error carries the limit that fired.
pub async fn with_idle_timeout<F: std::future::Future>(
    idle: Duration,
    hard: Duration,
    call: F,
) -> Result<F::Output, ModelTimeout> {
    let progress = crate::chat_bridge::streaming::StreamProgress::new();
    let started = tokio::time::Instant::now();
    let call = crate::chat_bridge::streaming::with_stream_progress(progress.clone(), call);
    tokio::pin!(call);
    loop {
        let idle_deadline = progress.last_activity() + idle;
        let hard_deadline = started + hard;
        tokio::select! {
            output = &mut call => return Ok(output),
            _ = tokio::time::sleep_until(idle_deadline.min(hard_deadline)) => {
                let now = tokio::time::Instant::now();
                if now >= hard_deadline {
                    return Err(ModelTimeout::Total(hard));
                }
                if now >= progress.last_activity() + idle {
                    return Err(if progress.has_activity() {
                        ModelTimeout::Stalled(idle)
                    } else {
                        ModelTimeout::Silent(idle)
                    });
                }
            }
        }
    }
}

/// `run` with each placed message (a system directive, or a user message
/// taken mid-turn) inserted before the run message at its position (after
/// the last one when it is at the end).
pub fn interleave_directives<T: Clone>(run: Vec<T>, directives: &[(usize, T)]) -> Vec<T> {
    if directives.is_empty() {
        return run;
    }
    let len = run.len();
    let at = |index: usize| {
        directives
            .iter()
            .filter(move |(position, _)| (*position).min(len) == index)
            .map(|(_, message)| message.clone())
    };
    let mut out = Vec::with_capacity(len + directives.len());
    for (index, message) in run.into_iter().enumerate() {
        out.extend(at(index));
        out.push(message);
    }
    out.extend(at(len));
    out
}

/// Whether a failed call (one model's, or a whole failover chain's) had a
/// model that gave no answer in time: worth another try.
pub fn a_model_ran_out_of_time(error: &crate::chat_bridge::ProviderError) -> bool {
    use crate::chat_bridge::ProviderErrorKind::Timeout;
    error.kind == Timeout
        || error
            .fallback_failures
            .iter()
            .any(|failure| failure.kind == Timeout)
}

/// Which limit stopped a model call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelTimeout {
    /// Nothing arrived from the provider for the idle limit: its queue or
    /// prompt processing (longer for a large uncached context), or a
    /// provider that does not stream generating the whole response.
    Silent(Duration),
    /// The stream started, then went quiet for the idle limit.
    Stalled(Duration),
    /// The stream kept going past the total limit: the response itself was
    /// too long for one call.
    Total(Duration),
}

impl ModelTimeout {
    pub fn limit(self) -> Duration {
        match self {
            Self::Silent(limit) | Self::Stalled(limit) | Self::Total(limit) => limit,
        }
    }
}

/// A model call that ran past its per-call ceiling.
#[derive(Debug)]
pub struct ModelCallTimedOut(ModelTimeout);

/// What the model that took over a turn is told: who it took over from,
/// and that the earlier model's reasoning did not reach it while its text
/// and tool calls did.
pub(crate) fn takeover_note(from: &str, to: &str) -> String {
    format!(
        "[SYSTEM] Model handoff: {from} could not answer, so {to} answered the last call and \
         answers the rest of this turn. The messages and tool calls above stand as they were \
         written; {from}'s own reasoning was not carried over."
    )
}

impl std::fmt::Display for ModelCallTimedOut {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "model call timed out after {}s",
            self.0.limit().as_secs()
        )
    }
}

impl std::error::Error for ModelCallTimedOut {}

impl TurnEngine<'_> {
    /// Make one model call for the SDK run through the daemon's provider
    /// stack: billing-aware retries, the fallback cascade and failover
    /// providers all apply.
    pub async fn serve_sdk_model_call(&self, scope: &TurnScope<'_>, call: ModelCall) {
        let ModelCall {
            request,
            reply: answer,
            text,
        } = call;
        let reply = self.sdk_model_call(scope, &request, text).await;
        if reply.is_ok() {
            // Every message taken so far rode in this call (placed messages
            // stay pinned in each later call): the model has answered it with
            // its tools in reach.
            if let Ok(mut absorbed) = scope.absorbed_steering.lock() {
                for entry in absorbed.iter_mut() {
                    entry.answered = true;
                }
            }
        }
        let _ = answer.send(reply);
    }

    /// Whether to try a failed model call again. The kernel runs the retry
    /// as a new turn, so `before_model` hooks shape it afresh.
    pub async fn serve_sdk_model_error(&self, scope: &TurnScope<'_>, check: ModelErrorCheck) {
        let _ = check
            .reply
            .send(self.model_error_decision(scope, check.timed_out));
    }

    pub fn model_error_decision(
        &self,
        scope: &TurnScope<'_>,
        timed_out: bool,
    ) -> sdk::ModelErrorDecision {
        let retry = sdk::ModelErrorDecision::Retry {
            after: Duration::ZERO,
        };
        // The provider rejected the request as too long: its window is now
        // recorded, so the retry compacts the run to fit.
        if scope.context_overflowed.swap(false, Ordering::Relaxed)
            && scope
                .context_overflow_retries
                .fetch_add(1, Ordering::Relaxed)
                < MAX_CONTEXT_OVERFLOW_RETRIES
        {
            return retry;
        }
        if !timed_out {
            return sdk::ModelErrorDecision::Fail;
        }
        // Only a timeout says which limit fired; another transient error
        // is retried without a note.
        let timeout = scope
            .last_model_timeout
            .lock()
            .ok()
            .and_then(|mut slot| slot.take());
        let retries = scope.model_call_timeouts.fetch_add(1, Ordering::Relaxed);
        if retries >= MAX_MODEL_CALL_TIMEOUT_RETRIES {
            return sdk::ModelErrorDecision::Fail;
        }
        warn!(
            session_id = scope.session_id,
            task_id = scope.task_id,
            retry = retries + 1,
            "SDK engine: retrying a timed-out model call"
        );
        if let Some(timeout) = timeout
            && let Ok(mut extra) = scope.extra_system.lock()
        {
            extra.push(
                crate::turn::system_directives::SystemDirective::ModelCallTimedOut {
                    timeout_secs: timeout.limit().as_secs(),
                    response_too_long: matches!(timeout, ModelTimeout::Total(_)),
                }
                .render(),
            );
        }
        retry
    }

    /// Record that `answered_by` took over a call meant for `asked`, so the
    /// turn's later calls for the turn's model (`turn_model`) start there,
    /// and tell the model that took over, once per takeover: it is
    /// answering in another model's conversation, whose replayed reasoning
    /// it did not receive.
    fn note_takeover(
        &self,
        scope: &TurnScope<'_>,
        turn_model: &str,
        asked: &str,
        answered_by: &str,
    ) {
        if answered_by == asked {
            return;
        }
        let Ok(mut slot) = scope.took_over.lock() else {
            return;
        };
        let changed = slot.as_ref().is_none_or(|(_, to)| to != answered_by);
        *slot = Some((turn_model.to_string(), answered_by.to_string()));
        drop(slot);
        if !changed {
            return;
        }
        info!(
            session_id = scope.session_id,
            task_id = scope.task_id,
            from = asked,
            to = answered_by,
            "Fallback model took over for the rest of the turn"
        );
        if let Ok(mut extra) = scope.extra_system.lock() {
            extra.push(takeover_note(asked, answered_by));
        }
    }

    /// The per-call ceiling: a hung provider must not hold the turn.
    pub fn sdk_model_call_timeout(&self) -> Duration {
        let ceiling = if self.mandate_execution().is_some() {
            MANDATE_MAX_MODEL_CALL
        } else {
            FOREGROUND_MAX_MODEL_CALL
        };
        self.turn_limits()
            .llm_call_timeout
            .unwrap_or(DEFAULT_MODEL_CALL_TIMEOUT)
            .min(ceiling)
    }

    pub async fn sdk_model_call(
        &self,
        scope: &TurnScope<'_>,
        request: &sdk::ModelRequest,
        text: Option<tokio::sync::mpsc::UnboundedSender<String>>,
    ) -> Result<sdk::ModelResponse, sdk::ProviderError> {
        if let Some(reply) = self.sdk_ready_reply(scope, request).await {
            return Ok(sdk::ModelResponse {
                text: reply,
                ..sdk::ModelResponse::default()
            });
        }
        let iteration = scope.model_calls.fetch_add(1, Ordering::Relaxed) + 1;
        if let Some(agent) = &scope.direct_agent {
            return Ok(direct_agent_response(scope, agent, request, iteration));
        }
        let snapshot = self.llm_runtime().snapshot();
        // A model that already failed over in this turn is not asked first
        // again: the call starts at the model that took over, and the usual
        // fallback chain stands behind it.
        let took_over = scope
            .took_over
            .lock()
            .ok()
            .and_then(|slot| slot.clone())
            .filter(|(from, _)| *from == request.model)
            .map(|(_, to)| to);
        let call_model = took_over.unwrap_or_else(|| request.model.clone());
        let tools = to_daemon_tools(&request.tools);
        let window = crate::context_budget::request_window(
            &call_model,
            &self.turn_runtime().context_window_config,
        );
        // Hook notes (recalled memory) ride in the wire prefix; the rest of
        // the kernel transcript after the starting prefix is this run's.
        let (notes, kernel) = split_injected_notes(&request.messages);
        let run = &kernel[scope.prefix_len.min(kernel.len())..];
        let prefix = prefix_with_notes(&scope.prefix, &notes);
        // Directives raised since the last call are pinned where the run
        // stands now, so the sent transcript only ever grows at its end.
        // A parent hears about its children here: pinned at the run's end
        // like any other directive, so the sent prefix never changes.
        if let Some(note) = scope
            .spawn_family
            .active_coordination()
            .and_then(|coordination| coordination.parent_note(scope.session_id))
            && let Ok(mut extra) = scope.extra_system.lock()
        {
            extra.push(note);
        }
        self.sdk_note_delivered_notices(scope).await;
        self.sdk_join_owner_units(scope, false).await;
        let run = {
            let raised: Vec<String> = scope
                .extra_system
                .lock()
                .map(|mut queue| std::mem::take(&mut *queue))
                .unwrap_or_default();
            // A call that offers no tools (a text-only reply retry) cannot
            // act on a new message: it stays queued for its own turn.
            let offers_tools =
                !request.tools.is_empty() && request.tool_choice != sdk::ToolChoice::None;
            let steering = if offers_tools {
                self.sdk_take_steering(scope).await
            } else {
                Vec::new()
            };
            let mut placed = scope
                .placed_directives
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            placed.extend(raised.into_iter().map(|text| {
                (
                    run.len(),
                    serde_json::json!({"role": "system", "content": text}),
                )
            }));
            placed.extend(steering.into_iter().map(|message| (run.len(), message)));
            let pinned: Vec<(usize, RunMessage)> = placed
                .iter()
                .map(|(at, message)| (*at, RunMessage::Pinned(message.clone())))
                .collect();
            interleave_directives(
                run.iter().cloned().map(RunMessage::Kernel).collect(),
                &pinned,
            )
        };
        // The one request budget: the policies' context window over the
        // prefix, the tool definitions and the run.
        let window = crate::engine::provider::run_context_window(
            window,
            &prefix,
            &request.tools,
            crate::context_budget::raw_tokens(
                &call_model,
                self.turn_runtime().context_window_config.run_context_tokens,
            ),
        );
        let call_kinds = scope
            .call_kinds
            .lock()
            .map(|kinds| kinds.clone())
            .unwrap_or_default();
        let fitted = fit_request_knowing(prefix, run, &request.tools, &window, &call_kinds);
        let messages = fitted.messages;
        self.observe_sent(scope.run_id, &messages);
        let mut options = to_chat_options(request);
        options.cache_key = Some(scope.session_id.to_string());
        // The effort a client set for the conversation, unless a hook
        // already chose one for this call.
        if options.reasoning_effort_override.is_none() {
            options.reasoning_effort_override =
                crate::turn::llm_calls::session_effort(self.host, scope.session_id, &call_model)
                    .await;
        }
        // llama.cpp slot pinning (opt-in): the root interactive agent carries
        // `Some(interactive_slot)` to keep its KV cache warm; sub-agents carry
        // `None` and use the provider's background slot.
        options.id_slot = self.interactive_slot();
        // Before any tool work a provider blip gets the long retry ladder: a
        // failure there loses the whole turn.
        options.uncommitted_work = scope
            .learning
            .lock()
            .map(|learning| learning.tool_calls.is_empty())
            .unwrap_or(true);
        // The raw estimate calibrates against what the provider counts; the
        // calibrated one is what the call is expected to cost.
        let raw_input_tokens = fitted.estimated_tokens;
        let est_input_tokens =
            crate::context_budget::calibrated_tokens(&call_model, raw_input_tokens);
        let mut telemetry = crate::turn::llm_calls::LlmCallTelemetry::default();
        // Mandate runs share one durable token balance across the task lead
        // and its executors: reserve before the call, settle after it.
        // Reserved and settled by the same work rule the task budget
        // charges, against this member's previous call.
        let prior_call = scope.spawn_family.budget().prior_call(scope.session_id);
        let lease = match self
            .sdk_mandate_token_lease(
                &mut options,
                crate::engine::mandate_run::mandate_expected_input_tokens(
                    est_input_tokens as u32,
                    prior_call,
                ),
            )
            .await
        {
            Ok(lease) => lease,
            Err(error) => {
                // The balance is used up. A WAIT/ASK/STOP the deliberator
                // already committed completed the review, which closes from
                // that decision. Without one the call fails, and the review
                // closes as failed: retried with backoff, owner told.
                if error.to_string().contains(MANDATE_BUDGET_EXHAUSTED)
                    && let Some(summary) =
                        crate::engine::mandate_run::committed_non_action_mandate_summary(self.host)
                            .await
                {
                    info!(
                        task_id = scope.task_id,
                        "SDK engine: mandate review closed from a committed non-action decision"
                    );
                    scope
                        .verdict
                        .record_budget_stop(summary, TaskOutcome::Succeeded);
                }
                return Err(error);
            }
        };
        let started = Instant::now();
        let idle_timeout = self.sdk_model_call_timeout();
        let call = crate::turn::llm_calls::call_llm_with_recovery(
            self.host,
            snapshot.provider(),
            snapshot.router(),
            &call_model,
            &messages,
            &tools,
            &options,
            &mut telemetry,
            None,
            first_attempt_deadline(idle_timeout),
        );
        // Only the reply's own call streams text to the run: no other model
        // call on this task is in scope.
        let call = async move {
            match text {
                Some(text) => crate::chat_bridge::streaming::with_stream_text(text, call).await,
                None => call.await,
            }
        };
        let (called, stream_timing) = aidaemon_providers::timing::observed(with_idle_timeout(
            idle_timeout,
            idle_timeout.max(STREAMING_MAX_MODEL_CALL),
            call,
        ))
        .await;
        let result = match called {
            Ok(result) => result,
            Err(timeout) => {
                if let Ok(mut slot) = scope.last_model_timeout.lock() {
                    *slot = Some(timeout);
                }
                Err(anyhow::Error::new(ModelCallTimedOut(timeout)))
            }
        };
        if result.is_ok() {
            // The retry allowance bounds failures in a row, not over the
            // run: a long run meets a slow provider now and then.
            scope.model_call_timeouts.store(0, Ordering::Relaxed);
        }
        let latency_ms = started.elapsed().as_millis() as u64;
        if let Some(lease) = lease.as_ref() {
            match &result {
                Ok(response) => {
                    let delta = response
                        .usage
                        .as_ref()
                        .map(|usage| {
                            i64::try_from(usage.work_tokens(prior_call)).unwrap_or(i64::MAX)
                        })
                        .unwrap_or_else(|| {
                            lease
                                .budget_per_cycle
                                .saturating_sub(lease.tokens_used_before)
                        });
                    if let Err(error) = self
                        .token_usage()
                        .settle_mandate_run_token_lease(
                            &lease.goal_run_id,
                            &lease.lease_token,
                            delta,
                        )
                        .await
                    {
                        warn!(task_id = scope.task_id, %error, "SDK engine: could not settle mandate spend");
                    }
                }
                // Every model refused before doing any work: nothing was
                // spent, so nothing is charged.
                Err(error) if spent_nothing(error) => {
                    if let Err(error) = self
                        .token_usage()
                        .settle_mandate_run_token_lease(&lease.goal_run_id, &lease.lease_token, 0)
                        .await
                    {
                        warn!(task_id = scope.task_id, %error, "SDK engine: could not settle mandate spend");
                    }
                }
                Err(_) => {
                    crate::engine::mandate_run::exhaust_mandate_run_token_lease_after_ambiguous_call(
                        self.host,
                        Some(lease),
                        scope.session_id,
                    )
                    .await;
                }
            }
        }
        // Every call is recorded, failed ones too, so failure telemetry
        // (`db_probe --gate-outcomes`, provider error kinds) sees SDK turns.
        let usage = result
            .as_ref()
            .ok()
            .and_then(|response| response.usage.clone());
        let (input_tokens, output_tokens) = usage
            .as_ref()
            .map(|usage| (usage.input_tokens, usage.output_tokens))
            .unwrap_or_default();
        let failure = result.as_ref().err();
        let provider_error =
            failure.and_then(|error| error.downcast_ref::<crate::chat_bridge::ProviderError>());
        let chosen_tools: Vec<String> = result
            .as_ref()
            .map(|response| {
                response
                    .tool_calls
                    .iter()
                    .map(|tc| tc.name.clone())
                    .collect()
            })
            .unwrap_or_default();
        if result.is_ok()
            && let Ok(mut slot) = scope.answered_by.lock()
        {
            *slot = Some(if telemetry.final_model.is_empty() {
                call_model.clone()
            } else {
                telemetry.final_model.clone()
            });
        }
        if result.is_ok() && telemetry.fell_back && !telemetry.final_model.is_empty() {
            self.note_takeover(scope, &request.model, &call_model, &telemetry.final_model);
        }
        if let Some(limit) = telemetry.answered_past_quota.clone()
            && let Ok(mut slot) = scope.answered_past_quota.lock()
        {
            slot.get_or_insert(limit);
        }
        aidaemon_events::model_call_telemetry::record_model_call_telemetry(
            scope.emitter,
            self.token_usage(),
            aidaemon_events::model_call_telemetry::ModelCallTelemetryInput {
                session_id: scope.session_id.to_string(),
                task_id: scope.task_id.to_string(),
                call_purpose: None,
                iteration: Some(iteration as u32),
                llm_call: aidaemon_events::payloads::LlmCallData {
                    call_id: None,
                    call_purpose: None,
                    task_id: scope.task_id.to_string(),
                    iteration: Some(iteration as u32),
                    model: call_model.clone(),
                    final_model: Some(if telemetry.final_model.is_empty() {
                        call_model.clone()
                    } else {
                        telemetry.final_model.clone()
                    }),
                    fell_back: telemetry.fell_back,
                    attempts: if failure.is_some() {
                        telemetry.attempts.max(1)
                    } else {
                        telemetry.attempts
                    },
                    latency_ms,
                    prompt_ms: usage.as_ref().and_then(|usage| usage.prompt_ms),
                    decode_ms: usage.as_ref().and_then(|usage| usage.decode_ms),
                    stream_timing: stream_timing.map(|timing| {
                        aidaemon_events::payloads::StreamTiming {
                            headers_ms: timing.headers_ms,
                            first_output_ms: timing.first_output_ms,
                            first_visible_ms: timing.first_visible_ms,
                            total_ms: timing.total_ms,
                            reasoning_tokens: timing.reasoning_tokens,
                        }
                    }),
                    input_tokens,
                    output_tokens,
                    cached_input_tokens: usage.as_ref().and_then(|u| u.cached_input_tokens),
                    cache_creation_input_tokens: usage
                        .as_ref()
                        .and_then(|u| u.cache_creation_input_tokens),
                    fresh_input_tokens: usage.as_ref().and_then(|u| u.fresh_input_tokens()),
                    est_input_tokens: Some(est_input_tokens as u32),
                    tool_calls_count: chosen_tools.len() as u32,
                    build_ms: None,
                    prefix_hash_system: None,
                    prefix_hash_pre_boundary: None,
                    tool_defs_hash: None,
                    offered_tools: request.tools.iter().map(|tool| tool.name.clone()).collect(),
                    chosen_tools,
                    session_summary_hash: None,
                    tail_hash: None,
                    prefix_hash_archived: None,
                    boundary_pos: None,
                    message_count: Some(messages.len()),
                    projected_source_message_ids: scope.projected_source_message_ids.clone(),
                    projected_source_turn_ids: scope.projected_source_turn_ids.clone(),
                    force_text: false,
                    token_usage_present: usage.is_some(),
                    token_usage_evidence:
                        aidaemon_events::payloads::TokenUsageEvidence::Unavailable,
                    failed: failure.is_some(),
                    error: failure.map(|error| error.to_string()),
                    provider_error_kind: provider_error.map(|error| error.kind),
                    provider_status: provider_error.and_then(|error| error.status),
                    reasoning: aidaemon_events::payloads::LlmCallData::kept_reasoning(
                        result
                            .as_ref()
                            .ok()
                            .and_then(|response| response.thinking.as_deref()),
                    )
                    .map(|reasoning| aidaemon_tools::sanitize::redact_for_owner(&reasoning)),
                },
                token_usage: usage.clone(),
            },
        )
        .await;
        if let Some(error) = failure {
            let _ = scope
                .emitter
                .emit(
                    EventType::Error,
                    aidaemon_events::payloads::ErrorData::llm_error(
                        error.to_string(),
                        Some(scope.task_id.to_string()),
                    )
                    .with_context("llm_call_failed"),
                )
                .await;
        } else if usage.is_some() {
            // Calibrates the chars/4 estimate the request budget and the
            // summarization threshold use.
            crate::context_budget::record_token_estimate_calibration(
                &call_model,
                raw_input_tokens,
                input_tokens as usize,
            );
        }
        let response = match result {
            Ok(response) => response,
            Err(error) => {
                warn!(
                    session_id = scope.session_id,
                    task_id = scope.task_id,
                    model = %call_model,
                    %error,
                    "SDK engine: model call failed after recovery"
                );
                if error.is::<ModelCallTimedOut>() {
                    return Err(sdk::ProviderError::Transient(error.to_string()));
                }
                // A chain that failed because a model gave no answer in
                // time (typed `Timeout` among its failures) may answer on
                // another try, even when every other model is out of quota:
                // the call is retried like a timed-out one, instead of
                // ending the run (live 2026-12-07: a helper's first,
                // uncached call to the main model went 88 s without an
                // answer while every fallback was out of credits).
                if error
                    .downcast_ref::<crate::chat_bridge::ProviderError>()
                    .is_some_and(a_model_ran_out_of_time)
                {
                    if let Ok(mut slot) = scope.last_model_timeout.lock() {
                        *slot = Some(ModelTimeout::Silent(first_attempt_deadline(
                            self.sdk_model_call_timeout(),
                        )));
                    }
                    return Err(sdk::ProviderError::Transient(error.to_string()));
                }
                if let Some(stated) = error
                    .downcast_ref::<crate::chat_bridge::ProviderError>()
                    .and_then(|provider| provider.context_overflow)
                    .map(|limit| limit.map(|l| l as usize))
                {
                    let budget = crate::settings::record_context_overflow(
                        &call_model,
                        stated,
                        est_input_tokens,
                    );
                    warn!(
                        task_id = scope.task_id,
                        model = %call_model,
                        est_input_tokens,
                        ?stated,
                        budget,
                        "SDK engine: the model's context window is smaller than assumed; \
                         recorded it and retrying with the run compacted"
                    );
                    scope.context_overflowed.store(true, Ordering::Relaxed);
                }
                if let (Some(typed), Ok(mut slot)) = (
                    error.downcast_ref::<crate::chat_bridge::ProviderError>(),
                    scope.provider_failure.lock(),
                ) {
                    *slot = Some(typed.clone());
                }
                // A used-up quota stays typed: the reply names it and its
                // reset instead of a generic provider error.
                if let Some(quota) = error
                    .downcast_ref::<crate::chat_bridge::ProviderError>()
                    .filter(|e| e.kind == crate::chat_bridge::ProviderErrorKind::QuotaExhausted)
                {
                    return Err(sdk::ProviderError::QuotaExhausted {
                        message: error.to_string(),
                        resets_at: quota.resets_at,
                        per_model: false,
                        in_stream: !quota.spent_nothing,
                    });
                }
                return Err(sdk::ProviderError::Other(error.to_string()));
            }
        };
        *scope
            .pending_charge
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = usage;
        if let Some(note) = response.response_note.clone()
            && let Ok(mut latest) = scope.verdict.response_note.lock()
        {
            *latest = Some(note);
        }
        let mut response = from_provider_response(response);
        if self.mandate_execution().is_none() {
            followups::split(&mut response.tool_calls, |name| {
                self.tools().iter().any(|tool| tool.name() == name)
            });
        }
        // The one checklist tool this call was offered: without it no tool
        // had the field.
        if let Some(checklist) = request.tools.iter().find(|tool| {
            self.turn_tool_facts(scope, &tool.name)
                .requirement_checklist
        }) {
            carried_checklist::split(&mut response.tool_calls, &checklist.name, |name| {
                self.turn_tool_facts(scope, name).carries_checklist
            });
        }
        scope
            .last_batch_size
            .store(response.tool_calls.len(), Ordering::Relaxed);
        Ok(response)
    }

    /// The answer the model wrote with its last call, when the call's tool
    /// confirmed the result it was written for (`ready_reply`). It stands
    /// in for one model call and nothing else: the stop it leads to is
    /// judged like any reply, and a check that sends it back asks the model.
    /// Taken once, and only while that call is all the model would read
    /// anew: its only call in the batch (a checklist written with it tells
    /// the model nothing back), last in the transcript, with no
    /// message, notice or directive since.
    async fn sdk_ready_reply(
        &self,
        scope: &TurnScope<'_>,
        request: &sdk::ModelRequest,
    ) -> Option<String> {
        let (call_id, reply) = scope.ready_reply.lock().ok()?.take()?;
        let is_checklist = |name: &str| self.turn_tool_facts(scope, name).requirement_checklist;
        if self.mandate_execution().is_some()
            || !only_new_result(&request.messages, &call_id, is_checklist)
        {
            return None;
        }
        self.sdk_note_delivered_notices(scope).await;
        if !scope.extra_system.lock().ok()?.is_empty() {
            return None;
        }
        let steering = self.sdk_take_steering(scope).await;
        if !steering.is_empty() {
            // Taken from the queue, so the model call that follows must
            // read it: raised where that call would have put it.
            let (_, kernel) = split_injected_notes(&request.messages);
            let at = kernel.len() - scope.prefix_len.min(kernel.len());
            scope
                .placed_directives
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .extend(steering.into_iter().map(|message| (at, message)));
            return None;
        }
        info!(
            task_id = scope.task_id,
            "The call's own confirmed answer stands in for a model call"
        );
        scope.last_batch_size.store(0, Ordering::Relaxed);
        Some(reply)
    }

    /// Notices delivered to this chat since the last model call of the turn
    /// (`notices_turn_context`), raised as context so the reply never
    /// contradicts what the owner was just told. Only the turn serving the
    /// chat reads them: children and mandate runs have sessions of their own.
    pub async fn sdk_note_delivered_notices(&self, scope: &TurnScope<'_>) {
        if self.depth() > 0 || self.mandate_execution().is_some() {
            return;
        }
        let Ok(since) = scope.notices_seen.lock().map(|seen| seen.0) else {
            return;
        };
        let notices = match self
            .notifications()
            .notices_delivered_since(scope.session_id, since)
            .await
        {
            Ok(notices) => notices,
            Err(error) => {
                warn!(task_id = scope.task_id, %error, "SDK engine: could not read notices sent during the turn");
                return;
            }
        };
        let fresh: Vec<_> = match scope.notices_seen.lock() {
            Ok(mut seen) => notices
                .into_iter()
                .filter(|notice| seen.1.insert(notice.id.clone()))
                .collect(),
            Err(_) => return,
        };
        let Some(context) = aidaemon_work::goals::notices_turn_context(&fresh) else {
            return;
        };
        if let Ok(mut extra) = scope.extra_system.lock() {
            extra.push(context);
        }
    }

    /// Messages the same sender sent while this root turn runs, taken from
    /// the channel queue (see `TaskRegistry::take_steering_messages`),
    /// recorded in the conversation history, and returned as user messages
    /// for the run. Mandate runs and agents without a channel queue take
    /// none.
    pub async fn sdk_take_steering(&self, scope: &TurnScope<'_>) -> Vec<Value> {
        // The queue is keyed by the chat's session, which only the turn
        // serving that chat runs in: children and goal runs have sessions of
        // their own. Mandate runs never take user input.
        if self.mandate_execution().is_some() {
            return Vec::new();
        }
        let Some(registry) = self.task_registry() else {
            return Vec::new();
        };
        let taken = registry
            .take_steering_messages(scope.session_id, scope.user_role, scope.channel_ctx)
            .await;
        let header = if scope.checklist_declared.load(Ordering::Relaxed) {
            format!("{STEERING_MARKER}\n{STEERING_CHECKLIST_NOTE}")
        } else {
            STEERING_MARKER.to_string()
        };
        // A message from a device capped at Medium caps the run it enters,
        // before the model reads it: every call from now on is judged
        // capped (`approvals::device_ceiling`), the tree's children too.
        if taken
            .iter()
            .any(|queued| queued.channel_ctx.sender_ceiling.is_some())
        {
            scope.spawn_family.device_cap().raise();
        }
        let mut messages = Vec::with_capacity(taken.len());
        for queued in taken {
            let mut message =
                Message::new_runtime(Uuid::new_v4().to_string(), scope.session_id, "user");
            message.content = Some(queued.text.clone());
            message.turn_id = Some(scope.turn_id.to_string());
            if let Err(error) = self
                .append_user_message_with_event(
                    scope.emitter,
                    &message,
                    scope.user_role,
                    scope.channel_ctx,
                    false,
                )
                .await
            {
                warn!(task_id = scope.task_id, %error, "SDK engine: could not record a mid-turn message");
            }
            info!(
                task_id = scope.task_id,
                chars = queued.text.len(),
                "SDK engine: took a message sent mid-turn into the run"
            );
            scope.user_spoke_since_demand.store(true, Ordering::Relaxed);
            scope.closeout_ended_unmet.store(false, Ordering::Relaxed);
            if let Some(tx) = scope.status_tx.as_ref() {
                let _ = tx.try_send(StatusUpdate::MessageTaken {
                    text: queued.text.clone(),
                    origin: queued.channel_ctx.platform.clone(),
                });
            }
            messages.push(serde_json::json!({
                "role": "user",
                "content": format!("{header}\n{}", queued.text),
            }));
            if let Ok(mut absorbed) = scope.absorbed_steering.lock() {
                absorbed.push(AbsorbedSteering {
                    message: queued,
                    answered: false,
                });
            }
        }
        messages
    }

    /// At run end, hand every message taken mid-turn that no model call
    /// answered (the call that carried it failed and the run ended) back to
    /// the channel queue, so it runs as its own turn right after this one
    /// instead of being dropped.
    pub async fn sdk_return_unanswered_steering(&self, scope: &TurnScope<'_>) {
        let unanswered: Vec<aidaemon_channels::tasks::QueuedMessage> = scope
            .absorbed_steering
            .lock()
            .map(|mut absorbed| {
                std::mem::take(&mut *absorbed)
                    .into_iter()
                    .filter(|entry| !entry.answered)
                    .map(|entry| entry.message)
                    .collect()
            })
            .unwrap_or_default();
        if unanswered.is_empty() {
            return;
        }
        let Some(registry) = self.task_registry() else {
            return;
        };
        warn!(
            task_id = scope.task_id,
            count = unanswered.len(),
            "SDK engine: a mid-turn message was never answered; queued for its own turn"
        );
        registry
            .return_steering_messages(scope.session_id, unanswered)
            .await;
    }

    /// Admit a mandate run's model call against its durable balance. Returns
    /// the lease to settle, or an error that ends the run when the balance
    /// cannot admit the call.
    pub async fn sdk_mandate_token_lease(
        &self,
        options: &mut aidaemon_events::provider::ChatOptions,
        est_input_tokens: u32,
    ) -> Result<Option<crate::engine::mandate_run::MandateRunTokenLease>, sdk::ProviderError> {
        use crate::engine::mandate_run::{
            MandateRunTokenAdmission, acquire_mandate_run_token_lease,
            mandate_output_token_ceiling, release_mandate_run_token_lease_without_dispatch,
        };
        let lease_secs = i64::try_from(MANDATE_MAX_MODEL_CALL.as_secs())
            .unwrap_or(900)
            .saturating_add(30);
        let admission = acquire_mandate_run_token_lease(self.host, lease_secs, &None)
            .await
            .map_err(|error| sdk::ProviderError::Other(error.to_string()))?;
        match admission {
            MandateRunTokenAdmission::NotApplicable => Ok(None),
            MandateRunTokenAdmission::Exhausted => {
                Err(sdk::ProviderError::Other(MANDATE_BUDGET_EXHAUSTED.into()))
            }
            MandateRunTokenAdmission::Acquired(lease) => {
                let remaining = lease
                    .budget_per_cycle
                    .saturating_sub(lease.tokens_used_before);
                let Some(ceiling) = mandate_output_token_ceiling(remaining, est_input_tokens)
                else {
                    release_mandate_run_token_lease_without_dispatch(self.host, Some(&lease), "")
                        .await;
                    return Err(sdk::ProviderError::Other(MANDATE_BUDGET_EXHAUSTED.into()));
                };
                options.max_tokens_override = Some(
                    options
                        .max_tokens_override
                        .map_or(ceiling, |configured| configured.min(ceiling)),
                );
                options.single_attempt_fail_closed = true;
                // A model that refused before doing any work spent nothing,
                // so the next model may answer; anything else stays one shot.
                options.fallback_when_unspent = true;
                // Durably mark the reservation dispatched before the provider
                // sees the request, so an interrupted call settles fail-closed.
                let fence = self
                    .mandate_execution()
                    .ok_or_else(|| sdk::ProviderError::Other("mandate fence missing".into()))?;
                let dispatched = self
                    .token_usage()
                    .mark_mandate_run_token_lease_dispatched(
                        &lease.goal_run_id,
                        &fence.mandate_id,
                        fence.mandate_version,
                        &lease.lease_token,
                    )
                    .await
                    .unwrap_or(false);
                if !dispatched {
                    release_mandate_run_token_lease_without_dispatch(self.host, Some(&lease), "")
                        .await;
                    return Err(sdk::ProviderError::Other(
                        "mandate model call was not durably reserved before provider dispatch"
                            .into(),
                    ));
                }
                Ok(Some(lease))
            }
        }
    }
}

/// The failed call provably used no tokens. A failover chain only moves
/// past such errors on a fenced call and stops at any other, so the error
/// it ends with speaks for every attempt.
fn spent_nothing(error: &anyhow::Error) -> bool {
    error
        .chain()
        .find_map(|cause| cause.downcast_ref::<crate::chat_bridge::ProviderError>())
        .is_some_and(|error| error.spent_nothing)
}

/// A model call of a conversation set to a coding agent, answered with no
/// model: the first hands the owner's message, as it is, to that agent in
/// the project's folder (the same `cli_agent` run the model would start,
/// so the kernel judges it and its card and thread are the usual ones);
/// any later one (the run finished in the turn, or a text-only retry)
/// ends the turn with what the run returned.
/// Whether the result of `call_id` is the one thing the transcript holds
/// that the model has not read: the last message, answering the only call of
/// the message before it. A checklist taken down before that call in the same
/// batch does not count, nor do the calls whose list it ends: it was written,
/// answer included, for the case that they succeed. One that failed does.
fn only_new_result(
    messages: &[sdk::Message],
    call_id: &str,
    is_checklist: impl Fn(&str) -> bool,
) -> bool {
    let results = messages
        .iter()
        .rev()
        .take_while(|message| message.role == sdk::Role::Tool)
        .count();
    let (before, results) = messages.split_at(messages.len() - results);
    let (Some(asked), Some((last, others))) = (before.last(), results.split_last()) else {
        return false;
    };
    last.tool_call_id.as_deref() == Some(call_id)
        && others.iter().all(|result| !result.is_error)
        && asked.tool_calls.split_last().is_some_and(|(call, lists)| {
            call.id == call_id
                && lists.len() == others.len()
                && lists.iter().all(|before| {
                    is_checklist(&before.name)
                        || followups::in_list_of(&before.id, followups::first_of(call_id))
                })
        })
}

fn direct_agent_response(
    scope: &TurnScope<'_>,
    agent: &str,
    request: &sdk::ModelRequest,
    iteration: u64,
) -> sdk::ModelResponse {
    // The reply is the agent's: it is recorded under the agent, not a model.
    if let Ok(mut author) = scope.answered_by.lock() {
        *author = Some(format!(
            "{}{agent}",
            crate::session_model::CODING_AGENT_AUTHOR
        ));
    }
    let offers_tools = request.tool_choice != sdk::ToolChoice::None;
    if iteration == 1 && offers_tools {
        let mut arguments = serde_json::json!({
            "action": "run",
            "tool": agent,
            "prompt": scope.user_text,
            "async_mode": true,
        });
        if scope.channel_ctx.fresh_agent_session {
            arguments["fresh_session"] = serde_json::Value::Bool(true);
        }
        if let Some(root) = scope
            .project
            .as_ref()
            .and_then(|project| project.root.as_ref())
        {
            let root = root.display().to_string();
            arguments["working_dir"] = serde_json::Value::String(root.clone());
            arguments["write_paths"] = serde_json::json!([root]);
        }
        return sdk::ModelResponse {
            tool_calls: vec![sdk::ToolCall::new(
                direct_agent_call_id(scope.turn_id),
                "cli_agent",
                arguments,
            )],
            ..sdk::ModelResponse::default()
        };
    }
    // Only a delivered call is reported as sent: the call's own result in
    // the transcript says whether it ran (typed: its id, `is_error`).
    let latest = scope
        .latest_tool_output
        .lock()
        .ok()
        .and_then(|output| output.clone());
    if let Some(undelivered) = undelivered_reply(
        agent,
        &request.messages,
        &direct_agent_call_id(scope.turn_id),
        latest.as_deref(),
    ) {
        return sdk::ModelResponse {
            text: undelivered,
            ..sdk::ModelResponse::default()
        };
    }
    let output = scope
        .latest_tool_output
        .lock()
        .ok()
        .and_then(|output| output.clone())
        .filter(|output| !output.trim().is_empty())
        .map(|output| {
            // Strip model-only follow-up instructions (`Use action="check"...`)
            // when a background launch line is echoed directly to the user.
            if let Some(first) = output.lines().next()
                && crate::background_run::is_launch_line(first)
            {
                first.to_string()
            } else {
                output
            }
        });
    sdk::ModelResponse {
        text: output.unwrap_or_else(|| format!("Sent to {agent}.")),
        ..sdk::ModelResponse::default()
    }
}

/// The id of the one `cli_agent` call a coding-agent conversation's turn
/// makes.
fn direct_agent_call_id(turn_id: &str) -> String {
    format!("direct-agent-{turn_id}")
}

/// What the owner is told when the turn's call to its coding agent did not
/// run: its result is missing from the transcript, or is an error (refused,
/// its approval declined or never given). `None`: it ran, and the agent's
/// own output (or "Sent to") is the reply. A refusal the tool itself gave
/// is said as the tool wrote it (`latest_output`, its raw output), else as
/// the transcript holds it.
pub(super) fn undelivered_reply(
    agent: &str,
    messages: &[sdk::Message],
    call_id: &str,
    latest_output: Option<&str>,
) -> Option<String> {
    let result = messages.iter().rev().find(|message| {
        message.role == sdk::Role::Tool && message.tool_call_id.as_deref() == Some(call_id)
    });
    let Some(result) = result else {
        return Some(format!(
            "{agent} did not get your message: it was not sent before the turn ended. Send it \
             again to try once more."
        ));
    };
    if !result.is_error {
        return None;
    }
    // Daemon-written markers (`OWNER_UNANSWERED`, `OWNER_DECLINED`) the
    // kernel puts on a call an owner's card held: what the card's answer was.
    let why = if result.content.contains(sdk::OWNER_UNANSWERED) {
        "it needed your OK on your phone or computer, and no answer came before the approval \
         expired. Send it again to try once more."
            .to_string()
    } else if result.content.contains(sdk::OWNER_DECLINED) {
        "the approval was declined.".to_string()
    } else {
        let refusal = latest_output
            .map(str::trim)
            .filter(|output| !output.is_empty())
            .unwrap_or_else(|| result.content.trim());
        if refusal.is_empty() {
            "it was refused.".to_string()
        } else {
            refusal.to_string()
        }
    };
    Some(format!("{agent} did not get your message: {why}"))
}

#[cfg(test)]
mod direct_agent_reply_tests {
    use super::*;

    fn result(content: &str, is_error: bool) -> sdk::Message {
        let mut message = sdk::Message::tool_result("direct-agent-turn-1", content);
        message.is_error = is_error;
        message
    }

    /// A call whose card expired, was declined or was refused is never
    /// reported as sent; a call that ran is.
    #[test]
    fn only_a_delivered_message_is_reported_sent() {
        let id = "direct-agent-turn-1";
        let expired = result(
            &format!(
                "{} `cli_agent` was not run: no answer",
                sdk::OWNER_UNANSWERED
            ),
            true,
        );
        let said = undelivered_reply("Antigravity", &[expired], id, None).unwrap();
        assert!(!said.contains("Sent to"), "{said}");
        assert!(said.contains("no answer came"), "{said}");
        let declined = result(
            &format!("{} declined by the owner", sdk::OWNER_DECLINED),
            true,
        );
        assert!(
            undelivered_reply("Antigravity", &[declined], id, None)
                .unwrap()
                .contains("declined")
        );
        let refused = result("Blocked: Antigravity is unavailable", true);
        assert!(
            undelivered_reply("Antigravity", &[refused], id, None)
                .unwrap()
                .contains("Blocked: Antigravity is unavailable")
        );
        // No result at all: not sent either.
        assert!(undelivered_reply("Antigravity", &[], id, None).is_some());
        // Another call's result does not count.
        let other = sdk::Message::tool_result("call-2", "done");
        assert!(undelivered_reply("Antigravity", &[other], id, None).is_some());
        // It ran: the usual reply stands.
        let ran = result("Started in the background: Antigravity", false);
        assert_eq!(undelivered_reply("Antigravity", &[ran], id, None), None);
    }
}

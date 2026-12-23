//! A turn's model calls: the model the turn runs on (an owner's pin, the
//! router's profile pick, or the agent's own), and one call with the
//! daemon's recovery as a kernel failover chain.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use aidaemon_events::provider::ChatOptions;
use aidaemon_providers::routing::Router;
use serde_json::Value;
use tracing::{info, warn};

use crate::chat_bridge::{ProviderError, ProviderErrorKind, ProviderRecoveryRoute};
use crate::host::TurnHost;
use crate::policy::metrics::{provider_kind_metric_label, record_llm_payload_invalid_metric};

/// Maximum number of retries for transient LLM errors.
const MAX_LLM_RETRIES: u32 = 3;
/// Transient-error retries when the request has committed no tool work.
const MAX_LLM_RETRIES_UNCOMMITTED: u32 = 5;
/// Cap on a single transient-error backoff sleep.
const TRANSIENT_RETRY_MAX_DELAY_SECS: u64 = 30;
/// Base delay for exponential backoff on transient errors (seconds).
const RETRY_BASE_DELAY_SECS: u64 = 2;
/// Single retry budget for malformed payloads that are likely deterministic
/// (shape/unknown). Parse errors use transient retry + fallback recovery.
const MAX_MALFORMED_PAYLOAD_RETRIES: u32 = 1;
/// Small delay before malformed-payload retry to smooth transient gateway glitches.
const MALFORMED_PAYLOAD_RETRY_DELAY_SECS: u64 = 1;

/// Telemetry captured during an LLM call with recovery, surfaced to the agent
/// loop so it can be persisted as an `LlmCall` event. Populated via an out-param
/// so the many return points in `call_llm_with_recovery` stay untouched.
#[derive(Debug, Clone, Default)]
pub struct LlmCallTelemetry {
    /// Model that actually produced the successful response.
    pub final_model: String,
    /// Whether recovery cascaded to a different model/provider.
    pub fell_back: bool,
    /// Total provider calls attempted (1 = succeeded on the first try).
    pub attempts: u32,
    /// The plan's usage limit stopped the chosen model and another answered.
    pub answered_past_quota: Option<QuotaFallback>,
}

/// The chosen model's plan limit was reached and another model answered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuotaFallback {
    pub chosen: String,
    /// The provider account whose plan ran out: its other models share the
    /// limit (a ChatGPT plan's every model), so one note covers them all.
    pub account: String,
    pub answered_by: String,
    /// When the limit resets, if the provider said.
    pub resets_at: Option<std::time::SystemTime>,
}

impl QuotaFallback {
    /// The owner-facing note, with when the limit resets if known.
    pub fn note(&self, now: std::time::SystemTime) -> String {
        let (chosen, answered_by) = (&self.chosen, &self.answered_by);
        match self.resets_at {
            Some(at) => format!(
                "{chosen} reached its plan's usage limit, so {answered_by} answered this instead. The limit resets {}.",
                crate::chat_bridge::describe_reset(at, now)
            ),
            None => format!(
                "{chosen} reached its plan's usage limit, so {answered_by} answered this instead."
            ),
        }
    }
}

/// Per conversation, the limit the owner was last told about: the account
/// whose plan ran out and its reset.
type ToldLimits = std::collections::HashMap<String, (String, Option<std::time::SystemTime>)>;

static QUOTA_TOLD: std::sync::LazyLock<std::sync::Mutex<ToldLimits>> =
    std::sync::LazyLock::new(Default::default);

/// Whether conversation `session_id` should hear about `fallback`: once per
/// limit. It stays quiet while the same account's limit it was told about
/// has not reset, whichever of that account's models was chosen (live
/// 2026-11-16: one ChatGPT plan's limit was told twice, once per model);
/// another account's limit, or the same one's after its reset, is told
/// again.
pub fn quota_note_due(
    session_id: &str,
    fallback: &QuotaFallback,
    now: std::time::SystemTime,
) -> bool {
    let mut told = QUOTA_TOLD.lock().unwrap_or_else(|e| e.into_inner());
    told.retain(|_, (_, reset)| reset.is_none_or(|at| at > now));
    // A limit with no known reset never expires above, so the map is capped:
    // past the cap those are forgotten (at worst one conversation hears
    // about the same limit again).
    const MAX_TOLD: usize = 256;
    if told.len() >= MAX_TOLD {
        told.retain(|_, (_, reset)| reset.is_some());
    }
    let quiet = told
        .get(session_id)
        .is_some_and(|(account, _)| *account == fallback.account);
    if !quiet {
        told.insert(
            session_id.to_string(),
            (fallback.account.clone(), fallback.resets_at),
        );
    }
    !quiet
}

fn malformed_reason_label(
    reason: Option<crate::chat_bridge::MalformedResponseReason>,
) -> &'static str {
    match reason {
        Some(crate::chat_bridge::MalformedResponseReason::Parse) => "parse",
        Some(crate::chat_bridge::MalformedResponseReason::Shape) => "shape",
        None => "unknown",
    }
}

/// The daemon's recovery rules as a kernel [`aidaemon_core::FailoverPolicy`]:
/// each provider error's recovery route decides whether to retry the same
/// step (with backoff, or with a rewritten request) or move to the next model.
/// One instance serves one call and records what it saw for telemetry.
struct DaemonRecovery {
    billing_failed_models: Arc<tokio::sync::RwLock<HashMap<String, Instant>>>,
    uncommitted_work: bool,
    provider_label: &'static str,
    /// Models attempted, in order, and whether the run left the first one.
    attempted: std::sync::Mutex<Vec<String>>,
    /// The first used-up quota the call met: when every later model also
    /// fails, it is the failure to report (with its reset), not the last
    /// fallback's error.
    quota: std::sync::Mutex<Option<aidaemon_core::ProviderError>>,
    /// The latest failure of each model tried, in first-attempt order.
    failures: std::sync::Mutex<Vec<crate::chat_bridge::ModelFailure>>,
}

impl DaemonRecovery {
    /// Note `model`'s latest failure, in first-attempt order.
    fn record_failure(&self, failure: crate::chat_bridge::ModelFailure) {
        if let Ok(mut failures) = self.failures.lock() {
            match failures
                .iter_mut()
                .find(|known| known.model == failure.model)
            {
                Some(known) => *known = failure,
                None => failures.push(failure),
            }
        }
    }

    fn failures(&self) -> Vec<crate::chat_bridge::ModelFailure> {
        self.failures
            .lock()
            .map(|failures| failures.clone())
            .unwrap_or_default()
    }
}

/// How long a billing failure is cached before the model is tried again
/// (credits may have been added).
const BILLING_FAIL_CACHE_TTL: Duration = Duration::from_secs(10 * 60);
/// The smallest output cap worth retrying with after a 402.
const MIN_USEFUL_TOKENS: u64 = 512;

fn has_media(request: &aidaemon_core::ModelRequest) -> bool {
    request
        .messages
        .iter()
        .any(|m| !m.images.is_empty() || !m.audio.is_empty())
}

fn without_media(request: &aidaemon_core::ModelRequest) -> aidaemon_core::ModelRequest {
    let mut request = request.clone();
    for message in &mut request.messages {
        message.images.clear();
        message.audio.clear();
    }
    request
}

/// The request with the provider's defaults instead of advanced options
/// (response format, forced tool choice, reasoning effort, output cap).
fn with_default_options(
    request: &aidaemon_core::ModelRequest,
) -> Option<aidaemon_core::ModelRequest> {
    // The cache key only routes prompt-cache lookups and adds no field a
    // provider could reject, so the retry keeps the conversation's cache.
    let defaults = aidaemon_core::ModelRequest {
        model: request.model.clone(),
        messages: request.messages.clone(),
        tools: request.tools.clone(),
        options: aidaemon_core::RequestOptions {
            cache_key: request.options.cache_key.clone(),
            ..Default::default()
        },
        ..Default::default()
    };
    (defaults != *request).then_some(defaults)
}

impl aidaemon_core::FailoverPolicy for DaemonRecovery {
    /// A fallback step gets the conversation without the reasoning another
    /// model produced: replayed reasoning is only valid for its own model.
    fn prepare_step(&self, request: &mut aidaemon_core::ModelRequest) {
        crate::chat_bridge::sdk_backed::drop_other_models_reasoning(
            &mut request.messages,
            &request.model,
        );
    }

    fn before_attempt(
        &self,
        request: &aidaemon_core::ModelRequest,
    ) -> Result<(), aidaemon_core::ProviderError> {
        if let Ok(mut attempted) = self.attempted.lock() {
            attempted.push(request.model.clone());
        }
        let cached = self
            .billing_failed_models
            .try_read()
            .ok()
            .and_then(|cache| cache.get(&request.model).copied())
            .is_some_and(|failed_at| failed_at.elapsed() < BILLING_FAIL_CACHE_TTL);
        if cached {
            info!(
                model = %request.model,
                "Skipping model — cached billing failure"
            );
            return Err(aidaemon_core::ProviderError::Billing {
                message: format!("Cached billing failure for {}", request.model),
                affordable_tokens: None,
            });
        }
        Ok(())
    }

    /// A model that gave no answer in time failed like any other: it is
    /// logged and listed with the chain's failures, so a reply about the
    /// whole chain failing never leaves out the model that was asked first
    /// (live 2026-12-06: the main model hung, and the reply named only the
    /// fallbacks' used-up plans).
    fn step_timed_out(&self, request: &aidaemon_core::ModelRequest, deadline: Duration) {
        warn!(
            model = %request.model,
            deadline_secs = deadline.as_secs(),
            "LLM call failed: no sign of an answer within the attempt's deadline"
        );
        self.record_failure(crate::chat_bridge::ModelFailure {
            model: request.model.clone(),
            kind: ProviderErrorKind::Timeout,
            status: None,
        });
    }

    fn after_error(
        &self,
        request: &aidaemon_core::ModelRequest,
        error: &aidaemon_core::ProviderError,
        attempt: u32,
        _attempts: u32,
    ) -> aidaemon_core::FailoverAction {
        use aidaemon_core::FailoverAction::{Next, Retry, RetryWith, Stop};
        let model = request.model.as_str();
        let daemon_error = crate::chat_bridge::sdk_backed::to_daemon_error(error.clone());
        warn!(
            model,
            attempt,
            kind = ?daemon_error.kind,
            status = ?daemon_error.status,
            "LLM call failed: {}",
            daemon_error
        );
        self.record_failure(crate::chat_bridge::ModelFailure {
            model: model.to_string(),
            kind: daemon_error.kind,
            status: daemon_error.status,
        });
        if matches!(error, aidaemon_core::ProviderError::QuotaExhausted { .. })
            && let Ok(mut quota) = self.quota.lock()
        {
            quota.get_or_insert_with(|| error.clone());
        }
        // Too long for this model's window: retrying cannot help. Record
        // the window so the caller shrinks the request.
        if let aidaemon_core::ProviderError::ContextOverflow { limit, .. } = error {
            let attempted = crate::context_budget::estimate_multimodal_message_tokens(
                &crate::chat_bridge::sdk_backed::to_chat_messages(&request.messages),
            );
            crate::settings::record_context_overflow(model, limit.map(|l| l as usize), attempted);
            return Stop;
        }
        let backoff = |base: Duration, max: Duration| {
            aidaemon_tools::backoff::exponential_backoff(base, attempt.saturating_sub(1), max)
        };
        match daemon_error.recovery_route(false) {
            // Unclassified: this model can't be trusted to answer; another
            // provider may.
            ProviderRecoveryRoute::Fail => Next,
            // A 402 that says what it can afford: retry once with that cap,
            // then remember the failure and move on.
            ProviderRecoveryRoute::RetryReducedBudgetThenFallback => {
                if let aidaemon_core::ProviderError::Billing {
                    affordable_tokens: Some(affordable),
                    ..
                } = error
                    && *affordable >= MIN_USEFUL_TOKENS
                    && request.max_output_tokens.is_none()
                {
                    let mut capped = request.clone();
                    capped.max_output_tokens =
                        Some(affordable.saturating_sub(100).max(MIN_USEFUL_TOKENS) as u32);
                    return RetryWith {
                        delay: Duration::ZERO,
                        request: Box::new(capped),
                    };
                }
                if let Ok(mut cache) = self.billing_failed_models.try_write() {
                    cache.insert(model.to_string(), Instant::now());
                    cache.retain(|_, at| at.elapsed() < BILLING_FAIL_CACHE_TTL);
                }
                Next
            }
            // Refused tool definitions: the same tools are refused again
            // whatever media or options go with them, so another model.
            ProviderRecoveryRoute::AdaptRequestOnce if daemon_error.rejected_tools => {
                warn!(
                    model,
                    "Provider refused the tool definitions; trying the next model"
                );
                Next
            }
            // A rejected request: drop media once, then advanced options once.
            ProviderRecoveryRoute::AdaptRequestOnce => {
                if has_media(request) {
                    warn!(
                        model,
                        "Provider rejected multimodal payload; retrying text-only"
                    );
                    return RetryWith {
                        delay: Duration::ZERO,
                        request: Box::new(without_media(request)),
                    };
                }
                match with_default_options(request) {
                    Some(defaults) => {
                        warn!(
                            model,
                            "Provider rejected advanced options; retrying with defaults"
                        );
                        RetryWith {
                            delay: Duration::ZERO,
                            request: Box::new(defaults),
                        }
                    }
                    None => Next,
                }
            }
            ProviderRecoveryRoute::RetryRateLimitThenFallback => {
                if attempt > MAX_LLM_RETRIES {
                    return Next;
                }
                let base = Duration::from_secs(daemon_error.retry_after_secs.unwrap_or(5));
                Retry(backoff(base, Duration::from_secs(120)))
            }
            ProviderRecoveryRoute::RetryTransientThenFallback => {
                // A server error on a multimodal payload: try once without
                // the media before backing off.
                if daemon_error.kind == ProviderErrorKind::ServerError && has_media(request) {
                    warn!(
                        model,
                        "Server error on a multimodal payload; retrying text-only"
                    );
                    return RetryWith {
                        delay: Duration::ZERO,
                        request: Box::new(without_media(request)),
                    };
                }
                // Before any tool work has committed, an outage is cheap to
                // wait out; after, keep the short ladder so a half-done task
                // closes from its receipts.
                let max = if self.uncommitted_work {
                    MAX_LLM_RETRIES_UNCOMMITTED
                } else {
                    MAX_LLM_RETRIES
                };
                if attempt > max {
                    return Next;
                }
                Retry(aidaemon_tools::backoff::jittered_delay(
                    backoff(
                        Duration::from_secs(RETRY_BASE_DELAY_SECS),
                        Duration::from_secs(TRANSIENT_RETRY_MAX_DELAY_SECS),
                    ),
                    0.2,
                ))
            }
            ProviderRecoveryRoute::RetryMalformedThenFallback => {
                record_llm_payload_invalid_metric(self.provider_label, model, "parse");
                if attempt > MAX_LLM_RETRIES {
                    return Next;
                }
                Retry(backoff(
                    Duration::from_secs(RETRY_BASE_DELAY_SECS),
                    Duration::MAX,
                ))
            }
            // A wrongly shaped reply is likely deterministic for this
            // model: one quick retry, then the next model.
            ProviderRecoveryRoute::RetryMalformedThenFail => {
                record_llm_payload_invalid_metric(
                    self.provider_label,
                    model,
                    malformed_reason_label(daemon_error.malformed_reason),
                );
                if attempt > MAX_MALFORMED_PAYLOAD_RETRIES {
                    return Next;
                }
                Retry(Duration::from_secs(MALFORMED_PAYLOAD_RETRY_DELAY_SECS))
            }
            ProviderRecoveryRoute::Fallback => Next,
        }
    }
}

/// Per-attempt deadline for each fallback model. Prevents a single hung
/// provider from blocking the rest of the chain.
const CASCADE_ATTEMPT_TIMEOUT: Duration = Duration::from_secs(120);
/// Attempts a step may make; the policy's per-route limits decide sooner.
const MAX_STEP_ATTEMPTS: u32 = 16;

/// The models to fall back to after `model`, in order: the stored
/// fallback model, then the router's models, each once.
async fn fallback_models(host: &dyn TurnHost, model: &str, router: Option<&Router>) -> Vec<String> {
    let stored =
        match tokio::time::timeout(Duration::from_secs(2), host.fallback_model_lock().read()).await
        {
            Ok(guard) => guard.clone(),
            Err(_) => {
                warn!("Timed out acquiring fallback_model lock while picking fallback");
                host.llm_runtime().snapshot().primary_model()
            }
        };
    let mut out: Vec<String> = Vec::new();
    for candidate in std::iter::once(stored).chain(
        router
            .map(|router| router.all_models_ordered())
            .unwrap_or_default(),
    ) {
        if candidate != model && !out.contains(&candidate) {
            out.push(candidate);
        }
    }
    out
}

/// One model call with the daemon's recovery, run as a kernel failover
/// chain: `model` on `provider` first (within `first_attempt_deadline`),
/// then the other models of its router, then each configured failover
/// provider's models (each within its own deadline). The chain is the
/// app's policy; `DaemonRecovery` decides retries per error:
///
/// - RateLimit, Timeout/Network/Server, malformed parse: backoff retries,
///   then the next model (a server error on media first retries without
///   it);
/// - BadRequest: retry once without media, then once with default
///   options, then the next model;
/// - Billing: retry once with the affordable cap, then cache the failure
///   and move on (cached models are skipped for ten minutes);
/// - NotFound or an unclassified error: next model; malformed shape: one
///   retry, then the next model;
/// - Auth or a used-up quota: the next provider (each backend's
///   `QuotaGuard` fails the account's other models without a request,
///   and keeps failing them until the quota resets); when every model
///   fails, the quota and its reset are what is reported;
/// - a context overflow (recorded for the caller, who shrinks the request
///   and calls again): stop.
///
/// Every other failure moves on: a call ends only when every configured
/// provider's models have been tried.
///
/// `pin_model` (an active computer-use task) keeps the call on `model`.
#[allow(clippy::too_many_arguments)]
pub async fn call_llm_with_recovery(
    host: &dyn TurnHost,
    provider: crate::llm::ModelBackend,
    router: Option<Router>,
    model: &str,
    messages: &[Value],
    tool_defs: &[Value],
    options: &ChatOptions,
    telemetry: &mut LlmCallTelemetry,
    pin_model: Option<&str>,
    first_attempt_deadline: Duration,
) -> anyhow::Result<aidaemon_events::provider::ProviderResponse> {
    use aidaemon_core::{Failover, FailoverStep};

    // A model a conversation pinned may belong to a failover provider: its
    // first attempt goes there, and the usual chain follows.
    let first = owner_of(&host.llm_runtime().snapshot(), model, provider.clone());
    let mut steps = vec![
        FailoverStep::from_arc(first)
            .model(model)
            .deadline(first_attempt_deadline)
            .attempts(MAX_STEP_ATTEMPTS),
    ];
    if pin_model.is_none() {
        for fallback in fallback_models(host, model, router.as_ref()).await {
            steps.push(
                FailoverStep::from_arc(provider.clone())
                    .model(fallback)
                    .deadline(CASCADE_ATTEMPT_TIMEOUT)
                    .attempts(MAX_STEP_ATTEMPTS),
            );
        }
        let wants_fast = router.as_ref().is_some_and(|router| {
            let fast = router.select(aidaemon_providers::routing::Tier::Fast);
            fast == model && fast != router.default_model()
        });
        for target in host.llm_runtime().snapshot().failover_targets() {
            for fallback in target.models_for_failover(wants_fast) {
                steps.push(
                    FailoverStep::from_arc(target.provider())
                        .model(fallback)
                        .deadline(CASCADE_ATTEMPT_TIMEOUT)
                        .attempts(MAX_STEP_ATTEMPTS),
                );
            }
        }
    }
    let recovery = Arc::new(DaemonRecovery {
        billing_failed_models: host.billing_failed_models().clone(),
        uncommitted_work: options.uncommitted_work,
        provider_label: provider_kind_metric_label(host.llm_runtime().snapshot().provider_kind()),
        attempted: std::sync::Mutex::new(Vec::new()),
        quota: std::sync::Mutex::new(None),
        failures: std::sync::Mutex::new(Vec::new()),
    });
    let chain = Failover::new(steps).policy(RecoveryHandle(recovery.clone()));

    let request =
        crate::chat_bridge::sdk_backed::to_sdk_request(model, messages, tool_defs, options);
    let result = crate::chat_bridge::sdk_backed::send(&chain, &request).await;

    let attempted = recovery
        .attempted
        .lock()
        .map(|models| models.clone())
        .unwrap_or_default();
    telemetry.attempts = attempted.len().max(1) as u32;
    telemetry.final_model = attempted
        .last()
        .cloned()
        .unwrap_or_else(|| model.to_string());
    telemetry.fell_back = attempted.iter().any(|attempt| attempt != model);

    match result {
        Ok(response) => {
            if telemetry.fell_back {
                info!(
                    requested = model,
                    answered_by = telemetry.final_model.as_str(),
                    attempts = telemetry.attempts,
                    "Answered by a fallback model"
                );
            }
            if telemetry.fell_back
                && let Some(quota) = recovery.quota.lock().ok().and_then(|quota| quota.clone())
            {
                let error = crate::chat_bridge::sdk_backed::to_daemon_error(quota);
                telemetry.answered_past_quota = Some(QuotaFallback {
                    chosen: model.to_string(),
                    account: plan_account(&host.llm_runtime().snapshot(), model),
                    answered_by: telemetry.final_model.clone(),
                    resets_at: error.resets_at,
                });
            }
            // The config works: stamp it as last known good.
            host.stamp_lastgood().await;
            Ok(crate::chat_bridge::sdk_backed::to_provider_response(
                response,
                &telemetry.final_model,
            ))
        }
        Err(error) => match error.downcast::<ProviderError>() {
            Ok(mut provider_err) => {
                let quota = recovery.quota.lock().ok().and_then(|quota| quota.clone());
                if let Some(quota) = quota {
                    return Err(quota_failure(quota, provider_err, recovery.failures()));
                }
                let failures = recovery.failures();
                if telemetry.fell_back {
                    provider_err.fallback_failures = failures.clone();
                }
                let terminal = matches!(
                    provider_err.kind,
                    ProviderErrorKind::Auth | ProviderErrorKind::NotConfigured
                ) || options.single_attempt_fail_closed
                    || provider_err.context_overflow.is_some();
                if terminal && !telemetry.fell_back {
                    return Err(provider_err.into());
                }
                let message = if telemetry.fell_back {
                    ProviderError::chain_failed_message(&failures, None)
                        .unwrap_or_else(|| provider_err.recovery_failed_message())
                } else {
                    provider_err.user_message()
                };
                Err(anyhow::Error::new(provider_err).context(message))
            }
            Err(other) => Err(other),
        },
    }
}

/// The error for a call that met a used-up quota and then failed on every
/// other model: the quota (and its reset) is what the user can act on, so it
/// is the typed error; what the fallbacks answered follows it.
fn quota_failure(
    quota: aidaemon_core::ProviderError,
    last: ProviderError,
    failures: Vec<crate::chat_bridge::ModelFailure>,
) -> anyhow::Error {
    let mut quota = crate::chat_bridge::sdk_backed::to_daemon_error(quota);
    // The call spent nothing only if its last attempt did too.
    quota.spent_nothing &= last.spent_nothing;
    // Each model and why it failed, the one asked first included: a used-up
    // plan behind a main model that hung is not why nothing answered.
    let message =
        ProviderError::chain_failed_message(&failures, quota.resets_at).unwrap_or_else(|| {
            let mut message = quota.user_message();
            if last.kind != ProviderErrorKind::QuotaExhausted {
                message.push_str(&format!(
                    " The fallback providers also failed: {}",
                    last.recovery_failed_message()
                ));
            }
            message
        });
    quota.fallback_failures = failures
        .into_iter()
        .filter(|failure| failure.kind != ProviderErrorKind::QuotaExhausted)
        .collect();
    anyhow::Error::new(quota).context(message)
}

/// Shares one [`DaemonRecovery`] between the chain and the caller, which
/// reads what it recorded.
struct RecoveryHandle(Arc<DaemonRecovery>);

impl aidaemon_core::FailoverPolicy for RecoveryHandle {
    fn prepare_step(&self, request: &mut aidaemon_core::ModelRequest) {
        self.0.prepare_step(request);
    }

    fn before_attempt(
        &self,
        request: &aidaemon_core::ModelRequest,
    ) -> Result<(), aidaemon_core::ProviderError> {
        self.0.before_attempt(request)
    }

    fn step_timed_out(&self, request: &aidaemon_core::ModelRequest, deadline: Duration) {
        self.0.step_timed_out(request, deadline);
    }

    fn after_error(
        &self,
        request: &aidaemon_core::ModelRequest,
        error: &aidaemon_core::ProviderError,
        attempt: u32,
        attempts: u32,
    ) -> aidaemon_core::FailoverAction {
        self.0.after_error(request, error, attempt, attempts)
    }
}

pub async fn model_override_active(host: &dyn TurnHost, session_id: &str) -> bool {
    let global =
        match tokio::time::timeout(Duration::from_secs(2), host.model_override_lock().read()).await
        {
            Ok(guard) => *guard,
            Err(_) => {
                warn!(
                    session_id,
                    "Timed out acquiring model_override lock; treating the model as pinned"
                );
                true
            }
        };
    global
        || session_pinned_model(host, &host.llm_runtime().snapshot(), session_id)
            .await
            .is_some()
}

/// The model a client pinned for this conversation, when the runtime still
/// has it. Only the root agent's turns follow it: sub-agents and
/// specialists keep their own choice.
pub async fn session_pinned_model(
    host: &dyn TurnHost,
    snapshot: &crate::llm::LlmRuntimeSnapshot,
    session_id: &str,
) -> Option<String> {
    if host.depth() != 0 {
        return None;
    }
    let pin = crate::session_model::get(host.settings(), session_id)
        .await
        .pinned?;
    match crate::session_model::resolve(snapshot, &pin) {
        Some(_) => Some(pin.model),
        None => {
            warn!(
                session_id,
                provider = %pin.provider,
                model = %pin.model,
                "The conversation's pinned model is no longer configured; choosing automatically"
            );
            None
        }
    }
}

/// The effort a client set for this conversation, when the provider that
/// owns `model` takes it. Root agent turns only, as for the model.
pub async fn session_effort(host: &dyn TurnHost, session_id: &str, model: &str) -> Option<String> {
    if host.depth() != 0 {
        return None;
    }
    let effort = crate::session_model::get(host.settings(), session_id)
        .await
        .effort?;
    let snapshot = host.llm_runtime().snapshot();
    let kind = crate::session_model::pickable(&snapshot)
        .into_iter()
        .find(|provider| provider.models.iter().any(|known| known == model))
        .map_or(snapshot.provider_kind(), |provider| provider.kind);
    crate::session_model::effort_valid(kind, &effort).then_some(effort)
}

/// The provider a request for `model` goes to: the first provider of the
/// runtime that lists it, else `fallback` (the main provider).
/// The provider a model's requests go to (its plan's account), or the
/// model itself when no configured provider lists it.
fn plan_account(snapshot: &crate::llm::LlmRuntimeSnapshot, model: &str) -> String {
    crate::session_model::pickable(snapshot)
        .into_iter()
        .find(|provider| provider.models.iter().any(|known| known == model))
        .map(|provider| provider.id)
        .unwrap_or_else(|| model.to_string())
}

fn owner_of(
    snapshot: &crate::llm::LlmRuntimeSnapshot,
    model: &str,
    fallback: crate::llm::ModelBackend,
) -> crate::llm::ModelBackend {
    if crate::session_model::pickable(snapshot)
        .first()
        .is_some_and(|main| main.models.iter().any(|known| known == model))
    {
        return fallback;
    }
    snapshot
        .failover_targets()
        .into_iter()
        .find(|target| {
            target
                .all_models_ordered()
                .iter()
                .any(|known| known == model)
                || target.offered_models().iter().any(|known| known == model)
        })
        .map_or(fallback, |target| target.provider())
}

pub async fn select_turn_model(
    host: &dyn TurnHost,
    snapshot: &crate::llm::LlmRuntimeSnapshot,
    router: Option<&aidaemon_providers::routing::Router>,
    profile: crate::policy::execution::ModelProfile,
    session_id: &str,
) -> (String, bool) {
    let is_override =
        match tokio::time::timeout(Duration::from_secs(2), host.model_override_lock().read()).await
        {
            Ok(guard) => *guard,
            Err(_) => {
                warn!(
                    session_id,
                    "Timed out acquiring model_override lock while selecting bootstrap model"
                );
                false
            }
        };
    let own_model = || async {
        match tokio::time::timeout(Duration::from_secs(2), host.model_lock().read()).await {
            Ok(guard) => guard.clone(),
            Err(_) => {
                warn!(
                    session_id,
                    "Timed out acquiring model lock while selecting a model"
                );
                snapshot.primary_model()
            }
        }
    };
    // The conversation's own pin is the more specific choice: it wins over
    // a daemon-wide `/model`.
    if let Some(model) = session_pinned_model(host, snapshot, session_id).await {
        return (model, false);
    }
    // A sub-agent's model was chosen when it was spawned (the parent's, its
    // specialist's, or the tier the parent asked for): its turns keep it.
    if host.depth() > 0 {
        return (own_model().await, false);
    }
    if is_override {
        return (own_model().await, false);
    }
    let autonomous = host
        .turn_runtime()
        .trust_tier_for_model(&snapshot.primary_model())
        == crate::policy::trust_tier::ModelTrustTier::Autonomous;
    if autonomous {
        return (snapshot.primary_model(), false);
    }
    if let Some(router) = router {
        return (router.select_for_profile(profile).to_string(), true);
    }
    (snapshot.primary_model(), false)
}

#[cfg(test)]
mod tests {
    use super::{DaemonRecovery, QuotaFallback, owner_of, quota_note_due};
    use crate::llm::{ModelBackend, ProviderRuntimeTarget, SharedLlmRuntime};
    use aidaemon_core::testing::ScriptedProvider;
    use aidaemon_providers::routing::ProviderKind;
    use std::sync::Arc;
    use std::time::{Duration, SystemTime};

    fn fallback(chosen: &str, resets_at: Option<SystemTime>) -> QuotaFallback {
        QuotaFallback {
            chosen: chosen.into(),
            account: format!("account-of-{chosen}"),
            answered_by: "synthetic-fallback".into(),
            resets_at,
        }
    }

    /// Live failover bug: the request was filtered once, for the model the
    /// turn asked for, so a fallback model received that model's encrypted
    /// reasoning. Each step now sends only reasoning its own model produced.
    #[tokio::test]
    async fn a_fallback_model_never_receives_the_failed_models_reasoning() {
        use aidaemon_core::{Failover, FailoverStep, Provider as _};
        use futures::StreamExt as _;
        use serde_json::json;

        let key = crate::chat_bridge::sdk_backed::PRODUCED_BY_KEY;
        let messages = vec![json!({"role": "assistant", "content": "", "tool_calls": [{
            "id": "c1", "type": "function",
            "function": {"name": "terminal", "arguments": "{}"},
            "extra_content": {"chatgpt_reasoning_items": ["sealed"], key: "model-a"},
        }]})];
        let request = crate::chat_bridge::sdk_backed::to_sdk_request(
            "model-a",
            &messages,
            &[],
            &super::ChatOptions::default(),
        );
        assert!(request.messages[0].tool_calls[0].provider_data.is_some());

        let primary = Arc::new(ScriptedProvider::with_results(vec![Err(
            aidaemon_core::ProviderError::Transient("down".into()),
        )]));
        let fallback = Arc::new(ScriptedProvider::new(vec![aidaemon_core::ModelResponse {
            text: "from model-b".into(),
            ..Default::default()
        }]));
        let chain = Failover::new(vec![
            FailoverStep::from_arc(primary.clone()).model("model-a"),
            FailoverStep::from_arc(fallback.clone()).model("model-b"),
        ])
        .policy(super::RecoveryHandle(Arc::new(recovery())));
        let _events: Vec<_> = chain.stream(&request).collect().await;

        let to_a = &primary.requests()[0].messages[0].tool_calls[0];
        assert!(
            to_a.provider_data.is_some(),
            "model-a keeps its own reasoning"
        );
        let to_b = &fallback.requests()[0].messages[0].tool_calls[0];
        assert_eq!(to_b.provider_data, None);
        assert_eq!(to_b.name, "terminal");
    }

    #[test]
    fn the_quota_fallback_note_names_both_models_and_the_reset() {
        let now = SystemTime::now();
        let note = fallback(
            "synthetic-primary",
            Some(now + Duration::from_secs(94 * 60)),
        )
        .note(now);
        assert!(
            note.starts_with(
                "synthetic-primary reached its plan's usage limit, so synthetic-fallback answered this instead. The limit resets "
            ),
            "{note}"
        );
        assert!(note.ends_with("(in 1h 34m)."), "{note}");
        assert_eq!(
            fallback("synthetic-primary", None).note(now),
            "synthetic-primary reached its plan's usage limit, so synthetic-fallback answered this instead."
        );
    }

    #[test]
    fn a_conversation_hears_about_a_limit_once_until_it_resets() {
        let now = SystemTime::now();
        let session = "app:synthetic-quota-once";
        let limit = fallback("synthetic-primary", Some(now + Duration::from_secs(3600)));
        assert!(quota_note_due(session, &limit, now));
        // Later replies in the same limit window stay quiet.
        assert!(!quota_note_due(
            session,
            &limit,
            now + Duration::from_secs(60)
        ));
        // Another conversation hears it once too.
        assert!(quota_note_due("app:synthetic-quota-other", &limit, now));
        // Another model on the same plan shares its limit: still quiet.
        let sibling = QuotaFallback {
            chosen: "synthetic-primary-mini".into(),
            ..limit.clone()
        };
        assert!(!quota_note_due(session, &sibling, now));
        // Another account's limit is new.
        let other = fallback("synthetic-other", Some(now + Duration::from_secs(3600)));
        assert!(quota_note_due(session, &other, now));
        // After the reset, the next limit is told again.
        let later = now + Duration::from_secs(7200);
        let next = fallback("synthetic-other", Some(later + Duration::from_secs(3600)));
        assert!(quota_note_due(session, &next, later));
    }

    fn recovery() -> DaemonRecovery {
        DaemonRecovery {
            billing_failed_models: Default::default(),
            uncommitted_work: false,
            provider_label: "synthetic",
            attempted: std::sync::Mutex::new(Vec::new()),
            quota: std::sync::Mutex::new(None),
            failures: std::sync::Mutex::new(Vec::new()),
        }
    }

    fn request_with_image() -> aidaemon_core::ModelRequest {
        let mut message = aidaemon_core::Message::user("draw it in these colors");
        message
            .images
            .push(aidaemon_core::Image::base64("image/png", "c3ludGhldGlj"));
        aidaemon_core::ModelRequest {
            model: "synthetic-primary".into(),
            messages: vec![message],
            ..Default::default()
        }
    }

    #[test]
    fn refused_tool_definitions_go_to_the_next_model_without_a_text_only_retry() {
        use aidaemon_core::{FailoverAction, FailoverPolicy, ProviderError};
        let request = request_with_image();
        let refused = ProviderError::InvalidTools(
            "HTTP 400: Invalid schema for 'tools[9].parameters'".into(),
        );
        assert!(matches!(
            recovery().after_error(&request, &refused, 1, 3),
            FailoverAction::Next
        ));
        // Any other rejection of a request with media still tries text-only.
        let other = ProviderError::InvalidRequest("HTTP 400: bad image".into());
        match recovery().after_error(&request, &other, 1, 3) {
            FailoverAction::RetryWith { request, .. } => {
                assert!(request.messages.iter().all(|m| m.images.is_empty()));
            }
            action => panic!("expected a text-only retry, got {action:?}"),
        }
    }

    #[test]
    fn a_catalog_only_model_is_owned_by_its_configured_provider() {
        let primary = Arc::new(ScriptedProvider::new([])) as ModelBackend;
        let failover = Arc::new(ScriptedProvider::new([])) as ModelBackend;
        let runtime = SharedLlmRuntime::new_with_failovers(
            primary.clone(),
            None,
            ProviderKind::Anthropic,
            "synthetic-primary".into(),
            vec![
                ProviderRuntimeTarget::new(
                    failover.clone(),
                    None,
                    ProviderKind::OpenaiCompatible,
                    "synthetic-configured".into(),
                )
                .with_offered_models(vec!["synthetic-catalog".into()]),
            ],
        );

        let owner = owner_of(&runtime.snapshot(), "synthetic-catalog", primary.clone());
        assert!(Arc::ptr_eq(&owner, &failover));
    }
}

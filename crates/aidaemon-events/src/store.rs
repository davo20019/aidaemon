//! Event store implementation using SQLite.
//!
//! The EventStore provides CRUD operations for events, with support for:
//! - Efficient querying by session, time window, and event type
//! - Conversation history retrieval from canonical events
//! - Consolidation tracking and pruning

use std::sync::Arc;

use chrono::{DateTime, Duration, Utc};
use sqlx::{Row, SqlitePool};
use tracing::{info, warn};

use super::conversation_turn::{FetchedRow, FetchedTurn, group_rows_into_turns};
use super::{
    DecisionPointData, DecisionType, Event, EventType, InteractionRequestedData,
    InteractionResolvedData, LlmCallData, PolicyDecisionData, ResourceRegisteredData, RunAggregate,
    TaskContractCompiledData, TaskEndData, TaskStatus, ToolCallData, ToolResultData,
};
use crate::traits::{Message, TokenUsage};
use aidaemon_tools::LexicalPaths;

#[derive(Debug, Clone)]
pub struct GeneratedResponseRef {
    pub response_id: String,
    pub task_id: String,
    pub turn_id: Option<String>,
    pub referenced_receipts: Vec<super::CompletionProofReference>,
    pub disposition: super::AssistantResponseDisposition,
    /// The model that wrote it, as recorded; `None` when not recorded.
    pub model: Option<String>,
}

#[derive(Debug, Clone)]
pub struct CapturedGeneratedResponse {
    pub content: String,
    pub response: GeneratedResponseRef,
}

#[derive(Clone)]
struct GeneratedResponseCapture {
    session_id: String,
    responses: Arc<std::sync::Mutex<Vec<CapturedGeneratedResponse>>>,
}

tokio::task_local! {
    static GENERATED_RESPONSE_CAPTURE: GeneratedResponseCapture;
}

/// Execute one ingress lifecycle with a causal response-identity collector.
/// Tokio task locals are intentionally not inherited by spawned background
/// tasks, so their later responses cannot race the channel handoff.
pub async fn capture_generated_responses<F, T>(
    session_id: &str,
    future: F,
) -> (T, Vec<CapturedGeneratedResponse>)
where
    F: std::future::Future<Output = T>,
{
    let responses = Arc::new(std::sync::Mutex::new(Vec::new()));
    let capture = GeneratedResponseCapture {
        session_id: session_id.to_string(),
        responses: Arc::clone(&responses),
    };
    let output = GENERATED_RESPONSE_CAPTURE.scope(capture, future).await;
    let captured = responses
        .lock()
        .map(|responses| responses.clone())
        .unwrap_or_default();
    (output, captured)
}

fn generated_response_from_event(event: &Event) -> Option<CapturedGeneratedResponse> {
    if event.event_type != EventType::AssistantResponse {
        return None;
    }
    let content = event.data.get("content")?.as_str()?.to_string();
    let response_id = event
        .data
        .get("message_id")?
        .as_str()
        .filter(|value| !value.trim().is_empty())?
        .to_string();
    let task_id = event
        .task_id
        .clone()
        .or_else(|| {
            event
                .data
                .get("task_id")
                .and_then(serde_json::Value::as_str)
                .map(str::to_string)
        })
        .filter(|value| !value.trim().is_empty())?;
    let turn_id = event.turn_id.clone().or_else(|| {
        event
            .data
            .get("turn_id")
            .and_then(serde_json::Value::as_str)
            .map(str::to_string)
    });
    let referenced_receipts = event
        .data
        .get("referenced_receipts")
        .cloned()
        .and_then(|value| serde_json::from_value(value).ok())
        .unwrap_or_default();
    let disposition = event
        .data
        .get("disposition")
        .cloned()
        .and_then(|value| serde_json::from_value(value).ok())
        .unwrap_or_default();
    let model = event
        .data
        .get("model")
        .and_then(serde_json::Value::as_str)
        .map(str::to_string);
    Some(CapturedGeneratedResponse {
        content,
        response: GeneratedResponseRef {
            response_id,
            task_id,
            turn_id,
            referenced_receipts,
            disposition,
            model,
        },
    })
}

/// Exact durable execution evidence that caused a runtime continuation.
///
/// Both halves are required: the call owns the requested arguments while the
/// terminal result owns the structured outcome and completion semantics. The
/// result provenance ID prevents an earlier background-transition receipt for
/// the same call from being mistaken for the eventual terminal outcome.
#[derive(Debug, Clone)]
pub struct ContinuationToolEvidence {
    pub call: ToolCallData,
    pub result: ToolResultData,
}

/// Durable reconciliation of one task's compiled invocation obligations.
/// Receipt IDs are references to proof edges; this projection evaluates the
/// referenced receipts against the actual persisted predicates before any
/// recovery path is allowed to close the task.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TaskReceiptClosure {
    pub contract_present: bool,
    pub required: usize,
    pub satisfied: usize,
    pub receipt_count: usize,
    /// Number of invocation predicates whose proposal cardinality was
    /// exceeded. A matching receipt is not enough when the request required
    /// an exact-once or bounded operation.
    pub cardinality_violations: usize,
    /// Durable effect reconciliation for contracts that require a mutation
    /// but do not bind it to one particular tool invocation.
    pub required_mutation_effects: crate::traits::ToolMutationEffects,
    pub observed_mutation_effects: crate::traits::ToolMutationEffects,
    /// Observation/evidence obligations are kept separate from invocation
    /// predicates because a successful tool transport is not itself proof of
    /// the requested subject fact.
    pub evidence_required: usize,
    pub evidence_satisfied: usize,
    pub observation_required: bool,
    pub observation_satisfied: bool,
}

impl TaskReceiptClosure {
    pub fn fulfilled(&self) -> bool {
        self.contract_present
            && self.required == self.satisfied
            && self.cardinality_violations == 0
            && self
                .observed_mutation_effects
                .satisfies(self.required_mutation_effects)
            && self.evidence_required == self.evidence_satisfied
            && (!self.observation_required || self.observation_satisfied)
    }
}

/// The event store backed by SQLite.
pub struct EventStore {
    pool: SqlitePool,
    /// How replayed run ledgers compare path targets: the execution backend's
    /// flavor and bases, fixed for this store's life.
    paths: LexicalPaths,
    /// The host's end of the projections and error grouping this store
    /// triggers but does not own.
    host: Arc<dyn EventHost>,
}

/// What the event store needs from its host. Exact-history search and memory
/// spans are projections of events that live in the host's own tables, and
/// the wrappers a host puts around error text are the host's to strip.
#[async_trait::async_trait]
pub trait EventHost: Send + Sync {
    /// Project a stored user or assistant message into exact-history search.
    async fn project_history(&self, pool: &SqlitePool, event_id: i64) -> anyhow::Result<bool>;

    /// Project a stored user message into long-term memory's span table.
    async fn project_memory_span(&self, pool: &SqlitePool, event_id: i64) -> anyhow::Result<()>;

    /// The recurrence pattern of a tool's error text.
    fn error_pattern(&self, error: &str) -> String;
}

/// A host with no projections: errors group by their own text.
pub struct NoEventHost;

#[async_trait::async_trait]
impl EventHost for NoEventHost {
    async fn project_history(&self, _pool: &SqlitePool, _event_id: i64) -> anyhow::Result<bool> {
        Ok(false)
    }

    async fn project_memory_span(&self, _pool: &SqlitePool, _event_id: i64) -> anyhow::Result<()> {
        Ok(())
    }

    fn error_pattern(&self, error: &str) -> String {
        error.trim().to_string()
    }
}

enum TaskLifecycleTransition {
    Start {
        task_id: String,
    },
    End {
        task_id: String,
        status: TaskStatus,
        outcome: crate::TaskOutcome,
    },
}

fn receipt_matches_predicate(
    result: &ToolResultData,
    predicate: &crate::traits::RequestReceiptPredicate,
) -> bool {
    let Some(receipt) = result.receipt.as_ref() else {
        return false;
    };
    let tool_matches = predicate.tool_names.is_empty()
        || predicate.tool_names.iter().any(|name| {
            name == &result.name || receipt.effective_tool_name.as_deref() == Some(name)
        });
    if !tool_matches {
        return false;
    }
    if !predicate.rejection_matches(receipt.contract_rejected) {
        return false;
    }
    if !predicate.exit_matches(receipt.receipt_kind, receipt.exit_code) {
        return false;
    }
    if !predicate.outcome_matches(
        receipt.outcome_status,
        receipt.invocation_stage,
        receipt.contract_rejected,
        receipt.receipt_kind,
        receipt.exit_code,
    ) {
        return false;
    }
    if predicate.requires_output {
        // Receipt predicates may rely only on durable authoritative
        // provenance. The result body is a display projection and cannot
        // repair a routed adapter that persisted an empty provenance record.
        let has_output = receipt.result_provenance.authoritative_chars > 0;
        if !has_output {
            return false;
        }
    }
    true
}

fn receipt_matches_tool(
    result: &ToolResultData,
    predicate: &crate::traits::RequestReceiptPredicate,
) -> bool {
    predicate.tool_names.is_empty()
        || predicate.tool_names.iter().any(|name| {
            name == &result.name
                || result
                    .receipt
                    .as_ref()
                    .and_then(|receipt| receipt.effective_tool_name.as_deref())
                    == Some(name.as_str())
        })
}

fn persisted_mutation_effects(
    value: Option<&serde_json::Value>,
) -> crate::traits::ToolMutationEffects {
    let bits = value
        .and_then(|value| {
            value
                .get("bits")
                .and_then(serde_json::Value::as_u64)
                .or_else(|| value.as_u64())
        })
        .and_then(|bits| u32::try_from(bits).ok())
        .unwrap_or_default();
    crate::traits::ToolMutationEffects::from_bits(bits)
}

fn receipt_proves_obligation(result: &ToolResultData, task_id: &str, local_id: &str) -> bool {
    let expected = format!("task:{task_id}/{local_id}");
    result.receipt.as_ref().is_some_and(|receipt| {
        receipt
            .completion_obligation_ids
            .iter()
            .any(|id| id == &expected)
    })
}

fn task_lifecycle_transition(event: &Event) -> anyhow::Result<Option<TaskLifecycleTransition>> {
    let lifecycle_task_id = |payload_task_id: String| {
        (!payload_task_id.trim().is_empty())
            .then_some(payload_task_id)
            .or_else(|| {
                event
                    .task_id
                    .as_deref()
                    .filter(|value| !value.trim().is_empty())
                    .map(|value| format!("legacy-task:{value}"))
            })
            .or_else(|| {
                event
                    .turn_id
                    .as_deref()
                    .filter(|value| !value.trim().is_empty())
                    .map(|value| format!("legacy-turn:{value}"))
            })
    };
    match event.event_type {
        EventType::TaskStart => {
            let data = event.parse_data::<super::TaskStartData>()?;
            Ok(lifecycle_task_id(data.task_id)
                .map(|task_id| TaskLifecycleTransition::Start { task_id }))
        }
        EventType::TaskEnd => {
            let data = event.parse_data::<TaskEndData>()?;
            let outcome = data.effective_outcome();
            Ok(
                lifecycle_task_id(data.task_id).map(|task_id| TaskLifecycleTransition::End {
                    task_id,
                    status: data.status,
                    outcome,
                }),
            )
        }
        _ => Ok(None),
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct TaskWindowStats {
    pub total: u64,
    pub completed: u64,
    pub failed: u64,
    pub cancelled: u64,
    #[serde(default)]
    pub interrupted: u64,
    pub stalled: u64,
    pub error_events: u64,
    pub outcome_succeeded: u64,
    pub outcome_partial: u64,
    pub outcome_failed: u64,
    pub outcome_unknown: u64,
    pub completion_rate: f64,
    pub error_rate: f64,
    pub stall_rate: f64,
    pub semantic_success_rate: f64,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ToolStats {
    pub total_calls: u64,
    pub successful: u64,
    pub failed: u64,
    pub avg_duration_ms: u64,
    /// (error pattern, count), top 3.
    pub common_errors: Vec<(String, u64)>,
}

struct AtomicMandateReceiptProjection {
    mandate_id: String,
    mandate_version: i64,
    decision_cycle_id: String,
    reserved_action_attempt: i64,
    action_digest: String,
    tool_call_id: String,
    status: &'static str,
    outcome_evidence: Option<&'static str>,
    http_status: Option<i64>,
    exit_code: Option<i32>,
    /// Set only for a strictly successful mutation whose receipt carries a
    /// canonical `[A-Za-z0-9_-]{1,64}` id.
    created_resource_id: Option<String>,
    completed_at: String,
}

/// The resource id format every store accepts: `[A-Za-z0-9_-]{1,64}`.
fn is_canonical_created_resource_id(candidate: &str) -> bool {
    !candidate.is_empty()
        && candidate.len() <= 64
        && candidate
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
}

fn mandate_projection_from_tool_result(
    result: &ToolResultData,
    completed_at: &str,
) -> anyhow::Result<Option<AtomicMandateReceiptProjection>> {
    let Some(receipt) = result.receipt.as_ref() else {
        return Ok(None);
    };
    let Some(grant) = receipt.mandate_authority.as_ref() else {
        return Ok(None);
    };
    anyhow::ensure!(
        grant.counts_toward_cycle_budget
            && grant.reserved_action_attempt > 0
            && grant.tool_call_id.as_deref() == Some(result.tool_call_id.as_str()),
        "mandate receipt carries an invalid action-bound grant"
    );
    let evidence = match receipt.outcome_evidence {
        crate::ToolOutcomeEvidenceSource::ToolReported => Some("tool_reported"),
        crate::ToolOutcomeEvidenceSource::StructuredMetadata => Some("structured_metadata"),
        crate::ToolOutcomeEvidenceSource::DurableReplay
        | crate::ToolOutcomeEvidenceSource::LegacyText => None,
    };
    let clean_transport = receipt.transport_error.is_none()
        && !receipt.timed_out
        && !receipt.background_started
        && !receipt.detached
        && !receipt.completion_notifications_enabled;
    let exit_success = receipt.exit_code.is_none_or(|code| code == 0);
    let http_success = result.name != "http_request"
        || receipt
            .http_status
            .is_some_and(|status| (200..300).contains(&status) && status != 202);
    let strict_success = receipt.schema_version == crate::ToolReceiptV1::SCHEMA_VERSION
        && receipt.outcome_status == crate::traits::ToolOutcomeStatus::Succeeded
        && evidence.is_some()
        && clean_transport
        && exit_success
        && http_success
        && receipt.semantics.mutates_state();
    let explicit_failure = receipt.schema_version == crate::ToolReceiptV1::SCHEMA_VERSION
        && receipt.outcome_status.is_failure()
        && evidence.is_some()
        && clean_transport
        && receipt.semantics.mutates_state();
    // A server that answered with a 4xx refused the request, so the call
    // changed nothing. Only a response that never arrived, or a 5xx, leaves
    // the outcome unknown.
    let http_refused = result.name == "http_request"
        && receipt.schema_version == crate::ToolReceiptV1::SCHEMA_VERSION
        && evidence.is_some()
        && clean_transport
        && receipt
            .http_status
            .is_some_and(|status| (400..500).contains(&status))
        && receipt.semantics.mutates_state();
    let status = if strict_success {
        "succeeded"
    } else if explicit_failure || http_refused {
        "failed"
    } else {
        "ambiguous"
    };
    Ok(Some(AtomicMandateReceiptProjection {
        mandate_id: grant.mandate_id.clone(),
        mandate_version: grant.mandate_version,
        decision_cycle_id: grant.decision_cycle_id.clone(),
        reserved_action_attempt: grant.reserved_action_attempt,
        action_digest: grant.action_digest.clone(),
        tool_call_id: result.tool_call_id.clone(),
        status,
        outcome_evidence: evidence,
        http_status: receipt.http_status.map(i64::from),
        exit_code: receipt.exit_code,
        created_resource_id: receipt
            .created_resource_id
            .clone()
            .filter(|id| strict_success && is_canonical_created_resource_id(id)),
        completed_at: completed_at.to_string(),
    }))
}

/// Aggregated latency + token telemetry over recent `LlmCall` events.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct LlmStats {
    pub total_calls: u64,
    pub failed_calls: u64,
    /// Estimate-only input tokens for provider calls that failed before
    /// authoritative usage was returned. This is never presented as an exact
    /// provider bill; it makes the missing-cost boundary explicit.
    #[serde(default)]
    pub failed_est_input_tokens: u64,
    pub avg_latency_ms: u64,
    pub p50_latency_ms: u64,
    pub p95_latency_ms: u64,
    pub max_latency_ms: u64,
    pub fell_back_count: u64,
    pub avg_input_tokens: u64,
    pub avg_output_tokens: u64,
}

/// Durable, non-invasive readiness projection for the configured model
/// provider. It observes completed call outcomes; it never spends tokens by
/// issuing a synthetic probe.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct ProviderReadiness {
    pub observed_calls: u64,
    pub consecutive_failures: u64,
    pub last_call_at: Option<DateTime<Utc>>,
    pub latest_failed: bool,
    pub failure_kind: Option<crate::provider::ProviderErrorKind>,
    pub provider_status: Option<u16>,
}

impl ProviderReadiness {
    /// A terminal account/configuration failure makes the provider unavailable
    /// immediately. Transient failures require repetition so one network blip
    /// does not flap service readiness.
    pub fn is_unavailable(&self) -> bool {
        self.latest_failed
            && (matches!(
                self.failure_kind,
                Some(
                    crate::provider::ProviderErrorKind::Auth
                        | crate::provider::ProviderErrorKind::Billing
                        | crate::provider::ProviderErrorKind::QuotaExhausted
                )
            ) || self.consecutive_failures >= 3)
    }
}

/// Per-task rollup of `LlmCall` telemetry. Powers the self-diagnosis LLM
/// summary (Tier 1) and the per-turn efficiency reflection signal (Tier 2).
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct TaskLlmSummary {
    pub total_calls: u64,
    pub failed_calls: u64,
    /// Estimate-only input tokens attached to failed provider calls.
    #[serde(default)]
    pub failed_est_input_tokens: u64,
    /// Most recent terminal provider error, when any call failed.
    pub last_error: Option<String>,
    /// Typed cause from the latest failed physical call. Goal recovery and
    /// diagnostics consume this field instead of parsing `last_error` prose.
    pub last_provider_error_kind: Option<crate::provider::ProviderErrorKind>,
    pub last_provider_status: Option<u16>,
    pub total_input_tokens: u64,
    pub total_output_tokens: u64,
    pub total_cached_input_tokens: u64,
    pub cached_input_token_samples: u64,
    pub total_cache_creation_input_tokens: u64,
    pub cache_creation_input_token_samples: u64,
    /// Sum of estimated input tokens over calls that carried an estimate.
    pub total_est_input_tokens: u64,
    /// Sum of actual input tokens over calls that carried an estimate
    /// (paired denominator for drift, so the comparison is apples-to-apples).
    pub actual_input_tokens_with_est: u64,
    /// Number of calls that carried an input-token estimate.
    pub est_samples: u64,
    pub avg_latency_ms: u64,
    pub p50_latency_ms: u64,
    pub p95_latency_ms: u64,
    pub max_latency_ms: u64,
    /// Iteration (1-based) of the slowest call in the task.
    pub max_latency_iteration: u32,
    pub fell_back_count: u64,
    /// Sum of provider attempts across calls (attempts > calls ⇒ retries).
    pub total_attempts: u64,
    /// Model that produced the final call (helps distinguish model vs logic).
    pub final_model: Option<String>,
}

impl TaskLlmSummary {
    /// Signed est-vs-actual input-token drift over calls that had an estimate.
    /// Positive ⇒ estimate ran high (over-counted); negative ⇒ under-counted.
    pub fn est_input_drift(&self) -> i64 {
        self.total_est_input_tokens as i64 - self.actual_input_tokens_with_est as i64
    }

    /// Whether this turn looks notably inefficient and worth flagging.
    /// Tuned to be quiet on healthy turns: fires on terminal provider failure,
    /// retries/fallback, heavy iteration loops, or large est-vs-actual token drift.
    pub fn is_inefficient(&self) -> bool {
        let retried = self.total_attempts > self.total_calls;
        let looped = self.total_calls >= 8;
        let drift_ratio = if self.actual_input_tokens_with_est > 0 {
            (self.est_input_drift().unsigned_abs() as f64)
                / (self.actual_input_tokens_with_est as f64)
        } else {
            0.0
        };
        let big_drift = self.est_samples > 0 && drift_ratio >= 0.30;
        self.failed_calls > 0 || self.fell_back_count > 0 || retried || looped || big_drift
    }
}

impl Default for TaskWindowStats {
    fn default() -> Self {
        Self {
            total: 0,
            completed: 0,
            failed: 0,
            cancelled: 0,
            interrupted: 0,
            stalled: 0,
            error_events: 0,
            outcome_succeeded: 0,
            outcome_partial: 0,
            outcome_failed: 0,
            outcome_unknown: 0,
            completion_rate: 1.0,
            error_rate: 0.0,
            stall_rate: 0.0,
            semantic_success_rate: 1.0,
        }
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PolicyGraduationReport {
    pub window_days: u32,
    pub observed_days: f64,
    pub total_decisions: u64,
    pub diverged_decisions: u64,
    pub divergence_rate: f64,
    pub current: TaskWindowStats,
    pub previous: TaskWindowStats,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SessionWriteDrift {
    pub session_id: String,
    pub message_rows: u64,
    pub event_rows: u64,
    pub delta: i64,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct WriteConsistencyReport {
    pub generated_at: String,
    pub conversation_event_rows: u64,
    pub missing_message_id_events: u64,
    pub global_delta: i64,
    pub session_mismatch_count: u64,
    pub stale_task_starts: u64,
    pub top_session_drifts: Vec<SessionWriteDrift>,
}

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct WriteConsistencyThresholds {
    pub max_abs_global_delta: u64,
    pub max_session_mismatch_count: u64,
    pub max_stale_task_starts: u64,
    pub max_missing_message_id_events: u64,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct WriteConsistencyGateStatus {
    pub passed: bool,
    pub reasons: Vec<String>,
    pub thresholds: WriteConsistencyThresholds,
}

impl PolicyGraduationReport {
    pub fn gate_passes(&self, max_divergence: f64) -> bool {
        if self.observed_days < self.window_days as f64 {
            return false;
        }
        if self.total_decisions == 0 {
            return false;
        }
        if self.divergence_rate >= max_divergence {
            return false;
        }
        // No-regression gate:
        // completion must not decrease; error/stall must not increase.
        let completion_ok = self.current.completion_rate >= self.previous.completion_rate;
        let error_ok = self.current.error_rate <= self.previous.error_rate;
        let stall_ok = self.current.stall_rate <= self.previous.stall_rate;
        completion_ok && error_ok && stall_ok
    }
}

impl Default for WriteConsistencyThresholds {
    fn default() -> Self {
        Self {
            // Canonical event-path defaults.
            max_abs_global_delta: 3,
            max_session_mismatch_count: 0,
            max_stale_task_starts: 0,
            max_missing_message_id_events: 0,
        }
    }
}

impl WriteConsistencyReport {
    pub fn evaluate_gate(&self) -> WriteConsistencyGateStatus {
        self.evaluate_gate_with(WriteConsistencyThresholds::default())
    }

    pub fn evaluate_gate_with(
        &self,
        thresholds: WriteConsistencyThresholds,
    ) -> WriteConsistencyGateStatus {
        let mut reasons = Vec::new();

        let abs_global_delta = self.global_delta.unsigned_abs();
        if abs_global_delta > thresholds.max_abs_global_delta {
            reasons.push(format!(
                "global delta {} exceeds threshold {}",
                abs_global_delta, thresholds.max_abs_global_delta
            ));
        }
        if self.session_mismatch_count > thresholds.max_session_mismatch_count {
            reasons.push(format!(
                "session mismatch count {} exceeds threshold {}",
                self.session_mismatch_count, thresholds.max_session_mismatch_count
            ));
        }

        if self.stale_task_starts > thresholds.max_stale_task_starts {
            reasons.push(format!(
                "stale task starts {} exceeds threshold {}",
                self.stale_task_starts, thresholds.max_stale_task_starts
            ));
        }

        if self.missing_message_id_events > thresholds.max_missing_message_id_events {
            reasons.push(format!(
                "events missing message_id {} exceeds threshold {}",
                self.missing_message_id_events, thresholds.max_missing_message_id_events
            ));
        }

        WriteConsistencyGateStatus {
            passed: reasons.is_empty(),
            reasons,
            thresholds,
        }
    }
}

impl EventStore {
    pub async fn event_watermark(&self) -> anyhow::Result<i64> {
        Ok(
            sqlx::query_scalar("SELECT COALESCE(MAX(id), 0) FROM events")
                .fetch_one(&self.pool)
                .await?,
        )
    }

    pub async fn session_context_boundary(&self, session_id: &str) -> anyhow::Result<Option<i64>> {
        Ok(sqlx::query_scalar(
            "SELECT cleared_after_id FROM session_context_boundaries WHERE session_id = ?",
        )
        .bind(session_id)
        .fetch_optional(&self.pool)
        .await?)
    }

    /// Turn identities whose compiled task policy excludes them from every
    /// automatic memory pipeline. Canonical history queries intentionally do
    /// not use this filter; memory consumers opt in explicitly.
    pub async fn memory_suppressed_turn_ids(
        &self,
        session_id: &str,
    ) -> anyhow::Result<std::collections::HashSet<String>> {
        Ok(sqlx::query_scalar(
            "SELECT DISTINCT turn_id FROM events
             WHERE session_id = ? AND event_type = 'memory_policy_compiled'
               AND turn_id IS NOT NULL
               AND json_extract(data, '$.access') = 'suppressed'",
        )
        .bind(session_id)
        .fetch_all(&self.pool)
        .await?
        .into_iter()
        .collect())
    }

    /// Return the exact generated-response identity for a completed agent
    /// handoff. The immutable pre-dispatch watermark bounds the candidate set;
    /// the returned content selects the response inside that set. A later
    /// internal response may legitimately be persisted before the transport
    /// regains control, so assuming the newest row is the returned row can turn
    /// a successful task into a user-visible dispatch diagnostic.
    pub async fn generated_response_after(
        &self,
        session_id: &str,
        event_watermark: i64,
        content: &str,
    ) -> anyhow::Result<Option<GeneratedResponseRef>> {
        let row = sqlx::query(
            "SELECT id, task_id, turn_id, data
             FROM events
             WHERE session_id = ? AND id > ? AND event_type = 'assistant_response'
               AND json_type(data, '$.message_id') = 'text'
               AND json_extract(data, '$.content') = ?
             ORDER BY id DESC LIMIT 1",
        )
        .bind(session_id)
        .bind(event_watermark)
        .bind(content)
        .fetch_optional(&self.pool)
        .await?;
        let Some(row) = row else {
            return Ok(None);
        };
        let raw: String = row.get("data");
        let data: serde_json::Value = serde_json::from_str(&raw)?;
        let response_id = data
            .get("message_id")
            .and_then(serde_json::Value::as_str)
            .filter(|value| !value.trim().is_empty())
            .ok_or_else(|| anyhow::anyhow!("assistant response is missing message_id"))?
            .to_string();
        let task_id = row
            .try_get::<Option<String>, _>("task_id")?
            .or_else(|| {
                data.get("task_id")
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_string)
            })
            .ok_or_else(|| anyhow::anyhow!("assistant response is missing task_id"))?;
        let referenced_receipts = data
            .get("referenced_receipts")
            .cloned()
            .and_then(|value| serde_json::from_value(value).ok())
            .unwrap_or_default();
        let disposition = data
            .get("disposition")
            .cloned()
            .and_then(|value| serde_json::from_value(value).ok())
            .unwrap_or_default();
        let model = data
            .get("model")
            .and_then(serde_json::Value::as_str)
            .map(str::to_string);
        Ok(Some(GeneratedResponseRef {
            response_id,
            task_id,
            turn_id: row.try_get("turn_id")?,
            referenced_receipts,
            disposition,
            model,
        }))
    }

    /// All durable structured receipts recorded under one exact task. The
    /// response and TaskEnd proof graphs both use this projection so audit
    /// cannot drift between two independent correlation rules.
    pub async fn task_completion_proof_references(
        &self,
        task_id: &str,
    ) -> anyhow::Result<Vec<super::CompletionProofReference>> {
        let rows = sqlx::query(
            "SELECT json_extract(data, '$.tool_call_id') AS receipt_id,
                    json_extract(data, '$.receipt.result_provenance.result_id') AS result_id,
                    json_extract(data, '$.receipt.completion_obligation_ids') AS obligation_ids
             FROM events
             WHERE event_type = 'tool_result' AND task_id = ?
               AND json_extract(data, '$.receipt.schema_version') IS NOT NULL
               AND (
                    json_array_length(
                        COALESCE(json_extract(data, '$.receipt.completion_obligation_ids'), '[]')
                    ) > 0
                    -- A typed pre-dispatch policy denial is a terminal
                    -- observation of the request's authority boundary; the
                    -- reply that narrates it is proven by that receipt even
                    -- when no compiled obligation credited it.
                    OR (
                        json_extract(data, '$.receipt.invocation_stage') = 'rejected_before_dispatch'
                        AND json_extract(data, '$.receipt.access_denial') IS NOT NULL
                    )
               )
             ORDER BY id ASC",
        )
        .bind(task_id)
        .fetch_all(&self.pool)
        .await?;
        let mut seen = std::collections::HashSet::new();
        let mut references = rows
            .into_iter()
            .filter_map(|row| {
                let receipt_id = row.try_get::<String, _>("receipt_id").ok()?;
                seen.insert(receipt_id.clone())
                    .then(|| super::CompletionProofReference {
                        receipt_id,
                        result_id: row.try_get("result_id").ok().flatten(),
                        obligation_ids: row
                            .try_get::<Option<String>, _>("obligation_ids")
                            .ok()
                            .flatten()
                            .and_then(|raw| serde_json::from_str(&raw).ok())
                            .unwrap_or_default(),
                    })
            })
            .collect::<Vec<_>>();

        // A continuation adopts a receipt; it does not copy or re-author it.
        // Resolve the exact typed parent edge and include that canonical
        // receipt in the same projection used by AssistantResponse and TaskEnd.
        let linked_rows = sqlx::query(
            "SELECT session_id, data
             FROM events
             WHERE event_type = 'background_continuation_linked' AND task_id = ?
             ORDER BY id ASC",
        )
        .bind(task_id)
        .fetch_all(&self.pool)
        .await?;
        for row in linked_rows {
            let session_id: String = row.get("session_id");
            let raw: String = row.get("data");
            let Ok(link) = serde_json::from_str::<super::BackgroundContinuationLinkedData>(&raw)
            else {
                continue;
            };
            let Some(parent_result_id) = link.parent_result_id.as_deref() else {
                continue;
            };
            let Some(evidence) = self
                .continuation_tool_evidence(
                    &session_id,
                    &link.parent_task_id,
                    &link.parent_tool_call_id,
                    parent_result_id,
                )
                .await?
            else {
                continue;
            };
            let Some(receipt) = evidence.result.receipt else {
                continue;
            };
            if receipt.schema_version != super::ToolReceiptV1::SCHEMA_VERSION
                || receipt.completion_obligation_ids.is_empty()
                || !seen.insert(link.parent_tool_call_id.clone())
            {
                continue;
            }
            references.push(super::CompletionProofReference {
                receipt_id: link.parent_tool_call_id,
                result_id: receipt.result_provenance.result_id,
                obligation_ids: receipt.completion_obligation_ids,
            });
        }
        Ok(references)
    }

    /// Load the exact parent receipt named by an internal continuation edge.
    ///
    /// Correlation is intentionally structural and fail-closed: session,
    /// parent task, tool-call ID, and result-provenance ID must all agree.
    pub async fn continuation_tool_evidence(
        &self,
        session_id: &str,
        parent_task_id: &str,
        parent_tool_call_id: &str,
        parent_result_id: &str,
    ) -> anyhow::Result<Option<ContinuationToolEvidence>> {
        let row = sqlx::query(
            r#"
            SELECT call_event.data AS call_data, result_event.data AS result_data
            FROM events AS result_event
            JOIN events AS call_event
              ON call_event.session_id = result_event.session_id
             AND call_event.task_id = result_event.task_id
             AND call_event.event_type = 'tool_call'
             AND json_extract(call_event.data, '$.tool_call_id') =
                 json_extract(result_event.data, '$.tool_call_id')
            WHERE result_event.session_id = ?
              AND result_event.task_id = ?
              AND result_event.event_type = 'tool_result'
              AND json_extract(result_event.data, '$.tool_call_id') = ?
              AND json_extract(
                    result_event.data,
                    '$.receipt.result_provenance.result_id'
                  ) = ?
            ORDER BY result_event.id DESC, call_event.id DESC
            LIMIT 1
            "#,
        )
        .bind(session_id)
        .bind(parent_task_id)
        .bind(parent_tool_call_id)
        .bind(parent_result_id)
        .fetch_optional(&self.pool)
        .await?;
        let Some(row) = row else {
            return Ok(None);
        };
        let call: ToolCallData = serde_json::from_str(&row.get::<String, _>("call_data"))?;
        let result: ToolResultData = serde_json::from_str(&row.get::<String, _>("result_data"))?;
        anyhow::ensure!(
            call.task_id.as_deref() == Some(parent_task_id)
                && result.task_id.as_deref() == Some(parent_task_id)
                && call.tool_call_id == parent_tool_call_id
                && result.tool_call_id == parent_tool_call_id,
            "continuation receipt correlation changed after query"
        );
        Ok(Some(ContinuationToolEvidence { call, result }))
    }

    /// Return the proof obligations attached to the task-local receipt that
    /// moved a process into the background. The terminal completion adapter
    /// uses this to preserve the original proof edge on the later terminal
    /// receipt instead of reconstructing obligations from mutable session
    /// state or notification prose.
    pub async fn tool_completion_obligation_ids(
        &self,
        session_id: &str,
        task_id: &str,
        tool_call_id: &str,
    ) -> anyhow::Result<Vec<String>> {
        let raw = sqlx::query_scalar::<_, String>(
            "SELECT CASE
                        WHEN json_array_length(COALESCE(
                            json_extract(data, '$.receipt.continuation_obligation_ids'), '[]')) > 0
                        THEN json_extract(data, '$.receipt.continuation_obligation_ids')
                        ELSE json_extract(data, '$.receipt.completion_obligation_ids')
                    END
             FROM events
             WHERE session_id = ? AND task_id = ? AND event_type = 'tool_result'
               AND json_extract(data, '$.tool_call_id') = ?
               AND (
                    json_array_length(COALESCE(
                        json_extract(data, '$.receipt.continuation_obligation_ids'), '[]')) > 0
                    OR json_array_length(COALESCE(
                        json_extract(data, '$.receipt.completion_obligation_ids'), '[]')) > 0
               )
             ORDER BY id DESC LIMIT 1",
        )
        .bind(session_id)
        .bind(task_id)
        .bind(tool_call_id)
        .fetch_optional(&self.pool)
        .await?;
        Ok(raw
            .and_then(|value| serde_json::from_str(&value).ok())
            .unwrap_or_default())
    }

    pub async fn task_response_message_ids(&self, task_id: &str) -> anyhow::Result<Vec<String>> {
        Ok(sqlx::query_scalar(
            "SELECT json_extract(data, '$.message_id')
             FROM events
             WHERE event_type = 'assistant_response' AND task_id = ?
               AND json_type(data, '$.message_id') = 'text'
             ORDER BY id ASC",
        )
        .bind(task_id)
        .fetch_all(&self.pool)
        .await?)
    }

    /// Create a new EventStore with the given database pool.
    /// This also runs migrations to create/update the events table.
    #[cfg(test)]
    pub async fn new(pool: SqlitePool) -> anyhow::Result<Self> {
        Self::on_paths(pool, LexicalPaths::daemon_host(), Arc::new(NoEventHost)).await
    }

    /// Open the store for a daemon whose execution backend has these paths.
    pub async fn on_paths(
        pool: SqlitePool,
        paths: LexicalPaths,
        host: Arc<dyn EventHost>,
    ) -> anyhow::Result<Self> {
        let store = Self { pool, paths, host };
        store.migrate().await?;
        Ok(store)
    }

    /// Get the underlying database pool (for sharing with other components)
    pub fn pool(&self) -> SqlitePool {
        self.pool.clone()
    }

    /// Run database migrations for the events table
    async fn migrate(&self) -> anyhow::Result<()> {
        crate::schema::migrate_events(&self.pool).await
    }

    // =========================================================================
    // Write Operations
    // =========================================================================

    /// Append a new event to the store. Returns the assigned event ID.
    pub async fn append(&self, event: Event) -> anyhow::Result<i64> {
        let generated_response = generated_response_from_event(&event);
        let lifecycle_transition = task_lifecycle_transition(&event)?;
        let data_json = serde_json::to_string(&event.data)?;
        let event_type_str = event.event_type.as_str();
        let created_at_str = event.created_at.to_rfc3339();

        let mandate_projection = if event.event_type == EventType::ToolResult {
            match serde_json::from_value::<ToolResultData>(event.data.clone()) {
                Ok(result) => mandate_projection_from_tool_result(&result, &created_at_str)?,
                Err(_) => None,
            }
        } else {
            None
        };

        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;

        let result = sqlx::query(
            r#"
            INSERT INTO events (session_id, event_type, data, created_at, task_id, tool_name, turn_id)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            "#,
        )
        .bind(&event.session_id)
        .bind(event_type_str)
        .bind(&data_json)
        .bind(&created_at_str)
        .bind(&event.task_id)
        .bind(&event.tool_name)
        .bind(&event.turn_id)
        .execute(&mut *tx)
        .await?;

        let event_id = result.last_insert_rowid();
        if let Some(transition) = lifecycle_transition {
            match transition {
                TaskLifecycleTransition::Start { task_id } => {
                    let projected = sqlx::query(
                        "INSERT INTO task_lifecycle (
                             session_id, task_id, state, version, start_event_id, started_at
                         ) VALUES (?, ?, 'running', 1, ?, ?)
                         ON CONFLICT(session_id, task_id) DO NOTHING",
                    )
                    .bind(&event.session_id)
                    .bind(&task_id)
                    .bind(event_id)
                    .bind(&created_at_str)
                    .execute(&mut *tx)
                    .await?;
                    if projected.rows_affected() == 0 {
                        let existing_id = sqlx::query_scalar::<_, Option<i64>>(
                            "SELECT COALESCE(start_event_id, terminal_event_id)
                             FROM task_lifecycle WHERE session_id = ? AND task_id = ?",
                        )
                        .bind(&event.session_id)
                        .bind(&task_id)
                        .fetch_one(&mut *tx)
                        .await?
                        .unwrap_or(event_id);
                        tx.rollback().await?;
                        return Ok(existing_id);
                    }
                }
                TaskLifecycleTransition::End {
                    task_id,
                    status,
                    outcome,
                } => {
                    let projected = sqlx::query(
                        "UPDATE task_lifecycle
                         SET state = 'terminal', status = ?, outcome = ?,
                             version = version + 1, terminal_event_id = ?, ended_at = ?
                         WHERE session_id = ? AND task_id = ?
                           AND state = 'running' AND terminal_event_id IS NULL",
                    )
                    .bind(status.as_str())
                    .bind(outcome.as_str())
                    .bind(event_id)
                    .bind(&created_at_str)
                    .bind(&event.session_id)
                    .bind(&task_id)
                    .execute(&mut *tx)
                    .await?;
                    if projected.rows_affected() == 0 {
                        let inserted = sqlx::query(
                            "INSERT INTO task_lifecycle (
                                 session_id, task_id, state, status, outcome, version,
                                 terminal_event_id, ended_at
                             ) VALUES (?, ?, 'terminal', ?, ?, 1, ?, ?)
                             ON CONFLICT(session_id, task_id) DO NOTHING",
                        )
                        .bind(&event.session_id)
                        .bind(&task_id)
                        .bind(status.as_str())
                        .bind(outcome.as_str())
                        .bind(event_id)
                        .bind(&created_at_str)
                        .execute(&mut *tx)
                        .await?;
                        if inserted.rows_affected() == 0 {
                            let existing_id = sqlx::query_scalar::<_, Option<i64>>(
                                "SELECT terminal_event_id FROM task_lifecycle
                                 WHERE session_id = ? AND task_id = ?",
                            )
                            .bind(&event.session_id)
                            .bind(&task_id)
                            .fetch_one(&mut *tx)
                            .await?
                            .unwrap_or(event_id);
                            tx.rollback().await?;
                            return Ok(existing_id);
                        }
                    }
                }
            }
        }
        if let Some(projection) = mandate_projection {
            let updated = sqlx::query(
                "UPDATE mandate_mutation_attempts
                 SET status = ?, outcome_evidence = ?, http_status = ?, exit_code = ?,
                     external_resource_id = ?, completed_at = ?
                 WHERE mandate_id = ? AND mandate_version = ?
                   AND decision_cycle_id = ? AND reserved_action_attempt = ?
                   AND action_digest = ? AND tool_call_id = ?
                   AND status = 'reserved' AND dispatch_claimed_at IS NOT NULL",
            )
            .bind(projection.status)
            .bind(projection.outcome_evidence)
            .bind(projection.http_status)
            .bind(projection.exit_code)
            .bind(projection.created_resource_id.as_deref())
            .bind(&projection.completed_at)
            .bind(&projection.mandate_id)
            .bind(projection.mandate_version)
            .bind(&projection.decision_cycle_id)
            .bind(projection.reserved_action_attempt)
            .bind(&projection.action_digest)
            .bind(&projection.tool_call_id)
            .execute(&mut *tx)
            .await?;
            anyhow::ensure!(
                updated.rows_affected() == 1,
                "mandate mutation receipt did not match its claimed reservation"
            );
        }
        tx.commit().await?;
        if matches!(event_type_str, "user_message" | "assistant_response")
            && let Err(error) = self.host.project_history(&self.pool, event_id).await
        {
            // Never couple the canonical append transaction to FTS health.
            tracing::debug!(%error, event_id, "Deferred exact-history projection");
        }
        if let Some(generated_response) = generated_response {
            let _ = GENERATED_RESPONSE_CAPTURE.try_with(|capture| {
                if capture.session_id == event.session_id
                    && let Ok(mut responses) = capture.responses.lock()
                {
                    responses.push(generated_response);
                }
            });
        }
        Ok(event_id)
    }

    /// Atomically decide and persist one tool-call proposal against the task's
    /// durable event history. A rejected proposal is still appended for audit
    /// and correlation with its typed pre-dispatch result; the returned
    /// admission is the only dispatch authority.
    pub async fn admit_and_append_tool_call(
        &self,
        mut event: Event,
        claim: &crate::TaskKernelOperationClaim,
    ) -> anyhow::Result<(i64, crate::TaskKernelAdmission)> {
        anyhow::ensure!(
            event.event_type == EventType::ToolCall,
            "expected tool_call event"
        );
        let task_id = event
            .task_id
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("kernel tool claim requires task identity"))?
            .to_string();
        let persisted_claim: ToolCallData = serde_json::from_value(event.data.clone())?;
        anyhow::ensure!(
            persisted_claim.tool_call_id == claim.operation_id
                && persisted_claim.name == claim.tool_name
                && persisted_claim.stable_operation_key.as_deref()
                    == Some(claim.stable_operation_key.as_str())
                && persisted_claim.obligation_ids == claim.obligation_ids
                && persisted_claim.max_operation_attempts == Some(claim.max_attempts.max(1))
                && persisted_claim.max_operation_invocations == Some(claim.max_invocations.max(1))
                && persisted_claim.idempotency_key == claim.idempotency_key
                && persisted_claim.operation_lineage == claim.operation_lineage,
            "persisted tool claim does not match kernel admission input"
        );

        // This transaction reads the task's event stream before writing the
        // claim. Under WAL, a deferred BEGIN that reads first is aborted with
        // SQLITE_BUSY — bypassing busy_timeout — when any writer commits
        // between the read and the write, which turned routine telemetry
        // contention into fatal "database is locked" tool failures. Take the
        // write lock up front so the read+admission+insert serializes behind
        // competing writers instead of losing its snapshot.
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        let rows = sqlx::query(
            r#"
            SELECT id, session_id, event_type, data, created_at, consolidated_at, task_id, tool_name, turn_id
            FROM events
            WHERE session_id = ? AND task_id = ?
            ORDER BY id ASC
            "#,
        )
        .bind(&event.session_id)
        .bind(&task_id)
        .fetch_all(&mut *tx)
        .await?;
        let aggregate = RunAggregate::replay_on_paths(
            &task_id,
            &self.rows_to_events(rows)?,
            self.paths.clone(),
        );
        let effective_claim = aggregate.effective_operation_claim(claim);
        let admission = aggregate.admit_operation(&effective_claim);

        // Persist the kernel's effective binding, not the producer's static
        // compatibility set. This makes replay and live admission share the
        // same authoritative ownership after sibling obligations close.
        let mut effective_call = persisted_claim;
        effective_call.obligation_ids = effective_claim.obligation_ids;
        effective_call.max_operation_attempts = Some(effective_claim.max_attempts);
        effective_call.max_operation_invocations = Some(effective_claim.max_invocations);
        event.data = serde_json::to_value(effective_call)?;

        let data_json = serde_json::to_string(&event.data)?;
        let result = sqlx::query(
            r#"
            INSERT INTO events (session_id, event_type, data, created_at, task_id, tool_name, turn_id)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            "#,
        )
        .bind(&event.session_id)
        .bind(event.event_type.as_str())
        .bind(data_json)
        .bind(event.created_at.to_rfc3339())
        .bind(&event.task_id)
        .bind(&event.tool_name)
        .bind(&event.turn_id)
        .execute(&mut *tx)
        .await?;
        let event_id = result.last_insert_rowid();
        tx.commit().await?;
        Ok((event_id, admission))
    }

    /// Project the canonical user-message event for a task only after the
    /// memory pipeline has persisted at least one durable fact from that turn.
    /// Task identity is the selection boundary; prose similarity never chooses
    /// which raw control turn enters the memory graph.
    pub async fn project_selected_user_message_memory_span_for_task(
        &self,
        task_id: &str,
    ) -> anyhow::Result<Option<i64>> {
        let event_id = sqlx::query_scalar::<_, i64>(
            "SELECT id FROM events
             WHERE task_id = ? AND event_type = 'user_message'
             ORDER BY id DESC LIMIT 1",
        )
        .bind(task_id)
        .fetch_optional(&self.pool)
        .await?;
        let Some(event_id) = event_id else {
            return Ok(None);
        };
        self.host.project_memory_span(&self.pool, event_id).await?;
        let projected = sqlx::query_scalar::<_, i64>(
            "SELECT COUNT(*) FROM memory_spans WHERE source_event_id = ? AND deleted_at IS NULL",
        )
        .bind(event_id)
        .fetch_one(&self.pool)
        .await?
            > 0;
        Ok(projected.then_some(event_id))
    }

    /// Atomically append the canonical model-call event and its aggregate
    /// token-usage projection. Keeping both writes on this store's shared
    /// SQLite transaction prevents token-only and event-only telemetry rows.
    pub async fn append_llm_call_with_token_usage(
        &self,
        event: Event,
        usage: Option<&TokenUsage>,
        call_id: &str,
    ) -> anyhow::Result<i64> {
        anyhow::ensure!(
            event.event_type == EventType::LlmCall,
            "atomic model telemetry append requires an llm_call event"
        );
        anyhow::ensure!(!call_id.trim().is_empty(), "model call_id is required");

        let data_json = serde_json::to_string(&event.data)?;
        let created_at_str = event.created_at.to_rfc3339();
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        let result = sqlx::query(
            r#"
            INSERT INTO events (session_id, event_type, data, created_at, task_id, tool_name, turn_id)
            VALUES (?, 'llm_call', ?, ?, ?, ?, ?)
            "#,
        )
        .bind(&event.session_id)
        .bind(&data_json)
        .bind(&created_at_str)
        .bind(&event.task_id)
        .bind(&event.tool_name)
        .bind(&event.turn_id)
        .execute(&mut *tx)
        .await?;

        if let Some(usage) = usage {
            sqlx::query(
                "INSERT INTO token_usage (
                    session_id, model, input_tokens, output_tokens,
                    cached_input_tokens, cache_creation_input_tokens, call_id, created_at
                 ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            )
            .bind(&event.session_id)
            .bind(&usage.model)
            .bind(i64::from(usage.input_tokens))
            .bind(i64::from(usage.output_tokens))
            .bind(usage.cached_input_tokens.map(i64::from))
            .bind(usage.cache_creation_input_tokens.map(i64::from))
            .bind(call_id)
            .bind(&created_at_str)
            .execute(&mut *tx)
            .await?;
        }

        tx.commit().await?;
        Ok(result.last_insert_rowid())
    }

    /// Mark events as consolidated
    pub async fn mark_consolidated(&self, event_ids: &[i64]) -> anyhow::Result<()> {
        if event_ids.is_empty() {
            return Ok(());
        }

        let now = Utc::now().to_rfc3339();
        let placeholders: Vec<String> = event_ids.iter().map(|_| "?".to_string()).collect();
        let query = format!(
            "UPDATE events SET consolidated_at = ? WHERE id IN ({})",
            placeholders.join(",")
        );

        let mut q = sqlx::query(sqlx::AssertSqlSafe(&*query)).bind(&now);
        for id in event_ids {
            q = q.bind(id);
        }
        q.execute(&self.pool).await?;

        Ok(())
    }

    // =========================================================================
    // Read Operations - General Queries
    // =========================================================================

    /// Query events for a session within a time window
    pub async fn query_events(
        &self,
        session_id: &str,
        since: DateTime<Utc>,
    ) -> anyhow::Result<Vec<Event>> {
        let since_str = since.to_rfc3339();

        let rows = sqlx::query(
            r#"
            SELECT id, session_id, event_type, data, created_at, consolidated_at, task_id, tool_name, turn_id
            FROM events
            WHERE session_id = ? AND created_at >= ?
            ORDER BY created_at ASC
            "#,
        )
        .bind(session_id)
        .bind(&since_str)
        .fetch_all(&self.pool)
        .await?;

        self.rows_to_events(rows)
    }

    /// Query events eligible for implicit conversation context. Unlike audit,
    /// memory, and explicit history queries, this respects the durable task
    /// boundary and excludes delayed events whose turn originated before it.
    pub async fn query_context_events(
        &self,
        session_id: &str,
        since: DateTime<Utc>,
    ) -> anyhow::Result<Vec<Event>> {
        let since_str = since.to_rfc3339();
        let rows = sqlx::query(
            r#"
            SELECT id, session_id, event_type, data, created_at, consolidated_at, task_id, tool_name, turn_id
            FROM events
            WHERE session_id = ?1
              AND created_at >= ?2
              AND id > COALESCE(
                (SELECT cleared_after_id FROM session_context_boundaries WHERE session_id = ?1),
                0)
              AND (
                turn_id IS NULL
                OR (SELECT MIN(origin.id)
                    FROM events origin
                    WHERE origin.session_id = ?1
                      AND origin.turn_id = events.turn_id) > COALESCE(
                    (SELECT cleared_after_id FROM session_context_boundaries WHERE session_id = ?1),
                    0)
              )
            ORDER BY created_at ASC
            "#,
        )
        .bind(session_id)
        .bind(&since_str)
        .fetch_all(&self.pool)
        .await?;

        self.rows_to_events(rows)
    }

    /// Query events by type for a session
    pub async fn query_events_by_types(
        &self,
        session_id: &str,
        types: &[EventType],
        limit: usize,
    ) -> anyhow::Result<Vec<Event>> {
        if types.is_empty() {
            return Ok(vec![]);
        }

        let type_strs: Vec<&str> = types.iter().map(|t| t.as_str()).collect();
        let placeholders: Vec<String> = types.iter().map(|_| "?".to_string()).collect();

        let query = format!(
            r#"
            SELECT id, session_id, event_type, data, created_at, consolidated_at, task_id, tool_name, turn_id
            FROM events
            WHERE session_id = ? AND event_type IN ({})
            ORDER BY created_at DESC
            LIMIT ?
            "#,
            placeholders.join(",")
        );

        let mut q = sqlx::query(sqlx::AssertSqlSafe(&*query)).bind(session_id);
        for type_str in type_strs {
            q = q.bind(type_str);
        }
        q = q.bind(limit as i64);

        let rows = q.fetch_all(&self.pool).await?;
        self.rows_to_events(rows)
    }

    /// Query recent events for a session (all types), in canonical append order.
    pub async fn query_recent_events(
        &self,
        session_id: &str,
        limit: usize,
    ) -> anyhow::Result<Vec<Event>> {
        let rows = sqlx::query(
            r#"
            SELECT id, session_id, event_type, data, created_at, consolidated_at, task_id, tool_name, turn_id
            FROM events
            WHERE session_id = ?
            ORDER BY id DESC
            LIMIT ?
            "#,
        )
        .bind(session_id)
        .bind(limit as i64)
        .fetch_all(&self.pool)
        .await?;

        // Reverse to get chronological order
        let mut events = self.rows_to_events(rows)?;
        events.reverse();
        Ok(events)
    }

    /// Reconstruct approvals that have a durable request but no later durable
    /// resolution. The projection deliberately reads the full interaction
    /// lifecycle for the session: silently dropping an old unresolved request
    /// because of an arbitrary recency limit would be unsafe.
    pub async fn get_pending_interactions(
        &self,
        session_id: &str,
    ) -> anyhow::Result<Vec<InteractionRequestedData>> {
        let rows = sqlx::query(
            r#"
            SELECT id, session_id, event_type, data, created_at, consolidated_at, task_id, tool_name, turn_id
            FROM events
            WHERE session_id = ?
              AND event_type IN ('interaction_requested', 'interaction_resolved')
            ORDER BY id ASC
            "#,
        )
        .bind(session_id)
        .fetch_all(&self.pool)
        .await?;
        let events = self.rows_to_events(rows)?;
        let mut pending =
            std::collections::HashMap::<String, (i64, InteractionRequestedData)>::new();
        for event in events {
            match event.event_type {
                EventType::InteractionRequested => {
                    if let Ok(data) = event.parse_data::<InteractionRequestedData>() {
                        pending.insert(data.interaction_id.clone(), (event.id, data));
                    }
                }
                EventType::InteractionResolved => {
                    if let Ok(data) = event.parse_data::<InteractionResolvedData>() {
                        pending.remove(&data.interaction_id);
                    }
                }
                _ => {}
            }
        }
        let mut pending = pending.into_values().collect::<Vec<_>>();
        pending.sort_by_key(|(event_id, _)| *event_id);
        Ok(pending.into_iter().map(|(_, data)| data).collect())
    }

    /// Query events for a specific task
    pub async fn query_task_events(&self, task_id: &str) -> anyhow::Result<Vec<Event>> {
        let rows = sqlx::query(
            r#"
            SELECT id, session_id, event_type, data, created_at, consolidated_at, task_id, tool_name, turn_id
            FROM events
            WHERE task_id = ?
            ORDER BY id ASC
            "#,
        )
        .bind(task_id)
        .fetch_all(&self.pool)
        .await?;

        self.rows_to_events(rows)
    }

    /// Query events for a specific task scoped to a session.
    pub async fn query_task_events_for_session(
        &self,
        session_id: &str,
        task_id: &str,
    ) -> anyhow::Result<Vec<Event>> {
        let rows = sqlx::query(
            r#"
            SELECT id, session_id, event_type, data, created_at, consolidated_at, task_id, tool_name, turn_id
            FROM events
            WHERE session_id = ? AND task_id = ?
            ORDER BY id ASC
            "#,
        )
        .bind(session_id)
        .bind(task_id)
        .fetch_all(&self.pool)
        .await?;

        self.rows_to_events(rows)
    }

    /// The tasks a session started, oldest first: a child agent's session
    /// is its own, so these are its runs.
    pub async fn task_ids_started_in_session(
        &self,
        session_id: &str,
    ) -> anyhow::Result<Vec<String>> {
        let ids = sqlx::query_scalar::<_, String>(
            "SELECT task_id FROM events \
             WHERE session_id = ? AND event_type = 'task_start' AND task_id IS NOT NULL \
             ORDER BY id ASC",
        )
        .bind(session_id)
        .fetch_all(&self.pool)
        .await?;
        let mut unique = Vec::new();
        for id in ids {
            if !unique.contains(&id) {
                unique.push(id);
            }
        }
        Ok(unique)
    }

    /// The tasks started by the given turns of a session, latest first.
    pub async fn task_ids_for_turns(
        &self,
        session_id: &str,
        turn_ids: &[String],
    ) -> anyhow::Result<Vec<String>> {
        if turn_ids.is_empty() {
            return Ok(Vec::new());
        }
        let placeholders = vec!["?"; turn_ids.len()].join(", ");
        let sql = format!(
            "SELECT task_id FROM events \
             WHERE session_id = ? AND event_type = 'task_start' AND task_id IS NOT NULL \
               AND turn_id IN ({placeholders}) \
             ORDER BY id DESC"
        );
        let mut query =
            sqlx::query_scalar::<_, String>(sqlx::AssertSqlSafe(&*sql)).bind(session_id);
        for turn_id in turn_ids {
            query = query.bind(turn_id);
        }
        let mut ids = Vec::new();
        for id in query.fetch_all(&self.pool).await? {
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
        Ok(ids)
    }

    /// The runs a task spawned as sub-agents (any session), oldest first.
    /// Served by `idx_events_spawned_by`: the predicate must keep that
    /// index's exact expression and its `event_type = 'task_start'` filter.
    pub async fn spawned_children(&self, task_id: &str) -> anyhow::Result<Vec<crate::TaskRef>> {
        let rows = sqlx::query_as::<_, (String, String)>(
            "SELECT session_id, task_id FROM events \
             WHERE event_type = 'task_start' AND task_id IS NOT NULL \
               AND json_extract(data, '$.spawned_by.task_id') = ? \
             ORDER BY id ASC",
        )
        .bind(task_id)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows
            .into_iter()
            .map(|(session_id, task_id)| crate::TaskRef {
                session_id,
                task_id,
            })
            .collect())
    }

    /// Whether all dispatched calls in these tasks, the runs started in
    /// these sessions, and their transitive spawned children provably
    /// changed nothing. Unknown records and an oversized tree fail closed.
    /// Task IDs are globally unique; include every goal-run task, and every
    /// session that worked on one (a goal's task lead runs under its own
    /// task id in its own session, with no `spawned_by` link to the work
    /// task it works on: only its attempt's worker session names it).
    pub async fn task_tree_is_effect_free(
        &self,
        roots: &[String],
        run_sessions: &[String],
    ) -> anyhow::Result<bool> {
        const MAX_TASKS: usize = 1024;
        const MAX_CALLS: usize = 100_000;
        let mut pending = roots.to_vec();
        for session in run_sessions {
            pending.extend(self.task_ids_started_in_session(session).await?);
            if pending.len() > MAX_TASKS {
                return Ok(false);
            }
        }
        let mut seen = std::collections::HashSet::new();
        let mut calls = 0;
        while let Some(task_id) = pending.pop() {
            if !seen.insert(task_id.clone()) {
                continue;
            }
            if seen.len() > MAX_TASKS {
                return Ok(false);
            }
            // A run started before every call was recorded may have saved
            // to memory with no record of it: its missing records prove
            // nothing.
            let uncovered_start = sqlx::query_scalar::<_, i64>(
                "SELECT EXISTS(SELECT 1 FROM events WHERE task_id = ? AND event_type = 'task_start'
                 AND COALESCE(json_extract(data, '$.call_record_coverage'), 0) < ?)",
            )
            .bind(&task_id)
            .bind(i64::from(crate::TaskStartData::CALL_RECORD_COVERAGE))
            .fetch_one(&self.pool)
            .await?;
            if uncovered_start != 0 {
                return Ok(false);
            }
            // Read at most the remaining count budget, plus a sentinel row.
            let rows = sqlx::query_scalar::<_, String>(
                "SELECT data FROM events WHERE task_id = ? AND event_type = 'tool_call' LIMIT ?",
            )
            .bind(&task_id)
            .bind((MAX_CALLS - calls + 1) as i64)
            .fetch_all(&self.pool)
            .await?;
            calls += rows.len();
            if calls > MAX_CALLS {
                return Ok(false);
            }
            for row in rows {
                let call: ToolCallData = serde_json::from_str(&row)?;
                let Some(effects) = call.declared_effects else {
                    return Ok(false);
                };
                if !effects.read_only
                    || effects.egress
                    || effects.destructive
                    || !effects.mutation_effects.is_empty()
                {
                    return Ok(false);
                }
                // A read-only spawn is safe only if its descendants are too.
            }
            let children = sqlx::query_scalar::<_, String>(
                "SELECT task_id FROM events WHERE event_type = 'task_start' AND task_id IS NOT NULL
                 AND json_extract(data, '$.spawned_by.task_id') = ? LIMIT ?",
            )
            .bind(&task_id)
            .bind((MAX_TASKS + 1) as i64)
            .fetch_all(&self.pool)
            .await?;
            if pending.len() + children.len() > MAX_TASKS {
                return Ok(false);
            }
            pending.extend(children);
        }
        Ok(true)
    }

    /// Every run in a restart tree (the tree [`Self::task_tree_is_effect_free`]
    /// walks: these tasks, the runs started in these sessions, and their
    /// transitive spawned children), each with the session it ran in when
    /// its start was recorded. `None` when the tree is too large to read
    /// whole.
    pub async fn restart_tree_runs(
        &self,
        roots: &[String],
        run_sessions: &[String],
    ) -> anyhow::Result<Option<Vec<crate::TaskRef>>> {
        const MAX_TASKS: usize = 1024;
        let mut pending = roots.to_vec();
        for session in run_sessions {
            pending.extend(self.task_ids_started_in_session(session).await?);
            if pending.len() > MAX_TASKS {
                return Ok(None);
            }
        }
        let mut seen = std::collections::HashSet::new();
        let mut runs = Vec::new();
        while let Some(task_id) = pending.pop() {
            if !seen.insert(task_id.clone()) {
                continue;
            }
            if seen.len() > MAX_TASKS {
                return Ok(None);
            }
            if let Some(session_id) = sqlx::query_scalar::<_, String>(
                "SELECT session_id FROM events WHERE task_id = ? AND event_type = 'task_start' \
                 ORDER BY id ASC LIMIT 1",
            )
            .bind(&task_id)
            .fetch_optional(&self.pool)
            .await?
            {
                runs.push(crate::TaskRef {
                    session_id,
                    task_id: task_id.clone(),
                });
            }
            let children = sqlx::query_scalar::<_, String>(
                "SELECT task_id FROM events WHERE event_type = 'task_start' AND task_id IS NOT NULL
                 AND json_extract(data, '$.spawned_by.task_id') = ? LIMIT ?",
            )
            .bind(&task_id)
            .bind((MAX_TASKS + 1) as i64)
            .fetch_all(&self.pool)
            .await?;
            if pending.len() + children.len() > MAX_TASKS {
                return Ok(None);
            }
            pending.extend(children);
        }
        Ok(Some(runs))
    }

    /// Whether every call in a restart tree ([`Self::restart_tree_runs`])
    /// that could change something has a settled result: a stored
    /// `ToolResult` for the same call id carrying a typed receipt that is
    /// neither still running in the background nor timed out. A call with no
    /// such result was cut off in flight: what it did is unknown. A call
    /// whose only declared effect is a write to the agent's own memory is
    /// left out: those are recorded without a result, and repeating one
    /// changes nothing outside the daemon. Unknown records and an oversized
    /// tree fail closed.
    pub async fn task_tree_changes_settled(
        &self,
        roots: &[String],
        run_sessions: &[String],
    ) -> anyhow::Result<bool> {
        use crate::traits::ToolMutationEffects;
        use aidaemon_tools::semantics::ToolOutcomeStatus;
        const MAX_ROWS: usize = 200_000;
        let Some(runs) = self.restart_tree_runs(roots, run_sessions).await? else {
            return Ok(false);
        };
        // Roots with no recorded start can still hold calls.
        let mut task_ids: Vec<String> = runs.into_iter().map(|run| run.task_id).collect();
        for root in roots {
            if !task_ids.contains(root) {
                task_ids.push(root.clone());
            }
        }
        let mut rows_read = 0;
        for task_id in task_ids {
            let rows = sqlx::query_as::<_, (String, String)>(
                "SELECT event_type, data FROM events \
                 WHERE task_id = ? AND event_type IN ('tool_call', 'tool_result') LIMIT ?",
            )
            .bind(&task_id)
            .bind((MAX_ROWS - rows_read + 1) as i64)
            .fetch_all(&self.pool)
            .await?;
            rows_read += rows.len();
            if rows_read > MAX_ROWS {
                return Ok(false);
            }
            let mut settled = std::collections::HashSet::new();
            let mut changing = Vec::new();
            for (event_type, data) in rows {
                if event_type == "tool_result" {
                    let result: ToolResultData = serde_json::from_str(&data)?;
                    let Some(receipt) = result.receipt.as_ref() else {
                        continue;
                    };
                    if receipt.outcome_status != ToolOutcomeStatus::Backgrounded
                        && !receipt.timed_out
                    {
                        settled.insert(result.tool_call_id);
                    }
                    continue;
                }
                let call: ToolCallData = serde_json::from_str(&data)?;
                let Some(effects) = call.declared_effects else {
                    changing.push(call.tool_call_id);
                    continue;
                };
                let reads = effects.read_only
                    && effects.mutation_effects.is_empty()
                    && !effects.egress
                    && !effects.destructive;
                let own_memory = !effects.egress
                    && !effects.destructive
                    && !effects.mutation_effects.is_empty()
                    && ToolMutationEffects::MEMORY_WRITE.contains(effects.mutation_effects);
                if !reads && !own_memory {
                    changing.push(call.tool_call_id);
                }
            }
            if changing.iter().any(|id| !settled.contains(id)) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// The aggregate of a run with no readable history.
    pub fn empty_run_aggregate(&self, task_id: &str) -> RunAggregate {
        RunAggregate::on_paths(task_id, self.paths.clone())
    }

    /// Rebuild the authoritative lifecycle state for one task from its
    /// immutable event history. The aggregate is deliberately a discardable
    /// projection: every caller observes the same obligations and outcome,
    /// including after a crash or provider failure.
    pub async fn task_run_aggregate(
        &self,
        session_id: &str,
        task_id: &str,
    ) -> anyhow::Result<RunAggregate> {
        let mut events = self
            .query_task_events_for_session(session_id, task_id)
            .await?;
        self.adopt_continuation_evidence(session_id, task_id, &mut events)
            .await?;
        self.adopt_delegated_evidence(session_id, task_id, &mut events)
            .await?;
        Ok(RunAggregate::replay_on_paths(
            task_id,
            &events,
            self.paths.clone(),
        ))
    }

    /// Work a run delegated is work the run did: the successful receipts of
    /// the sub-agent runs it spawned (and theirs, through the typed
    /// `spawned_by` link, bounded) are adopted into its history as durable
    /// replays, so its own expectations are credited by what its sub-agents
    /// observed or changed, matched by exact target like any receipt.
    ///
    /// Only typed, succeeded receipts are adopted; never a failed, refused or
    /// in-flight one, and never a child's `spawn_agent` receipt (its own
    /// children are read directly). A child's obligation ids are dropped: an
    /// adopted receipt can satisfy the parent's expectations only by what it
    /// touched, never bind to the child's own checklist. Each keeps its own
    /// event id, so the replay orders it where it happened.
    async fn adopt_delegated_evidence(
        &self,
        session_id: &str,
        task_id: &str,
        events: &mut Vec<Event>,
    ) -> anyhow::Result<()> {
        // The tree is as deep as spawning allowed (`subagents.max_depth`,
        // enforced where children start); this walk bounds only how many
        // runs it reads, never how deep it looks.
        const MAX_DELEGATED_RUNS: usize = 24;
        let mut pending = self.spawned_children(task_id).await?;
        let mut seen = std::collections::HashSet::from([task_id.to_string()]);
        let mut adopted = Vec::new();
        while let Some(child) = pending.pop() {
            if !seen.insert(child.task_id.clone()) {
                continue;
            }
            if seen.len() > MAX_DELEGATED_RUNS + 1 {
                break;
            }
            pending.extend(self.spawned_children(&child.task_id).await?);
            let child_events = self
                .query_task_events_for_session(&child.session_id, &child.task_id)
                .await?;
            let mut calls = std::collections::HashMap::new();
            for event in &child_events {
                if event.event_type == EventType::ToolCall
                    && let Ok(call) =
                        serde_json::from_value::<super::ToolCallData>(event.data.clone())
                {
                    calls.insert(call.tool_call_id.clone(), call);
                }
            }
            for event in &child_events {
                if event.event_type != EventType::ToolResult {
                    continue;
                }
                let Ok(mut result) =
                    serde_json::from_value::<super::ToolResultData>(event.data.clone())
                else {
                    continue;
                };
                let Some(result_id) = result
                    .receipt
                    .as_ref()
                    .and_then(|receipt| receipt.result_provenance.result_id.clone())
                else {
                    continue;
                };
                if !result.succeeded() {
                    continue;
                }
                let Some(mut call) = calls.remove(&result.tool_call_id) else {
                    continue;
                };
                if call.name == "spawn_agent" {
                    continue;
                }
                call.task_id = Some(task_id.to_string());
                call.obligation_ids.clear();
                call.operation_lineage = Some(super::ToolOperationLineage::DurableReplay {
                    source_operation_id: call.tool_call_id.clone(),
                    source_result_id: result_id,
                });
                result.task_id = Some(task_id.to_string());
                if let Some(receipt) = result.receipt.as_mut() {
                    receipt.completion_obligation_ids.clear();
                }
                let mut call_event = Event::new(
                    session_id,
                    EventType::ToolCall,
                    serde_json::to_value(&call)?,
                );
                call_event.id = event.id;
                call_event.task_id = Some(task_id.to_string());
                let mut result_event = Event::new(
                    session_id,
                    EventType::ToolResult,
                    serde_json::to_value(&result)?,
                );
                result_event.id = event.id;
                result_event.task_id = Some(task_id.to_string());
                adopted.push(call_event);
                adopted.push(result_event);
            }
        }
        events.extend(adopted);
        Ok(())
    }

    /// A background continuation child inherits the parent's observation
    /// obligations, but the parent's completion receipt is stamped with the
    /// parent task id and would never enter the child's replay. Every typed
    /// `BackgroundContinuationLinked` edge names that exact receipt; adopt it
    /// into the child's history as a durable replay of the parent operation
    /// so the kernel projection can credit the inherited obligation (or close
    /// the run by evidence) instead of demanding a receipt that already
    /// exists. Correlation is fail-closed: session, parent task, call id, and
    /// result id must all agree, exactly as the proof graph requires.
    async fn adopt_continuation_evidence(
        &self,
        session_id: &str,
        task_id: &str,
        events: &mut Vec<Event>,
    ) -> anyhow::Result<()> {
        let mut adopted = Vec::new();
        for (index, event) in events.iter().enumerate() {
            if event.event_type != EventType::BackgroundContinuationLinked {
                continue;
            }
            let Ok(link) = serde_json::from_value::<super::BackgroundContinuationLinkedData>(
                event.data.clone(),
            ) else {
                continue;
            };
            if link.child_task_id != task_id {
                continue;
            }
            let Some(parent_result_id) = link.parent_result_id.as_deref() else {
                continue;
            };
            let Some(evidence) = self
                .continuation_tool_evidence(
                    session_id,
                    &link.parent_task_id,
                    &link.parent_tool_call_id,
                    parent_result_id,
                )
                .await?
            else {
                continue;
            };
            if evidence.result.receipt.is_none() {
                continue;
            }
            let mut call = evidence.call;
            call.task_id = Some(task_id.to_string());
            call.operation_lineage = Some(super::ToolOperationLineage::DurableReplay {
                source_operation_id: call.tool_call_id.clone(),
                source_result_id: parent_result_id.to_string(),
            });
            let mut result = evidence.result;
            result.task_id = Some(task_id.to_string());
            let mut call_event = Event::new(
                session_id,
                EventType::ToolCall,
                serde_json::to_value(&call)?,
            );
            call_event.id = event.id;
            call_event.task_id = Some(task_id.to_string());
            let mut result_event = Event::new(
                session_id,
                EventType::ToolResult,
                serde_json::to_value(&result)?,
            );
            result_event.id = event.id;
            result_event.task_id = Some(task_id.to_string());
            adopted.push((index, call_event, result_event));
        }
        // Insert after the link so the stable id sort keeps contract
        // installation before the adopted operation.
        for (index, call_event, result_event) in adopted.into_iter().rev() {
            events.insert(index + 1, result_event);
            events.insert(index + 1, call_event);
        }
        Ok(())
    }

    /// Fold one event kind for an exact task. Terminal telemetry uses this
    /// durable count so pre-dispatch guards, adapter calls, and supervisor
    /// exits cannot disagree with in-memory loop counters.
    pub async fn task_event_count(
        &self,
        session_id: &str,
        task_id: &str,
        event_type: EventType,
    ) -> anyhow::Result<u32> {
        Ok(sqlx::query_scalar::<_, i64>(
            "SELECT COUNT(*) FROM events
             WHERE session_id = ? AND task_id = ? AND event_type = ?",
        )
        .bind(session_id)
        .bind(task_id)
        .bind(event_type.as_str())
        .fetch_one(&self.pool)
        .await?
        .max(0) as u32)
    }

    /// Return the newest typed tool result for an exact task. Recovery paths
    /// use this durable boundary when a provider/finalizer fails after a tool
    /// already produced a terminal receipt; they must not depend on the
    /// in-memory response loop still being alive.
    pub async fn latest_task_tool_result(
        &self,
        session_id: &str,
        task_id: &str,
    ) -> anyhow::Result<Option<ToolResultData>> {
        let raw = sqlx::query_scalar::<_, String>(
            "SELECT data
             FROM events
             WHERE session_id = ? AND task_id = ? AND event_type = 'tool_result'
             ORDER BY id DESC LIMIT 1",
        )
        .bind(session_id)
        .bind(task_id)
        .fetch_optional(&self.pool)
        .await?;
        raw.map(|data| serde_json::from_str::<ToolResultData>(&data).map_err(Into::into))
            .transpose()
    }

    /// Return the typed result for an exact causal operation. This avoids
    /// selecting an unrelated later observation merely because it is newest.
    pub async fn task_tool_result_by_call_id(
        &self,
        session_id: &str,
        task_id: &str,
        tool_call_id: &str,
    ) -> anyhow::Result<Option<ToolResultData>> {
        let raw = sqlx::query_scalar::<_, String>(
            "SELECT data
             FROM events
             WHERE session_id = ? AND task_id = ? AND event_type = 'tool_result'
               AND json_extract(data, '$.tool_call_id') = ?
             ORDER BY id DESC LIMIT 1",
        )
        .bind(session_id)
        .bind(task_id)
        .bind(tool_call_id)
        .fetch_optional(&self.pool)
        .await?;
        raw.map(|data| serde_json::from_str::<ToolResultData>(&data).map_err(Into::into))
            .transpose()
    }

    /// Return the newest *completed observation* for an exact task.
    ///
    /// A later rejected/blocked proposal is not allowed to erase an earlier
    /// dispatched terminal receipt.  Recovery therefore walks the durable
    /// result boundary in reverse and selects the newest typed observation,
    /// rather than trusting the last row's legacy boolean or prose.  Malformed
    /// legacy rows are skipped so one old event cannot make a task unrecoverable.
    pub async fn latest_completed_task_tool_result(
        &self,
        session_id: &str,
        task_id: &str,
    ) -> anyhow::Result<Option<ToolResultData>> {
        let rows = sqlx::query_scalar::<_, String>(
            "SELECT data
             FROM events
             WHERE session_id = ? AND task_id = ? AND event_type = 'tool_result'
             ORDER BY id DESC",
        )
        .bind(session_id)
        .bind(task_id)
        .fetch_all(&self.pool)
        .await?;

        Ok(rows.into_iter().find_map(|data| {
            serde_json::from_str::<ToolResultData>(&data)
                .ok()
                .filter(ToolResultData::completed_observation)
        }))
    }

    /// Reconcile receipt-bound invocation obligations from the persisted task
    /// assessment and result events. This is deliberately independent of the
    /// response model and of in-memory completion progress, so provider
    /// failures cannot turn an unfulfilled mutation into success.
    pub async fn task_receipt_closure(
        &self,
        session_id: &str,
        task_id: &str,
    ) -> anyhow::Result<TaskReceiptClosure> {
        let events = self
            .query_task_events_for_session(session_id, task_id)
            .await?;
        let mut predicates = Vec::<crate::traits::RequestReceiptPredicate>::new();
        let mut evidence_requirements = Vec::<crate::traits::RequestEvidenceRequirement>::new();
        let mut required_mutation_effects = crate::traits::ToolMutationEffects::NONE;
        let mut expects_mutation = false;
        let mut requires_observation = false;
        let mut contract_observed = false;
        // The typed contract event is correctness-critical and wins over the
        // optional decision-point flight recorder. Older tasks fall back to
        // the latter for compatibility, but new outcome reconciliation never
        // depends on diagnostics being enabled.
        if let Some(compiled) = events
            .iter()
            .rev()
            .filter(|event| event.event_type == EventType::TaskContractCompiled)
            .filter_map(|event| event.parse_data::<TaskContractCompiledData>().ok())
            .find(|compiled| compiled.task_id == task_id)
        {
            contract_observed = true;
            predicates = compiled.required_invocations;
            evidence_requirements = compiled.contract.evidence_requirements;
            required_mutation_effects = compiled.contract.required_mutation_effects;
            expects_mutation = compiled.contract.expects_mutation;
            requires_observation = compiled.contract.requires_observation;
        } else {
            for event in events.iter().rev() {
                if event.event_type != EventType::DecisionPoint {
                    continue;
                }
                let Ok(decision) = event.parse_data::<DecisionPointData>() else {
                    continue;
                };
                let Some(contract) = decision.metadata.get("completion_contract") else {
                    continue;
                };
                contract_observed = true;
                predicates = contract
                    .get("required_invocations")
                    .and_then(serde_json::Value::as_array)
                    .map(|values| {
                        values
                            .iter()
                            .filter_map(|value| {
                                serde_json::from_value::<crate::traits::RequestReceiptPredicate>(
                                    value.clone(),
                                )
                                .ok()
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                evidence_requirements = contract
                    .get("evidence_requirements")
                    .and_then(serde_json::Value::as_array)
                    .map(|values| {
                        values
                            .iter()
                            .filter_map(|value| {
                                serde_json::from_value::<crate::traits::RequestEvidenceRequirement>(
                                    value.clone(),
                                )
                                .ok()
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                required_mutation_effects =
                    persisted_mutation_effects(contract.get("required_mutation_effects"));
                expects_mutation = contract
                    .get("expects_mutation")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false);
                requires_observation = contract
                    .get("requires_observation")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false);
                break;
            }
        }

        let results = events
            .iter()
            .filter(|event| event.event_type == EventType::ToolResult)
            .filter_map(|event| event.parse_data::<ToolResultData>().ok())
            .collect::<Vec<_>>();
        if expects_mutation && required_mutation_effects.is_empty() {
            // This is the durable equivalent of CompletionProgress's generic
            // mutation obligation. It requires a completed typed mutation but
            // does not pretend to know whether it was a source edit, cache
            // write, deployment, or another more specific effect.
            required_mutation_effects = crate::traits::ToolMutationEffects::UNSPECIFIED;
        }
        let contract_present = contract_observed
            && (expects_mutation
                || requires_observation
                || !predicates.is_empty()
                || !evidence_requirements.is_empty());
        let mut closure = TaskReceiptClosure {
            contract_present,
            required: predicates.len(),
            receipt_count: results
                .iter()
                .filter(|result| result.receipt.is_some())
                .count(),
            required_mutation_effects,
            evidence_required: evidence_requirements.len(),
            observation_required: requires_observation,
            ..TaskReceiptClosure::default()
        };

        for predicate in &predicates {
            let matching_results = results
                .iter()
                .filter(|result| receipt_matches_predicate(result, predicate))
                .count();
            if matching_results > 0 {
                closure.satisfied = closure.satisfied.saturating_add(1);
            }
            if let Some(max_invocations) = predicate.max_invocations {
                let invocation_count = results
                    .iter()
                    // Cardinality limits govern adapter dispatch attempts, not
                    // proposals that were rejected by a policy/argument gate.
                    // A blocked prerequisite may therefore be retried once
                    // through a different prepared strategy without making a
                    // later real dispatch look like a duplicate. Replayed
                    // receipts remain counted because they represent the same
                    // durable invocation, not a fresh proposal.
                    .filter(|result| {
                        receipt_matches_tool(result, predicate)
                            && result
                                .receipt
                                .as_ref()
                                .is_some_and(|receipt| receipt.invocation_stage.reached_dispatch())
                    })
                    .count();
                closure.cardinality_violations = closure
                    .cardinality_violations
                    .saturating_add(invocation_count.saturating_sub(max_invocations));
            }
        }

        for (index, requirement) in evidence_requirements.iter().enumerate() {
            let satisfied = if let Some(predicate) = requirement.receipt.as_ref() {
                results
                    .iter()
                    .any(|result| receipt_matches_predicate(result, predicate))
            } else {
                let local_id = format!("obligation:evidence:{index}");
                results
                    .iter()
                    .any(|result| receipt_proves_obligation(result, task_id, &local_id))
            };
            if satisfied {
                closure.evidence_satisfied = closure.evidence_satisfied.saturating_add(1);
            }
        }

        for result in &results {
            let Some(receipt) = result.receipt.as_ref() else {
                continue;
            };
            // A receipt may carry a proof-graph edge even when an adapter's
            // persisted semantics are legacy/empty. Rehydrate only the exact
            // typed mutation effect named by that edge; never infer an effect
            // from the result text or from the tool name.
            for effect_name in closure.required_mutation_effects.protocol_names() {
                if receipt_proves_obligation(
                    result,
                    task_id,
                    &format!("obligation:mutation:{effect_name}"),
                ) && let Some(effect) =
                    crate::traits::ToolMutationEffects::from_protocol_name(effect_name)
                {
                    closure.observed_mutation_effects =
                        closure.observed_mutation_effects.union(effect);
                }
            }
            if result.succeeded()
                && receipt.invocation_stage.reached_dispatch()
                && receipt.semantics.mutates_state()
            {
                let effects = if receipt.semantics.mutation_effects.is_empty() {
                    crate::traits::ToolMutationEffects::UNSPECIFIED
                } else {
                    receipt.semantics.mutation_effects
                };
                closure.observed_mutation_effects =
                    closure.observed_mutation_effects.union(effects);
            }
        }
        closure.observation_satisfied = if !requires_observation {
            true
        } else if !evidence_requirements.is_empty() {
            closure.evidence_required == closure.evidence_satisfied
        } else {
            results.iter().any(|result| {
                result.completed_observation()
                    && result.receipt.as_ref().is_some_and(|receipt| {
                        receipt.invocation_stage.reached_dispatch()
                            && receipt.semantics.observes_state()
                    })
            })
        };

        // Keep the generic observation fallback proof-aware when the evidence
        // obligation has a durable graph ID but no subject predicate.
        if requires_observation && evidence_requirements.is_empty() {
            closure.observation_satisfied = closure.observation_satisfied
                || results.iter().any(|result| {
                    receipt_proves_obligation(result, task_id, "obligation:verification")
                });
        }
        Ok(closure)
    }

    /// End-to-end duration from the canonical TaskStart, including bootstrap,
    /// semantic assessment, queue-dispatched work, and finalization.
    pub async fn task_elapsed_secs(
        &self,
        session_id: &str,
        task_id: &str,
    ) -> anyhow::Result<Option<u64>> {
        let started_at = sqlx::query_scalar::<_, String>(
            "SELECT started_at FROM task_lifecycle
             WHERE session_id = ? AND task_id = ?",
        )
        .bind(session_id)
        .bind(task_id)
        .fetch_optional(&self.pool)
        .await?;
        let Some(raw) = started_at else {
            return Ok(None);
        };
        let started_at = DateTime::parse_from_rfc3339(&raw)?;
        Ok(Some(
            (Utc::now() - started_at.with_timezone(&Utc))
                .num_seconds()
                .max(0) as u64,
        ))
    }

    /// Query recent task_end events for a session.
    /// When failures_only is true, only failed task_end events are returned.
    pub async fn query_recent_task_ends(
        &self,
        session_id: &str,
        failures_only: bool,
        limit: usize,
    ) -> anyhow::Result<Vec<Event>> {
        let fetch_limit = if failures_only {
            limit.saturating_mul(8)
        } else {
            limit
        }
        .max(1);
        let rows = sqlx::query(
            r#"
            SELECT id, session_id, event_type, data, created_at, consolidated_at, task_id, tool_name, turn_id
            FROM events
            WHERE session_id = ?
              AND event_type = 'task_end'
            ORDER BY id DESC
            LIMIT ?
            "#,
        )
        .bind(session_id)
        .bind(fetch_limit as i64)
        .fetch_all(&self.pool)
        .await?;

        let mut events = self.rows_to_events(rows)?;
        if failures_only {
            events.retain(|e| {
                e.parse_data::<TaskEndData>()
                    .ok()
                    .is_some_and(|d| d.effective_outcome() != crate::TaskOutcome::Succeeded)
            });
        }
        events.truncate(limit.max(1));
        Ok(events)
    }

    /// Query decision_point events for a specific task scoped to a session.
    pub async fn query_decision_points(
        &self,
        session_id: &str,
        task_id: &str,
    ) -> anyhow::Result<Vec<Event>> {
        let rows = sqlx::query(
            r#"
            SELECT id, session_id, event_type, data, created_at, consolidated_at, task_id, tool_name, turn_id
            FROM events
            WHERE session_id = ? AND task_id = ? AND event_type = 'decision_point'
            ORDER BY created_at ASC
            "#,
        )
        .bind(session_id)
        .bind(task_id)
        .fetch_all(&self.pool)
        .await?;

        self.rows_to_events(rows)
    }

    /// Query recent intent-gate decision_point events scoped to a session.
    /// Returned in reverse-chronological order.
    pub async fn query_recent_intent_gate_decision_points(
        &self,
        session_id: &str,
        limit: usize,
    ) -> anyhow::Result<Vec<Event>> {
        let fetch_limit = limit.max(1).saturating_mul(5).max(20);
        let rows = sqlx::query(
            r#"
            SELECT id, session_id, event_type, data, created_at, consolidated_at, task_id, tool_name, turn_id
            FROM events
            WHERE session_id = ? AND event_type = 'decision_point'
            ORDER BY created_at DESC
            LIMIT ?
            "#,
        )
        .bind(session_id)
        .bind(fetch_limit as i64)
        .fetch_all(&self.pool)
        .await?;

        let mut events = self.rows_to_events(rows)?;
        events.retain(|e| {
            e.parse_data::<DecisionPointData>()
                .ok()
                .is_some_and(|d| d.decision_type == DecisionType::IntentGate)
        });
        events.truncate(limit.max(1));
        Ok(events)
    }

    /// Get unconsolidated events for a session (for consolidation)
    pub async fn query_unconsolidated(&self, session_id: &str) -> anyhow::Result<Vec<Event>> {
        let rows = sqlx::query(
            r#"
            SELECT id, session_id, event_type, data, created_at, consolidated_at, task_id, tool_name, turn_id
            FROM events
            WHERE session_id = ? AND consolidated_at IS NULL
            ORDER BY created_at ASC
            "#,
        )
        .bind(session_id)
        .fetch_all(&self.pool)
        .await?;

        self.rows_to_events(rows)
    }

    /// Get sessions with old unconsolidated events (before cutoff)
    pub async fn get_sessions_with_old_unconsolidated_events(
        &self,
        before: DateTime<Utc>,
    ) -> anyhow::Result<Vec<String>> {
        let before_str = before.to_rfc3339();

        let rows = sqlx::query(
            r#"
            SELECT DISTINCT session_id
            FROM events
            WHERE consolidated_at IS NULL AND created_at < ?
            "#,
        )
        .bind(&before_str)
        .fetch_all(&self.pool)
        .await?;

        Ok(rows.iter().map(|r| r.get("session_id")).collect())
    }

    // =========================================================================
    // Read Operations - Conversation History
    // =========================================================================

    /// Get conversation history for a session (for LLM context)
    /// Returns runtime messages projected from canonical events.
    pub async fn get_conversation_history(
        &self,
        session_id: &str,
        limit: usize,
    ) -> anyhow::Result<Vec<Message>> {
        self.conversation_history_after(session_id, limit, None)
            .await
    }

    /// Like [`Self::get_conversation_history`], but without anything at or
    /// before the session's `/clear` boundary.
    pub async fn get_conversation_history_since_clear(
        &self,
        session_id: &str,
        limit: usize,
    ) -> anyhow::Result<Vec<Message>> {
        let boundary = self.session_context_boundary(session_id).await?;
        self.conversation_history_after(session_id, limit, boundary)
            .await
    }

    async fn conversation_history_after(
        &self,
        session_id: &str,
        limit: usize,
        after_event_id: Option<i64>,
    ) -> anyhow::Result<Vec<Message>> {
        let events = self
            .query_events_by_types(
                session_id,
                &[
                    EventType::UserMessage,
                    EventType::AssistantResponse,
                    EventType::ToolResult,
                ],
                limit * 3, // Fetch more to account for tool results
            )
            .await?;

        // Convert events to runtime Message format.
        // Reverse to chronological (query returns newest-first).
        let mut messages = Vec::new();
        for event in events.into_iter().rev() {
            if after_event_id.is_some_and(|boundary| event.id <= boundary) {
                continue;
            }
            if let Some(msg) = crate::turn_from_event(
                event.id,
                &event.session_id,
                event.event_type.as_str(),
                &event.data,
                event.created_at,
            )
            .map(|turn| turn.into_message())
            {
                messages.push(msg);
            }
        }

        Ok(crate::conversation::truncate_with_anchor(messages, limit))
    }

    // =========================================================================
    // Read Operations - Turn-Anchored Conversation Fetch (Pillar B)
    // =========================================================================

    /// Fetch all whole turns whose turn-start sequence is `>= anchor_turn_seq`,
    /// ordered by `(turn_seq, msg_seq)` — id-only ordering, no timestamps.
    ///
    /// `turn_seq = MIN(events.id)` per `turn_id`, computed at fetch time via a
    /// join subquery (immutable: a later, higher id cannot lower the MIN).
    /// `msg_seq = events.id`. Legacy `turn_id IS NULL` rows are excluded.
    /// Each turn's `terminal_status` comes from a LEFT JOIN to its latest
    /// `task_end` (`MAX(id)` among that turn's `task_end` rows — latest-wins),
    /// folded into the same query (no N+1). `task_end` is not part of the
    /// reconstructed conversation rows.
    ///
    /// `anchor_turn_seq = 0` is a full-session scan; do NOT use it as a
    /// cold-start init path for long-lived sessions — use
    /// [`Self::get_recent_turns_page`] for bounded, reverse-walked init.
    pub async fn get_turns_from_anchor(
        &self,
        session_id: &str,
        anchor_turn_seq: i64,
    ) -> anyhow::Result<Vec<FetchedTurn>> {
        let rows = sqlx::query(
            r#"
            SELECT e.id, e.event_type, e.data, e.created_at, e.turn_id, t.turn_seq, s.status
            FROM events e
            JOIN (
                SELECT turn_id, MIN(id) AS turn_seq
                FROM events
                WHERE session_id = ?1 AND turn_id IS NOT NULL
                GROUP BY turn_id
                HAVING MIN(id) > COALESCE(
                    (SELECT cleared_after_id FROM session_context_boundaries WHERE session_id = ?1),
                    0)
            ) t ON e.turn_id = t.turn_id
            LEFT JOIN (
                SELECT te.turn_id,
                       json_extract(te.data, '$.status') AS status,
                       te.id
                FROM events te
                WHERE te.session_id = ?1 AND te.turn_id IS NOT NULL
                  AND te.event_type = 'task_end'
                  AND te.id = (SELECT MAX(te2.id) FROM events te2
                               WHERE te2.session_id = ?1
                                 AND te2.turn_id = te.turn_id
                                 AND te2.event_type = 'task_end')
            ) s ON e.turn_id = s.turn_id
            WHERE e.session_id = ?1
              AND e.turn_id IS NOT NULL
              AND t.turn_seq >= ?2
              AND e.event_type IN ('user_message','assistant_response','tool_result')
            ORDER BY t.turn_seq ASC, e.id ASC
            "#,
        )
        .bind(session_id)
        .bind(anchor_turn_seq)
        .fetch_all(&self.pool)
        .await?;

        Ok(group_rows_into_turns(self.fetched_rows(session_id, rows)?))
    }

    /// The turn-start sequence of turn `turn_id` of `session_id` (its
    /// `MIN(events.id)`, as [`Self::get_turns_from_anchor`] orders turns);
    /// `None` for a turn with no event, or one before the session's context
    /// boundary (`/clear`).
    pub async fn turn_seq_of(
        &self,
        session_id: &str,
        turn_id: &str,
    ) -> anyhow::Result<Option<i64>> {
        let seq: Option<i64> = sqlx::query_scalar(
            r#"
            SELECT MIN(id) FROM events
            WHERE session_id = ?1 AND turn_id = ?2
            HAVING MIN(id) > COALESCE(
                (SELECT cleared_after_id FROM session_context_boundaries WHERE session_id = ?1),
                0)
            "#,
        )
        .bind(session_id)
        .bind(turn_id)
        .fetch_optional(&self.pool)
        .await?
        .flatten();
        Ok(seq)
    }

    /// Reverse-walk a bounded page of the most recent turns for cold-start
    /// init. Turns are selected newest→oldest (`turn_seq DESC`, `LIMIT`) in a
    /// `selected_turns` CTE BEFORE message rows are expanded, so `LIMIT` counts
    /// whole turns — a large turn is never split or skipped. The returned rows
    /// are grouped oldest→newest within the page. For the next reverse page,
    /// pass `before_turn_seq = page.first().turn_seq`.
    pub async fn get_recent_turns_page(
        &self,
        session_id: &str,
        before_turn_seq: Option<i64>,
        limit: usize,
    ) -> anyhow::Result<Vec<FetchedTurn>> {
        let rows = sqlx::query(
            r#"
            WITH turn_starts AS (
                SELECT turn_id, MIN(id) AS turn_seq
                FROM events
                WHERE session_id = ?1 AND turn_id IS NOT NULL
                GROUP BY turn_id
                HAVING MIN(id) > COALESCE(
                    (SELECT cleared_after_id FROM session_context_boundaries WHERE session_id = ?1),
                    0)
            ),
            selected_turns AS (
                SELECT turn_id, turn_seq
                FROM turn_starts
                WHERE (?2 IS NULL OR turn_seq < ?2)
                ORDER BY turn_seq DESC
                LIMIT ?3
            )
            SELECT e.id, e.event_type, e.data, e.created_at, e.turn_id,
                   selected_turns.turn_seq, s.status
            FROM selected_turns
            JOIN events e
              ON e.session_id = ?1 AND e.turn_id = selected_turns.turn_id
            LEFT JOIN (
                SELECT te.turn_id,
                       json_extract(te.data, '$.status') AS status
                FROM events te
                WHERE te.session_id = ?1
                  AND te.turn_id IS NOT NULL
                  AND te.event_type = 'task_end'
                  AND te.id = (
                      SELECT MAX(te2.id)
                      FROM events te2
                      WHERE te2.session_id = ?1
                        AND te2.turn_id = te.turn_id
                        AND te2.event_type = 'task_end'
                  )
            ) s
              ON s.turn_id = selected_turns.turn_id
            WHERE e.event_type IN ('user_message','assistant_response','tool_result')
            ORDER BY selected_turns.turn_seq ASC, e.id ASC
            "#,
        )
        .bind(session_id)
        .bind(before_turn_seq)
        .bind(limit as i64)
        .fetch_all(&self.pool)
        .await?;

        Ok(group_rows_into_turns(self.fetched_rows(session_id, rows)?))
    }

    /// Project turn-anchored query rows into [`FetchedRow`]s: hydrate each
    /// conversation row through `turn_from_event(...).into_message()` (turn_id
    /// flows through) and carry the per-turn `turn_seq` + latest terminal
    /// `status`. No `created_at` ordering anywhere; rows arrive pre-ordered by
    /// `(turn_seq, id)`.
    fn fetched_rows(
        &self,
        session_id: &str,
        rows: Vec<sqlx::sqlite::SqliteRow>,
    ) -> anyhow::Result<Vec<FetchedRow>> {
        let mut out = Vec::with_capacity(rows.len());
        for row in rows {
            let id: i64 = row.get("id");
            let event_type: String = row.get("event_type");
            let data_str: String = row.get("data");
            let created_at_str: String = row.get("created_at");
            let turn_id: Option<String> = row.get("turn_id");
            let turn_seq: i64 = row.get("turn_seq");
            let status_str: Option<String> = row.get("status");

            let data: serde_json::Value = serde_json::from_str(&data_str)?;
            let created_at = DateTime::parse_from_rfc3339(&created_at_str)
                .map(|dt| dt.with_timezone(&Utc))
                .unwrap_or_else(|_| Utc::now());

            let Some(message) =
                crate::turn_from_event(id, session_id, &event_type, &data, created_at)
                    .map(|turn| turn.into_message())
            else {
                continue;
            };

            let terminal_status = status_str.as_deref().and_then(TaskStatus::from_str);

            out.push(FetchedRow {
                turn_id,
                turn_seq,
                terminal_status,
                message,
            });
        }
        Ok(out)
    }

    // =========================================================================
    // Read Operations - Specific Queries for Context
    // =========================================================================

    /// When the owner last sent a message in `session_id`, if ever.
    pub async fn last_owner_message_at(
        &self,
        session_id: &str,
    ) -> anyhow::Result<Option<DateTime<Utc>>> {
        let created: Option<String> = sqlx::query_scalar(
            r#"
            SELECT created_at FROM events
            WHERE session_id = ? AND event_type = 'user_message'
              AND json_extract(data, '$.user_role') = 'owner'
              AND NOT EXISTS (
                  SELECT 1 FROM json_each(data, '$.annotations')
                  WHERE json_extract(value, '$.type') = 'internal_continuation'
              )
            ORDER BY id DESC
            LIMIT 1
            "#,
        )
        .bind(session_id)
        .fetch_optional(&self.pool)
        .await?;
        Ok(created
            .as_deref()
            .and_then(|at| DateTime::parse_from_rfc3339(at).ok())
            .map(|at| at.with_timezone(&Utc)))
    }

    /// Get the current active task (TaskStart without matching TaskEnd).
    ///
    /// This intentionally has no wall-clock cutoff. Activity age is a stale
    /// task policy concern, not an identity concern: a long-running task must
    /// remain resumable until its matching terminal event exists.
    pub async fn get_active_task(&self, session_id: &str) -> anyhow::Result<Option<Event>> {
        let rows = sqlx::query(
            r#"
            SELECT start.id, start.session_id, start.event_type, start.data,
                   start.created_at, start.consolidated_at, start.task_id,
                   start.tool_name, start.turn_id
            FROM task_lifecycle AS lifecycle
            JOIN events AS start ON start.id = lifecycle.start_event_id
            WHERE lifecycle.session_id = ?
              AND lifecycle.state = 'running'
            ORDER BY start.id DESC
            LIMIT 1
            "#,
        )
        .bind(session_id)
        .fetch_all(&self.pool)
        .await?;

        Ok(self.rows_to_events(rows)?.into_iter().next())
    }

    /// Close the session's currently running task from durable evidence.
    ///
    /// Channel supervisors own cancellation and wall-clock watchdogs, so they
    /// can drop the in-process agent future before its ordinary exit path gets
    /// a chance to emit `TaskEnd`. This is the shared terminal boundary for
    /// those exits. The lifecycle projection makes the append idempotent when
    /// a normal task end races this method, and all counters are folded from
    /// persisted events rather than guessed by the supervisor.
    pub async fn terminalize_active_task(
        &self,
        session_id: &str,
        status: TaskStatus,
        error: Option<String>,
        summary: Option<String>,
    ) -> anyhow::Result<Option<String>> {
        let row = sqlx::query(
            r#"
            SELECT lifecycle.task_id AS task_id,
                   start.created_at AS started_at,
                   start.turn_id AS turn_id,
                   start.data AS start_data
            FROM task_lifecycle AS lifecycle
            JOIN events AS start ON start.id = lifecycle.start_event_id
            WHERE lifecycle.session_id = ?
              AND lifecycle.state = 'running'
            ORDER BY start.id DESC
            LIMIT 1
            "#,
        )
        .bind(session_id)
        .fetch_optional(&self.pool)
        .await?;
        let Some(row) = row else {
            return Ok(None);
        };

        let task_id: String = row.get("task_id");
        let started_at_raw: String = row.get("started_at");
        let started_at = DateTime::parse_from_rfc3339(&started_at_raw)
            .map(|value| value.with_timezone(&Utc))
            .unwrap_or_else(|_| Utc::now());
        let start_data: serde_json::Value =
            serde_json::from_str(&row.get::<String, _>("start_data"))?;
        let turn_id = row.try_get::<Option<String>, _>("turn_id")?.or_else(|| {
            start_data
                .get("turn_id")
                .and_then(serde_json::Value::as_str)
                .map(str::to_string)
        });

        let tool_calls_count = sqlx::query_scalar::<_, i64>(
            "SELECT COUNT(*) FROM events
             WHERE session_id = ? AND task_id = ? AND event_type = 'tool_call'",
        )
        .bind(session_id)
        .bind(&task_id)
        .fetch_one(&self.pool)
        .await?
        .max(0) as u32;
        let iterations = sqlx::query_scalar::<_, i64>(
            "SELECT COUNT(*) FROM events
             WHERE session_id = ? AND task_id = ? AND event_type = 'llm_call'",
        )
        .bind(session_id)
        .bind(&task_id)
        .fetch_one(&self.pool)
        .await?
        .max(0) as u32;
        let aggregate = self
            .task_run_aggregate(session_id, &task_id)
            .await
            .unwrap_or_else(|_| self.empty_run_aggregate(&task_id));
        let terminal_decision = aggregate.terminal_decision();
        let outcome = match (status, terminal_decision) {
            (TaskStatus::Cancelled, _) => crate::TaskOutcome::Failed,
            (
                _,
                super::RunTerminalDecision::Succeeded
                | super::RunTerminalDecision::SucceededByEvidence,
            ) => crate::TaskOutcome::Succeeded,
            // Refused by policy: the work did not happen; final, not failed.
            (_, super::RunTerminalDecision::ClosedByPolicyDenial) => crate::TaskOutcome::Partial,
            (_, super::RunTerminalDecision::Failed) => crate::TaskOutcome::Failed,
            (TaskStatus::Completed, super::RunTerminalDecision::Unspecified) => {
                crate::TaskOutcome::Succeeded
            }
            (TaskStatus::Completed | TaskStatus::Interrupted, _) => crate::TaskOutcome::Partial,
            (TaskStatus::Failed, _) => crate::TaskOutcome::Failed,
        };
        // The working agent's own `partial`/`blocked` is never a success.
        let outcome = if outcome == crate::TaskOutcome::Succeeded
            && aggregate.executor_claimed_unfinished()
        {
            crate::TaskOutcome::Partial
        } else {
            outcome
        };
        let efficiency = Some(
            self.task_efficiency_data(&task_id)
                .await
                .unwrap_or_default(),
        );
        let harness_eval = Some(Self::supervisor_harness_snapshot(
            &task_id,
            turn_id.clone(),
            iterations,
            tool_calls_count,
            efficiency.as_ref(),
            outcome,
        ));
        let completion_proof = crate::TaskCompletionProofData {
            schema_version: 1,
            task_id: task_id.clone(),
            request_turn_id: turn_id.clone(),
            response_message_ids: self.task_response_message_ids(&task_id).await?,
            receipt_refs: self.task_completion_proof_references(&task_id).await?,
            closed_at: Utc::now().to_rfc3339(),
            proof_basis: match terminal_decision {
                super::RunTerminalDecision::Succeeded => Some(crate::TaskProofBasis::Contract),
                super::RunTerminalDecision::SucceededByEvidence => {
                    Some(crate::TaskProofBasis::Evidence)
                }
                super::RunTerminalDecision::ClosedByPolicyDenial => {
                    Some(crate::TaskProofBasis::PolicyDenial)
                }
                _ => None,
            },
        };
        let event = Event::new(
            session_id,
            EventType::TaskEnd,
            serde_json::to_value(TaskEndData {
                task_id: task_id.clone(),
                status,
                outcome: Some(outcome),
                duration_secs: (Utc::now() - started_at).num_seconds().max(0) as u64,
                iterations,
                tool_calls_count,
                error,
                summary,
                efficiency,
                turn_id,
                completion_proof: Some(completion_proof),
                harness_eval,
            })?,
        );
        self.append(event).await?;
        Ok(Some(task_id))
    }

    /// Latest cumulative policy-counter checkpoint for every daemon boot.
    /// Each boot emits cumulative values, so returning only its newest row is
    /// essential to avoid double counting.
    pub async fn latest_policy_metrics_by_boot(
        &self,
    ) -> anyhow::Result<Vec<crate::PolicyMetricsSnapshotData>> {
        let rows = sqlx::query(
            r#"
            SELECT e.data
            FROM events AS e
            JOIN (
                SELECT json_extract(data, '$.boot_id') AS boot_id, MAX(id) AS latest_id
                FROM events
                WHERE event_type = 'policy_metrics_snapshot'
                  AND json_valid(data)
                  AND json_extract(data, '$.boot_id') IS NOT NULL
                GROUP BY json_extract(data, '$.boot_id')
            ) AS latest ON latest.latest_id = e.id
            ORDER BY e.id DESC
            "#,
        )
        .fetch_all(&self.pool)
        .await?;
        rows.into_iter()
            .map(|row| {
                let data: String = row.get("data");
                Ok(serde_json::from_str(&data)?)
            })
            .collect()
    }

    /// Reconcile stale TaskStart events that never received a matching TaskEnd.
    ///
    /// This emits synthetic interrupted TaskEnd events so UI/DB task state
    /// self-heals even when an agent process died outside channel watchdog
    /// loops. A silent task stopped without a semantic terminal result, which is
    /// `Interrupted`, not `Failed`: counting it as a failure let these synthetic
    /// rows dominate the failure rate.
    pub async fn reconcile_stale_task_starts(
        &self,
        stale_after_secs: i64,
        batch_size: usize,
    ) -> anyhow::Result<u64> {
        let stale_after_secs = stale_after_secs.max(1);
        let cutoff = Utc::now() - Duration::seconds(stale_after_secs);
        let cutoff_str = cutoff.to_rfc3339();

        let rows = sqlx::query(
            r#"
            SELECT lifecycle.session_id AS session_id,
                   lifecycle.task_id AS task_id,
                   s.created_at AS started_at
            FROM task_lifecycle AS lifecycle
            JOIN events AS s ON s.id = lifecycle.start_event_id
            WHERE lifecycle.state = 'running'
              AND s.created_at < ?
              AND NOT EXISTS (
                SELECT 1
                FROM events a
                WHERE a.session_id = lifecycle.session_id
                  AND a.task_id = lifecycle.task_id
                  AND a.created_at >= ?
              )
            ORDER BY s.created_at ASC
            LIMIT ?
            "#,
        )
        .bind(&cutoff_str)
        .bind(&cutoff_str)
        .bind(batch_size.max(1) as i64)
        .fetch_all(&self.pool)
        .await?;

        let mut reconciled = 0u64;
        for row in rows {
            let session_id: String = row.get("session_id");
            let task_id: String = row.get("task_id");
            let started_at_raw: String = row.get("started_at");

            // Re-check both terminal state and activity to avoid racing a live
            // task that emitted an event after the candidate query.
            let is_terminal_or_active = sqlx::query(
                r#"
                SELECT 1 FROM task_lifecycle AS lifecycle
                WHERE lifecycle.session_id = ?
                  AND lifecycle.task_id = ?
                  AND (
                      lifecycle.state = 'terminal'
                      OR EXISTS (
                          SELECT 1 FROM events AS activity
                          WHERE activity.session_id = lifecycle.session_id
                            AND activity.task_id = lifecycle.task_id
                            AND activity.created_at >= ?
                      )
                  )
                LIMIT 1
                "#,
            )
            .bind(&session_id)
            .bind(&task_id)
            .bind(&cutoff_str)
            .fetch_optional(&self.pool)
            .await?
            .is_some();
            if is_terminal_or_active {
                continue;
            }

            let started_at = DateTime::parse_from_rfc3339(&started_at_raw)
                .map(|dt| dt.with_timezone(&Utc))
                .unwrap_or(cutoff);
            let duration_secs = (Utc::now() - started_at).num_seconds().max(0) as u64;
            let stale_after_mins = (stale_after_secs / 60).max(1);
            let tool_calls_count = self
                .task_event_count(&session_id, &task_id, EventType::ToolCall)
                .await
                .unwrap_or_default();
            let iterations = self
                .task_event_count(&session_id, &task_id, EventType::LlmCall)
                .await
                .unwrap_or_default();
            let efficiency = Some(
                self.task_efficiency_data(&task_id)
                    .await
                    .unwrap_or_default(),
            );
            let outcome = crate::TaskOutcome::Partial;
            let harness_eval = Some(Self::supervisor_harness_snapshot(
                &task_id,
                None,
                iterations,
                tool_calls_count,
                efficiency.as_ref(),
                outcome,
            ));
            let completion_proof = crate::TaskCompletionProofData {
                schema_version: 1,
                task_id: task_id.clone(),
                request_turn_id: None,
                response_message_ids: self.task_response_message_ids(&task_id).await?,
                receipt_refs: self.task_completion_proof_references(&task_id).await?,
                closed_at: Utc::now().to_rfc3339(),
                proof_basis: None,
            };

            let event = Event::new(
                session_id.clone(),
                EventType::TaskEnd,
                serde_json::to_value(TaskEndData {
                    task_id: task_id.clone(),
                    status: TaskStatus::Interrupted,
                    outcome: Some(outcome),
                    duration_secs,
                    iterations,
                    tool_calls_count,
                    error: Some(format!(
                        "Interrupted by watchdog after {} minute(s) without activity",
                        stale_after_mins
                    )),
                    summary: Some("Recovered stale in-flight task".to_string()),
                    efficiency,
                    // Watchdog-synthesized TaskEnd has no in-process turn
                    // context; legacy/unscoped => None.
                    turn_id: None,
                    completion_proof: Some(completion_proof),
                    harness_eval,
                })?,
            );
            self.append(event).await?;
            reconciled += 1;
            info!(
                session_id = %session_id,
                task_id = %task_id,
                duration_secs,
                "Reconciled stale task_start with synthetic task_end"
            );
        }

        Ok(reconciled)
    }

    /// Retire a resource handle in `session_id` (its file is gone or no
    /// longer what was registered), so [`Self::get_resource`] stops
    /// resolving it.
    pub async fn invalidate_resource(
        &self,
        session_id: &str,
        resource_id: &str,
        reason: &str,
    ) -> anyhow::Result<()> {
        let data = super::ResourceInvalidatedData {
            schema_version: super::ResourceInvalidatedData::SCHEMA_VERSION,
            resource_id: resource_id.to_string(),
            reason: reason.to_string(),
            turn_id: None,
        };
        self.append(Event::new(
            session_id,
            EventType::ResourceInvalidated,
            serde_json::to_value(data)?,
        ))
        .await?;
        Ok(())
    }

    /// Resolve the latest state of an opaque resource handle inside one
    /// session. The latest lifecycle event wins, so an invalidation prevents a
    /// stale locator from being used even when an older registration exists.
    pub async fn get_resource(
        &self,
        session_id: &str,
        resource_id: &str,
    ) -> anyhow::Result<Option<ResourceRegisteredData>> {
        let row = sqlx::query(
            r#"
            SELECT event_type, data
            FROM events
            WHERE session_id = ?
              AND event_type IN ('resource_registered', 'resource_invalidated')
              AND json_extract(data, '$.resource_id') = ?
            ORDER BY id DESC
            LIMIT 1
            "#,
        )
        .bind(session_id)
        .bind(resource_id)
        .fetch_optional(&self.pool)
        .await?;

        let Some(row) = row else {
            return Ok(None);
        };
        let event_type: String = row.get("event_type");
        if event_type == EventType::ResourceInvalidated.as_str() {
            return Ok(None);
        }
        let data: String = row.get("data");
        Ok(Some(serde_json::from_str(&data)?))
    }

    /// Return the latest durable result for an exact idempotency key.
    pub async fn get_tool_result_by_idempotency_key(
        &self,
        session_id: &str,
        idempotency_key: &str,
    ) -> anyhow::Result<Option<ToolResultData>> {
        let row = sqlx::query(
            r#"
            SELECT data
            FROM events
            WHERE session_id = ?
              AND event_type = 'tool_result'
              AND json_extract(data, '$.receipt.idempotency_key') = ?
            ORDER BY id DESC
            LIMIT 1
            "#,
        )
        .bind(session_id)
        .bind(idempotency_key)
        .fetch_optional(&self.pool)
        .await?;
        let Some(row) = row else {
            return Ok(None);
        };
        let data: String = row.get("data");
        Ok(Some(serde_json::from_str(&data)?))
    }

    /// Whether execution was durably claimed for this key without a result.
    /// This is an indeterminate side effect after a crash and must be
    /// reconciled rather than blindly replayed.
    pub async fn has_unresolved_tool_call_for_idempotency_key(
        &self,
        session_id: &str,
        idempotency_key: &str,
    ) -> anyhow::Result<bool> {
        let row = sqlx::query(
            r#"
            SELECT 1
            FROM events
            WHERE session_id = ?
              AND event_type = 'tool_call'
              AND json_extract(data, '$.idempotency_key') = ?
            LIMIT 1
            "#,
        )
        .bind(session_id)
        .bind(idempotency_key)
        .fetch_optional(&self.pool)
        .await?;
        Ok(row.is_some())
    }

    pub async fn get_tool_stats(
        &self,
        tool_name: &str,
        since: DateTime<Utc>,
    ) -> anyhow::Result<ToolStats> {
        let since_str = since.to_rfc3339();
        let rows = sqlx::query(
            r#"
            SELECT data
            FROM events
            WHERE event_type = 'tool_result'
              AND tool_name = ?
              AND created_at >= ?
            ORDER BY created_at DESC
            LIMIT 500
            "#,
        )
        .bind(tool_name)
        .bind(&since_str)
        .fetch_all(&self.pool)
        .await?;

        let mut total_calls = 0u64;
        let mut successful = 0u64;
        let mut failed = 0u64;
        let mut duration_sum_ms: u128 = 0;
        let mut error_counts: std::collections::HashMap<String, u64> =
            std::collections::HashMap::new();

        for row in rows {
            let data_str: String = row.get("data");
            let tr: ToolResultData = match serde_json::from_str(&data_str) {
                Ok(v) => v,
                Err(_) => continue,
            };

            if is_synthetic_tool_result(&tr) {
                continue;
            }

            total_calls += 1;
            duration_sum_ms += tr.duration_ms as u128;
            if tr.completed_observation() {
                successful += 1;
                continue;
            }
            failed += 1;

            let raw_error = tr.error.as_deref().unwrap_or(&tr.result);
            let normalized = normalize_tool_error_text(raw_error);
            let pattern = self.host.error_pattern(&normalized);
            if !pattern.trim().is_empty() {
                *error_counts.entry(pattern).or_insert(0) += 1;
            }
        }

        let avg_duration_ms = if total_calls == 0 {
            0
        } else {
            (duration_sum_ms / total_calls as u128) as u64
        };

        let mut common_errors: Vec<(String, u64)> = error_counts.into_iter().collect();
        common_errors.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        common_errors.truncate(3);

        Ok(ToolStats {
            total_calls,
            successful,
            failed,
            avg_duration_ms,
            common_errors,
        })
    }

    /// Aggregate latency + token telemetry over recent `LlmCall` events.
    /// Powers the dashboard `/api/llm/latency` endpoint and ad-hoc diagnostics.
    pub async fn get_llm_stats(&self, since: DateTime<Utc>) -> anyhow::Result<LlmStats> {
        let since_str = since.to_rfc3339();
        let rows = sqlx::query(
            r#"
            SELECT data
            FROM events
            WHERE event_type = 'llm_call'
              AND created_at >= ?
            ORDER BY created_at DESC
            LIMIT 2000
            "#,
        )
        .bind(&since_str)
        .fetch_all(&self.pool)
        .await?;

        let mut latencies: Vec<u64> = Vec::with_capacity(rows.len());
        let mut latency_sum: u128 = 0;
        let mut input_sum: u128 = 0;
        let mut output_sum: u128 = 0;
        let mut fell_back_count = 0u64;
        let mut failed_calls = 0u64;
        let mut failed_est_input_tokens = 0u64;

        for row in rows {
            let data_str: String = row.get("data");
            let call: LlmCallData = match serde_json::from_str(&data_str) {
                Ok(v) => v,
                Err(_) => continue,
            };
            latencies.push(call.latency_ms);
            latency_sum += call.latency_ms as u128;
            input_sum += call.input_tokens as u128;
            output_sum += call.output_tokens as u128;
            if call.fell_back {
                fell_back_count += 1;
            }
            if call.failed {
                failed_calls += 1;
                failed_est_input_tokens = failed_est_input_tokens
                    .saturating_add(call.est_input_tokens.map(u64::from).unwrap_or_default());
            }
        }

        let total_calls = latencies.len() as u64;
        if total_calls == 0 {
            return Ok(LlmStats::default());
        }

        latencies.sort_unstable();
        let percentile = |sorted: &[u64], pct: f64| -> u64 {
            if sorted.is_empty() {
                return 0;
            }
            // Nearest-rank percentile.
            let rank = (pct / 100.0 * sorted.len() as f64).ceil() as usize;
            let idx = rank.saturating_sub(1).min(sorted.len() - 1);
            sorted[idx]
        };

        Ok(LlmStats {
            total_calls,
            failed_calls,
            failed_est_input_tokens,
            avg_latency_ms: (latency_sum / total_calls as u128) as u64,
            p50_latency_ms: percentile(&latencies, 50.0),
            p95_latency_ms: percentile(&latencies, 95.0),
            max_latency_ms: *latencies.last().unwrap_or(&0),
            fell_back_count,
            avg_input_tokens: (input_sum / total_calls as u128) as u64,
            avg_output_tokens: (output_sum / total_calls as u128) as u64,
        })
    }

    /// Project provider readiness from the latest durable physical-call
    /// outcomes. A later success closes an earlier incident by construction.
    pub async fn get_provider_readiness(
        &self,
        since: DateTime<Utc>,
    ) -> anyhow::Result<ProviderReadiness> {
        let rows = sqlx::query(
            r#"
            SELECT data, created_at
            FROM events
            WHERE event_type = 'llm_call'
              AND created_at >= ?
            ORDER BY created_at DESC, id DESC
            LIMIT 20
            "#,
        )
        .bind(since.to_rfc3339())
        .fetch_all(&self.pool)
        .await?;

        let mut readiness = ProviderReadiness::default();
        for row in rows {
            let data: String = row.get("data");
            let Ok(call) = serde_json::from_str::<LlmCallData>(&data) else {
                continue;
            };
            let created_at: String = row.get("created_at");
            let observed_at = DateTime::parse_from_rfc3339(&created_at)
                .ok()
                .map(|value| value.with_timezone(&Utc));
            if readiness.observed_calls == 0 {
                readiness.last_call_at = observed_at;
                readiness.latest_failed = call.failed;
                readiness.failure_kind = call.provider_error_kind;
                readiness.provider_status = call.provider_status;
            }
            readiness.observed_calls = readiness.observed_calls.saturating_add(1);
            if call.failed && readiness.consecutive_failures + 1 == readiness.observed_calls {
                readiness.consecutive_failures = readiness.consecutive_failures.saturating_add(1);
            }
        }
        Ok(readiness)
    }

    /// Roll up `LlmCall` telemetry for a single task. Used by `self_diagnose`
    /// (Tier 1) and the per-turn efficiency signal at task end (Tier 2).
    pub async fn get_task_llm_stats(&self, task_id: &str) -> anyhow::Result<TaskLlmSummary> {
        let rows = sqlx::query(
            r#"
            SELECT data
            FROM events
            WHERE event_type = 'llm_call'
              AND task_id = ?
            ORDER BY created_at ASC
            LIMIT 2000
            "#,
        )
        .bind(task_id)
        .fetch_all(&self.pool)
        .await?;

        let mut summary = TaskLlmSummary::default();
        let mut latencies: Vec<u64> = Vec::with_capacity(rows.len());
        let mut latency_sum: u128 = 0;
        let mut max_latency = 0u64;

        for row in rows {
            let data_str: String = row.get("data");
            let call: LlmCallData = match serde_json::from_str(&data_str) {
                Ok(v) => v,
                Err(_) => continue,
            };
            summary.total_calls += 1;
            if call.failed {
                summary.failed_calls += 1;
                summary.failed_est_input_tokens = summary
                    .failed_est_input_tokens
                    .saturating_add(call.est_input_tokens.map(u64::from).unwrap_or_default());
                if call.error.is_some() {
                    summary.last_error = call.error.clone();
                }
                if call.provider_error_kind.is_some() {
                    summary.last_provider_error_kind = call.provider_error_kind;
                    summary.last_provider_status = call.provider_status;
                }
            }
            summary.total_input_tokens += call.input_tokens as u64;
            summary.total_output_tokens += call.output_tokens as u64;
            if let Some(cached) = call.cached_input_tokens {
                summary.cached_input_token_samples += 1;
                summary.total_cached_input_tokens += cached as u64;
            }
            if let Some(created) = call.cache_creation_input_tokens {
                summary.cache_creation_input_token_samples += 1;
                summary.total_cache_creation_input_tokens += created as u64;
            }
            summary.total_attempts += call.attempts.max(1) as u64;
            if call.fell_back {
                summary.fell_back_count += 1;
            }
            if let Some(est) = call.est_input_tokens {
                summary.est_samples += 1;
                summary.total_est_input_tokens += est as u64;
                summary.actual_input_tokens_with_est += call.input_tokens as u64;
            }
            latencies.push(call.latency_ms);
            latency_sum += call.latency_ms as u128;
            if call.latency_ms >= max_latency {
                max_latency = call.latency_ms;
                summary.max_latency_iteration = call.iteration.unwrap_or(0);
            }
            // Last row wins (ASC order) so this is the final model used.
            summary.final_model = call.final_model.or(Some(call.model));
        }

        if summary.total_calls == 0 {
            return Ok(summary);
        }

        latencies.sort_unstable();
        let percentile = |sorted: &[u64], pct: f64| -> u64 {
            if sorted.is_empty() {
                return 0;
            }
            let rank = (pct / 100.0 * sorted.len() as f64).ceil() as usize;
            let idx = rank.saturating_sub(1).min(sorted.len() - 1);
            sorted[idx]
        };

        summary.avg_latency_ms = (latency_sum / summary.total_calls as u128) as u64;
        summary.p50_latency_ms = percentile(&latencies, 50.0);
        summary.p95_latency_ms = percentile(&latencies, 95.0);
        summary.max_latency_ms = max_latency;
        Ok(summary)
    }

    /// Build the same durable efficiency shape used by the in-process agent
    /// when a supervisor has already dropped that agent future.  Keeping this
    /// projection in the event store makes cancellation/crash terminalization
    /// observable instead of silently omitting failed-call cost.
    pub async fn task_efficiency_data(&self, task_id: &str) -> Option<crate::TaskEfficiencyData> {
        let summary = self.get_task_llm_stats(task_id).await.ok()?;
        if summary.total_calls == 0 {
            return None;
        }
        let drift = summary.est_input_drift();
        let mut reasons = Vec::new();
        if summary.failed_calls > 0 {
            reasons.push(format!("{} failed call(s)", summary.failed_calls));
        }
        if summary.fell_back_count > 0 {
            reasons.push(format!("{} fallback(s)", summary.fell_back_count));
        }
        if summary.total_attempts > summary.total_calls {
            reasons.push(format!(
                "{} retry attempt(s) over {} call(s)",
                summary.total_attempts - summary.total_calls,
                summary.total_calls
            ));
        }
        if summary.total_calls >= 8 {
            reasons.push(format!("{} LLM calls (heavy loop)", summary.total_calls));
        }
        if summary.est_samples > 0 && summary.actual_input_tokens_with_est > 0 {
            let pct =
                (drift.unsigned_abs() as f64 / summary.actual_input_tokens_with_est as f64) * 100.0;
            if pct >= 30.0 {
                reasons.push(format!("token estimate off by {pct:.0}%"));
            }
        }
        Some(crate::TaskEfficiencyData {
            llm_calls: summary.total_calls,
            attempts: summary.total_attempts,
            fell_back_count: summary.fell_back_count,
            p95_latency_ms: summary.p95_latency_ms,
            max_latency_ms: summary.max_latency_ms,
            max_latency_iteration: summary.max_latency_iteration,
            input_tokens: summary.total_input_tokens,
            output_tokens: summary.total_output_tokens,
            failed_est_input_tokens: (summary.failed_est_input_tokens > 0)
                .then_some(summary.failed_est_input_tokens),
            cached_input_tokens: (summary.cached_input_token_samples > 0)
                .then_some(summary.total_cached_input_tokens),
            cache_creation_input_tokens: (summary.cache_creation_input_token_samples > 0)
                .then_some(summary.total_cache_creation_input_tokens),
            fresh_input_tokens: (summary.cached_input_token_samples > 0).then_some(
                summary
                    .total_input_tokens
                    .saturating_sub(summary.total_cached_input_tokens),
            ),
            est_input_drift: drift,
            final_model: summary.final_model,
            reasons,
        })
    }

    fn supervisor_harness_snapshot(
        task_id: &str,
        turn_id: Option<String>,
        iterations: u32,
        tool_calls_count: u32,
        efficiency: Option<&crate::TaskEfficiencyData>,
        outcome: crate::TaskOutcome,
    ) -> crate::HarnessEvalSnapshot {
        let input_tokens = efficiency.map_or(0, |data| data.input_tokens);
        let output_tokens = efficiency.map_or(0, |data| data.output_tokens);
        let llm_calls = efficiency.map_or(0, |data| data.llm_calls as u32);
        let fell_back_count = efficiency.map_or(0, |data| data.fell_back_count as u32);
        let succeeded = outcome == crate::TaskOutcome::Succeeded;
        crate::HarnessEvalSnapshot {
            task_id: task_id.to_string(),
            turn_id,
            depth: 0,
            parent_task_id: None,
            goal_id: None,
            durable_task_id: None,
            completion_task_kind: "unknown".to_string(),
            orchestration_route: "supervisor_terminalization".to_string(),
            followup_mode: None,
            routing: crate::RoutingEvalPayload {
                orchestration_route: "supervisor_terminalization".to_string(),
                tools_required_predicted: tool_calls_count > 0,
                tools_actually_used: tool_calls_count > 0,
                direct_return_attempted: false,
                skills_activated: Vec::new(),
                policy_profile: None,
                model_escalated: false,
                response_fallthrough: true,
                intent_gate_fires: 0,
                evidence_gate_blocks: 0,
                critique_replan_fires: 0,
            },
            progress: crate::ProgressEvalPayload {
                iterations,
                tool_calls_attempted: tool_calls_count,
                tool_calls_succeeded: 0,
                evidence_gain_total: 0,
                no_progress_iterations: 0,
                stall_guard_fires: 0,
                repetition_guard_fires: 0,
                plan_steps_completed: None,
                plan_steps_total: None,
                tool_defs_count: 0,
                est_input_tokens: efficiency
                    .map_or(0, |data| data.input_tokens.min(u32::MAX as u64) as u32),
                context_drops: 0,
                deferred_no_tool_events: 0,
                budget_extensions: 0,
            },
            quality: crate::QualityEvalPayload {
                outcome: outcome.as_str().to_string(),
                stop_reason: "supervisor_terminalization".to_string(),
                contract: crate::ContractFulfillmentPayload {
                    expects_mutation: false,
                    forbids_mutation: false,
                    forbidden_mutation_attempts: 0,
                    mutation_attempt_count: 0,
                    indeterminate_mutation_count: 0,
                    mutation_count: 0,
                    requires_observation: false,
                    observation_count: 0,
                    verification_required: false,
                    verification_count: 0,
                    verification_blocks: 0,
                    evidence_requirements_total: 0,
                    evidence_requirements_satisfied: 0,
                    fulfilled: succeeded,
                },
                post_exec_validation_failures: 0,
                unrecovered_errors: u32::from(!succeeded),
                approval_denied: false,
                contract_fulfilled: succeeded,
            },
            cost: crate::CostEvalPayload {
                total_input_tokens: input_tokens,
                total_output_tokens: output_tokens,
                failed_est_input_tokens: efficiency
                    .and_then(|data| data.failed_est_input_tokens)
                    .unwrap_or_default(),
                weighted_tokens: input_tokens.saturating_add(output_tokens),
                llm_calls,
                fell_back_count,
                sub_agent_weighted_tokens: 0,
                sub_agent_spawn_count: 0,
                sub_agent_failures: 0,
                tokens_failed_waste: !succeeded && llm_calls > 0,
            },
            scores: crate::HarnessScoresPayload {
                routing_accuracy: 0.0,
                progress_yield: 0.0,
                contract_fulfillment: if succeeded { 1.0 } else { 0.0 },
                cost_efficiency: 0.0,
                overall: 0.0,
            },
        }
    }

    /// Query all events of a single type in [start, end).
    pub async fn query_events_by_type_between(
        &self,
        event_type: EventType,
        start: DateTime<Utc>,
        end: DateTime<Utc>,
    ) -> anyhow::Result<Vec<Event>> {
        let rows = sqlx::query(
            r#"
            SELECT id, session_id, event_type, data, created_at, consolidated_at, task_id, tool_name, turn_id
            FROM events
            WHERE event_type = ? AND created_at >= ? AND created_at < ?
            ORDER BY created_at ASC
            "#,
        )
        .bind(event_type.as_str())
        .bind(start.to_rfc3339())
        .bind(end.to_rfc3339())
        .fetch_all(&self.pool)
        .await?;
        self.rows_to_events(rows)
    }

    /// Return the earliest created_at for an event type.
    pub async fn earliest_event_time_by_type(
        &self,
        event_type: EventType,
    ) -> anyhow::Result<Option<DateTime<Utc>>> {
        let row = sqlx::query(
            r#"
            SELECT created_at
            FROM events
            WHERE event_type = ?
            ORDER BY created_at ASC
            LIMIT 1
            "#,
        )
        .bind(event_type.as_str())
        .fetch_optional(&self.pool)
        .await?;
        let Some(row) = row else {
            return Ok(None);
        };
        let raw: String = row.get("created_at");
        let parsed = DateTime::parse_from_rfc3339(&raw)
            .map(|dt| dt.with_timezone(&Utc))
            .ok();
        Ok(parsed)
    }

    /// Build a graduation report for policy routing gate checks.
    pub async fn policy_graduation_report(
        &self,
        window_days: u32,
    ) -> anyhow::Result<PolicyGraduationReport> {
        let now = Utc::now();
        let window = Duration::days(window_days as i64);
        let start_current = now - window;
        let start_previous = start_current - window;

        let decisions = self
            .query_events_by_type_between(EventType::PolicyDecision, start_current, now)
            .await?;
        let mut total_decisions = 0u64;
        let mut diverged_decisions = 0u64;
        for event in decisions {
            if let Ok(data) = event.parse_data::<PolicyDecisionData>() {
                total_decisions += 1;
                if data.diverged {
                    diverged_decisions += 1;
                }
            }
        }
        let divergence_rate = if total_decisions > 0 {
            diverged_decisions as f64 / total_decisions as f64
        } else {
            0.0
        };

        let current = self
            .task_window_stats(start_current, now)
            .await
            .unwrap_or_default();
        let previous = self
            .task_window_stats(start_previous, start_current)
            .await
            .unwrap_or_default();

        let observed_days = match self
            .earliest_event_time_by_type(EventType::PolicyDecision)
            .await?
        {
            Some(first) => (now - first).num_seconds().max(0) as f64 / 86_400.0,
            None => 0.0,
        };

        Ok(PolicyGraduationReport {
            window_days,
            observed_days,
            total_decisions,
            diverged_decisions,
            divergence_rate,
            current,
            previous,
        })
    }

    /// Return canonical write-path consistency metrics from the event stream.
    ///
    /// `messages` was intentionally removed when events became canonical. The
    /// projection measured here is therefore the stable `message_id` identity
    /// carried by each conversation event. A non-zero delta identifies missing
    /// or duplicate identities without reviving the obsolete dual-write path.
    pub async fn write_consistency_report(
        &self,
        top_n_sessions: usize,
    ) -> anyhow::Result<WriteConsistencyReport> {
        let conversation_event_rows: i64 = sqlx::query_scalar(
            r#"
            SELECT COUNT(*)
            FROM events
            WHERE event_type IN ('user_message', 'assistant_response', 'tool_result')
            "#,
        )
        .fetch_one(&self.pool)
        .await
        .unwrap_or(0);

        let stable_message_rows: i64 = sqlx::query_scalar(
            r#"
            SELECT COUNT(*)
            FROM (
                SELECT session_id,
                       CAST(json_extract(data, '$.message_id') AS TEXT) AS message_id
                FROM events
                WHERE event_type IN ('user_message', 'assistant_response', 'tool_result')
                  AND json_extract(data, '$.message_id') IS NOT NULL
                  AND TRIM(CAST(json_extract(data, '$.message_id') AS TEXT)) != ''
                GROUP BY session_id, message_id
            )
            "#,
        )
        .fetch_one(&self.pool)
        .await
        .unwrap_or(0);

        let session_mismatch_count: i64 = sqlx::query_scalar(
            r#"
            SELECT COUNT(*)
            FROM (
                SELECT session_id,
                       COUNT(*) AS event_rows,
                       COUNT(DISTINCT CASE
                           WHEN json_extract(data, '$.message_id') IS NOT NULL
                            AND TRIM(CAST(json_extract(data, '$.message_id') AS TEXT)) != ''
                           THEN CAST(json_extract(data, '$.message_id') AS TEXT)
                       END) AS message_rows
                FROM events
                WHERE event_type IN ('user_message', 'assistant_response', 'tool_result')
                GROUP BY session_id
                HAVING event_rows != message_rows
            )
            "#,
        )
        .fetch_one(&self.pool)
        .await
        .unwrap_or(0);

        let top_session_drifts = if top_n_sessions == 0 {
            Vec::new()
        } else {
            sqlx::query(
                r#"
                SELECT session_id,
                       COUNT(*) AS event_rows,
                       COUNT(DISTINCT CASE
                           WHEN json_extract(data, '$.message_id') IS NOT NULL
                            AND TRIM(CAST(json_extract(data, '$.message_id') AS TEXT)) != ''
                           THEN CAST(json_extract(data, '$.message_id') AS TEXT)
                       END) AS message_rows
                FROM events
                WHERE event_type IN ('user_message', 'assistant_response', 'tool_result')
                GROUP BY session_id
                HAVING event_rows != message_rows
                ORDER BY ABS(event_rows - message_rows) DESC, session_id ASC
                LIMIT ?
                "#,
            )
            .bind(top_n_sessions as i64)
            .fetch_all(&self.pool)
            .await?
            .into_iter()
            .map(|row| {
                let message_rows = row.get::<i64, _>("message_rows");
                let event_rows = row.get::<i64, _>("event_rows");
                SessionWriteDrift {
                    session_id: row.get("session_id"),
                    message_rows: to_u64(message_rows),
                    event_rows: to_u64(event_rows),
                    delta: event_rows - message_rows,
                }
            })
            .collect()
        };

        let missing_message_id_events: i64 = sqlx::query_scalar(
            r#"
            SELECT COUNT(*)
            FROM events
            WHERE event_type IN ('user_message', 'assistant_response', 'tool_result')
              AND (
                json_extract(data, '$.message_id') IS NULL
                OR TRIM(CAST(json_extract(data, '$.message_id') AS TEXT)) = ''
              )
            "#,
        )
        .fetch_one(&self.pool)
        .await
        .unwrap_or(0);

        let stale_task_starts: i64 = sqlx::query_scalar(
            r#"
            SELECT COUNT(*)
            FROM (
                SELECT s.session_id, s.task_id
                FROM events s
                WHERE s.event_type = 'task_start'
                  AND s.task_id IS NOT NULL
                GROUP BY s.session_id, s.task_id
                HAVING NOT EXISTS (
                    SELECT 1
                    FROM events e
                    WHERE e.session_id = s.session_id
                      AND e.task_id = s.task_id
                      AND e.event_type = 'task_end'
                )
            )
            "#,
        )
        .fetch_one(&self.pool)
        .await
        .unwrap_or(0);

        Ok(WriteConsistencyReport {
            generated_at: Utc::now().to_rfc3339(),
            conversation_event_rows: to_u64(conversation_event_rows),
            missing_message_id_events: to_u64(missing_message_id_events),
            global_delta: conversation_event_rows - stable_message_rows,
            session_mismatch_count: to_u64(session_mismatch_count),
            stale_task_starts: to_u64(stale_task_starts),
            top_session_drifts,
        })
    }

    async fn task_window_stats(
        &self,
        start: DateTime<Utc>,
        end: DateTime<Utc>,
    ) -> anyhow::Result<TaskWindowStats> {
        let task_ends = self
            .query_events_by_type_between(EventType::TaskEnd, start, end)
            .await?;
        let errors = self
            .query_events_by_type_between(EventType::Error, start, end)
            .await?;

        let mut stats = TaskWindowStats {
            total: task_ends.len() as u64,
            ..TaskWindowStats::default()
        };
        for event in task_ends {
            if let Ok(data) = event.parse_data::<TaskEndData>() {
                match data.status {
                    TaskStatus::Completed => stats.completed += 1,
                    TaskStatus::Failed => stats.failed += 1,
                    TaskStatus::Cancelled => stats.cancelled += 1,
                    TaskStatus::Interrupted => stats.interrupted += 1,
                }
                match data.effective_outcome() {
                    crate::TaskOutcome::Succeeded => stats.outcome_succeeded += 1,
                    crate::TaskOutcome::Partial => stats.outcome_partial += 1,
                    crate::TaskOutcome::Failed => stats.outcome_failed += 1,
                }
                let stalled = data
                    .error
                    .as_deref()
                    .map(|e| e.to_ascii_lowercase().contains("stalled"))
                    .unwrap_or(false)
                    || data
                        .summary
                        .as_deref()
                        .map(|s| s.to_ascii_lowercase().contains("stalled"))
                        .unwrap_or(false);
                if stalled {
                    stats.stalled += 1;
                }
            } else {
                stats.outcome_unknown += 1;
            }
        }
        stats.error_events = errors.len() as u64;

        if stats.total > 0 {
            stats.completion_rate = stats.completed as f64 / stats.total as f64;
            stats.error_rate = stats.error_events as f64 / stats.total as f64;
            stats.stall_rate = stats.stalled as f64 / stats.total as f64;
            let semantic_known = stats.total.saturating_sub(stats.outcome_unknown);
            if semantic_known > 0 {
                stats.semantic_success_rate =
                    stats.outcome_succeeded as f64 / semantic_known as f64;
            }
        }

        Ok(stats)
    }

    // =========================================================================
    // Helper Methods
    // =========================================================================

    fn rows_to_events(&self, rows: Vec<sqlx::sqlite::SqliteRow>) -> anyhow::Result<Vec<Event>> {
        let mut events = Vec::new();
        for row in rows {
            let id: i64 = row.get("id");
            let session_id: String = row.get("session_id");
            let event_type_str: String = row.get("event_type");
            let data_str: String = row.get("data");
            let created_at_str: String = row.get("created_at");
            let consolidated_at_str: Option<String> = row.get("consolidated_at");
            let task_id: Option<String> = row.get("task_id");
            let tool_name: Option<String> = row.get("tool_name");
            let turn_id: Option<String> = row.get("turn_id");

            let event_type = match EventType::from_str(&event_type_str) {
                Some(et) => et,
                None => {
                    warn!("Unknown event type: {}", event_type_str);
                    continue;
                }
            };

            let data: serde_json::Value = serde_json::from_str(&data_str)?;

            let created_at = DateTime::parse_from_rfc3339(&created_at_str)
                .map(|dt| dt.with_timezone(&Utc))
                .unwrap_or_else(|_| Utc::now());

            let consolidated_at = consolidated_at_str.and_then(|s| {
                DateTime::parse_from_rfc3339(&s)
                    .ok()
                    .map(|dt| dt.with_timezone(&Utc))
            });

            events.push(Event {
                id,
                session_id,
                event_type,
                data,
                created_at,
                consolidated_at,
                task_id,
                tool_name,
                turn_id,
            });
        }
        Ok(events)
    }
}

fn to_u64(value: i64) -> u64 {
    if value <= 0 { 0 } else { value as u64 }
}

fn normalize_tool_error_text(raw: &str) -> std::borrow::Cow<'_, str> {
    crate::traits::extract_primary_message_content(raw, &[])
}

fn is_synthetic_tool_result(tr: &ToolResultData) -> bool {
    tr.succeeded()
        && tr.duration_ms == 0
        && tr.error.is_none()
        && crate::traits::message_content_is_structural_only(&tr.result, &tr.annotations)
}

/// Builder for emitting events with a consistent session context
#[derive(Clone)]
pub struct EventEmitter {
    store: Arc<EventStore>,
    session_id: String,
    current_task_id: Option<String>,
}

impl EventEmitter {
    pub fn new(store: Arc<EventStore>, session_id: impl Into<String>) -> Self {
        Self {
            store,
            session_id: session_id.into(),
            current_task_id: None,
        }
    }

    pub fn with_task_id(mut self, task_id: impl Into<String>) -> Self {
        self.current_task_id = Some(task_id.into());
        self
    }

    pub fn set_task_id(&mut self, task_id: Option<String>) {
        self.current_task_id = task_id;
    }

    pub fn task_id(&self) -> Option<&str> {
        self.current_task_id.as_deref()
    }

    pub async fn session_context_boundary(&self) -> anyhow::Result<Option<i64>> {
        self.store.session_context_boundary(&self.session_id).await
    }

    /// Emit an event with the current context
    pub async fn emit<T: serde::Serialize>(
        &self,
        event_type: EventType,
        data: T,
    ) -> anyhow::Result<i64> {
        let mut json_data = serde_json::to_value(data)?;

        // Inject task_id if present and not already in data
        if let Some(task_id) = &self.current_task_id
            && let Some(obj) = json_data.as_object_mut()
            && !obj.contains_key("task_id")
        {
            obj.insert("task_id".to_string(), serde_json::json!(task_id));
        }

        let event = Event::new(&self.session_id, event_type, json_data);
        self.store.append(event).await
    }

    pub async fn emit_admitted_tool_call(
        &self,
        mut data: ToolCallData,
        claim: &crate::TaskKernelOperationClaim,
    ) -> anyhow::Result<(i64, crate::TaskKernelAdmission)> {
        if data.task_id.is_none() {
            data.task_id = self.current_task_id.clone();
        }
        let event = Event::new(
            &self.session_id,
            EventType::ToolCall,
            serde_json::to_value(data)?,
        );
        self.store.admit_and_append_tool_call(event, claim).await
    }

    /// Emit an `llm_call` event and correlated token projection as one durable
    /// transaction. This is intentionally specialized so unrelated event
    /// writers cannot accidentally couple themselves to the projection table.
    pub async fn emit_model_call_with_token_usage(
        &self,
        mut data: LlmCallData,
        usage: Option<&TokenUsage>,
        call_id: &str,
    ) -> anyhow::Result<i64> {
        if data.task_id.trim().is_empty()
            && let Some(task_id) = &self.current_task_id
        {
            data.task_id = task_id.clone();
        }
        let event = Event::new(
            &self.session_id,
            EventType::LlmCall,
            serde_json::to_value(data)?,
        );
        self.store
            .append_llm_call_with_token_usage(event, usage, call_id)
            .await
    }

    /// Get the underlying store
    pub fn store(&self) -> Arc<EventStore> {
        self.store.clone()
    }

    /// Get the session ID
    pub fn session_id(&self) -> &str {
        &self.session_id
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ToolOutcomeEvidenceSource, ToolReceiptV1};
    use chrono::Duration;
    use serde_json::json;

    fn mandate_post_result(http_status: Option<u16>, timed_out: bool) -> ToolResultData {
        let metadata = crate::traits::ToolCallMetadata {
            outcome_status: Some(crate::traits::ToolOutcomeStatus::CompletedWithNegativeResult),
            invocation_stage: crate::traits::ToolInvocationStage::Dispatched,
            semantics: crate::traits::ToolCallSemantics::mutation_with(
                crate::traits::ToolMutationEffects::EXTERNAL_DELIVERY,
            ),
            http_status,
            timed_out,
            ..Default::default()
        };
        let mut receipt = ToolReceiptV1::from_metadata(
            &metadata,
            crate::traits::ToolOutcomeStatus::CompletedWithNegativeResult,
            ToolOutcomeEvidenceSource::ToolReported,
            None,
        );
        receipt.mandate_authority = Some(crate::traits::MandateAuthorityGrant {
            mandate_id: "mandate-synthetic".to_string(),
            mandate_version: 1,
            owner_principal_id: "principal:telegram:synthetic-user-1".to_string(),
            decision_cycle_id: "cycle-synthetic".to_string(),
            action_digest: "a".repeat(64),
            counts_toward_cycle_budget: true,
            reserved_action_attempt: 1,
            tool_call_id: Some("call-synthetic".to_string()),
        });
        ToolResultData {
            message_id: None,
            tool_call_id: "call-synthetic".to_string(),
            name: "http_request".to_string(),
            result: String::new(),
            success: false,
            duration_ms: 0,
            error: None,
            task_id: None,
            receipt: Some(receipt),
            ..serde_json::from_value(json!({
                "tool_call_id": "call-synthetic",
                "name": "http_request",
                "result": "",
                "success": false,
                "duration_ms": 0
            }))
            .unwrap()
        }
    }

    /// A 4xx answer is a refusal: the mandate ledger records it as failed,
    /// not as an outcome that needs checking on the account.
    #[test]
    fn a_refused_mandate_post_is_failed_and_an_unanswered_one_stays_ambiguous() {
        let status = |http_status, timed_out| {
            mandate_projection_from_tool_result(
                &mandate_post_result(http_status, timed_out),
                "2026-11-10T00:00:00Z",
            )
            .unwrap()
            .unwrap()
            .status
        };
        assert_eq!(status(Some(400), false), "failed");
        assert_eq!(status(Some(403), false), "failed");
        assert_eq!(status(Some(503), false), "ambiguous");
        assert_eq!(status(None, true), "ambiguous");
        assert_eq!(status(Some(400), true), "ambiguous");
    }

    /// Only a strictly successful mutation projects its created id, and only
    /// when the id is canonical.
    #[test]
    fn a_created_id_projects_only_from_a_strict_success() {
        let projected = |http_status: u16, id: &str| {
            let mut result = mandate_post_result(Some(http_status), false);
            let receipt = result.receipt.as_mut().unwrap();
            receipt.outcome_status = crate::traits::ToolOutcomeStatus::Succeeded;
            receipt.created_resource_id = Some(id.to_string());
            mandate_projection_from_tool_result(&result, "2026-11-10T00:00:00Z")
                .unwrap()
                .unwrap()
                .created_resource_id
        };
        assert_eq!(
            projected(201, "synthetic-post-9").as_deref(),
            Some("synthetic-post-9")
        );
        assert_eq!(projected(202, "synthetic-post-9"), None);
        assert_eq!(projected(201, "not canonical"), None);
        assert_eq!(projected(201, &"x".repeat(65)), None);
        let refused = mandate_projection_from_tool_result(
            &mandate_post_result(Some(400), false),
            "2026-11-10T00:00:00Z",
        )
        .unwrap()
        .unwrap();
        assert_eq!(refused.created_resource_id, None);
    }

    async fn setup_store() -> (EventStore, tempfile::NamedTempFile) {
        let db_file = tempfile::NamedTempFile::new().expect("temp db file");
        let db_url = format!("sqlite:{}", db_file.path().display());
        let pool = SqlitePool::connect(&db_url).await.expect("connect sqlite");
        let store = EventStore::new(pool).await.expect("init event store");
        (store, db_file)
    }

    async fn append_spawn_task_start(
        store: &EventStore,
        session: &str,
        task: &str,
        turn: &str,
        spawned_by: Option<crate::TaskRef>,
    ) {
        let mut event = Event::new(
            session,
            EventType::TaskStart,
            serde_json::to_value(crate::TaskStartData {
                task_id: task.to_string(),
                description: "synthetic".to_string(),
                parent_task_id: None,
                user_message: None,
                turn_id: Some(turn.to_string()),
                spawned_by,
                call_record_coverage: Some(crate::TaskStartData::CALL_RECORD_COVERAGE),
            })
            .unwrap(),
        );
        event.task_id = Some(task.to_string());
        event.turn_id = Some(turn.to_string());
        store.append(event).await.expect("append task start");
    }

    #[tokio::test]
    async fn restart_replay_tree_requires_known_read_only_calls() {
        use crate::ToolCallDeclaredEffects;
        for effects in [
            Some(ToolCallDeclaredEffects {
                read_only: true,
                ..Default::default()
            }),
            Some(ToolCallDeclaredEffects {
                read_only: true,
                spawns_child_agents: true,
                ..Default::default()
            }),
            Some(ToolCallDeclaredEffects {
                read_only: true,
                mutation_effects: crate::traits::ToolMutationEffects::EXTERNAL_DELIVERY,
                ..Default::default()
            }),
            Some(ToolCallDeclaredEffects::default()),
            None,
            Some(ToolCallDeclaredEffects {
                read_only: true,
                egress: true,
                ..Default::default()
            }),
            Some(ToolCallDeclaredEffects {
                read_only: true,
                destructive: true,
                ..Default::default()
            }),
        ] {
            let (store, _file) = setup_store().await;
            let roots = vec![
                "synthetic-root".to_string(),
                "synthetic-sibling".to_string(),
            ];
            assert!(store.task_tree_is_effect_free(&roots, &[]).await.unwrap());
            // A sibling in the goal run spawns a child in a different session,
            // which spawns another child: inspect the entire transitive tree.
            for (child, parent) in [
                ("synthetic-child", "synthetic-sibling"),
                ("synthetic-grandchild", "synthetic-child"),
            ] {
                append_spawn_task_start(
                    &store,
                    "synthetic-child-session",
                    child,
                    child,
                    Some(crate::TaskRef {
                        session_id: "synthetic-session".into(),
                        task_id: parent.into(),
                    }),
                )
                .await;
            }
            let mut call = ToolCallData::from_tool_call(
                "synthetic-call",
                "synthetic-tool",
                serde_json::json!({}),
                Some("synthetic-grandchild".into()),
            );
            call.declared_effects = effects;
            let mut event = Event::new(
                "synthetic-child-session",
                EventType::ToolCall,
                serde_json::to_value(call).unwrap(),
            );
            event.task_id = Some("synthetic-grandchild".into());
            store.append(event).await.unwrap();
            let expected = effects.is_some_and(|e| {
                e.read_only && !e.egress && !e.destructive && e.mutation_effects.is_empty()
            });
            assert_eq!(
                store.task_tree_is_effect_free(&roots, &[]).await.unwrap(),
                expected
            );
            // The root alone has no link to the sibling's tree.
            assert!(
                store
                    .task_tree_is_effect_free(&roots[..1], &[])
                    .await
                    .unwrap()
            );
        }
    }

    /// A goal's task lead runs under its own task id in its own session,
    /// with no `spawned_by` link to the work task: a write it made is found
    /// through its worker session, so the tree is not called effect-free
    /// (live 2026-12-05: a scheduled run's task lead wrote a blog post).
    #[tokio::test]
    async fn restart_replay_tree_reads_a_task_leads_own_session() {
        let (store, _file) = setup_store().await;
        let roots = vec!["synthetic-work-task".to_string()];
        let lead_session = "specialist:task_lead:synthetic-lead".to_string();
        append_spawn_task_start(&store, &lead_session, "synthetic-lead-run", "turn-1", None).await;
        let mut call = ToolCallData::from_tool_call(
            "synthetic-write",
            "write_file",
            serde_json::json!({}),
            Some("synthetic-lead-run".into()),
        );
        call.declared_effects = Some(crate::ToolCallDeclaredEffects {
            mutation_effects: crate::traits::ToolMutationEffects::LOCAL_WORKSPACE_WRITE,
            ..Default::default()
        });
        let mut event = Event::new(
            &lead_session,
            EventType::ToolCall,
            serde_json::to_value(call).unwrap(),
        );
        event.task_id = Some("synthetic-lead-run".into());
        store.append(event).await.unwrap();
        // The work task alone shows nothing; its worker session shows the write.
        assert!(store.task_tree_is_effect_free(&roots, &[]).await.unwrap());
        assert!(
            !store
                .task_tree_is_effect_free(&roots, std::slice::from_ref(&lead_session))
                .await
                .unwrap()
        );
    }

    /// A run from a binary that did not record every call (a memory save
    /// the kernel ran itself left no `ToolCall`) proves nothing by its
    /// missing records; one with coverage and only read-only calls does.
    #[tokio::test]
    async fn restart_replay_tree_requires_call_record_coverage() {
        let session = "synthetic-session";
        let task = "synthetic-run";
        for coverage in [
            None,
            Some(0),
            Some(crate::TaskStartData::CALL_RECORD_COVERAGE),
        ] {
            let (store, _file) = setup_store().await;
            let mut event = Event::new(
                session,
                EventType::TaskStart,
                serde_json::to_value(crate::TaskStartData {
                    task_id: task.to_string(),
                    description: "synthetic".to_string(),
                    parent_task_id: None,
                    user_message: None,
                    turn_id: Some("turn-1".to_string()),
                    spawned_by: None,
                    call_record_coverage: coverage,
                })
                .unwrap(),
            );
            event.task_id = Some(task.to_string());
            store.append(event).await.unwrap();
            let mut call = ToolCallData::from_tool_call(
                "synthetic-recall",
                "synthetic-recall-tool",
                serde_json::json!({}),
                Some(task.into()),
            );
            call.declared_effects = Some(crate::ToolCallDeclaredEffects {
                read_only: true,
                ..Default::default()
            });
            let mut event = Event::new(
                session,
                EventType::ToolCall,
                serde_json::to_value(call).unwrap(),
            );
            event.task_id = Some(task.into());
            store.append(event).await.unwrap();
            let roots = vec![task.to_string()];
            assert_eq!(
                store.task_tree_is_effect_free(&roots, &[]).await.unwrap(),
                coverage.is_some_and(|c| c >= 1),
                "coverage {coverage:?}"
            );
        }
    }

    /// A requested stop's run may go on only when every call that could
    /// change something has a settled result: one cut off in flight (no
    /// result) or still running in the background leaves it in doubt. A
    /// read and a write to the agent's own memory do not count.
    #[tokio::test]
    async fn restart_resume_requires_every_change_settled() {
        use crate::ToolCallDeclaredEffects;
        use crate::traits::{ToolMutationEffects, ToolOutcomeStatus};
        let write = Some(ToolCallDeclaredEffects {
            mutation_effects: ToolMutationEffects::LOCAL_WORKSPACE_WRITE,
            ..Default::default()
        });
        let memory = Some(ToolCallDeclaredEffects {
            mutation_effects: ToolMutationEffects::MEMORY_WRITE,
            ..Default::default()
        });
        let read = Some(ToolCallDeclaredEffects {
            read_only: true,
            ..Default::default()
        });
        for (effects, result, settled) in [
            (write, Some(ToolOutcomeStatus::Succeeded), true),
            (write, Some(ToolOutcomeStatus::FailedPermanent), true),
            (write, Some(ToolOutcomeStatus::Backgrounded), false),
            (write, None, false),
            (None, None, false),
            (memory, None, true),
            (read, None, true),
        ] {
            let (store, _file) = setup_store().await;
            let roots = vec!["synthetic-work-task".to_string()];
            let lead_session = "specialist:task_lead:synthetic-lead".to_string();
            append_spawn_task_start(&store, &lead_session, "synthetic-lead-run", "turn-1", None)
                .await;
            // The change is made by a sub-agent of the lead, in its own session.
            append_spawn_task_start(
                &store,
                "synthetic-child-session",
                "synthetic-child",
                "turn-2",
                Some(crate::TaskRef {
                    session_id: lead_session.clone(),
                    task_id: "synthetic-lead-run".into(),
                }),
            )
            .await;
            let mut call = ToolCallData::from_tool_call(
                "synthetic-call",
                "synthetic-tool",
                serde_json::json!({}),
                Some("synthetic-child".into()),
            );
            call.declared_effects = effects;
            let mut event = Event::new(
                "synthetic-child-session",
                EventType::ToolCall,
                serde_json::to_value(call).unwrap(),
            );
            event.task_id = Some("synthetic-child".into());
            store.append(event).await.unwrap();
            if let Some(status) = result {
                let metadata = crate::traits::ToolCallMetadata {
                    outcome_status: Some(status),
                    invocation_stage: crate::traits::ToolInvocationStage::Dispatched,
                    ..Default::default()
                };
                let receipt = ToolReceiptV1::from_metadata(
                    &metadata,
                    status,
                    ToolOutcomeEvidenceSource::ToolReported,
                    None,
                );
                let mut data: ToolResultData = serde_json::from_value(json!({
                    "tool_call_id": "synthetic-call",
                    "name": "synthetic-tool",
                    "result": "",
                    "success": status == ToolOutcomeStatus::Succeeded,
                    "duration_ms": 0
                }))
                .unwrap();
                data.task_id = Some("synthetic-child".into());
                data.receipt = Some(receipt);
                let mut event = Event::new(
                    "synthetic-child-session",
                    EventType::ToolResult,
                    serde_json::to_value(data).unwrap(),
                );
                event.task_id = Some("synthetic-child".into());
                store.append(event).await.unwrap();
            }
            let case = format!("{effects:?} {result:?}");
            assert_eq!(
                store
                    .task_tree_changes_settled(&roots, std::slice::from_ref(&lead_session))
                    .await
                    .unwrap(),
                settled,
                "{case}"
            );
            // The tree holds the lead's run and its sub-agent's.
            let runs = store
                .restart_tree_runs(&roots, std::slice::from_ref(&lead_session))
                .await
                .unwrap()
                .unwrap();
            let mut ids: Vec<_> = runs.into_iter().map(|run| run.task_id).collect();
            ids.sort();
            assert_eq!(ids, ["synthetic-child", "synthetic-lead-run"], "{case}");
        }
    }

    #[tokio::test]
    async fn restart_replay_tree_count_bound_fails_closed() {
        let (store, _file) = setup_store().await;
        let roots = (0..1025)
            .map(|n| format!("synthetic-{n}"))
            .collect::<Vec<_>>();
        assert!(!store.task_tree_is_effect_free(&roots, &[]).await.unwrap());
    }

    /// Following a spawn link is an index lookup, never a parse of every
    /// run's start event.
    #[tokio::test]
    async fn spawned_children_reads_the_spawned_by_index() {
        let (store, _database) = setup_store().await;
        let plan = sqlx::query_as::<_, (i64, i64, i64, String)>(
            "EXPLAIN QUERY PLAN SELECT session_id, task_id FROM events \
             WHERE event_type = 'task_start' AND task_id IS NOT NULL \
               AND json_extract(data, '$.spawned_by.task_id') = ? \
             ORDER BY id ASC",
        )
        .bind("task-parent")
        .fetch_all(&store.pool)
        .await
        .unwrap();
        let details = plan.into_iter().map(|row| row.3).collect::<Vec<_>>();
        assert!(
            details
                .iter()
                .any(|detail| detail.contains("USING INDEX idx_events_spawned_by")),
            "{details:?}"
        );
    }

    /// A parent finds the runs it spawned through the typed link, across
    /// sessions, and turns map to the tasks they started.
    #[tokio::test]
    async fn spawned_children_and_turn_tasks_follow_typed_links() {
        let (store, _database) = setup_store().await;
        let parent = crate::TaskRef {
            session_id: "telegram:synthetic-user-1".to_string(),
            task_id: "task-parent".to_string(),
        };
        append_spawn_task_start(&store, &parent.session_id, "task-parent", "turn-1", None).await;
        append_spawn_task_start(
            &store,
            "specialist:a",
            "task-child-a",
            "turn-a",
            Some(parent.clone()),
        )
        .await;
        append_spawn_task_start(
            &store,
            "specialist:b",
            "task-child-b",
            "turn-b",
            Some(parent.clone()),
        )
        .await;
        append_spawn_task_start(&store, "specialist:c", "task-unrelated", "turn-c", None).await;

        let children = store.spawned_children("task-parent").await.unwrap();
        assert_eq!(
            children,
            vec![
                crate::TaskRef {
                    session_id: "specialist:a".to_string(),
                    task_id: "task-child-a".to_string(),
                },
                crate::TaskRef {
                    session_id: "specialist:b".to_string(),
                    task_id: "task-child-b".to_string(),
                },
            ]
        );
        assert!(
            store
                .spawned_children("task-child-a")
                .await
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            store
                .task_ids_for_turns(
                    &parent.session_id,
                    &["turn-1".to_string(), "turn-x".to_string()]
                )
                .await
                .unwrap(),
            vec!["task-parent".to_string()]
        );
        assert!(
            store
                .task_ids_for_turns("specialist:a", &[])
                .await
                .unwrap()
                .is_empty()
        );
    }

    /// Only the owner's messages count, the latest one, in that chat only.
    #[tokio::test]
    async fn last_owner_message_at_reads_the_owners_latest_message() {
        let (store, _database) = setup_store().await;
        assert!(store.last_owner_message_at("chat").await.unwrap().is_none());
        let at = Utc::now() - Duration::minutes(5);
        for (session, role, offset) in [
            ("chat", "owner", 0),
            ("chat", "guest", 3),
            ("other", "owner", 4),
            ("chat", "continuation", 4),
        ] {
            // A runtime continuation is stored as an owner message; it is
            // not the owner writing.
            let data = if role == "continuation" {
                json!({"content": "synthetic continuation", "user_role": "owner",
                       "annotations": [{"type": "internal_continuation"}]})
            } else {
                json!({"content": "synthetic message", "user_role": role})
            };
            let mut event = Event::new(session, EventType::UserMessage, data);
            event.created_at = at + Duration::minutes(offset);
            store.append(event).await.unwrap();
        }
        let last = store.last_owner_message_at("chat").await.unwrap().unwrap();
        assert_eq!(last.timestamp(), at.timestamp());
    }

    #[tokio::test]
    async fn recent_events_select_latest_appends_regardless_of_timestamps() {
        for offsets in [[0, 0, 0, 0], [30, 10, 20, 0]] {
            let (store, _database) = setup_store().await;
            let timestamp = Utc::now();
            let mut ids = Vec::new();
            for offset in offsets {
                let mut event = Event::new(
                    "session-ordering",
                    EventType::UserMessage,
                    json!({"content": "synthetic message"}),
                );
                event.created_at = timestamp + Duration::seconds(offset);
                ids.push(store.append(event).await.expect("append event"));
            }
            store
                .append(Event::new(
                    "session-other",
                    EventType::UserMessage,
                    json!({"content": "unrelated message"}),
                ))
                .await
                .expect("append unrelated event");

            for limit in [0, 1, 2, 4, 10] {
                let events = store
                    .query_recent_events("session-ordering", limit)
                    .await
                    .expect("query recent events");
                assert_eq!(
                    events.iter().map(|event| event.id).collect::<Vec<_>>(),
                    ids[ids.len().saturating_sub(limit)..],
                    "latest appends must be returned in insertion order: offsets={offsets:?}, limit={limit}",
                );
            }
        }
    }

    #[tokio::test]
    async fn recent_task_ends_select_latest_append_not_latest_timestamp() {
        let (store, _database) = setup_store().await;
        let timestamp = Utc::now();
        for (task, offset) in [("task-first", 30), ("task-second", 0)] {
            append_task_end(
                &store,
                "session-ordering",
                task,
                TaskStatus::Completed,
                timestamp + Duration::seconds(offset),
                None,
                Some("synthetic completion"),
            )
            .await;
        }
        let ends = store
            .query_recent_task_ends("session-ordering", false, 1)
            .await
            .unwrap();
        assert_eq!(ends[0].task_id.as_deref(), Some("task-second"));
    }

    #[tokio::test]
    async fn task_event_queries_preserve_append_order_regardless_of_timestamps() {
        for offsets in [[0, 0, 0, 0], [30, 10, 20, 0]] {
            let (store, _database) = setup_store().await;
            let timestamp = Utc::now();
            let mut task_ids = Vec::new();
            let mut session_task_ids = Vec::new();
            for (index, offset) in offsets.into_iter().enumerate() {
                let session_id = if index == 1 {
                    "session-other"
                } else {
                    "session-ordering"
                };
                let mut event = Event::new(
                    session_id,
                    EventType::UserMessage,
                    json!({"content": "synthetic message", "task_id": "task-ordering"}),
                );
                event.created_at = timestamp + Duration::seconds(offset);
                let id = store.append(event).await.expect("append event");
                task_ids.push(id);
                if session_id == "session-ordering" {
                    session_task_ids.push(id);
                }
            }
            store
                .append(Event::new(
                    "session-ordering",
                    EventType::UserMessage,
                    json!({"content": "unrelated task", "task_id": "task-other"}),
                ))
                .await
                .expect("append unrelated task event");

            let events = store
                .query_task_events("task-ordering")
                .await
                .expect("query task events");
            assert_eq!(
                events.iter().map(|event| event.id).collect::<Vec<_>>(),
                task_ids,
                "task history must preserve insertion order: offsets={offsets:?}",
            );
            let events = store
                .query_task_events_for_session("session-ordering", "task-ordering")
                .await
                .expect("query session task events");
            assert_eq!(
                events.iter().map(|event| event.id).collect::<Vec<_>>(),
                session_task_ids,
                "session task history must preserve insertion order: offsets={offsets:?}",
            );
        }
    }

    #[test]
    fn receipt_predicate_accepts_typed_negative_process_evidence() {
        let metadata = crate::traits::ToolCallMetadata {
            outcome_status: Some(crate::traits::ToolOutcomeStatus::CompletedWithNegativeResult),
            invocation_stage: crate::traits::ToolInvocationStage::Dispatched,
            receipt_kind: crate::traits::ToolReceiptKind::Process,
            exit_code: Some(1),
            semantics: crate::traits::ToolCallSemantics::observation(),
            result_provenance: Some(
                crate::traits::ToolResultProvenance::from_authoritative_result(
                    "[exit code: 1]",
                    &crate::traits::ToolCallMetadata::default(),
                    crate::traits::ToolResultContentSource::ToolOutput,
                ),
            ),
            ..crate::traits::ToolCallMetadata::default()
        };
        let result = ToolResultData {
            message_id: None,
            tool_call_id: "call-negative".to_string(),
            name: "run_command".to_string(),
            result: "[exit code: 1]".to_string(),
            success: false,
            duration_ms: 1,
            error: None,
            task_id: None,
            annotations: Vec::new(),
            turn_id: None,
            attachments: Vec::new(),
            receipt: Some(ToolReceiptV1::from_metadata(
                &metadata,
                crate::traits::ToolOutcomeStatus::CompletedWithNegativeResult,
                ToolOutcomeEvidenceSource::StructuredMetadata,
                None,
            )),
        };
        let predicate = crate::traits::RequestReceiptPredicate {
            tool_names: vec!["run_command".to_string()],
            exit_codes: vec![1],
            outcome_statuses: vec![crate::traits::ToolOutcomeStatus::CompletedWithNegativeResult],
            requires_output: true,
            ..crate::traits::RequestReceiptPredicate::default()
        };
        assert!(receipt_matches_predicate(&result, &predicate));
    }

    #[tokio::test]
    async fn receipt_closure_rejects_duplicate_bounded_invocations() {
        let (store, _database) = setup_store().await;
        let session_id = "session-cardinality";
        let task_id = "task-cardinality";
        let predicate = crate::traits::RequestReceiptPredicate {
            tool_names: vec!["terminal".to_string()],
            outcome_statuses: vec![crate::traits::ToolOutcomeStatus::Succeeded],
            max_invocations: Some(1),
            ..crate::traits::RequestReceiptPredicate::default()
        };
        let decision = DecisionPointData {
            decision_type: DecisionType::ExecutionPlanningGate,
            task_id: task_id.to_string(),
            iteration: 0,
            severity: crate::DiagnosticSeverity::Info,
            code: None,
            metadata: serde_json::json!({
                "completion_contract": {
                    "expects_mutation": false,
                    "requires_observation": false,
                    "evidence_requirements": [],
                    "required_invocations": [predicate]
                }
            }),
            summary: "synthetic contract".to_string(),
        };
        store
            .append(Event::new(
                session_id,
                EventType::DecisionPoint,
                serde_json::to_value(decision).expect("decision JSON"),
            ))
            .await
            .expect("append contract");

        for call_id in ["call-one", "call-two"] {
            let metadata = crate::traits::ToolCallMetadata {
                outcome_status: Some(crate::traits::ToolOutcomeStatus::Succeeded),
                invocation_stage: crate::traits::ToolInvocationStage::Dispatched,
                semantics: crate::traits::ToolCallSemantics::observation(),
                ..crate::traits::ToolCallMetadata::default()
            };
            let result = ToolResultData {
                message_id: None,
                tool_call_id: call_id.to_string(),
                name: "terminal".to_string(),
                result: "ok".to_string(),
                success: true,
                duration_ms: 1,
                error: None,
                task_id: Some(task_id.to_string()),
                annotations: Vec::new(),
                turn_id: None,
                attachments: Vec::new(),
                receipt: Some(ToolReceiptV1::from_metadata(
                    &metadata,
                    crate::traits::ToolOutcomeStatus::Succeeded,
                    ToolOutcomeEvidenceSource::StructuredMetadata,
                    None,
                )),
            };
            store
                .append(Event::new(
                    session_id,
                    EventType::ToolResult,
                    serde_json::to_value(result).expect("result JSON"),
                ))
                .await
                .expect("append result");
        }

        let closure = store
            .task_receipt_closure(session_id, task_id)
            .await
            .expect("closure");
        assert_eq!(closure.required, 1);
        assert_eq!(closure.satisfied, 1);
        assert_eq!(closure.cardinality_violations, 1);
        assert!(!closure.fulfilled());
    }

    #[tokio::test]
    async fn receipt_closure_uses_typed_contract_event_without_diagnostics() {
        let (store, _database) = setup_store().await;
        let session_id = "session-typed-contract";
        let task_id = "task-typed-contract";
        let predicate = crate::traits::RequestReceiptPredicate {
            tool_names: vec!["terminal".to_string()],
            outcome_statuses: vec![crate::traits::ToolOutcomeStatus::Succeeded],
            max_invocations: Some(1),
            ..crate::traits::RequestReceiptPredicate::default()
        };
        let contract = crate::traits::RequestCompletionContract {
            scope_task_id: Some(task_id.to_string()),
            adopted_from_task_ids: Vec::new(),
            task_kind: crate::traits::RequestTaskKind::Check,
            expects_mutation: false,
            required_mutation_effects: crate::traits::ToolMutationEffects::NONE,
            forbids_mutation: false,
            forbids_tool_use: false,
            allowed_tool_names: Vec::new(),
            forbidden_tool_scopes: Vec::new(),
            dispatch_stop_rules: Vec::new(),
            required_response_fields: Vec::new(),
            response_contract: None,
            forbidden_actions: Vec::new(),
            requires_observation: true,
            requires_reverification_after_mutation: false,
            explicit_verification_requested: true,
            minimum_sources: 0,
            requires_primary_sources: false,
            requires_exact_history: false,
            evidence_requirements: vec![crate::traits::RequestEvidenceRequirement {
                summary: "one terminal observation".to_string(),
                acceptable_scopes: Vec::new(),
                purpose: crate::traits::EvidencePurpose::Outcome,
                minimum_authority: crate::traits::EvidenceAuthority::Direct,
                temporal_scope: crate::traits::EvidenceTemporalScope::Current,
                required_content_markers: Vec::new(),
                receipt: Some(predicate.clone()),
                target: None,
            }],
            adopted_evidence_bindings: Vec::new(),
            verification_targets: Vec::new(),
            owner_units: Vec::new(),
        };
        store
            .append(Event::new(
                session_id,
                EventType::TaskContractCompiled,
                serde_json::to_value(TaskContractCompiledData {
                    schema_version: TaskContractCompiledData::SCHEMA_VERSION,
                    task_id: task_id.to_string(),
                    contract,
                    required_invocations: vec![predicate],
                })
                .expect("typed contract JSON"),
            ))
            .await
            .expect("append typed contract");

        let metadata = crate::traits::ToolCallMetadata {
            outcome_status: Some(crate::traits::ToolOutcomeStatus::Succeeded),
            invocation_stage: crate::traits::ToolInvocationStage::Dispatched,
            semantics: crate::traits::ToolCallSemantics::observation(),
            ..crate::traits::ToolCallMetadata::default()
        };
        let result = ToolResultData {
            message_id: None,
            tool_call_id: "call-typed-contract".to_string(),
            name: "terminal".to_string(),
            result: "typed observation".to_string(),
            success: true,
            duration_ms: 1,
            error: None,
            task_id: Some(task_id.to_string()),
            annotations: Vec::new(),
            turn_id: None,
            attachments: Vec::new(),
            receipt: Some(ToolReceiptV1::from_metadata(
                &metadata,
                crate::traits::ToolOutcomeStatus::Succeeded,
                ToolOutcomeEvidenceSource::StructuredMetadata,
                None,
            )),
        };
        store
            .append(Event::new(
                session_id,
                EventType::ToolResult,
                serde_json::to_value(result).expect("result JSON"),
            ))
            .await
            .expect("append result");

        let closure = store
            .task_receipt_closure(session_id, task_id)
            .await
            .expect("closure");
        assert!(closure.contract_present);
        assert_eq!(closure.required, 1);
        assert_eq!(closure.satisfied, 1);
        assert_eq!(closure.evidence_required, 1);
        assert_eq!(closure.evidence_satisfied, 1);
        assert!(closure.fulfilled());
    }

    #[tokio::test]
    async fn latest_task_tool_result_reads_the_durable_terminal_boundary() {
        let (store, _database) = setup_store().await;
        let session_id = "session-latest-result";
        let task_id = "task-latest-result";
        for content in ["first result", "terminal result"] {
            let metadata = crate::traits::ToolCallMetadata {
                outcome_status: Some(crate::traits::ToolOutcomeStatus::Succeeded),
                exit_code: Some(0),
                ..crate::traits::ToolCallMetadata::default()
            };
            let receipt = ToolReceiptV1::from_metadata(
                &metadata,
                crate::traits::ToolOutcomeStatus::Succeeded,
                ToolOutcomeEvidenceSource::StructuredMetadata,
                None,
            );
            let result = ToolResultData {
                message_id: None,
                tool_call_id: format!("call-{content}"),
                name: "terminal".to_string(),
                result: content.to_string(),
                success: true,
                duration_ms: 1,
                error: None,
                task_id: Some(task_id.to_string()),
                annotations: Vec::new(),
                turn_id: None,
                attachments: Vec::new(),
                receipt: Some(receipt),
            };
            store
                .append(Event::new(
                    session_id,
                    EventType::ToolResult,
                    serde_json::to_value(result).expect("tool result JSON"),
                ))
                .await
                .expect("append tool result");
        }

        // A later rejected proposal is not allowed to erase the durable
        // dispatched observation used by lifecycle recovery.
        let blocked_metadata = crate::traits::ToolCallMetadata {
            outcome_status: Some(crate::traits::ToolOutcomeStatus::Blocked),
            invocation_stage: crate::traits::ToolInvocationStage::RejectedBeforeDispatch,
            contract_rejected: true,
            ..crate::traits::ToolCallMetadata::default()
        };
        let blocked = ToolResultData {
            message_id: None,
            tool_call_id: "call-blocked-after-terminal".to_string(),
            name: "terminal".to_string(),
            result: "proposal rejected before dispatch".to_string(),
            success: false,
            duration_ms: 0,
            error: Some("blocked".to_string()),
            task_id: Some(task_id.to_string()),
            annotations: Vec::new(),
            turn_id: None,
            attachments: Vec::new(),
            receipt: Some(ToolReceiptV1::from_metadata(
                &blocked_metadata,
                crate::traits::ToolOutcomeStatus::Blocked,
                ToolOutcomeEvidenceSource::StructuredMetadata,
                None,
            )),
        };
        store
            .append(Event::new(
                session_id,
                EventType::ToolResult,
                serde_json::to_value(blocked).expect("blocked result JSON"),
            ))
            .await
            .expect("append blocked result");

        let latest = store
            .latest_task_tool_result(session_id, task_id)
            .await
            .expect("query latest result")
            .expect("latest result");
        assert_eq!(latest.result, "proposal rejected before dispatch");
        assert!(!latest.completed_observation());
        let completed = store
            .latest_completed_task_tool_result(session_id, task_id)
            .await
            .expect("query completed result")
            .expect("completed result");
        assert_eq!(completed.result, "terminal result");
        assert!(completed.completed_observation());
    }

    #[tokio::test]
    async fn generated_response_identity_is_bounded_by_dispatch_watermark() {
        let (store, _database) = setup_store().await;
        let content = "synthetic identical response";
        for (task_id, message_id) in [("task-old", "response-old")] {
            store
                .append(Event::new(
                    "session-a",
                    EventType::AssistantResponse,
                    json!({
                        "task_id": task_id,
                        "turn_id": "turn-old",
                        "message_id": message_id,
                        "content": content,
                        "model": "test",
                        "referenced_receipts": []
                    }),
                ))
                .await
                .unwrap();
        }
        let watermark = store.event_watermark().await.unwrap();
        store
            .append(Event::new(
                "session-a",
                EventType::AssistantResponse,
                json!({
                    "task_id": "task-current",
                    "turn_id": "turn-current",
                    "message_id": "response-current",
                    "content": content,
                    "model": "test",
                    "referenced_receipts": []
                }),
            ))
            .await
            .unwrap();

        let generated = store
            .generated_response_after("session-a", watermark, content)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(generated.response_id, "response-current");
        assert_eq!(generated.task_id, "task-current");
        assert_eq!(generated.turn_id.as_deref(), Some("turn-current"));
    }

    #[tokio::test]
    async fn generated_response_selection_ignores_later_internal_response() {
        let (store, _database) = setup_store().await;
        let watermark = store.event_watermark().await.unwrap();
        for (task_id, message_id, content) in [
            (
                "task-returned",
                "response-returned",
                "returned to transport",
            ),
            (
                "task-internal",
                "response-internal",
                "later internal response",
            ),
        ] {
            store
                .append(Event::new(
                    "session-a",
                    EventType::AssistantResponse,
                    json!({
                        "task_id": task_id,
                        "turn_id": format!("turn-{task_id}"),
                        "message_id": message_id,
                        "content": content,
                        "model": "test",
                        "referenced_receipts": []
                    }),
                ))
                .await
                .unwrap();
        }

        let generated = store
            .generated_response_after("session-a", watermark, "returned to transport")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(generated.response_id, "response-returned");
        assert_eq!(generated.task_id, "task-returned");
    }

    #[tokio::test]
    async fn ingress_capture_collects_only_causally_scoped_session_responses() {
        let (store, _database) = setup_store().await;
        let store = Arc::new(store);
        let ((), captured) = capture_generated_responses("session-a", async {
            for (session_id, task_id, message_id, content) in [
                ("session-a", "task-a", "response-a", "returned response"),
                ("session-b", "task-b", "response-b", "unrelated response"),
            ] {
                store
                    .append(Event::new(
                        session_id,
                        EventType::AssistantResponse,
                        json!({
                            "task_id": task_id,
                            "turn_id": format!("turn-{task_id}"),
                            "message_id": message_id,
                            "content": content,
                            "disposition": if session_id == "session-a" {
                                "background_handoff"
                            } else {
                                "terminal"
                            },
                            "referenced_receipts": []
                        }),
                    ))
                    .await
                    .unwrap();
            }
            let background_store = Arc::clone(&store);
            tokio::spawn(async move {
                background_store
                    .append(Event::new(
                        "session-a",
                        EventType::AssistantResponse,
                        json!({
                            "task_id": "task-background",
                            "turn_id": "turn-background",
                            "message_id": "response-background",
                            "content": "background response",
                            "referenced_receipts": []
                        }),
                    ))
                    .await
                    .unwrap();
            })
            .await
            .unwrap();
        })
        .await;

        assert_eq!(captured.len(), 1);
        assert_eq!(captured[0].content, "returned response");
        assert_eq!(captured[0].response.response_id, "response-a");
        assert_eq!(captured[0].response.task_id, "task-a");
        assert_eq!(
            captured[0].response.disposition,
            crate::AssistantResponseDisposition::BackgroundHandoff
        );
    }

    #[tokio::test]
    async fn completion_proof_references_only_graph_satisfying_receipts() {
        let (store, _database) = setup_store().await;
        for (call_id, obligations) in [
            ("receipt-incidental", json!([])),
            (
                "receipt-proof",
                json!(["task:synthetic-task/obligation:evidence:0"]),
            ),
        ] {
            store
                .append(Event::new(
                    "session-a",
                    EventType::ToolResult,
                    json!({
                        "task_id": "synthetic-task",
                        "tool_call_id": call_id,
                        "name": "read_file",
                        "result": "synthetic",
                        "success": true,
                        "duration_ms": 1,
                        "receipt": {
                            "schema_version": crate::ToolReceiptV1::SCHEMA_VERSION,
                            "result_provenance": {"result_id": format!("result:{call_id}")},
                            "completion_obligation_ids": obligations
                        }
                    }),
                ))
                .await
                .unwrap();
        }

        let proof = store
            .task_completion_proof_references("synthetic-task")
            .await
            .unwrap();
        assert_eq!(proof.len(), 1);
        assert_eq!(proof[0].receipt_id, "receipt-proof");
        assert_eq!(
            proof[0].obligation_ids,
            ["task:synthetic-task/obligation:evidence:0"]
        );
    }

    async fn append_child_receipt(
        store: &EventStore,
        session: &str,
        task: &str,
        call_id: &str,
        path: &str,
        outcome: crate::traits::ToolOutcomeStatus,
    ) {
        let call = ToolCallData {
            tool_call_id: call_id.to_string(),
            name: "read_file".to_string(),
            arguments: json!({"path": path}),
            summary: None,
            task_id: Some(task.to_string()),
            idempotency_key: None,
            policy_rev: None,
            risk_score: None,
            stable_operation_key: None,
            obligation_ids: vec![format!("task:{task}/obligation:checklist:0")],
            max_operation_attempts: None,
            max_operation_invocations: None,
            operation_lineage: None,
            turn_id: None,
            declared_effects: None,
        };
        store
            .append(Event::new(
                session,
                EventType::ToolCall,
                serde_json::to_value(&call).unwrap(),
            ))
            .await
            .unwrap();
        let mut semantics = crate::traits::ToolCallSemantics::observation()
            .with_verification_mode(crate::traits::ToolVerificationMode::ResultContent);
        semantics.target_hints.push(
            crate::traits::ToolTargetHint::new(crate::traits::ToolTargetHintKind::Path, path)
                .unwrap(),
        );
        let metadata = crate::traits::ToolCallMetadata {
            outcome_status: Some(outcome),
            semantics,
            ..crate::traits::ToolCallMetadata::default()
        };
        let mut receipt = crate::ToolReceiptV1::from_metadata(
            &metadata,
            outcome,
            crate::ToolOutcomeEvidenceSource::ToolReported,
            None,
        );
        receipt.result_provenance.result_id = Some(format!("result:{call_id}"));
        receipt.invocation_stage = crate::traits::ToolInvocationStage::Dispatched;
        receipt.completion_obligation_ids = vec![format!("task:{task}/obligation:checklist:0")];
        let result = ToolResultData {
            message_id: None,
            tool_call_id: call_id.to_string(),
            name: "read_file".to_string(),
            result: "synthetic".to_string(),
            success: outcome == crate::traits::ToolOutcomeStatus::Succeeded,
            duration_ms: 1,
            error: None,
            task_id: Some(task.to_string()),
            annotations: Vec::new(),
            turn_id: None,
            attachments: Vec::new(),
            receipt: Some(receipt),
        };
        store
            .append(Event::new(
                session,
                EventType::ToolResult,
                serde_json::to_value(&result).unwrap(),
            ))
            .await
            .unwrap();
    }

    /// A run's record includes what its sub-agents (and theirs) did
    /// successfully, by exact target and without the children's own
    /// obligations; failed calls and unrelated runs never enter it.
    #[tokio::test]
    async fn delegated_evidence_folds_sub_agent_receipts_into_the_parent() {
        use crate::traits::ToolOutcomeStatus::{FailedPermanent, Succeeded};
        let (store, _database) = setup_store().await;
        let parent = crate::TaskRef {
            session_id: "telegram:synthetic-user-1".to_string(),
            task_id: "task-parent".to_string(),
        };
        let child = crate::TaskRef {
            session_id: "specialist:child".to_string(),
            task_id: "task-child".to_string(),
        };
        append_spawn_task_start(&store, &parent.session_id, "task-parent", "turn-1", None).await;
        append_spawn_task_start(
            &store,
            "specialist:child",
            "task-child",
            "turn-c",
            Some(parent.clone()),
        )
        .await;
        append_spawn_task_start(
            &store,
            "specialist:grandchild",
            "task-grandchild",
            "turn-g",
            Some(child.clone()),
        )
        .await;
        append_spawn_task_start(&store, "specialist:other", "task-other", "turn-o", None).await;
        append_child_receipt(
            &store,
            "specialist:child",
            "task-child",
            "call-routes",
            "/srv/app/routes.yml",
            Succeeded,
        )
        .await;
        append_child_receipt(
            &store,
            "specialist:child",
            "task-child",
            "call-guess",
            "/home/guessed/app",
            FailedPermanent,
        )
        .await;
        append_child_receipt(
            &store,
            "specialist:grandchild",
            "task-grandchild",
            "call-tests",
            "/srv/app/tests",
            Succeeded,
        )
        .await;
        append_child_receipt(
            &store,
            "specialist:other",
            "task-other",
            "call-other",
            "/srv/app/other",
            Succeeded,
        )
        .await;

        let run = store
            .task_run_aggregate(&parent.session_id, "task-parent")
            .await
            .unwrap();
        let mut adopted = run.operations.keys().cloned().collect::<Vec<_>>();
        adopted.sort();
        assert_eq!(
            adopted,
            vec!["call-routes".to_string(), "call-tests".to_string()]
        );
        for operation in run.operations.values() {
            assert!(
                operation.obligation_ids.is_empty(),
                "a child's obligations never bind"
            );
            assert!(operation.dispatched);
        }
        assert!(
            run.operations["call-tests"]
                .targets
                .iter()
                .any(|hint| hint.value == "/srv/app/tests")
        );
    }

    /// The walk follows the tree as deep as spawning allowed it to grow:
    /// a run four levels down still credits the root.
    #[tokio::test]
    async fn delegated_evidence_reaches_any_depth() {
        let (store, _database) = setup_store().await;
        append_spawn_task_start(&store, "root", "task-0", "turn-0", None).await;
        for level in 1..=4 {
            append_spawn_task_start(
                &store,
                &format!("specialist:{level}"),
                &format!("task-{level}"),
                &format!("turn-{level}"),
                Some(crate::TaskRef {
                    session_id: if level == 1 {
                        "root".to_string()
                    } else {
                        format!("specialist:{}", level - 1)
                    },
                    task_id: format!("task-{}", level - 1),
                }),
            )
            .await;
        }
        append_child_receipt(
            &store,
            "specialist:4",
            "task-4",
            "call-deep",
            "/srv/app/deep",
            crate::traits::ToolOutcomeStatus::Succeeded,
        )
        .await;
        let run = store.task_run_aggregate("root", "task-0").await.unwrap();
        assert!(run.operations.contains_key("call-deep"));
    }

    #[tokio::test]
    async fn continuation_evidence_requires_exact_task_call_and_result_identity() {
        let (store, _database) = setup_store().await;
        let call = ToolCallData {
            tool_call_id: "call-exact".to_string(),
            name: "terminal".to_string(),
            arguments: json!({"command": "/usr/bin/false", "working_dir": "/tmp"}),
            summary: None,
            task_id: Some("task-parent".to_string()),
            idempotency_key: None,
            policy_rev: None,
            risk_score: None,
            stable_operation_key: None,
            obligation_ids: Vec::new(),
            max_operation_attempts: None,
            max_operation_invocations: None,
            operation_lineage: None,
            turn_id: None,
            declared_effects: None,
        };
        store
            .append(Event::new(
                "session-a",
                EventType::ToolCall,
                serde_json::to_value(&call).unwrap(),
            ))
            .await
            .unwrap();
        let metadata = crate::traits::ToolCallMetadata {
            outcome_status: Some(crate::traits::ToolOutcomeStatus::CompletedWithNegativeResult),
            exit_code: Some(1),
            semantics: crate::traits::ToolCallSemantics::observation()
                .with_verification_mode(crate::traits::ToolVerificationMode::ResultContent),
            ..crate::traits::ToolCallMetadata::default()
        };
        let mut receipt = crate::ToolReceiptV1::from_metadata(
            &metadata,
            crate::traits::ToolOutcomeStatus::CompletedWithNegativeResult,
            crate::ToolOutcomeEvidenceSource::StructuredMetadata,
            None,
        );
        receipt.result_provenance.result_id = Some("result-exact".to_string());
        receipt.completion_obligation_ids =
            vec!["task:task-child/obligation:background-result".to_string()];
        receipt.continuation_obligation_ids =
            vec!["task:task-parent/obligation:evidence:0".to_string()];
        let result = ToolResultData {
            message_id: None,
            tool_call_id: "call-exact".to_string(),
            name: "terminal".to_string(),
            result: String::new(),
            success: true,
            duration_ms: 1,
            error: None,
            task_id: Some("task-parent".to_string()),
            annotations: Vec::new(),
            turn_id: None,
            attachments: Vec::new(),
            receipt: Some(receipt),
        };
        store
            .append(Event::new(
                "session-a",
                EventType::ToolResult,
                serde_json::to_value(&result).unwrap(),
            ))
            .await
            .unwrap();

        assert_eq!(
            store
                .tool_completion_obligation_ids("session-a", "task-parent", "call-exact")
                .await
                .unwrap(),
            ["task:task-parent/obligation:evidence:0"]
        );

        let found = store
            .continuation_tool_evidence("session-a", "task-parent", "call-exact", "result-exact")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(found.call.arguments["command"], "/usr/bin/false");
        assert_eq!(found.result.receipt.unwrap().exit_code, Some(1));
        assert!(
            store
                .continuation_tool_evidence(
                    "session-a",
                    "task-parent",
                    "call-exact",
                    "result-other",
                )
                .await
                .unwrap()
                .is_none()
        );
        assert!(store
            .continuation_tool_evidence("session-a", "task-other", "call-exact", "result-exact",)
            .await
            .unwrap()
            .is_none());

        let mut link = serde_json::to_value(crate::BackgroundContinuationLinkedData {
            parent_task_id: "task-parent".to_string(),
            child_task_id: "task-child".to_string(),
            parent_tool_call_id: "call-exact".to_string(),
            parent_result_id: Some("result-exact".to_string()),
            child_response_id: Some("response-child".to_string()),
        })
        .unwrap();
        link["task_id"] = json!("task-child");
        store
            .append(Event::new(
                "session-a",
                EventType::BackgroundContinuationLinked,
                link,
            ))
            .await
            .unwrap();
        let proof = store
            .task_completion_proof_references("task-child")
            .await
            .unwrap();
        assert_eq!(proof.len(), 1);
        assert_eq!(proof[0].receipt_id, "call-exact");
        assert_eq!(proof[0].result_id.as_deref(), Some("result-exact"));
        assert_eq!(
            proof[0].obligation_ids,
            ["task:task-child/obligation:background-result"]
        );

        // The child's durable projection adopts the exact parent receipt as a
        // replayed operation: the run has evidence even though the receipt
        // event itself is stamped with the parent task.
        let child = store
            .task_run_aggregate("session-a", "task-child")
            .await
            .unwrap();
        let adopted = child
            .operations
            .get("call-exact")
            .expect("adopted operation");
        assert!(matches!(
            adopted.operation_lineage,
            Some(crate::ToolOperationLineage::DurableReplay { ref source_result_id, .. })
                if source_result_id == "result-exact"
        ));
        assert_eq!(
            adopted.outcome,
            Some(crate::traits::ToolOutcomeStatus::CompletedWithNegativeResult)
        );
        // A link that names the wrong result id adopts nothing (fail closed).
        let mut wrong = serde_json::to_value(crate::BackgroundContinuationLinkedData {
            parent_task_id: "task-parent".to_string(),
            child_task_id: "task-other-child".to_string(),
            parent_tool_call_id: "call-exact".to_string(),
            parent_result_id: Some("result-other".to_string()),
            child_response_id: None,
        })
        .unwrap();
        wrong["task_id"] = json!("task-other-child");
        store
            .append(Event::new(
                "session-a",
                EventType::BackgroundContinuationLinked,
                wrong,
            ))
            .await
            .unwrap();
        let other = store
            .task_run_aggregate("session-a", "task-other-child")
            .await
            .unwrap();
        assert!(other.operations.is_empty());
    }

    #[tokio::test]
    async fn durable_tool_claim_admission_and_append_share_one_transaction() {
        let (store, _database) = setup_store().await;
        let claim = crate::TaskKernelOperationClaim {
            operation_id: "call-1".to_string(),
            stable_operation_key: "stable-operation".to_string(),
            tool_name: "terminal".to_string(),
            obligation_ids: Vec::new(),
            max_attempts: 1,
            max_invocations: 1,
            idempotency_key: None,
            operation_lineage: None,
        };
        let call = ToolCallData::from_tool_call(
            "call-1",
            "terminal",
            json!({"command": "synthetic"}),
            Some("task-atomic".to_string()),
        )
        .with_kernel_claim("stable-operation", Vec::new(), 1, 1);
        let first = store
            .admit_and_append_tool_call(
                Event::new(
                    "session-atomic",
                    EventType::ToolCall,
                    serde_json::to_value(call).unwrap(),
                ),
                &claim,
            )
            .await
            .expect("first atomic claim");
        assert_eq!(first.1, crate::TaskKernelAdmission::Admitted);

        let second_claim = crate::TaskKernelOperationClaim {
            operation_id: "call-2".to_string(),
            ..claim
        };
        let second_call = ToolCallData::from_tool_call(
            "call-2",
            "terminal",
            json!({"command": "synthetic"}),
            Some("task-atomic".to_string()),
        )
        .with_kernel_claim("stable-operation", Vec::new(), 1, 1);
        let second = store
            .admit_and_append_tool_call(
                Event::new(
                    "session-atomic",
                    EventType::ToolCall,
                    serde_json::to_value(second_call).unwrap(),
                ),
                &second_claim,
            )
            .await
            .expect("second atomic claim");
        assert!(matches!(
            second.1,
            crate::TaskKernelAdmission::Rejected {
                code: "operation_invocations_exhausted",
                ..
            }
        ));
        assert_eq!(
            store
                .task_event_count("session-atomic", "task-atomic", EventType::ToolCall)
                .await
                .unwrap(),
            2
        );
    }

    #[tokio::test]
    async fn durable_tool_claim_waits_for_a_wal_writer_instead_of_losing_its_snapshot() {
        // The admission transaction reads the task's event stream before
        // inserting the claim. Under WAL, a deferred BEGIN that reads first
        // aborts with SQLITE_BUSY (bypassing busy_timeout) if any writer
        // commits between the read and the write — which converted routine
        // telemetry contention into "database is locked" tool failures and
        // blocked goal runs. The claim must take the write lock up front and
        // wait for the competing writer instead.
        let (store, _database) = setup_store().await;
        let mode: String = sqlx::query_scalar("PRAGMA journal_mode = WAL")
            .fetch_one(&store.pool)
            .await
            .unwrap();
        assert_eq!(mode.to_ascii_lowercase(), "wal");

        // Seed an unrelated event so the admission SELECT has rows to read.
        store
            .append(Event::new(
                "session-wal",
                EventType::UserMessage,
                json!({"content": "seed", "task_id": "task-wal"}),
            ))
            .await
            .unwrap();

        let mut competing_writer = store.pool.begin_with("BEGIN IMMEDIATE").await.unwrap();
        sqlx::query(
            "INSERT INTO events (session_id, event_type, data, created_at)
             VALUES ('session-other', 'user_message', '{}', datetime('now'))",
        )
        .execute(&mut *competing_writer)
        .await
        .unwrap();

        let store = Arc::new(store);
        let claim_store = store.clone();
        let admitted = tokio::spawn(async move {
            let claim = crate::TaskKernelOperationClaim {
                operation_id: "call-wal".to_string(),
                stable_operation_key: "stable-wal".to_string(),
                tool_name: "terminal".to_string(),
                obligation_ids: Vec::new(),
                max_attempts: 1,
                max_invocations: 1,
                idempotency_key: None,
                operation_lineage: None,
            };
            let call = ToolCallData::from_tool_call(
                "call-wal",
                "terminal",
                json!({"command": "synthetic"}),
                Some("task-wal".to_string()),
            )
            .with_kernel_claim("stable-wal", Vec::new(), 1, 1);
            claim_store
                .admit_and_append_tool_call(
                    Event::new(
                        "session-wal",
                        EventType::ToolCall,
                        serde_json::to_value(call).unwrap(),
                    ),
                    &claim,
                )
                .await
        });

        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        competing_writer.commit().await.unwrap();
        let outcome = tokio::time::timeout(std::time::Duration::from_secs(5), admitted)
            .await
            .expect("claim should resume after the competing writer commits")
            .unwrap()
            .expect("claim must persist instead of failing with 'database is locked'");
        assert_eq!(outcome.1, crate::TaskKernelAdmission::Admitted);
    }

    #[tokio::test]
    async fn append_persists_and_reads_back_turn_id() {
        let (store, _db) = setup_store().await;
        let data = serde_json::json!({"content": "hi", "turn_id": "turn-abc"});
        let ev = Event::new("sess-1", EventType::UserMessage, data);
        assert_eq!(
            ev.turn_id.as_deref(),
            Some("turn-abc"),
            "Event::new extracts turn_id from data"
        );
        let id = store.append(ev).await.unwrap();
        let rows = store
            .query_events("sess-1", Utc::now() - Duration::days(1))
            .await
            .unwrap();
        let got = rows.iter().find(|e| e.id == id).unwrap();
        assert_eq!(got.turn_id.as_deref(), Some("turn-abc"));
    }

    #[tokio::test]
    async fn append_turn_id_null_when_absent() {
        let (store, _db) = setup_store().await;
        let ev = Event::new(
            "sess-1",
            EventType::UserMessage,
            serde_json::json!({"content": "hi"}),
        );
        assert!(ev.turn_id.is_none());
        let id = store.append(ev).await.unwrap();
        let rows = store
            .query_events("sess-1", Utc::now() - Duration::days(1))
            .await
            .unwrap();
        assert!(rows.iter().find(|e| e.id == id).unwrap().turn_id.is_none());
    }

    #[tokio::test]
    async fn model_call_and_token_projection_commit_atomically() {
        let (store, _db) = setup_store().await;
        sqlx::query(
            "CREATE TABLE token_usage (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                model TEXT NOT NULL,
                input_tokens INTEGER NOT NULL,
                output_tokens INTEGER NOT NULL,
                cached_input_tokens INTEGER,
                cache_creation_input_tokens INTEGER,
                call_id TEXT,
                created_at TEXT NOT NULL
            )",
        )
        .execute(&store.pool)
        .await
        .expect("token projection table");

        let call_id = "synthetic-call-atomic";
        let event = Event::new(
            "synthetic-session",
            EventType::LlmCall,
            json!({
                "call_id": call_id,
                "task_id": "synthetic-task",
                "model": "synthetic-model",
                "latency_ms": 1,
                "token_usage_present": true
            }),
        );
        let usage = TokenUsage {
            input_tokens: 11,
            output_tokens: 7,
            model: "synthetic-model".to_string(),
            ..TokenUsage::default()
        };

        store
            .append_llm_call_with_token_usage(event, Some(&usage), call_id)
            .await
            .expect("atomic telemetry append");

        let event_count: i64 =
            sqlx::query_scalar("SELECT COUNT(*) FROM events WHERE event_type = 'llm_call'")
                .fetch_one(&store.pool)
                .await
                .expect("event count");
        let token_count: i64 =
            sqlx::query_scalar("SELECT COUNT(*) FROM token_usage WHERE call_id = ?")
                .bind(call_id)
                .fetch_one(&store.pool)
                .await
                .expect("token count");
        assert_eq!((event_count, token_count), (1, 1));
    }

    #[tokio::test]
    async fn model_call_event_rolls_back_when_token_projection_fails() {
        let (store, _db) = setup_store().await;
        let call_id = "synthetic-call-rollback";
        let event = Event::new(
            "synthetic-session",
            EventType::LlmCall,
            json!({
                "call_id": call_id,
                "task_id": "synthetic-task",
                "model": "synthetic-model",
                "latency_ms": 1,
                "token_usage_present": true
            }),
        );
        let usage = TokenUsage {
            input_tokens: 3,
            output_tokens: 2,
            model: "synthetic-model".to_string(),
            ..TokenUsage::default()
        };

        assert!(
            store
                .append_llm_call_with_token_usage(event, Some(&usage), call_id)
                .await
                .is_err()
        );
        let event_count: i64 =
            sqlx::query_scalar("SELECT COUNT(*) FROM events WHERE event_type = 'llm_call'")
                .fetch_one(&store.pool)
                .await
                .expect("event count");
        assert_eq!(event_count, 0, "failed projection must roll back event");
    }

    async fn append_event_at(
        store: &EventStore,
        session_id: &str,
        event_type: EventType,
        data: serde_json::Value,
        created_at: DateTime<Utc>,
    ) {
        let mut event = Event::new(session_id, event_type, data);
        event.created_at = created_at;
        store.append(event).await.expect("append event");
    }

    async fn append_policy_decision(
        store: &EventStore,
        session_id: &str,
        task_id: &str,
        diverged: bool,
        created_at: DateTime<Utc>,
    ) {
        let payload = PolicyDecisionData {
            task_id: task_id.to_string(),
            old_model: "old-model".to_string(),
            new_model: "new-model".to_string(),
            old_tier: "primary".to_string(),
            new_profile: "balanced".to_string(),
            diverged,
            policy_enforce: false,
            risk_score: 0.3,
            uncertainty_score: 0.2,
        };
        append_event_at(
            store,
            session_id,
            EventType::PolicyDecision,
            serde_json::to_value(payload).expect("serialize policy decision"),
            created_at,
        )
        .await;
    }

    async fn append_task_end(
        store: &EventStore,
        session_id: &str,
        task_id: &str,
        status: TaskStatus,
        created_at: DateTime<Utc>,
        error: Option<&str>,
        summary: Option<&str>,
    ) {
        let payload = TaskEndData {
            task_id: task_id.to_string(),
            status,
            outcome: Some(match status {
                TaskStatus::Completed => crate::TaskOutcome::Succeeded,
                TaskStatus::Cancelled | TaskStatus::Failed => crate::TaskOutcome::Failed,
                TaskStatus::Interrupted => crate::TaskOutcome::Partial,
            }),
            duration_secs: 1,
            iterations: 1,
            tool_calls_count: 0,
            error: error.map(str::to_string),
            summary: summary.map(str::to_string),
            efficiency: None,
            turn_id: None,
            completion_proof: None,
            harness_eval: None,
        };
        append_event_at(
            store,
            session_id,
            EventType::TaskEnd,
            serde_json::to_value(payload).expect("serialize task end"),
            created_at,
        )
        .await;
    }

    async fn append_task_start(
        store: &EventStore,
        session_id: &str,
        task_id: &str,
        created_at: DateTime<Utc>,
    ) {
        append_event_at(
            store,
            session_id,
            EventType::TaskStart,
            json!({
                "task_id": task_id,
                "description": format!("task {}", task_id)
            }),
            created_at,
        )
        .await;
    }

    async fn append_decision_point(
        store: &EventStore,
        session_id: &str,
        task_id: &str,
        created_at: DateTime<Utc>,
    ) {
        append_event_at(
            store,
            session_id,
            EventType::DecisionPoint,
            json!({
                "decision_type":"intent_gate",
                "task_id": task_id,
                "iteration": 1,
                "metadata":{"needs_tools":true},
                "summary":"intent gate forced tool mode"
            }),
            created_at,
        )
        .await;
    }

    struct ToolResultFixture<'a> {
        tool: &'a str,
        success: bool,
        duration_ms: u64,
        result: &'a str,
        error: Option<&'a str>,
        created_at: DateTime<Utc>,
    }

    async fn append_tool_result(
        store: &EventStore,
        session_id: &str,
        fixture: ToolResultFixture<'_>,
    ) {
        let mut payload = json!({
            "tool_call_id": format!(
                "tc-{}-{}",
                fixture.tool,
                fixture.created_at.timestamp_nanos_opt().unwrap_or(0)
            ),
            "name": fixture.tool,
            "result": fixture.result,
            "success": fixture.success,
            "duration_ms": fixture.duration_ms,
        });
        if let Some(err) = fixture.error {
            payload["error"] = json!(err);
        }
        append_event_at(
            store,
            session_id,
            EventType::ToolResult,
            payload,
            fixture.created_at,
        )
        .await;
    }

    #[tokio::test]
    async fn graduation_report_passes_with_low_divergence_and_no_regression() {
        let (store, _db_file) = setup_store().await;
        let now = Utc::now();
        let session = "s-pass";

        // Ensure observed_days >= 7
        append_policy_decision(&store, session, "old-task", false, now - Duration::days(8)).await;
        for i in 0..20 {
            append_policy_decision(
                &store,
                session,
                &format!("cur-{i}"),
                false,
                now - Duration::hours(6) + Duration::minutes(i as i64),
            )
            .await;
        }

        // Previous window: weaker quality
        append_task_end(
            &store,
            session,
            "prev-1",
            TaskStatus::Completed,
            now - Duration::days(10),
            None,
            Some("completed"),
        )
        .await;
        append_task_end(
            &store,
            session,
            "prev-2",
            TaskStatus::Failed,
            now - Duration::days(9),
            Some("stalled waiting for output"),
            Some("stalled"),
        )
        .await;
        append_event_at(
            &store,
            session,
            EventType::Error,
            json!({"message":"previous error"}),
            now - Duration::days(9),
        )
        .await;

        // Current window: improved quality
        append_task_end(
            &store,
            session,
            "cur-1",
            TaskStatus::Completed,
            now - Duration::days(2),
            None,
            Some("done"),
        )
        .await;
        append_task_end(
            &store,
            session,
            "cur-2",
            TaskStatus::Completed,
            now - Duration::days(1),
            None,
            Some("done"),
        )
        .await;

        let report = store.policy_graduation_report(7).await.expect("report");
        assert!(report.observed_days >= 7.0);
        assert_eq!(report.total_decisions, 20);
        assert_eq!(report.diverged_decisions, 0);
        assert!(report.gate_passes(0.05));
        assert!(report.current.completion_rate >= report.previous.completion_rate);
        assert!(report.current.error_rate <= report.previous.error_rate);
        assert!(report.current.stall_rate <= report.previous.stall_rate);
    }

    #[tokio::test]
    async fn graduation_report_fails_when_divergence_exceeds_threshold() {
        let (store, _db_file) = setup_store().await;
        let now = Utc::now();
        let session = "s-diverge";

        append_policy_decision(&store, session, "old-task", false, now - Duration::days(8)).await;
        for i in 0..20 {
            append_policy_decision(
                &store,
                session,
                &format!("cur-{i}"),
                i < 2,
                now - Duration::hours(3) + Duration::minutes(i as i64),
            )
            .await;
        }

        // Keep quality metrics equal so divergence is the failing reason.
        append_task_end(
            &store,
            session,
            "prev-1",
            TaskStatus::Completed,
            now - Duration::days(9),
            None,
            Some("done"),
        )
        .await;
        append_task_end(
            &store,
            session,
            "cur-1",
            TaskStatus::Completed,
            now - Duration::days(1),
            None,
            Some("done"),
        )
        .await;

        let report = store.policy_graduation_report(7).await.expect("report");
        assert!(report.observed_days >= 7.0);
        assert!(report.divergence_rate > 0.05);
        assert!(!report.gate_passes(0.05));
    }

    #[tokio::test]
    async fn graduation_report_fails_when_observation_window_is_too_short() {
        let (store, _db_file) = setup_store().await;
        let now = Utc::now();
        let session = "s-short-window";

        // Earliest policy decision is only 2 days old.
        for i in 0..8 {
            append_policy_decision(
                &store,
                session,
                &format!("cur-{i}"),
                false,
                now - Duration::days(2) + Duration::hours(i as i64),
            )
            .await;
        }

        append_task_end(
            &store,
            session,
            "cur-1",
            TaskStatus::Completed,
            now - Duration::hours(12),
            None,
            Some("done"),
        )
        .await;

        let report = store.policy_graduation_report(7).await.expect("report");
        assert!(report.observed_days < 7.0);
        assert!(!report.gate_passes(0.05));
    }

    #[tokio::test]
    async fn query_recent_task_ends_and_decision_points_are_session_scoped() {
        let (store, _db_file) = setup_store().await;
        let now = Utc::now();

        append_task_end(
            &store,
            "s1",
            "task-failed",
            TaskStatus::Failed,
            now - Duration::minutes(2),
            Some("boom"),
            None,
        )
        .await;
        append_task_end(
            &store,
            "s1",
            "task-ok",
            TaskStatus::Completed,
            now - Duration::minutes(1),
            None,
            Some("ok"),
        )
        .await;
        append_task_end(
            &store,
            "s2",
            "task-s2",
            TaskStatus::Failed,
            now - Duration::minutes(1),
            Some("other"),
            None,
        )
        .await;
        append_decision_point(&store, "s1", "task-failed", now - Duration::minutes(2)).await;
        append_decision_point(&store, "s2", "task-failed", now - Duration::minutes(2)).await;

        let s1_failed = store
            .query_recent_task_ends("s1", true, 10)
            .await
            .expect("query failed");
        assert_eq!(s1_failed.len(), 1);
        assert_eq!(s1_failed[0].session_id, "s1");

        let s1_decisions = store
            .query_decision_points("s1", "task-failed")
            .await
            .expect("query decision points");
        assert_eq!(s1_decisions.len(), 1);
        assert_eq!(s1_decisions[0].session_id, "s1");
    }

    #[tokio::test]
    async fn query_recent_intent_gate_decision_points_filters_and_scopes() {
        let (store, _db_file) = setup_store().await;
        let now = Utc::now();

        append_decision_point(&store, "s1", "task-1", now - Duration::minutes(3)).await;
        append_event_at(
            &store,
            "s1",
            EventType::DecisionPoint,
            json!({
                "decision_type":"stopping_condition",
                "task_id":"task-1",
                "iteration":2,
                "metadata":{"reason":"stall"},
                "summary":"stopping condition fired"
            }),
            now - Duration::minutes(2),
        )
        .await;
        append_decision_point(&store, "s2", "task-2", now - Duration::minutes(1)).await;

        let s1_recent = store
            .query_recent_intent_gate_decision_points("s1", 10)
            .await
            .expect("query recent intent gate decision points");
        assert_eq!(s1_recent.len(), 1);
        assert_eq!(s1_recent[0].session_id, "s1");
        let parsed = s1_recent[0]
            .parse_data::<DecisionPointData>()
            .expect("parse decision point");
        assert_eq!(parsed.decision_type, DecisionType::IntentGate);
    }

    #[tokio::test]
    async fn supervisor_terminalization_folds_durable_task_evidence_and_is_idempotent() {
        let (store, _db_file) = setup_store().await;
        let now = Utc::now();
        append_event_at(
            &store,
            "s-supervisor",
            EventType::TaskStart,
            json!({
                "task_id": "task-supervisor",
                "description": "synthetic long task",
                "turn_id": "turn-supervisor"
            }),
            now - Duration::minutes(2),
        )
        .await;
        append_event_at(
            &store,
            "s-supervisor",
            EventType::ToolCall,
            json!({
                "task_id": "task-supervisor",
                "tool_call_id": "call-1",
                "name": "synthetic_tool",
                "arguments": {}
            }),
            now - Duration::minutes(1),
        )
        .await;

        let closed = store
            .terminalize_active_task(
                "s-supervisor",
                TaskStatus::Cancelled,
                Some("cancelled by test supervisor".to_string()),
                Some("Supervisor stopped the running task".to_string()),
            )
            .await
            .expect("terminalize active task");
        assert_eq!(closed.as_deref(), Some("task-supervisor"));
        assert!(
            store
                .terminalize_active_task(
                    "s-supervisor",
                    TaskStatus::Failed,
                    Some("duplicate".to_string()),
                    None,
                )
                .await
                .expect("idempotent terminalization")
                .is_none()
        );

        let events = store
            .query_task_events_for_session("s-supervisor", "task-supervisor")
            .await
            .expect("query task events");
        assert_eq!(
            events
                .iter()
                .filter(|event| event.event_type == EventType::TaskEnd)
                .count(),
            1
        );
        let end = events
            .iter()
            .find(|event| event.event_type == EventType::TaskEnd)
            .expect("task end")
            .parse_data::<TaskEndData>()
            .expect("parse task end");
        assert_eq!(end.status, TaskStatus::Cancelled);
        assert_eq!(end.tool_calls_count, 1);
        assert!(
            end.duration_secs >= 119,
            "duration must include bootstrap time"
        );
        assert_eq!(end.turn_id.as_deref(), Some("turn-supervisor"));
        assert_eq!(
            end.completion_proof
                .as_ref()
                .and_then(|proof| proof.request_turn_id.as_deref()),
            Some("turn-supervisor")
        );
    }

    #[tokio::test]
    async fn reconcile_stale_task_starts_appends_interrupted_task_end() {
        let (store, _db_file) = setup_store().await;
        let now = Utc::now();

        // Stale task with no task_end -> should be reconciled.
        append_task_start(
            &store,
            "s-reconcile",
            "task-stale",
            now - Duration::minutes(10),
        )
        .await;

        // Stale task with task_end already present -> should be ignored.
        append_task_start(
            &store,
            "s-reconcile",
            "task-complete",
            now - Duration::minutes(10),
        )
        .await;
        append_task_end(
            &store,
            "s-reconcile",
            "task-complete",
            TaskStatus::Completed,
            now - Duration::minutes(9),
            None,
            Some("ok"),
        )
        .await;

        // Recent task start -> should remain active.
        append_task_start(
            &store,
            "s-reconcile",
            "task-recent",
            now - Duration::minutes(1),
        )
        .await;

        // An old task that is still emitting events is active, not stale. This
        // covers long-running tools and detached continuation turns.
        append_task_start(
            &store,
            "s-reconcile",
            "task-active",
            now - Duration::minutes(10),
        )
        .await;
        append_decision_point(
            &store,
            "s-reconcile",
            "task-active",
            now - Duration::minutes(1),
        )
        .await;

        let reconciled = store
            .reconcile_stale_task_starts(300, 10)
            .await
            .expect("reconcile stale starts");
        assert_eq!(reconciled, 1);

        let stale_events = store
            .query_task_events_for_session("s-reconcile", "task-stale")
            .await
            .expect("query stale task events");
        assert_eq!(stale_events.len(), 2, "task-stale should have start+end");
        assert_eq!(stale_events[1].event_type, EventType::TaskEnd);
        let stale_end = stale_events[1]
            .parse_data::<TaskEndData>()
            .expect("parse stale task_end");
        assert_eq!(stale_end.status, TaskStatus::Interrupted);
        assert_eq!(stale_end.outcome, Some(crate::TaskOutcome::Partial));
        assert!(stale_end.efficiency.is_some());
        assert!(stale_end.harness_eval.is_some());
        assert!(stale_end.completion_proof.is_some());
        assert!(
            stale_end
                .error
                .as_deref()
                .is_some_and(|e| e.contains("Interrupted by watchdog")),
            "synthetic task_end should include watchdog reason"
        );

        let recent_events = store
            .query_task_events_for_session("s-reconcile", "task-recent")
            .await
            .expect("query recent task events");
        assert_eq!(recent_events.len(), 1, "recent task should stay open");

        let active_events = store
            .query_task_events_for_session("s-reconcile", "task-active")
            .await
            .expect("query active task events");
        assert_eq!(
            active_events.len(),
            2,
            "recent activity should keep an old task open"
        );

        // Running again should be idempotent.
        let reconciled_again = store
            .reconcile_stale_task_starts(300, 10)
            .await
            .expect("second reconcile");
        assert_eq!(reconciled_again, 0);
    }

    #[tokio::test]
    async fn conversation_history_since_clear_hides_turns_before_the_boundary() {
        let (store, _db_file) = setup_store().await;
        let now = Utc::now();
        for (message_id, content) in [("before", "old question"), ("after", "new question")] {
            append_event_at(
                &store,
                "s-clear",
                EventType::UserMessage,
                json!({"message_id": message_id, "content": content}),
                now,
            )
            .await;
            if message_id == "before" {
                sqlx::query(
                    "INSERT INTO session_context_boundaries (session_id, cleared_after_id, cleared_at)
                     VALUES ('s-clear', (SELECT MAX(id) FROM events WHERE session_id = 's-clear'), '')",
                )
                .execute(&store.pool)
                .await
                .expect("set boundary");
            }
        }

        let full = store.get_conversation_history("s-clear", 10).await.unwrap();
        assert_eq!(full.len(), 2);
        let cleared = store
            .get_conversation_history_since_clear("s-clear", 10)
            .await
            .unwrap();
        assert_eq!(cleared.len(), 1);
        assert_eq!(cleared[0].content.as_deref(), Some("new question"));
    }

    #[tokio::test]
    async fn conversation_history_preserves_tool_call_extra_content() {
        let (store, _db_file) = setup_store().await;
        let now = Utc::now();

        append_event_at(
            &store,
            "s-extra",
            EventType::AssistantResponse,
            json!({
                "message_id": "assistant-msg-1",
                "content": null,
                "tool_calls": [{
                    "id": "call-1",
                    "name": "run_command",
                    "arguments": { "command": "ls -la" },
                    "extra_content": { "thought_signature": "sig-123" }
                }],
                "model": "gemini-2.5-pro",
                "input_tokens": 12,
                "output_tokens": 3
            }),
            now,
        )
        .await;

        let history = store
            .get_conversation_history("s-extra", 10)
            .await
            .expect("conversation history");
        assert_eq!(history.len(), 1);
        assert_eq!(history[0].role, "assistant");

        let tool_calls_json = history[0]
            .tool_calls_json
            .as_deref()
            .expect("assistant tool calls should exist");
        let tool_calls: Vec<crate::traits::ToolCall> =
            serde_json::from_str(tool_calls_json).expect("parse tool calls");
        assert_eq!(tool_calls.len(), 1);
        let extra = tool_calls[0]
            .extra_content
            .as_ref()
            .expect("extra_content should be preserved");
        assert_eq!(extra["thought_signature"], "sig-123");
    }

    #[tokio::test]
    async fn write_consistency_report_compares_events_with_stable_message_ids() {
        let (store, _db_file) = setup_store().await;
        let now = Utc::now();

        append_event_at(
            &store,
            "s-no-messages",
            EventType::UserMessage,
            json!({
                "content": "hello from event stream",
                "message_id": "event-msg-1",
                "has_attachments": false
            }),
            now,
        )
        .await;

        let report = store
            .write_consistency_report(5)
            .await
            .expect("write consistency");
        assert_eq!(report.conversation_event_rows, 1);
        assert_eq!(report.missing_message_id_events, 0);
        assert_eq!(report.global_delta, 0);
        assert_eq!(report.session_mismatch_count, 0);
        assert!(report.top_session_drifts.is_empty());
        assert!(
            report.evaluate_gate().passed,
            "canonical events should pass with unique stable message IDs"
        );
    }

    #[tokio::test]
    async fn write_consistency_report_counts_missing_message_ids() {
        let (store, _db_file) = setup_store().await;
        append_event_at(
            &store,
            "s-drift",
            EventType::UserMessage,
            json!({
                "content": "hello from event stream",
                "message_id": null,
                "has_attachments": false
            }),
            Utc::now(),
        )
        .await;

        let report = store
            .write_consistency_report(5)
            .await
            .expect("write consistency");

        assert_eq!(report.conversation_event_rows, 1);
        assert_eq!(report.missing_message_id_events, 1);
        assert_eq!(report.global_delta, 1);
        assert_eq!(report.session_mismatch_count, 1);
        assert_eq!(report.top_session_drifts.len(), 1);
        assert_eq!(report.top_session_drifts[0].session_id, "s-drift");
        assert_eq!(report.top_session_drifts[0].message_rows, 0);
        assert_eq!(report.top_session_drifts[0].event_rows, 1);
        assert_eq!(report.top_session_drifts[0].delta, 1);
        assert!(
            !report.evaluate_gate().passed,
            "default gate should fail when event payloads are missing message_id"
        );
    }

    #[tokio::test]
    async fn write_consistency_report_detects_duplicate_stable_message_ids_and_honors_limit() {
        let (store, _db_file) = setup_store().await;
        for (session, message_id) in [
            ("s-duplicate-a", "same-a"),
            ("s-duplicate-a", "same-a"),
            ("s-duplicate-b", "same-b"),
            ("s-duplicate-b", "same-b"),
        ] {
            append_event_at(
                &store,
                session,
                EventType::UserMessage,
                json!({
                    "content": "synthetic event",
                    "message_id": message_id,
                    "has_attachments": false
                }),
                Utc::now(),
            )
            .await;
        }

        let report = store
            .write_consistency_report(1)
            .await
            .expect("write consistency");
        assert_eq!(report.conversation_event_rows, 4);
        assert_eq!(report.global_delta, 2);
        assert_eq!(report.session_mismatch_count, 2);
        assert_eq!(report.top_session_drifts.len(), 1);
    }

    #[tokio::test]
    async fn active_task_does_not_expire_after_one_hour() {
        let (store, _db_file) = setup_store().await;
        append_task_start(
            &store,
            "s-long-task",
            "task-long-running",
            Utc::now() - Duration::hours(3),
        )
        .await;

        let active = store
            .get_active_task("s-long-task")
            .await
            .expect("active task lookup")
            .expect("old unresolved task remains active");
        assert_eq!(active.task_id.as_deref(), Some("task-long-running"));
    }

    #[tokio::test]
    async fn task_lifecycle_allows_exactly_one_terminal_transition() {
        let (store, _db_file) = setup_store().await;
        let now = Utc::now();
        append_task_start(&store, "s-terminal-race", "task-1", now).await;
        append_task_end(
            &store,
            "s-terminal-race",
            "task-1",
            TaskStatus::Completed,
            now + Duration::seconds(1),
            None,
            Some("completed"),
        )
        .await;
        append_task_end(
            &store,
            "s-terminal-race",
            "task-1",
            TaskStatus::Failed,
            now + Duration::seconds(2),
            Some("late watchdog"),
            None,
        )
        .await;

        let terminal_events: i64 = sqlx::query_scalar(
            "SELECT COUNT(*) FROM events
             WHERE session_id = 's-terminal-race'
               AND task_id = 'task-1' AND event_type = 'task_end'",
        )
        .fetch_one(&store.pool)
        .await
        .expect("terminal count");
        assert_eq!(terminal_events, 1);
        let lifecycle: (String, String, String, i64) = sqlx::query_as(
            "SELECT state, status, outcome, version FROM task_lifecycle
             WHERE session_id = 's-terminal-race' AND task_id = 'task-1'",
        )
        .fetch_one(&store.pool)
        .await
        .expect("lifecycle row");
        assert_eq!(
            lifecycle,
            (
                "terminal".to_string(),
                "completed".to_string(),
                "succeeded".to_string(),
                2,
            )
        );
        assert!(
            store
                .get_active_task("s-terminal-race")
                .await
                .expect("active lookup")
                .is_none()
        );
    }

    #[tokio::test]
    async fn policy_metric_history_keeps_only_latest_cumulative_snapshot_per_boot() {
        let (store, _db_file) = setup_store().await;
        for (boot_id, samples) in [("boot-a", 1_u64), ("boot-b", 4), ("boot-a", 7)] {
            let metrics = crate::PolicyMetricsData {
                tool_exposure_samples: samples,
                ..Default::default()
            };
            append_event_at(
                &store,
                "synthetic-policy-session",
                EventType::PolicyMetricsSnapshot,
                serde_json::to_value(crate::PolicyMetricsSnapshotData {
                    schema_version: crate::PolicyMetricsSnapshotData::SCHEMA_VERSION,
                    boot_id: boot_id.to_string(),
                    metrics,
                })
                .expect("serialize policy snapshot"),
                Utc::now(),
            )
            .await;
        }

        let snapshots = store
            .latest_policy_metrics_by_boot()
            .await
            .expect("durable policy history");
        assert_eq!(snapshots.len(), 2);
        assert_eq!(
            snapshots
                .iter()
                .find(|snapshot| snapshot.boot_id == "boot-a")
                .expect("boot-a")
                .metrics
                .tool_exposure_samples,
            7
        );
    }

    #[tokio::test]
    async fn get_tool_stats_excludes_synthetic_system_results() {
        let (store, _db_file) = setup_store().await;
        let now = Utc::now();
        let session = "s-tool-stats-2";

        // Synthetic: success + duration 0 + no error + [SYSTEM] prefix.
        append_tool_result(
            &store,
            session,
            ToolResultFixture {
                tool: "web_search",
                success: true,
                duration_ms: 0,
                result: "[SYSTEM] You have already called web_search 3 times.",
                error: None,
                created_at: now - Duration::minutes(10),
            },
        )
        .await;
        append_tool_result(
            &store,
            session,
            ToolResultFixture {
                tool: "web_search",
                success: true,
                duration_ms: 0,
                result: "[SYSTEM] BLOCKED: repetitive tool call",
                error: None,
                created_at: now - Duration::minutes(9),
            },
        )
        .await;
        append_tool_result(
            &store,
            session,
            ToolResultFixture {
                tool: "web_search",
                success: true,
                duration_ms: 0,
                result: "[SYSTEM] Before executing tools, briefly state what you understand...",
                error: None,
                created_at: now - Duration::minutes(8),
            },
        )
        .await;

        // Real execution result
        append_tool_result(
            &store,
            session,
            ToolResultFixture {
                tool: "web_search",
                success: true,
                duration_ms: 120,
                result: "some results",
                error: None,
                created_at: now - Duration::minutes(7),
            },
        )
        .await;

        let stats = store
            .get_tool_stats("web_search", now - Duration::hours(24))
            .await
            .expect("tool stats");

        assert_eq!(stats.total_calls, 1);
        assert_eq!(stats.successful, 1);
        assert_eq!(stats.failed, 0);
        assert_eq!(stats.avg_duration_ms, 120);
    }

    #[allow(clippy::too_many_arguments)]
    async fn append_llm_call(
        store: &EventStore,
        session_id: &str,
        task_id: &str,
        iteration: u32,
        latency_ms: u64,
        input_tokens: u32,
        est_input_tokens: Option<u32>,
        fell_back: bool,
        attempts: u32,
        final_model: Option<&str>,
        cached_input_tokens: Option<u32>,
        cache_creation_input_tokens: Option<u32>,
        created_at: DateTime<Utc>,
    ) {
        let payload = LlmCallData {
            call_id: None,
            call_purpose: None,
            task_id: task_id.to_string(),
            iteration: Some(iteration),
            model: "primary-model".to_string(),
            final_model: final_model.map(str::to_string),
            fell_back,
            attempts,
            latency_ms,
            prompt_ms: None,
            decode_ms: None,
            stream_timing: None,
            input_tokens,
            output_tokens: 100,
            cached_input_tokens,
            cache_creation_input_tokens,
            fresh_input_tokens: cached_input_tokens
                .map(|cached| input_tokens.saturating_sub(cached)),
            est_input_tokens,
            tool_calls_count: 0,
            offered_tools: Vec::new(),
            chosen_tools: Vec::new(),
            build_ms: Some(5),
            prefix_hash_system: None,
            prefix_hash_pre_boundary: None,
            tool_defs_hash: None,
            session_summary_hash: None,
            tail_hash: None,
            prefix_hash_archived: None,
            boundary_pos: None,
            message_count: None,
            projected_source_message_ids: Vec::new(),
            projected_source_turn_ids: Vec::new(),
            force_text: false,
            token_usage_present: true,
            token_usage_evidence: crate::TokenUsageEvidence::ProviderMeasured,
            failed: false,
            error: None,
            provider_error_kind: None,
            provider_status: None,
            reasoning: None,
        };
        append_event_at(
            store,
            session_id,
            EventType::LlmCall,
            serde_json::to_value(payload).expect("serialize llm call"),
            created_at,
        )
        .await;
    }

    #[test]
    fn provider_readiness_uses_typed_terminal_causes_and_bounded_transients() {
        let auth = ProviderReadiness {
            observed_calls: 1,
            consecutive_failures: 1,
            latest_failed: true,
            failure_kind: Some(crate::provider::ProviderErrorKind::Auth),
            ..ProviderReadiness::default()
        };
        assert!(auth.is_unavailable());

        let one_timeout = ProviderReadiness {
            observed_calls: 1,
            consecutive_failures: 1,
            latest_failed: true,
            failure_kind: Some(crate::provider::ProviderErrorKind::Timeout),
            ..ProviderReadiness::default()
        };
        assert!(!one_timeout.is_unavailable());

        let repeated_timeout = ProviderReadiness {
            observed_calls: 3,
            consecutive_failures: 3,
            ..one_timeout
        };
        assert!(repeated_timeout.is_unavailable());
    }

    #[tokio::test]
    async fn get_task_llm_stats_aggregates_latency_and_drift() {
        let (store, _db_file) = setup_store().await;
        let now = Utc::now();
        let session = "s-llm-task";
        let task = "task-llm-1";

        // Two calls in this task; second is slower, fell back, and retried.
        append_llm_call(
            &store,
            session,
            task,
            1,
            100,
            1000,
            Some(1200),
            false,
            1,
            None,
            Some(700),
            Some(50),
            now - Duration::minutes(2),
        )
        .await;
        append_llm_call(
            &store,
            session,
            task,
            2,
            500,
            2000,
            Some(2000),
            true,
            3,
            Some("fallback-model"),
            Some(1000),
            None,
            now - Duration::minutes(1),
        )
        .await;
        // A call belonging to a different task must be excluded.
        append_llm_call(
            &store,
            session,
            "other-task",
            1,
            9999,
            50,
            None,
            false,
            1,
            None,
            Some(49),
            None,
            now - Duration::seconds(30),
        )
        .await;

        let s = store
            .get_task_llm_stats(task)
            .await
            .expect("task llm stats");

        assert_eq!(s.total_calls, 2);
        assert_eq!(s.total_input_tokens, 3000);
        assert_eq!(s.total_cached_input_tokens, 1700);
        assert_eq!(s.cached_input_token_samples, 2);
        assert_eq!(s.total_cache_creation_input_tokens, 50);
        assert_eq!(s.cache_creation_input_token_samples, 1);
        assert_eq!(s.total_attempts, 4);
        assert_eq!(s.fell_back_count, 1);
        assert_eq!(s.max_latency_ms, 500);
        assert_eq!(s.max_latency_iteration, 2);
        assert_eq!(s.est_samples, 2);
        // est 1200+2000=3200 vs actual 1000+2000=3000 ⇒ over-estimated by 200.
        assert_eq!(s.total_est_input_tokens, 3200);
        assert_eq!(s.actual_input_tokens_with_est, 3000);
        assert_eq!(s.est_input_drift(), 200);
        assert_eq!(s.final_model.as_deref(), Some("fallback-model"));
        // Fallback + retries ⇒ flagged inefficient.
        assert!(s.is_inefficient());
    }

    #[tokio::test]
    async fn get_task_llm_stats_surfaces_failed_call_error() {
        let (store, _db_file) = setup_store().await;
        let task = "task-llm-failed";
        append_event_at(
            &store,
            "s-llm-failed",
            EventType::LlmCall,
            json!({
                "task_id": task,
                "iteration": 8,
                "model": "gpt-test",
                "final_model": "gpt-test",
                "attempts": 2,
                "latency_ms": 42,
                "est_input_tokens": 777,
                "failed": true,
                "error": "synthetic provider auth rejection",
                "provider_error_kind": "auth",
                "provider_status": 401
            }),
            Utc::now(),
        )
        .await;

        let summary = store
            .get_task_llm_stats(task)
            .await
            .expect("failed-call stats");
        assert_eq!(summary.total_calls, 1);
        assert_eq!(summary.failed_calls, 1);
        assert_eq!(summary.failed_est_input_tokens, 777);
        assert_eq!(summary.total_attempts, 2);
        assert_eq!(
            summary.last_error.as_deref(),
            Some("synthetic provider auth rejection")
        );
        assert_eq!(
            summary.last_provider_error_kind,
            Some(crate::provider::ProviderErrorKind::Auth)
        );
        assert_eq!(summary.last_provider_status, Some(401));
        assert!(summary.is_inefficient());
    }

    #[test]
    fn task_llm_summary_healthy_turn_is_not_flagged() {
        let s = TaskLlmSummary {
            total_calls: 3,
            total_attempts: 3,
            fell_back_count: 0,
            est_samples: 3,
            total_est_input_tokens: 1050,
            actual_input_tokens_with_est: 1000,
            ..Default::default()
        };
        // 5% drift, no retries/fallbacks, light loop ⇒ healthy.
        assert_eq!(s.est_input_drift(), 50);
        assert!(!s.is_inefficient());
    }

    #[test]
    fn task_llm_summary_large_token_drift_is_flagged() {
        let s = TaskLlmSummary {
            total_calls: 2,
            total_attempts: 2,
            fell_back_count: 0,
            est_samples: 2,
            total_est_input_tokens: 2000,
            actual_input_tokens_with_est: 1000,
            ..Default::default()
        };
        // 100% over-estimate ⇒ flagged even without fallbacks/retries.
        assert!(s.is_inefficient());
    }

    #[test]
    fn write_consistency_gate_can_be_tuned_with_custom_thresholds() {
        let report = WriteConsistencyReport {
            generated_at: Utc::now().to_rfc3339(),
            conversation_event_rows: 10,
            missing_message_id_events: 1,
            global_delta: 2,
            session_mismatch_count: 1,
            stale_task_starts: 0,
            top_session_drifts: Vec::new(),
        };

        let strict = report.evaluate_gate_with(WriteConsistencyThresholds {
            max_abs_global_delta: 0,
            max_session_mismatch_count: 0,
            max_stale_task_starts: 0,
            max_missing_message_id_events: 0,
        });
        assert!(!strict.passed);
        assert!(!strict.reasons.is_empty());

        let relaxed = report.evaluate_gate_with(WriteConsistencyThresholds {
            max_abs_global_delta: 2,
            max_session_mismatch_count: 1,
            max_stale_task_starts: 0,
            max_missing_message_id_events: 1,
        });
        assert!(relaxed.passed);
    }
}

#[cfg(test)]
mod turn_anchored_tests {
    use super::*;
    use serde_json::json;

    /// Build an `EventStore` over a temp DB. The backing file lives until the test
    /// process exits (`delete_at_exit`), so the open pool keeps a valid file without
    /// the caller having to thread a guard through every helper.
    async fn test_event_store() -> EventStore {
        let db_file = tempfile::NamedTempFile::new().expect("temp db file");
        let path = aidaemon_tools::testing::delete_at_exit(
            db_file.into_temp_path().keep().expect("keep temp db path"),
        );
        let db_url = format!("sqlite:{}", path.display());
        let pool = SqlitePool::connect(&db_url).await.expect("connect sqlite");
        EventStore::new(pool).await.expect("init event store")
    }

    async fn append_user(store: &EventStore, session: &str, turn_id: &str, content: &str) {
        let ev = Event::new(
            session,
            EventType::UserMessage,
            json!({ "content": content, "turn_id": turn_id }),
        );
        store.append(ev).await.expect("append user_message");
    }

    async fn append_assistant(store: &EventStore, session: &str, turn_id: &str, content: &str) {
        let ev = Event::new(
            session,
            EventType::AssistantResponse,
            json!({ "content": content, "turn_id": turn_id }),
        );
        store.append(ev).await.expect("append assistant_response");
    }

    async fn append_tool(store: &EventStore, session: &str, turn_id: &str, content: &str) {
        let ev = Event::new(
            session,
            EventType::ToolResult,
            json!({
                "tool_call_id": format!("tc-{turn_id}-{content}"),
                "name": "terminal",
                "result": content,
                "success": true,
                "duration_ms": 1,
                "turn_id": turn_id,
            }),
        );
        store.append(ev).await.expect("append tool_result");
    }

    async fn append_legacy_user(store: &EventStore, session: &str, content: &str) {
        // Legacy row: no turn_id in data ⇒ turn_id column NULL.
        let ev = Event::new(
            session,
            EventType::UserMessage,
            json!({ "content": content }),
        );
        assert!(ev.turn_id.is_none());
        store.append(ev).await.expect("append legacy user_message");
    }

    async fn append_task_end(store: &EventStore, session: &str, turn_id: &str, status: &str) {
        let ev = Event::new(
            session,
            EventType::TaskEnd,
            json!({ "status": status, "turn_id": turn_id }),
        );
        store.append(ev).await.expect("append task_end");
    }

    #[tokio::test]
    async fn turn_anchored_fetch_orders_by_turn_then_msg_seq() {
        let store = test_event_store().await;
        // Turn A: user(id1) assistant(id2). Turn B: user(id3) tool(id4).
        append_user(&store, "sess", "turn-A", "a-user").await;
        append_assistant(&store, "sess", "turn-A", "a-asst").await;
        append_user(&store, "sess", "turn-B", "b-user").await;
        append_tool(&store, "sess", "turn-B", "b-tool").await;
        let turns = store.get_turns_from_anchor("sess", 0).await.unwrap();
        // Two whole turns, in turn_seq order; within each, msg_seq (id) order.
        assert_eq!(turns.len(), 2);
        assert_eq!(turns[0].turn_id.as_deref(), Some("turn-A"));
        assert_eq!(
            turns[0]
                .messages
                .iter()
                .map(|m| m.role.as_str())
                .collect::<Vec<_>>(),
            vec!["user", "assistant"]
        );
        assert_eq!(turns[1].turn_id.as_deref(), Some("turn-B"));
    }

    #[tokio::test]
    async fn turn_anchored_fetch_late_write_sorts_last_within_its_turn() {
        let store = test_event_store().await;
        append_user(&store, "sess", "turn-A", "a-user").await; // id1
        append_assistant(&store, "sess", "turn-A", "a-asst").await; // id2
        append_user(&store, "sess", "turn-B", "b-user").await; // id3
        // Late write under already-finished turn-A (id4 > id3) — a background notifier.
        append_tool(&store, "sess", "turn-A", "late-tool").await; // id4
        let turns = store.get_turns_from_anchor("sess", 0).await.unwrap();
        // turn-A's turn_seq is MIN(id)=1 < turn-B's 3, so turn-A still sorts first;
        // the late tool (id4) sorts LAST inside turn-A by msg_seq.
        assert_eq!(turns[0].turn_id.as_deref(), Some("turn-A"));
        assert_eq!(
            turns[0].messages.last().unwrap().content.as_deref(),
            Some("late-tool")
        );
        assert_eq!(turns[1].turn_id.as_deref(), Some("turn-B"));
    }

    #[tokio::test]
    async fn turn_anchored_fetch_respects_anchor_floor_and_excludes_legacy_null() {
        let store = test_event_store().await;
        append_legacy_user(&store, "sess", "legacy").await; // turn_id NULL
        append_user(&store, "sess", "turn-A", "a-user").await; // turn_seq = its id
        append_user(&store, "sess", "turn-B", "b-user").await;
        let all = store.get_turns_from_anchor("sess", 0).await.unwrap();
        // Legacy NULL-turn rows are excluded from reconstruction (covered by summary).
        assert!(all.iter().all(|t| t.turn_id.is_some()));
        // Anchor at turn-B's turn_seq drops turn-A.
        let b_seq = all
            .iter()
            .find(|t| t.turn_id.as_deref() == Some("turn-B"))
            .unwrap()
            .turn_seq;
        let from_b = store.get_turns_from_anchor("sess", b_seq).await.unwrap();
        assert_eq!(from_b.len(), 1);
        assert_eq!(from_b[0].turn_id.as_deref(), Some("turn-B"));
    }

    #[tokio::test]
    async fn turn_seq_is_immutable_across_late_writes() {
        let store = test_event_store().await;
        append_user(&store, "sess", "turn-A", "a-user").await; // id1, turn_seq = 1
        append_assistant(&store, "sess", "turn-A", "a-asst").await;
        let before = store.get_turns_from_anchor("sess", 0).await.unwrap();
        let a_seq = before
            .iter()
            .find(|t| t.turn_id.as_deref() == Some("turn-A"))
            .unwrap()
            .turn_seq;
        append_tool(&store, "sess", "turn-A", "late-tool").await; // higher id, must not lower MIN
        let after = store.get_turns_from_anchor("sess", 0).await.unwrap();
        let a_seq2 = after
            .iter()
            .find(|t| t.turn_id.as_deref() == Some("turn-A"))
            .unwrap()
            .turn_seq;
        assert_eq!(
            a_seq, a_seq2,
            "turn_seq = MIN(id) is immutable; the anchor relies on this"
        );
    }

    #[tokio::test]
    async fn fetch_groups_turn_with_no_user_message() {
        // Scheduled/background turn: starts with a tool/assistant, no user_message.
        let store = test_event_store().await;
        append_assistant(&store, "sess", "turn-bg", "bg-asst").await;
        append_tool(&store, "sess", "turn-bg", "bg-tool").await;
        let turns = store.get_turns_from_anchor("sess", 0).await.unwrap();
        assert_eq!(turns.len(), 1);
        assert_eq!(turns[0].turn_id.as_deref(), Some("turn-bg"));
        assert!(
            turns[0].messages.iter().all(|m| m.role != "user"),
            "no synthesized user message"
        );
    }

    #[tokio::test]
    async fn fetch_carries_latest_terminal_status() {
        let store = test_event_store().await;
        append_user(&store, "sess", "turn-A", "a-user").await;
        append_task_end(&store, "sess", "turn-A", "failed").await; // earlier
        append_task_end(&store, "sess", "turn-A", "completed").await; // latest wins
        let turns = store.get_turns_from_anchor("sess", 0).await.unwrap();
        let a = turns
            .iter()
            .find(|t| t.turn_id.as_deref() == Some("turn-A"))
            .unwrap();
        assert_eq!(a.terminal_status, Some(TaskStatus::Failed));
    }

    #[tokio::test]
    async fn recent_turn_page_limits_turns_not_message_rows() {
        let store = test_event_store().await;
        // Newest turn has more messages than the page's turn limit. The page must
        // still return every row in that selected turn.
        append_user(&store, "sess", "turn-A", "a-user").await;
        append_user(&store, "sess", "turn-B", "b-user").await;
        append_assistant(&store, "sess", "turn-B", "b-a1").await;
        append_tool(&store, "sess", "turn-B", "b-t1").await;
        append_assistant(&store, "sess", "turn-B", "b-a2").await;

        let page1 = store.get_recent_turns_page("sess", None, 1).await.unwrap();
        assert_eq!(page1.len(), 1);
        assert_eq!(page1[0].turn_id.as_deref(), Some("turn-B"));
        assert_eq!(
            page1[0].messages.len(),
            4,
            "LIMIT applies to turns, not rows"
        );

        let page2 = store
            .get_recent_turns_page("sess", Some(page1[0].turn_seq), 1)
            .await
            .unwrap();
        assert_eq!(page2.len(), 1);
        assert_eq!(page2[0].turn_id.as_deref(), Some("turn-A"));
    }
}

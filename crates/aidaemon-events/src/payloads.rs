//! Event payload data structures.
//!
//! Each event type has a corresponding payload struct that contains
//! the event-specific data serialized as JSON.

use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;

use super::{TaskOutcome, TaskStatus};
use crate::traits::{
    MessageAnnotation, MessageAttachment, RequestCompletionContract, RequestReceiptPredicate,
    ToolCallMetadata, ToolCallSemantics, ToolOutcomeStatus, TruncationInfo,
};

// =============================================================================
// Session Events
// =============================================================================

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionEndReason {
    /// User explicitly ended the session
    UserEnded,
    /// Session timed out due to inactivity
    Timeout,
    /// Process is shutting down
    Shutdown,
    /// Error caused session to end
    Error,
}

// =============================================================================
// Conversation Events (canonical event stream)
// =============================================================================

/// Data for UserMessage event
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserMessageData {
    /// The message content
    pub content: String,
    /// Platform-specific message ID (for reference)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message_id: Option<String>,
    /// Whether this message has attachments
    #[serde(default)]
    pub has_attachments: bool,
    /// Structured annotations attached to the rendered content.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub annotations: Vec<MessageAnnotation>,
    /// Role of the speaker when the message was received.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user_role: Option<String>,
    /// Durable execution provenance for memory and retention policy. Mandate
    /// workers stamp `mandate`; ordinary owner turns omit this field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_origin: Option<String>,
    /// Turn ID (globally-unique UUID = this turn's opening user-message id).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_id: Option<String>,
    /// Structured file attachments (images, documents, etc.) saved to the inbox.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attachments: Vec<MessageAttachment>,
}
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AssistantResponseDisposition {
    /// A completed response that must be delivered as a new platform event.
    #[default]
    Terminal,
    /// A nonterminal acknowledgement whose platform surface remains owned by
    /// the background lifecycle for later progress and completion updates.
    BackgroundHandoff,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssistantResponseData {
    /// Canonical conversation message ID
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message_id: Option<String>,
    /// The response text content
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    /// Tool calls included in this response
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallInfo>>,
    /// Model used for this response
    pub model: String,
    /// Input tokens used
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_tokens: Option<u32>,
    /// Output tokens used
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_tokens: Option<u32>,
    /// Structured annotations attached to the rendered content.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub annotations: Vec<MessageAnnotation>,
    /// Turn ID (globally-unique UUID = this turn's opening user-message id).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_id: Option<String>,
    /// Task that generated this response. `EventEmitter` injects this field at
    /// the write boundary when the caller omits it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
    /// Durable execution receipts the runtime used to close this response.
    /// This is a graph edge, not a claim inferred later from response prose.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub referenced_receipts: Vec<CompletionProofReference>,
    /// Typed lifecycle role consumed by channel delivery. Transports must not
    /// infer this state from response wording.
    #[serde(default)]
    pub disposition: AssistantResponseDisposition,
    /// Files this message delivered to the owner (a picture or document the
    /// agent sent), kept so the transcript shows them again.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attachments: Vec<MessageAttachment>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CompletionProofReference {
    pub receipt_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result_id: Option<String>,
    /// Task-scoped obligation nodes this exact receipt closed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub obligation_ids: Vec<String>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ResponseDeliveryState {
    Queued,
    Sent,
    PlatformAcknowledged,
    Edited,
    Failed,
    Rendered,
    Read,
}

/// One immutable transport transition for a generated assistant response.
/// Unsupported states simply remain absent; a successful API call records
/// `PlatformAcknowledged`, while transports with weaker APIs can stop at
/// `Sent`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ResponseDeliveryData {
    pub response_id: String,
    pub task_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_id: Option<String>,
    pub platform: String,
    pub state: ResponseDeliveryState,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub platform_message_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_code: Option<String>,
    pub occurred_at: String,
}

/// Tool call information (subset of ToolCall for storage)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallInfo {
    /// Tool call ID from the provider
    pub id: String,
    /// Tool name
    pub name: String,
    /// Arguments as JSON value (not string, for better querying)
    pub arguments: JsonValue,
    /// Provider-specific metadata (e.g., Gemini thought_signature).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra_content: Option<JsonValue>,
}

// =============================================================================
// Tool Events
// =============================================================================

/// Data for ToolCall event
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallData {
    /// Tool call ID (for matching with result)
    pub tool_call_id: String,
    /// Tool name
    pub name: String,
    /// Arguments passed to the tool
    pub arguments: JsonValue,
    /// Brief summary for display (e.g., "ls -la /home")
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    /// Associated task ID
    #[serde(skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
    /// Optional idempotency key for replay-safe execution tracking.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idempotency_key: Option<String>,
    /// Optional policy revision used when this tool call was emitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy_rev: Option<u32>,
    /// Optional risk score (0.0-1.0) observed at tool-call time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub risk_score: Option<f32>,
    /// Canonical operation identity assigned by the durable task kernel before
    /// adapter dispatch. Model call IDs and plan-step IDs are intentionally not
    /// operation identities because both can change during replanning.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stable_operation_key: Option<String>,
    /// Exact task-local obligations this proposal is eligible to satisfy.
    /// The kernel assigns these IDs before the claim is persisted; downstream
    /// reducers never reconstruct cardinality ownership from tool-name overlap.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub obligation_ids: Vec<String>,
    /// Producer-declared ceilings captured with the durable claim. These are
    /// replay inputs, not mutable in-process counters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_operation_attempts: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_operation_invocations: Option<usize>,
    /// Typed lineage for a proposal which does not represent an unrelated
    /// fresh operation. Durable replay reuses an existing receipt without
    /// consuming invocation cardinality; reconciliation records that a tool's
    /// postcondition check invalidated that exact receipt before re-execution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operation_lineage: Option<ToolOperationLineage>,
    /// Turn ID (globally-unique UUID = this turn's opening user-message id).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_id: Option<String>,
    /// What the call declared it may do, recorded before it was dispatched.
    /// `None` (every row written before this field existed, and records
    /// that are not a dispatch) means unknown: a reader must treat the call
    /// as possibly having changed anything.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub declared_effects: Option<ToolCallDeclaredEffects>,
}

/// The typed effects one tool call declared before dispatch: the kernel's
/// per-call annotations and the call's mutation effects (the same set its
/// receipt carries in `semantics.mutation_effects`). A call whose
/// `read_only` is false is dispatched only after its `ToolCall` event is
/// stored, so a missing record proves such a call never ran; a record with
/// no result is a call cut off in flight, classified by these effects.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct ToolCallDeclaredEffects {
    /// The kernel's `ToolAnnotations::read_only` for this exact call: it
    /// changes nothing (it may still read from outside the machine).
    #[serde(default)]
    pub read_only: bool,
    /// The call sends data or acts outside the owner's machine and
    /// workspace (`ToolAnnotations::egress`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub egress: bool,
    /// `ToolAnnotations::destructive`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub destructive: bool,
    /// The call's declared mutation effects (empty for a read).
    #[serde(
        default,
        skip_serializing_if = "crate::traits::ToolMutationEffects::is_empty"
    )]
    pub mutation_effects: crate::traits::ToolMutationEffects,
    /// The call starts child agents, whose own calls are recorded under
    /// their own tasks (`ToolDispatchFacts::spawns_child_agents`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub spawns_child_agents: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ToolOperationLineage {
    DurableReplay {
        source_operation_id: String,
        source_result_id: String,
    },
    ReconcileInvalidated {
        source_operation_id: String,
        source_result_id: String,
    },
}

/// Data for ToolResult event
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolResultData {
    /// Canonical conversation message ID
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message_id: Option<String>,
    /// Tool call ID (matches ToolCall event)
    pub tool_call_id: String,
    /// Tool name
    pub name: String,
    /// Result content (may be truncated for large outputs)
    pub result: String,
    /// Whether the tool succeeded
    pub success: bool,
    /// Execution duration in milliseconds
    pub duration_ms: u64,
    /// Error message if failed
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// Associated task ID
    #[serde(skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
    /// Structured annotations attached to the rendered content.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub annotations: Vec<MessageAnnotation>,
    /// Turn ID (globally-unique UUID = this turn's opening user-message id).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_id: Option<String>,
    /// Files saved for agent vision (e.g. browser screenshots).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attachments: Vec<MessageAttachment>,
    /// Versioned structured execution receipt. Legacy events omit this field;
    /// readers must treat an absent receipt as unknown rather than infer that
    /// every requested effect occurred.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub receipt: Option<ToolReceiptV1>,
}

impl ToolResultData {
    /// Canonical adapter outcome for control-plane decisions. New events carry
    /// a receipt; the boolean is consulted only for legacy rows that predate
    /// typed outcomes.
    pub fn outcome_status(&self) -> ToolOutcomeStatus {
        self.receipt.as_ref().map_or(
            if self.success {
                ToolOutcomeStatus::Succeeded
            } else {
                ToolOutcomeStatus::FailedPermanent
            },
            |receipt| receipt.outcome_status,
        )
    }

    pub fn succeeded(&self) -> bool {
        self.outcome_status() == ToolOutcomeStatus::Succeeded
    }

    /// The invocation reached a terminal, usable observation. A negative
    /// domain result is complete evidence, but is deliberately not relabeled
    /// as adapter success.
    pub fn completed_observation(&self) -> bool {
        matches!(
            self.outcome_status(),
            ToolOutcomeStatus::Succeeded | ToolOutcomeStatus::CompletedWithNegativeResult
        )
    }

    pub fn failed(&self) -> bool {
        self.outcome_status().is_failure()
    }

    /// Projection retained solely for old event readers and serialized schema
    /// compatibility. It must always be derived from the typed receipt when a
    /// receipt exists.
    pub fn compatibility_success(&self) -> bool {
        self.succeeded()
    }
}

/// How the daemon obtained the durable outcome recorded in a tool receipt.
///
/// `LegacyText` is deliberately explicit: compatibility parsing can guide a
/// retry, but it is weaker evidence than an outcome reported by the tool or
/// derived from exit/HTTP/transport metadata.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ToolOutcomeEvidenceSource {
    ToolReported,
    StructuredMetadata,
    DurableReplay,
    LegacyText,
}

/// Durable, content-safe subset of [`ToolCallMetadata`].
///
/// Large read bodies and direct-response prose intentionally stay out of this
/// record. The receipt owns execution facts needed for recovery, policy audit,
/// and completion evaluation; `ToolResultData::result` owns the bounded durable
/// display/audit text.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ToolReceiptV1 {
    pub schema_version: u16,
    pub outcome_status: ToolOutcomeStatus,
    #[serde(default)]
    pub invocation_stage: crate::traits::ToolInvocationStage,
    pub outcome_evidence: ToolOutcomeEvidenceSource,
    #[serde(default)]
    pub receipt_kind: crate::traits::ToolReceiptKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub access_manifest: Option<crate::traits::ToolCallAccessManifest>,
    #[serde(default)]
    pub access_enforcement: crate::traits::ToolAccessEnforcement,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub access_denial: Option<crate::traits::ToolAccessDenial>,
    #[serde(default)]
    pub contract_rejected: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_tool_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idempotency_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
    #[serde(default)]
    pub timed_out: bool,
    #[serde(default)]
    pub background_started: bool,
    #[serde(default)]
    pub detached: bool,
    #[serde(default)]
    pub completion_notifications_enabled: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transport_error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub http_status: Option<u16>,
    /// Canonical id of the resource a strictly successful write created,
    /// copied from the adapter's metadata (never from result text).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created_resource_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub truncation: Option<TruncationInfo>,
    /// Completeness, range, source, and stable digest of the result body.
    /// Schema-v1 rows deserialize to an explicit unavailable provenance.
    #[serde(default)]
    pub result_provenance: crate::traits::ToolResultProvenance,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub authorization_preflight: Option<crate::traits::AuthorizationPreflightRecord>,
    /// Exact task-scoped proof-graph obligations closed by this receipt.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub completion_obligation_ids: Vec<String>,
    /// Pending obligations owned by a nonterminal invocation. Background
    /// transition receipts use this field to carry proof ownership across the
    /// process boundary without falsely marking the obligation complete.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub continuation_obligation_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "ToolCallSemantics::is_empty")]
    pub semantics: ToolCallSemantics,
    /// Exact observations produced by a dispatched adapter result. These are
    /// copied from result metadata only after dispatch; intended call
    /// semantics are never promoted into observed evidence.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub observations: Vec<crate::traits::ToolObservationEvidence>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub collection_observations: Vec<crate::traits::ToolCollectionObservation>,
    /// Exact owner-mandate grant checked for this call. This is an audit fact,
    /// not a reusable capability; replay still revalidates current policy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mandate_authority: Option<crate::traits::MandateAuthorityGrant>,
    /// The declared checklist items this call took on (a launch's
    /// `checklist_items`), copied from its metadata.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub checklist_items: Vec<usize>,
    /// How many runs the call launched (still working or ended within it),
    /// from its metadata.
    #[serde(default, skip_serializing_if = "is_zero_runs")]
    pub launched_runs: usize,
    /// How many separate changes the call made, from its metadata.
    #[serde(default, skip_serializing_if = "is_zero_runs")]
    pub changes_made: usize,
}

fn is_zero_runs(value: &usize) -> bool {
    *value == 0
}

impl ToolReceiptV1 {
    // Exact-observation assertions are additive, serde-defaulted fields. Keep
    // the existing version so durable v7 mutation and continuation receipts
    // remain admissible across this upgrade.
    pub const SCHEMA_VERSION: u16 = 7;

    pub fn from_metadata(
        metadata: &ToolCallMetadata,
        outcome_status: ToolOutcomeStatus,
        outcome_evidence: ToolOutcomeEvidenceSource,
        idempotency_key: Option<String>,
    ) -> Self {
        let dispatched = metadata.invocation_stage.reached_dispatch();
        Self {
            schema_version: Self::SCHEMA_VERSION,
            outcome_status,
            invocation_stage: metadata.invocation_stage,
            outcome_evidence,
            receipt_kind: metadata.receipt_kind,
            access_manifest: metadata.access_manifest.clone(),
            access_enforcement: metadata.access_enforcement,
            access_denial: metadata.access_denial.clone(),
            contract_rejected: metadata.contract_rejected,
            effective_tool_name: metadata.effective_tool_name.clone(),
            idempotency_key,
            exit_code: metadata.exit_code,
            timed_out: metadata.timed_out,
            background_started: metadata.background_started,
            detached: metadata.detached,
            completion_notifications_enabled: metadata.completion_notifications_enabled,
            transport_error: metadata.transport_error.clone(),
            http_status: metadata.http_status,
            created_resource_id: metadata.created_resource_id.clone(),
            truncation: metadata.truncation.clone(),
            result_provenance: metadata.result_provenance.clone().unwrap_or_default(),
            authorization_preflight: metadata.authorization_preflight.clone(),
            completion_obligation_ids: Vec::new(),
            continuation_obligation_ids: Vec::new(),
            semantics: metadata.semantics.clone(),
            observations: if dispatched {
                metadata.observations.clone()
            } else {
                Vec::new()
            },
            collection_observations: if dispatched {
                metadata.collection_observations.clone()
            } else {
                Vec::new()
            },
            mandate_authority: None,
            checklist_items: metadata.checklist_items.clone(),
            launched_runs: metadata.launched_runs,
            changes_made: metadata.changes_made,
        }
    }

    pub fn to_metadata(&self) -> ToolCallMetadata {
        ToolCallMetadata {
            receipt_kind: self.receipt_kind,
            access_manifest: self.access_manifest.clone(),
            access_enforcement: self.access_enforcement,
            access_denial: self.access_denial.clone(),
            outcome_status: Some(self.outcome_status),
            invocation_stage: crate::traits::ToolInvocationStage::Replayed,
            receipt_replayed: true,
            contract_rejected: self.contract_rejected,
            effective_tool_name: self.effective_tool_name.clone(),
            exit_code: self.exit_code,
            timed_out: self.timed_out,
            background_started: self.background_started,
            detached: self.detached,
            completion_notifications_enabled: self.completion_notifications_enabled,
            transport_error: self.transport_error.clone(),
            http_status: self.http_status,
            created_resource_id: self.created_resource_id.clone(),
            truncation: self.truncation.clone(),
            result_provenance: Some({
                let mut provenance = self.result_provenance.clone();
                provenance.source = crate::traits::ToolResultContentSource::DurableReplay;
                provenance
            }),
            authorization_preflight: self.authorization_preflight.clone(),
            semantics: self.semantics.clone(),
            observations: self.observations.clone(),
            collection_observations: self.collection_observations.clone(),
            checklist_items: self.checklist_items.clone(),
            launched_runs: self.launched_runs,
            changes_made: self.changes_made,
            ..ToolCallMetadata::default()
        }
    }

    /// The typed outcome recorded in the receipt line [`Self::context_header`]
    /// wrote at the start of a reconstructed tool result, or `None` when the
    /// text does not start with one. This reads the daemon's own machine
    /// line, never the result's words.
    pub fn outcome_in_context_header(text: &str) -> Option<ToolOutcomeStatus> {
        let fields = Self::context_header_fields(text)?;
        let (_, fields) = fields.split_once(": ")?;
        let value = fields
            .split("; ")
            .find_map(|field| field.strip_prefix("outcome="))?;
        [
            ToolOutcomeStatus::Succeeded,
            ToolOutcomeStatus::CompletedWithNegativeResult,
            ToolOutcomeStatus::FailedRetryable,
            ToolOutcomeStatus::FailedPermanent,
            ToolOutcomeStatus::Blocked,
            ToolOutcomeStatus::Backgrounded,
        ]
        .into_iter()
        .find(|status| status.as_str() == value)
    }

    /// The fields of the receipt line [`Self::context_header`] wrote at the
    /// start of `text`, or `None` when it does not start with one.
    fn context_header_fields(text: &str) -> Option<&str> {
        let line = text.trim_start().lines().next()?;
        // Machine marker: the line `context_header` writes.
        line.strip_prefix("[Tool receipt v")?.strip_suffix(']')
    }

    /// A reconstructed tool result without the receipt line
    /// [`Self::context_header`] put before it for the model; the text as it
    /// is when it starts with none.
    pub fn without_context_header(text: &str) -> &str {
        if Self::context_header_fields(text).is_none() {
            return text;
        }
        let text = text.trim_start();
        text.split_once('\n').map_or("", |(_, rest)| rest)
    }

    /// Compact trusted control-plane header prepended when a durable tool
    /// result is reconstructed for a later model turn.
    pub fn context_header(&self) -> String {
        let provenance = &self.result_provenance;
        let requested = match provenance.requested_range.as_ref() {
            Some(crate::traits::ReadFileSelectionMetadata::Full) => "full".to_string(),
            Some(crate::traits::ReadFileSelectionMetadata::BoundedRange {
                start_line,
                end_line,
            }) => format!("lines:{start_line}-{end_line}"),
            Some(crate::traits::ReadFileSelectionMetadata::OpenEndedRange { start_line }) => {
                format!("lines:{start_line}-end")
            }
            Some(crate::traits::ReadFileSelectionMetadata::Tail { requested_lines }) => {
                format!("tail:{requested_lines}")
            }
            None => "not_applicable".to_string(),
        };
        let returned = match (provenance.returned_start_line, provenance.returned_end_line) {
            (Some(start), Some(end)) => format!("lines:{start}-{end}"),
            _ => "not_applicable".to_string(),
        };
        let result_id = provenance.result_id.as_deref().unwrap_or("unavailable");
        // Every fact a reply may state about this call is on this one line:
        // whether anything ran, whether it was backgrounded/detached, the exit
        // code, how many authoritative bytes came back, and which authority
        // boundary (if any) refused it. Adapters never need a bespoke note.
        let exit_code = self
            .exit_code
            .map(|code| code.to_string())
            .unwrap_or_else(|| "none".to_string());
        let denial = self
            .access_denial
            .as_ref()
            .map(|denial| denial.reason_code.as_str())
            .unwrap_or("none");
        format!(
            "[Tool receipt v{}: stage={:?}; outcome={}; dispatched={}; background_started={}; detached={}; exit_code={}; bytes_returned={}; denial={}; result_id={}; source={}; model_view={}; durable_view={}; requested_range={}; returned_range={}]",
            self.schema_version,
            self.invocation_stage,
            self.outcome_status.as_str(),
            self.invocation_stage.reached_dispatch(),
            self.background_started,
            self.detached,
            exit_code,
            provenance.authoritative_chars,
            denial,
            result_id,
            provenance.source.as_str(),
            provenance.model_view_completeness.as_str(),
            provenance.durable_view_completeness.as_str(),
            requested,
            returned,
        )
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ResourceProvenance {
    CurrentAttachment,
    ToolObservation,
    ToolArtifact,
    ToolTarget,
}

/// Durable resource identity projected from the canonical event stream.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ResourceRegisteredData {
    pub schema_version: u16,
    pub resource_id: String,
    pub kind: String,
    pub locator: String,
    pub display_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mime_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    pub provenance: ResourceProvenance,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub produced_by_tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_tool: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_id: Option<String>,
}

impl ResourceRegisteredData {
    pub const SCHEMA_VERSION: u16 = 1;

    pub fn from_attachment(
        attachment: &MessageAttachment,
        produced_by_tool_call_id: Option<String>,
        task_id: Option<String>,
        turn_id: Option<String>,
    ) -> Option<Self> {
        let resource_id = attachment.resource_id.clone()?;
        let provenance = match attachment.provenance {
            crate::traits::AttachmentProvenance::Inbound => ResourceProvenance::CurrentAttachment,
            crate::traits::AttachmentProvenance::ToolObservation => {
                ResourceProvenance::ToolObservation
            }
            crate::traits::AttachmentProvenance::ToolArtifact => ResourceProvenance::ToolArtifact,
        };
        Some(Self {
            schema_version: Self::SCHEMA_VERSION,
            resource_id,
            kind: "file".to_string(),
            locator: attachment.local_path.clone(),
            display_name: attachment.filename.clone(),
            mime_type: Some(attachment.mime_type.clone()),
            size_bytes: Some(attachment.size_bytes),
            sha256: attachment.sha256.clone(),
            provenance,
            produced_by_tool_call_id,
            source_tool: attachment.source_tool.clone(),
            task_id,
            turn_id,
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ResourceInvalidatedData {
    pub schema_version: u16,
    pub resource_id: String,
    pub reason: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_id: Option<String>,
}

impl ResourceInvalidatedData {
    pub const SCHEMA_VERSION: u16 = 1;
}

// =============================================================================
// LLM Events
// =============================================================================

/// Data for LlmCall event — per-call latency and token telemetry.
///
/// The stages of one streamed model call, in milliseconds from the start of
/// its last attempt (`latency_ms - total_ms` is time spent before it).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamTiming {
    /// Response headers arrived: connection, upload and admission.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub headers_ms: Option<u64>,
    /// First sign of generation: reasoning, text or a tool call.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_output_ms: Option<u64>,
    /// First text or tool-call output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_visible_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_ms: Option<u64>,
    /// Output tokens spent on reasoning (included in `output_tokens`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_tokens: Option<u64>,
}

/// Emitted once per LLM provider call in the agent loop (including the root
/// orchestrator turns that `task_activity` rows do not cover). Captures the
/// missing "how long did the model take?" signal plus fallback metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmCallData {
    /// Unique identifier correlating this event with a token_usage row.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub call_id: Option<String>,
    /// Background or auxiliary call purpose (e.g. summarization).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub call_purpose: Option<String>,
    /// Associated task ID.
    pub task_id: String,
    /// Iteration where this call occurred (1-based).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iteration: Option<u32>,
    /// Model requested for this call.
    pub model: String,
    /// Model that actually produced the response (differs from `model` on fallback).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_model: Option<String>,
    /// Whether the call fell back to a different model/provider.
    #[serde(default)]
    pub fell_back: bool,
    /// Number of provider attempts made (1 = no retry/fallback).
    #[serde(default)]
    pub attempts: u32,
    /// End-to-end latency including any recovery/fallback, in milliseconds.
    pub latency_ms: u64,
    /// Server-reported prefill (prompt evaluation) time in ms, when the backend
    /// exposes it (llama.cpp `timings.prompt_ms`). Splits `latency_ms` into its
    /// prefill component so a slow call can be attributed to cold prefill vs
    /// long decode vs queue contention (`latency_ms - prompt_ms - decode_ms`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_ms: Option<f64>,
    /// Server-reported decode (token generation) time in ms, when exposed
    /// (llama.cpp `timings.predicted_ms`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_ms: Option<f64>,
    /// Where the answering attempt spent its time, seen from this side.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_timing: Option<StreamTiming>,
    /// Actual input (prompt) tokens reported by the provider.
    #[serde(default)]
    pub input_tokens: u32,
    /// Actual output (completion) tokens reported by the provider.
    #[serde(default)]
    pub output_tokens: u32,
    /// Input tokens served from a provider-side cache, when reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_input_tokens: Option<u32>,
    /// Input tokens newly written into a provider-side cache, when reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_creation_input_tokens: Option<u32>,
    /// Input tokens that were not provider-cache hits (`input_tokens - cached_input_tokens`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fresh_input_tokens: Option<u32>,
    /// Estimated input tokens computed at message-build time (for est-vs-actual drift).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub est_input_tokens: Option<u32>,
    /// Number of tool calls requested in the response.
    #[serde(default)]
    pub tool_calls_count: u32,
    /// Message-build phase duration for this iteration, in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub build_ms: Option<u64>,
    /// Hash of message zero (system prompt) for prefix-cache attribution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_hash_system: Option<String>,
    /// Hash of the pre-current-turn history region for prefix-cache attribution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_hash_pre_boundary: Option<String>,
    /// Hash of effective tool definitions sent to the provider.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_defs_hash: Option<String>,
    /// Tool names actually offered to the model on this call (after policy
    /// filtering, force-text, and budget fitting). Lets `db_probe --task` answer
    /// "was tool X available when the model chose tool Y" — e.g. whether
    /// computer_use was present when the model fell back to terminal.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub offered_tools: Vec<String>,
    /// Tool names the model called in its response to this call (empty for a
    /// text-only response).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub chosen_tools: Vec<String>,
    /// Hash of the injected session summary message, if present.
    /// Retired by Pillar A; always written as `None`/empty. Kept for
    /// parser/back-compat so older event rows can still be deserialized.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_summary_hash: Option<String>,
    /// Hash of the task-context tail message (the `role == "system"` message
    /// whose content starts with `[Task Context]`) within the `[1..boundary)`
    /// region. `None`/empty when no tail is present.
    ///
    /// A tail-only flip (this field changes while `prefix_hash_archived` is
    /// stable) is EXPECTED per task: the tail carries per-task volatile context
    /// (timestamp, session context, memories) that changes every turn. It is
    /// not a bug signal. Only a `prefix_hash_archived` flip without a Window
    /// decision / Prefix mutation / fp_mismatch indicates a problem.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tail_hash: Option<String>,
    /// Hash of the pre-boundary archived region `[1..boundary)` EXCLUDING the
    /// tail message. Equals `prefix_hash_pre_boundary` when no tail is
    /// present.
    ///
    /// Diagnosis rule: `prefix_hash_archived` flipping WITHOUT a Window
    /// decision / Prefix mutation / fp_mismatch = bug; tail-only flip =
    /// expected.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_hash_archived: Option<String>,
    /// Index of the current-turn boundary in the final provider payload.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boundary_pos: Option<usize>,
    /// Number of messages in the final provider payload.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message_count: Option<usize>,
    /// Exact persisted source identities whose content survived rendering and
    /// eviction into this provider call. Internal/synthetic prompt records have
    /// no source identity and are intentionally absent.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub projected_source_message_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub projected_source_turn_ids: Vec<String>,
    /// Whether this call forced text-only mode and omitted tool definitions.
    #[serde(default)]
    pub force_text: bool,
    /// Whether provider token usage was available for this call.
    #[serde(default)]
    pub token_usage_present: bool,
    /// Authoritative provenance for token accounting. Failed/time-limited
    /// calls commonly lack provider usage; an input estimate remains visible
    /// without being mixed into measured billing totals.
    #[serde(default)]
    pub token_usage_evidence: TokenUsageEvidence,
    /// Whether the provider call ultimately failed after recovery was exhausted.
    #[serde(default)]
    pub failed: bool,
    /// Final provider/recovery error for failed calls.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// Typed terminal provider cause. This is the stable operational signal;
    /// `error` remains human-readable context and is never parsed for health or
    /// recovery decisions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_error_kind: Option<crate::provider::ProviderErrorKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_status: Option<u16>,
    /// The model's reasoning summary for this call, secrets redacted and
    /// capped at [`LlmCallData::REASONING_MAX_CHARS`]: why it chose what it
    /// did, for reading a run after the fact. Never fed back to a model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
}

impl LlmCallData {
    /// The longest reasoning summary an event keeps.
    pub const REASONING_MAX_CHARS: usize = 8_000;

    /// `reasoning` as an event keeps it: blank is none, a long summary keeps
    /// its first [`Self::REASONING_MAX_CHARS`] characters and says so.
    pub fn kept_reasoning(reasoning: Option<&str>) -> Option<String> {
        let reasoning = reasoning?.trim();
        if reasoning.is_empty() {
            return None;
        }
        let mut chars = reasoning.char_indices();
        Some(match chars.nth(Self::REASONING_MAX_CHARS) {
            Some((cut, _)) => format!("{} [...]", &reasoning[..cut]),
            None => reasoning.to_string(),
        })
    }
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TokenUsageEvidence {
    ProviderMeasured,
    EstimatedInputOnly,
    #[default]
    Unavailable,
}

// =============================================================================
// Agent Thinking Events
// =============================================================================

/// Data for ThinkingStart event
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThinkingStartData {
    /// Current iteration number (1-based)
    pub iteration: u32,
    /// Associated task ID
    pub task_id: String,
    /// Total tool calls so far in this task
    #[serde(default)]
    pub total_tool_calls: u32,
}

// =============================================================================
// Policy / Routing Events
// =============================================================================

/// Data for PolicyDecision event (shadow vs thin-router decisions).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolicyDecisionData {
    /// Associated task ID.
    pub task_id: String,
    /// Baseline model decision from prior routing path.
    pub old_model: String,
    /// Policy profile-based model decision.
    pub new_model: String,
    /// Baseline tier ("fast" | "primary" | "smart").
    pub old_tier: String,
    /// Policy profile ("cheap" | "balanced" | "strong").
    pub new_profile: String,
    /// Whether old/new decisions differed.
    pub diverged: bool,
    /// Whether policy routing is enforced.
    pub policy_enforce: bool,
    /// Risk score at routing time.
    pub risk_score: f32,
    /// Uncertainty score at routing time.
    pub uncertainty_score: f32,
}

/// Runtime policy metrics snapshot exposed by the dashboard API.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct PolicyMetricsData {
    pub tool_exposure_samples: u64,
    pub tool_exposure_before_sum: u64,
    pub tool_exposure_after_sum: u64,
    pub tool_schema_contract_rejections_total: u64,
    pub context_bleed_prevented_total: u64,
    pub context_mismatch_preflight_drop_total: u64,
    pub followup_mode_overrides_total: u64,
    pub tokens_failed_tasks_total: u64,
    pub est_input_token_samples: u64,
    pub est_input_tokens_total: u64,
    pub est_msg_tokens_total: u64,
    pub est_tool_tokens_total: u64,
    pub est_tool_tokens_high_share_total: u64,
    pub est_tool_tokens_high_abs_total: u64,
    pub llm_payload_invalid_total: u64,
    pub llm_payload_invalid_breakdown: Vec<LlmPayloadInvalidMetric>,
    pub harness_eval_tasks_total: u64,
    pub harness_eval_overall_avg: f64,
}

/// Durable cumulative policy counters for one daemon boot. Consumers select
/// the latest snapshot per `boot_id`; summing every row would double count.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolicyMetricsSnapshotData {
    pub schema_version: u16,
    pub boot_id: String,
    pub metrics: PolicyMetricsData,
}

impl PolicyMetricsSnapshotData {
    pub const SCHEMA_VERSION: u16 = 1;
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmPayloadInvalidMetric {
    pub provider: String,
    pub model: String,
    pub reason: String,
    pub count: u64,
}

/// Durable capability policy shared by prompt retrieval and every background
/// memory projection. The reason is a bounded runtime code, never copied user
/// prose.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct MemoryPolicyCompiledData {
    pub task_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_id: Option<String>,
    pub access: MemoryPipelineAccess,
    pub reason_code: String,
    pub retrieval_suppressed: bool,
    pub persistence_suppressed: bool,
}

/// Correctness-critical snapshot of the contract that owns a task's receipt
/// obligations. This is separate from `DecisionPointData`: diagnostics may be
/// sampled or disabled, while task outcome reconciliation must always have a
/// durable typed contract to evaluate after provider/finalizer failures.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskContractCompiledData {
    pub schema_version: u16,
    pub task_id: String,
    pub contract: RequestCompletionContract,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub required_invocations: Vec<RequestReceiptPredicate>,
}

impl TaskContractCompiledData {
    pub const SCHEMA_VERSION: u16 = 3;
}

/// One typed expectation the executing model declared for the current task
/// (from its `track_requirements` checklist). Only typed content is kept:
/// mutation effects, an observation flag, exact targets, and the model's own
/// status. Free text is never an obligation.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ExecutorExpectationItem {
    pub index: usize,
    pub description: String,
    #[serde(default)]
    pub requires_observation: bool,
    #[serde(default)]
    pub mutation_effects: crate::traits::ToolMutationEffects,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub targets: Vec<String>,
    /// Exact subject/facet evidence bindings. `targets` remains as the legacy
    /// string protocol for persisted events; new declarations populate both.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub observation_targets: Vec<crate::traits::RequestObservationTarget>,
    /// Resource IDs the model named that no registered tool advertises. They
    /// were removed from `targets` before compilation because no receipt can
    /// ever carry them; recorded so the drop stays auditable.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unbound_targets: Vec<String>,
    /// Indices of earlier items this one builds on (`depends_on`). An
    /// observation another item depends on is a prerequisite: the dependent
    /// work cannot make it stale.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub depends_on: Vec<usize>,
    /// The owner's units of work (indices into the turn contract's
    /// `owner_units`) this item carries out: the typed link from the
    /// executor's plan to the owner's request.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub owner_units: Vec<usize>,
    /// The model's declared status (`pending`, `in_progress`, `completed`,
    /// `deferred`, ...). Receipts decide satisfaction; only an explicit
    /// `deferred`/`skipped` abandons an item.
    pub status: String,
}

/// The executing model's own typed statement of what the request requires.
/// Compiled into ledger obligations exactly like assessor-authored
/// expectations, but treated as strong: the model declared them with full
/// context, so leaving them open is incompleteness, not contract noise.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ExecutorExpectationsDeclaredData {
    pub schema_version: u16,
    pub task_id: String,
    pub items: Vec<ExecutorExpectationItem>,
    /// The model's own verdict on the whole request, when it gave one
    /// (`track_requirements`' `outcome`). A claimed `done` is still judged
    /// by receipts and can be downgraded; `partial` and `blocked` end the
    /// run unmet and nothing upgrades them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outcome: Option<ExecutorClaimedOutcome>,
    /// With an unfinished outcome: the resource on this machine the work
    /// ran out of, when that is what stopped it (`track_requirements`'
    /// `short_of`). The owner can free it, so the run's end offers how.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub short_of: Option<ShortResource>,
}

/// A resource on the owner's machine that work can run out of and the owner
/// can free: the typed reason a run stopped, declared by the working agent
/// that saw it run out, never read from an error's wording.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ShortResource {
    /// The computer's own disk.
    DiskSpace,
    /// The disk Docker keeps its images, containers and volumes on.
    DockerDiskSpace,
    /// Memory.
    Memory,
}

impl ShortResource {
    pub const PROTOCOL_NAMES: [&'static str; 3] = ["disk_space", "docker_disk_space", "memory"];

    pub fn from_protocol_name(name: &str) -> Option<Self> {
        match name {
            "disk_space" => Some(Self::DiskSpace),
            "docker_disk_space" => Some(Self::DockerDiskSpace),
            "memory" => Some(Self::Memory),
            _ => None,
        }
    }
}

/// How the working agent says the request ended.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ExecutorClaimedOutcome {
    /// Everything asked for is done (receipts still judge it).
    Done,
    /// Some of it is done; the rest is not.
    Partial,
    /// It could not be done; something outside the run stands in the way.
    Blocked,
    /// The work waits on the owner's choice, asked as the run's final reply
    /// (for example: earlier results exist, and redoing the work would
    /// replace or duplicate them). Nothing is done in the owner's name until
    /// they answer.
    NeedsOwner,
    /// Done, and nothing has changed since the previous run of this
    /// scheduled work: there is nothing new to tell the owner. Judged as
    /// done; an automation set to report only changes stays quiet.
    NothingNew,
}

impl ExecutorClaimedOutcome {
    pub fn from_protocol_name(name: &str) -> Option<Self> {
        match name {
            "done" => Some(Self::Done),
            "partial" => Some(Self::Partial),
            "blocked" => Some(Self::Blocked),
            "needs_owner" => Some(Self::NeedsOwner),
            "nothing_new" => Some(Self::NothingNew),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Done => "done",
            Self::Partial => "partial",
            Self::Blocked => "blocked",
            Self::NeedsOwner => "needs_owner",
            Self::NothingNew => "nothing_new",
        }
    }

    pub const PROTOCOL_NAMES: [&'static str; 5] =
        ["done", "partial", "blocked", "needs_owner", "nothing_new"];

    /// The unmet requirement a run ending on this verdict records, in words
    /// the owner reads.
    pub fn unmet_line(self) -> String {
        match self {
            Self::NeedsOwner => "the request waits on the owner's answer".to_string(),
            other => format!("the agent reported the request as {}", other.as_str()),
        }
    }

    /// Whether the agent says the request is not fully done.
    pub const fn unfinished(self) -> bool {
        !matches!(self, Self::Done | Self::NothingNew)
    }
}

impl ExecutorExpectationsDeclaredData {
    pub const SCHEMA_VERSION: u16 = 2;
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MemoryPipelineAccess {
    Allowed,
    Suppressed,
}

/// Data for DecisionPoint event (flight recorder).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionPointData {
    /// Decision type emitted at this point in the task.
    pub decision_type: DecisionType,
    /// Associated task ID.
    pub task_id: String,
    /// Iteration where this decision occurred (0 when outside loop).
    pub iteration: u32,
    /// Severity of the persisted decision signal.
    #[serde(default)]
    pub severity: DiagnosticSeverity,
    /// Stable machine-readable code for analytics/grouping.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    /// Flexible structured data for this decision.
    pub metadata: JsonValue,
    /// Human-readable summary of the decision.
    pub summary: String,
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, strum::IntoStaticStr,
)]
#[serde(rename_all = "snake_case")]
#[strum(serialize_all = "snake_case")]
pub enum DiagnosticSeverity {
    #[default]
    Info,
    Warning,
    Error,
}

impl DiagnosticSeverity {
    pub fn as_str(self) -> &'static str {
        self.into()
    }

    pub fn is_warning_or_higher(self) -> bool {
        matches!(
            self,
            DiagnosticSeverity::Warning | DiagnosticSeverity::Error
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, strum::IntoStaticStr)]
#[serde(rename_all = "snake_case")]
#[strum(serialize_all = "snake_case")]
pub enum DecisionType {
    SkillMatch,
    MemoryRetrieval,
    IntentGate,
    ExecutionPlanningGate,
    ExecutionCritiquePass,
    ExecutionBudgetSelection,
    ExecutionStateSnapshot,
    MandateDeliberation,
    MandateAuthorityGate,
    IdempotencyReceiptReplayed,
    IdempotencyReceiptInvalidated,
    IdempotencyIndeterminateBlock,
    EvidenceGate,
    FinalizationStateSnapshot,
    ExecutionFailureClassification,
    PostExecutionValidation,
    RepetitiveCallDetection,
    SemanticReadDecision,
    ConsecutiveSameToolDetection,
    AlternatingPatternDetection,
    ToolBudgetBlock,
    RouteDriftAlert,
    StoppingCondition,
    InstructionsSnapshot,
    BudgetAutoExtension,
    LlmEfficiencyAlert,
    CoreProfileSelection,
    GateTelemetry,
    HandHoldingTelemetry,
}

impl DecisionType {
    pub fn as_str(self) -> &'static str {
        self.into()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailureCategory {
    BadAssumption,
    MissingContext,
    ToolFailure,
    SandboxPermissionBlock,
    InvalidEditPatch,
    DependencyRuntimeMismatch,
    PartialCompletionRegression,
    AgentLoop,
    ProviderError,
    IncorrectResult,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvidenceRef {
    pub event_id: i64,
    pub event_type: String,
    pub timestamp: String,
    pub summary: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RootCauseCandidate {
    pub category: FailureCategory,
    pub confidence: f32,
    pub description: String,
    pub evidence: Vec<EvidenceRef>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub why_previous_step_looked_valid: Option<String>,
}

// =============================================================================
// Task Events
// =============================================================================

/// Data for TaskStart event
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskStartData {
    /// Unique task ID
    pub task_id: String,
    /// Brief description of the task (from user message)
    pub description: String,
    /// Parent task ID if this is a sub-task
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_task_id: Option<String>,
    /// The full user message that triggered this task
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user_message: Option<String>,
    /// Turn ID (globally-unique UUID = this turn's opening user-message id).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_id: Option<String>,
    /// The run that spawned this one as a sub-agent. Distinct from
    /// `parent_task_id` (the task a continuation resumes): this is the
    /// delegation link a parent follows to fold its children's results back
    /// into its own context.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spawned_by: Option<TaskRef>,
    /// Which tool calls this run records as `ToolCall` events
    /// ([`TaskStartData::CALL_RECORD_COVERAGE`] for a run started by this
    /// binary). `None`: a run from an older binary, whose calls the kernel
    /// ran itself (memory tools, `skip_learning`) left no record, so the
    /// absence of a record there proves nothing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub call_record_coverage: Option<u8>,
}

impl TaskStartData {
    /// The current call-record coverage: every call the turn's kernel runs,
    /// the dispatcher's and the kernel's own (memory tools,
    /// `skip_learning`), writes a `ToolCall` record before it runs.
    pub const CALL_RECORD_COVERAGE: u8 = 1;
}

/// One task in one session.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TaskRef {
    pub session_id: String,
    pub task_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BackgroundContinuationLinkedData {
    pub parent_task_id: String,
    pub child_task_id: String,
    pub parent_tool_call_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_result_id: Option<String>,
    /// Optional response identity retained for backward compatibility. New
    /// lifecycle edges are emitted before finalization and bind through the
    /// child task ID; the ordinary assistant-response/delivery events own the
    /// later response identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub child_response_id: Option<String>,
}

/// Data for TaskEnd event
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskEndData {
    /// Task ID (matches TaskStart)
    ///
    /// Events written before task identity was embedded in the payload carry
    /// it only in the event envelope. Keep those durable rows readable; code
    /// that needs identity must prefer the envelope when this is empty.
    #[serde(default)]
    pub task_id: String,
    /// How the task ended
    pub status: TaskStatus,
    /// Semantic result delivered by this execution.
    #[serde(default)]
    pub outcome: Option<TaskOutcome>,
    /// Total duration in seconds
    #[serde(default)]
    pub duration_secs: u64,
    /// Number of thinking iterations
    #[serde(default)]
    pub iterations: u32,
    /// Number of tool calls made
    #[serde(default)]
    pub tool_calls_count: u32,
    /// Error message if failed
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// Brief summary of what was accomplished
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    /// Per-task efficiency rollup captured when the task ends.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub efficiency: Option<TaskEfficiencyData>,
    /// Turn ID (globally-unique UUID = this turn's opening user-message id).
    /// For recovery TaskEnd this is the interrupted task's ORIGINAL turn_id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_id: Option<String>,
    /// Closed task proof graph. Legacy and watchdog-synthesized ends may omit
    /// it, which is explicitly different from an empty proof set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_proof: Option<TaskCompletionProofData>,
    /// Per-task harness effectiveness snapshot (routing, progress, quality, cost).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub harness_eval: Option<HarnessEvalSnapshot>,
}

/// What a closed task end is grounded in.
///
/// `Contract` means every compiled obligation was credited by the durable
/// reducer. `Evidence` means the compiled contract could not credit the work
/// but every terminal operation receipt succeeded or was credited, so the
/// receipt set is the proof. Telemetry keeps the distinction; downstream
/// consumers treat both as a success because the requested work happened.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TaskProofBasis {
    Contract,
    Evidence,
    /// Every open obligation was refused by a typed authority boundary before
    /// dispatch and the reply narrates that boundary. Nothing the request
    /// asked for could be reached; the run is complete at that boundary, and
    /// it ends `Partial` (the work did not happen), never `Succeeded`.
    PolicyDenial,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TaskCompletionProofData {
    pub schema_version: u16,
    pub task_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_turn_id: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub response_message_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub receipt_refs: Vec<CompletionProofReference>,
    pub closed_at: String,
    /// Present only on successful ends produced after the evidence rule
    /// shipped; legacy rows omit it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proof_basis: Option<TaskProofBasis>,
}

impl TaskEndData {
    /// Single resolver for semantic outcome, including legacy fallback from status.
    pub fn effective_outcome(&self) -> TaskOutcome {
        if let Some(outcome) = self.outcome {
            return outcome;
        }
        match self.status {
            TaskStatus::Completed => TaskOutcome::Succeeded,
            TaskStatus::Cancelled | TaskStatus::Failed => TaskOutcome::Failed,
            TaskStatus::Interrupted => TaskOutcome::Partial,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TaskEfficiencyData {
    pub llm_calls: u64,
    pub attempts: u64,
    pub fell_back_count: u64,
    pub p95_latency_ms: u64,
    pub max_latency_ms: u64,
    pub max_latency_iteration: u32,
    pub input_tokens: u64,
    pub output_tokens: u64,
    /// Estimate-only input tokens for provider calls that failed before
    /// authoritative usage was returned. This is a cost bound, not a bill.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failed_est_input_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_input_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_creation_input_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fresh_input_tokens: Option<u64>,
    pub est_input_drift: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_model: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reasons: Vec<String>,
}

// =============================================================================
// Harness evaluation (effectiveness snapshot on TaskEnd)
// =============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HarnessEvalSnapshot {
    pub task_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_id: Option<String>,
    #[serde(default)]
    pub depth: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_task_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub goal_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub durable_task_id: Option<String>,
    pub completion_task_kind: String,
    pub orchestration_route: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub followup_mode: Option<String>,
    pub routing: RoutingEvalPayload,
    pub progress: ProgressEvalPayload,
    pub quality: QualityEvalPayload,
    pub cost: CostEvalPayload,
    pub scores: HarnessScoresPayload,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HarnessScoresPayload {
    pub routing_accuracy: f32,
    pub progress_yield: f32,
    pub contract_fulfillment: f32,
    pub cost_efficiency: f32,
    pub overall: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoutingEvalPayload {
    pub orchestration_route: String,
    pub tools_required_predicted: bool,
    pub tools_actually_used: bool,
    pub direct_return_attempted: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skills_activated: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy_profile: Option<String>,
    #[serde(default)]
    pub model_escalated: bool,
    #[serde(default)]
    pub response_fallthrough: bool,
    #[serde(default)]
    pub intent_gate_fires: u32,
    #[serde(default)]
    pub evidence_gate_blocks: u32,
    #[serde(default)]
    pub critique_replan_fires: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProgressEvalPayload {
    pub iterations: u32,
    pub tool_calls_attempted: u32,
    pub tool_calls_succeeded: u32,
    pub evidence_gain_total: u32,
    pub no_progress_iterations: u32,
    pub stall_guard_fires: u32,
    pub repetition_guard_fires: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan_steps_completed: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan_steps_total: Option<u32>,
    #[serde(default)]
    pub tool_defs_count: u32,
    #[serde(default)]
    pub est_input_tokens: u32,
    #[serde(default)]
    pub context_drops: u32,
    #[serde(default)]
    pub deferred_no_tool_events: u32,
    #[serde(default)]
    pub budget_extensions: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QualityEvalPayload {
    pub outcome: String,
    pub stop_reason: String,
    pub contract: ContractFulfillmentPayload,
    pub post_exec_validation_failures: u32,
    pub unrecovered_errors: u32,
    #[serde(default)]
    pub approval_denied: bool,
    #[serde(default)]
    pub contract_fulfilled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContractFulfillmentPayload {
    pub expects_mutation: bool,
    #[serde(default)]
    pub forbids_mutation: bool,
    #[serde(default)]
    pub forbidden_mutation_attempts: u32,
    #[serde(default)]
    pub mutation_attempt_count: u32,
    #[serde(default)]
    pub indeterminate_mutation_count: u32,
    pub mutation_count: u32,
    pub requires_observation: bool,
    pub observation_count: u32,
    pub verification_required: bool,
    pub verification_count: u32,
    pub verification_blocks: u32,
    #[serde(default)]
    pub evidence_requirements_total: u32,
    #[serde(default)]
    pub evidence_requirements_satisfied: u32,
    #[serde(default)]
    pub fulfilled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CostEvalPayload {
    pub total_input_tokens: u64,
    pub total_output_tokens: u64,
    /// Estimate-only input tokens for failed provider calls.
    #[serde(default)]
    pub failed_est_input_tokens: u64,
    pub weighted_tokens: u64,
    pub llm_calls: u32,
    pub fell_back_count: u32,
    #[serde(default)]
    pub sub_agent_weighted_tokens: u64,
    #[serde(default)]
    pub sub_agent_spawn_count: u32,
    #[serde(default)]
    pub sub_agent_failures: u32,
    #[serde(default)]
    pub tokens_failed_waste: bool,
}

// =============================================================================
// Error Events
// =============================================================================

/// Data for Error event
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ErrorData {
    /// Error message
    pub message: String,
    /// Error type/category
    pub error_type: ErrorType,
    /// Additional context about what was happening
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context: Option<String>,
    /// Whether the error was recovered from
    #[serde(default)]
    pub recovered: bool,
    /// Associated task ID
    #[serde(skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
    /// Associated tool name (if tool error)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorType {
    /// Error from tool execution
    ToolError,
    /// Error from LLM provider
    LlmError,
    /// Timeout during operation
    Timeout,
    /// Rate limit hit
    RateLimit,
    /// Permission/approval denied
    PermissionDenied,
    /// Internal/unexpected error
    Internal,
    /// User cancelled the operation
    Cancelled,
}

// =============================================================================
// Sub-Agent Events
// =============================================================================

/// Data for SubAgentSpawn event
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubAgentSpawnData {
    /// Session ID of the child agent
    pub child_session_id: String,
    /// Stable specialist profile assigned to the child agent
    #[serde(skip_serializing_if = "Option::is_none")]
    pub specialist_kind: Option<String>,
    /// Mission description for the sub-agent
    pub mission: String,
    /// Specific task assigned
    pub task: String,
    /// Depth in the agent hierarchy (1 = first sub-agent)
    pub depth: u32,
    /// Parent task ID
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_task_id: Option<String>,
    /// The access level the child actually runs with.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub authority_level: Option<String>,
    /// The only tools the child may use, when it was narrowed to a list.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub authority_tools: Option<Vec<String>>,
}

/// Data for SubAgentComplete event
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubAgentCompleteData {
    /// Session ID of the child agent
    pub child_session_id: String,
    /// Stable specialist profile assigned to the child agent
    #[serde(skip_serializing_if = "Option::is_none")]
    pub specialist_kind: Option<String>,
    /// Whether the sub-agent succeeded
    pub success: bool,
    /// Brief summary of the result
    pub result_summary: String,
    /// Duration in seconds
    pub duration_secs: u64,
    /// Parent task ID
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_task_id: Option<String>,
}

// =============================================================================
// Approval Events
// =============================================================================

/// Durable, provider-independent human-interaction request.
///
/// Unlike the legacy approval events below, this record is emitted by the
/// central approval broker for every approval-producing tool. The matching
/// [`InteractionResolvedData`] makes pending approvals reconstructable after
/// a process restart instead of leaving the wait state only in a oneshot
/// channel.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct InteractionRequestedData {
    pub schema_version: u32,
    pub interaction_id: String,
    pub interaction_kind: String,
    /// Exact action shown to the user. Approval is action-bound; a paraphrase
    /// is not sufficient to safely resume it.
    pub action: String,
    /// Stable digest used for reconciliation and audit comparisons.
    pub action_sha256: String,
    pub risk_level: String,
    #[serde(default)]
    pub warnings: Vec<String>,
    pub permission_mode: String,
}

impl InteractionRequestedData {
    pub const SCHEMA_VERSION: u32 = 1;
}

/// Resolution for a durable human-interaction request.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct InteractionResolvedData {
    pub schema_version: u32,
    pub interaction_id: String,
    /// `approved_once`, `approved_session`, `approved_always`, `denied`, or
    /// `unavailable`. Kept as an open string so adding a channel response does
    /// not make old event readers fail to deserialize.
    pub resolution: String,
}

impl InteractionResolvedData {
    pub const SCHEMA_VERSION: u32 = 1;
}

/// Data for ApprovalRequested event
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApprovalRequestedData {
    /// The command or action requiring approval
    pub command: String,
    /// Risk level assessed
    pub risk_level: String,
    /// Warning messages shown to user
    #[serde(default)]
    pub warnings: Vec<String>,
    /// Associated task ID
    #[serde(skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
}

/// Data for ApprovalGranted event
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApprovalGrantedData {
    /// The command that was approved
    pub command: String,
    /// Type of approval (once, session, always)
    pub approval_type: String,
    /// Associated task ID
    #[serde(skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
}

/// Data for ApprovalDenied event
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApprovalDeniedData {
    /// The command that was denied
    pub command: String,
    /// Associated task ID
    #[serde(skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
}

// =============================================================================
// Helper Implementations
// =============================================================================

impl ToolCallData {
    /// Create from a tool call, generating a summary
    pub fn from_tool_call(
        tool_call_id: impl Into<String>,
        name: impl Into<String>,
        arguments: JsonValue,
        task_id: Option<String>,
    ) -> Self {
        let name = name.into();
        let summary = Self::generate_summary(&name, &arguments);

        Self {
            tool_call_id: tool_call_id.into(),
            name,
            arguments,
            summary: Some(summary),
            task_id,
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
        }
    }

    /// Record the effects this call declared before it was dispatched.
    pub fn with_declared_effects(mut self, effects: ToolCallDeclaredEffects) -> Self {
        self.declared_effects = Some(effects);
        self
    }

    pub fn with_policy_metadata(
        mut self,
        idempotency_key: Option<String>,
        policy_rev: Option<u32>,
        risk_score: Option<f32>,
    ) -> Self {
        self.idempotency_key = idempotency_key;
        self.policy_rev = policy_rev;
        self.risk_score = risk_score;
        self
    }

    pub fn with_kernel_claim(
        mut self,
        stable_operation_key: impl Into<String>,
        obligation_ids: Vec<String>,
        max_operation_attempts: usize,
        max_operation_invocations: usize,
    ) -> Self {
        self.stable_operation_key = Some(stable_operation_key.into());
        self.obligation_ids = obligation_ids;
        self.max_operation_attempts = Some(max_operation_attempts.max(1));
        self.max_operation_invocations = Some(max_operation_invocations.max(1));
        self
    }

    /// Project one authoritative task-kernel claim into its persisted call.
    ///
    /// Admission compares every claim field atomically. Keeping that projection
    /// in one constructor prevents dispatched and pre-dispatch-rejected paths
    /// from drifting on idempotency, lineage, ownership, or cardinality.
    pub fn with_task_kernel_claim(mut self, claim: &TaskKernelOperationClaim) -> Self {
        self.tool_call_id = claim.operation_id.clone();
        self.name = claim.tool_name.clone();
        self.idempotency_key = claim.idempotency_key.clone();
        self.stable_operation_key = Some(claim.stable_operation_key.clone());
        self.obligation_ids = claim.obligation_ids.clone();
        self.max_operation_attempts = Some(claim.max_attempts.max(1));
        self.max_operation_invocations = Some(claim.max_invocations.max(1));
        self.operation_lineage = claim.operation_lineage.clone();
        self
    }

    pub fn with_operation_lineage(mut self, lineage: Option<ToolOperationLineage>) -> Self {
        self.operation_lineage = lineage;
        self
    }

    fn generate_summary(name: &str, arguments: &JsonValue) -> String {
        use crate::text::truncate_str;
        // Generate a brief human-readable summary of the tool call
        match name {
            "terminal" => {
                if let Some(cmd) = arguments.get("command").and_then(|v| v.as_str()) {
                    format!("`{}`", truncate_str(cmd, 50))
                } else {
                    "terminal command".to_string()
                }
            }
            "web_search" => {
                if let Some(query) = arguments.get("query").and_then(|v| v.as_str()) {
                    format!("\"{}\"", query)
                } else {
                    "web search".to_string()
                }
            }
            "web_fetch" => {
                if let Some(url) = arguments.get("url").and_then(|v| v.as_str()) {
                    truncate_str(url, 40)
                } else {
                    "fetch URL".to_string()
                }
            }
            _ => {
                // Generic: show first argument value if simple
                if let Some(obj) = arguments.as_object()
                    && let Some((_, first_val)) = obj.iter().next()
                    && let Some(s) = first_val.as_str()
                {
                    return truncate_str(s, 30);
                }
                name.to_string()
            }
        }
    }
}

impl ErrorData {
    /// Create a tool error
    pub fn tool_error(
        tool_name: impl Into<String>,
        message: impl Into<String>,
        task_id: Option<String>,
    ) -> Self {
        Self {
            message: message.into(),
            error_type: ErrorType::ToolError,
            context: None,
            recovered: false,
            task_id,
            tool_name: Some(tool_name.into()),
        }
    }

    /// Create an LLM error
    pub fn llm_error(message: impl Into<String>, task_id: Option<String>) -> Self {
        Self {
            message: message.into(),
            error_type: ErrorType::LlmError,
            context: None,
            recovered: false,
            task_id,
            tool_name: None,
        }
    }

    /// Add context
    pub fn with_context(mut self, context: impl Into<String>) -> Self {
        self.context = Some(context.into());
        self
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TaskKernelOperationClaim {
    pub operation_id: String,
    pub stable_operation_key: String,
    pub tool_name: String,
    #[serde(default)]
    pub obligation_ids: Vec<String>,
    pub max_attempts: usize,
    pub max_invocations: usize,
    pub idempotency_key: Option<String>,
    pub operation_lineage: Option<ToolOperationLineage>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn tool_call_data_defaults_policy_metadata_to_none() {
        let data: ToolCallData = serde_json::from_value(json!({
            "tool_call_id": "c1",
            "name": "read_file",
            "arguments": {"path":"README.md"}
        }))
        .expect("deserialize ToolCallData");
        assert!(data.idempotency_key.is_none());
        assert!(data.policy_rev.is_none());
        assert!(data.risk_score.is_none());
    }

    #[test]
    fn tool_call_data_with_policy_metadata_sets_optional_fields() {
        let data = ToolCallData::from_tool_call(
            "c1",
            "write_file",
            json!({"path":"notes.txt"}),
            Some("task-1".to_string()),
        )
        .with_policy_metadata(Some("idem-task-1-c1".to_string()), Some(3), Some(0.72));

        assert_eq!(data.idempotency_key.as_deref(), Some("idem-task-1-c1"));
        assert_eq!(data.policy_rev, Some(3));
        assert_eq!(data.risk_score, Some(0.72));
    }

    /// An event keeps a reasoning summary whole up to the cap, cuts a longer
    /// one on a character boundary, and keeps nothing for a blank one.
    #[test]
    fn llm_call_keeps_reasoning_up_to_the_cap() {
        assert_eq!(LlmCallData::kept_reasoning(None), None);
        assert_eq!(LlmCallData::kept_reasoning(Some("  \n")), None);
        assert_eq!(
            LlmCallData::kept_reasoning(Some(" Use member_ids as written. ")).as_deref(),
            Some("Use member_ids as written.")
        );
        let long = "é".repeat(LlmCallData::REASONING_MAX_CHARS + 5);
        let kept = LlmCallData::kept_reasoning(Some(&long)).unwrap();
        assert_eq!(
            kept,
            format!("{} [...]", "é".repeat(LlmCallData::REASONING_MAX_CHARS))
        );
        let exact = "a".repeat(LlmCallData::REASONING_MAX_CHARS);
        assert_eq!(LlmCallData::kept_reasoning(Some(&exact)), Some(exact));
    }

    #[test]
    fn llm_call_data_serde_roundtrip() {
        let data = LlmCallData {
            call_id: Some("call-42".to_string()),
            call_purpose: Some("agent_loop".to_string()),
            task_id: "task-42".to_string(),
            iteration: Some(2),
            model: "primary".to_string(),
            final_model: Some("fallback".to_string()),
            fell_back: true,
            attempts: 3,
            latency_ms: 1234,
            prompt_ms: Some(800.0),
            decode_ms: Some(400.0),
            stream_timing: Some(StreamTiming {
                first_output_ms: Some(700),
                reasoning_tokens: Some(12),
                ..Default::default()
            }),
            input_tokens: 100,
            output_tokens: 50,
            cached_input_tokens: Some(60),
            cache_creation_input_tokens: Some(10),
            fresh_input_tokens: Some(40),
            est_input_tokens: Some(120),
            tool_calls_count: 1,
            offered_tools: vec!["web_search".to_string(), "computer_use".to_string()],
            chosen_tools: vec!["web_search".to_string()],
            build_ms: Some(7),
            prefix_hash_system: Some("sys-hash".to_string()),
            prefix_hash_pre_boundary: Some("pre-hash".to_string()),
            tool_defs_hash: Some("tools-hash".to_string()),
            // session_summary_hash: retired by Pillar A; always None at write time.
            session_summary_hash: None,
            tail_hash: Some("tail-hash".to_string()),
            prefix_hash_archived: Some("archived-hash".to_string()),
            boundary_pos: Some(12),
            message_count: Some(18),
            projected_source_message_ids: vec!["message-1".to_string()],
            projected_source_turn_ids: vec!["turn-1".to_string()],
            force_text: true,
            token_usage_present: true,
            token_usage_evidence: TokenUsageEvidence::ProviderMeasured,
            failed: false,
            error: None,
            provider_error_kind: Some(crate::provider::ProviderErrorKind::Auth),
            provider_status: Some(401),
            reasoning: Some("Read the CSV header first.".to_string()),
        };
        let json = serde_json::to_value(&data).expect("serialize");
        let back: LlmCallData = serde_json::from_value(json).expect("deserialize");
        assert_eq!(back.task_id, "task-42");
        assert_eq!(back.iteration, Some(2));
        assert_eq!(back.final_model.as_deref(), Some("fallback"));
        assert!(back.fell_back);
        assert_eq!(back.attempts, 3);
        assert_eq!(back.latency_ms, 1234);
        assert_eq!(back.prompt_ms, Some(800.0));
        assert_eq!(back.decode_ms, Some(400.0));
        assert_eq!(back.stream_timing, data.stream_timing);
        assert_eq!(back.input_tokens, 100);
        assert_eq!(back.output_tokens, 50);
        assert_eq!(
            back.reasoning.as_deref(),
            Some("Read the CSV header first.")
        );
        assert_eq!(back.cached_input_tokens, Some(60));
        assert_eq!(back.cache_creation_input_tokens, Some(10));
        assert_eq!(back.fresh_input_tokens, Some(40));
        assert_eq!(back.est_input_tokens, Some(120));
        assert_eq!(back.tool_calls_count, 1);
        assert_eq!(back.build_ms, Some(7));
        assert_eq!(back.prefix_hash_system.as_deref(), Some("sys-hash"));
        assert_eq!(back.prefix_hash_pre_boundary.as_deref(), Some("pre-hash"));
        assert_eq!(back.tool_defs_hash.as_deref(), Some("tools-hash"));
        // session_summary_hash is retired; None skips serialization, deserializes as None.
        assert!(back.session_summary_hash.is_none());
        assert_eq!(back.tail_hash.as_deref(), Some("tail-hash"));
        assert_eq!(back.prefix_hash_archived.as_deref(), Some("archived-hash"));
        assert_eq!(back.boundary_pos, Some(12));
        assert_eq!(back.message_count, Some(18));
        assert!(back.force_text);
        assert!(!back.failed);
        assert!(back.error.is_none());
        assert_eq!(
            back.provider_error_kind,
            Some(crate::provider::ProviderErrorKind::Auth)
        );
        assert_eq!(back.provider_status, Some(401));
    }

    #[test]
    fn llm_call_data_minimal_defaults() {
        // Only required fields present; optionals/defaults fill in.
        let data: LlmCallData = serde_json::from_value(json!({
            "task_id": "t1",
            "iteration": 1,
            "model": "m",
            "latency_ms": 0
        }))
        .expect("deserialize minimal LlmCallData");
        assert!(!data.fell_back);
        assert_eq!(data.attempts, 0);
        assert_eq!(data.input_tokens, 0);
        assert!(data.cached_input_tokens.is_none());
        assert!(data.cache_creation_input_tokens.is_none());
        assert!(data.fresh_input_tokens.is_none());
        assert!(data.final_model.is_none());
        assert!(data.est_input_tokens.is_none());
        assert!(data.build_ms.is_none());
        assert!(data.prefix_hash_system.is_none());
        assert!(data.prefix_hash_pre_boundary.is_none());
        assert!(data.tool_defs_hash.is_none());
        assert!(data.session_summary_hash.is_none());
        assert!(data.tail_hash.is_none());
        assert!(data.prefix_hash_archived.is_none());
        assert!(data.boundary_pos.is_none());
        assert!(!data.failed);
        assert!(data.error.is_none());
        assert!(data.message_count.is_none());
        assert!(!data.force_text);
    }

    #[test]
    fn task_end_data_defaults_efficiency_to_none() {
        let data: TaskEndData = serde_json::from_value(json!({
            "task_id": "t1",
            "status": "completed",
            "duration_secs": 5,
            "iterations": 2,
            "tool_calls_count": 1
        }))
        .expect("deserialize minimal TaskEndData");

        assert!(data.efficiency.is_none());
        assert!(data.harness_eval.is_none());
        assert!(data.outcome.is_none());
        assert_eq!(data.effective_outcome(), TaskOutcome::Succeeded);
    }

    #[test]
    fn task_end_legacy_failed_status_defaults_outcome_to_failed() {
        let data: TaskEndData = serde_json::from_value(json!({
            "task_id": "t1",
            "status": "failed",
            "duration_secs": 1,
            "iterations": 1,
            "tool_calls_count": 0
        }))
        .expect("deserialize legacy failed task end");
        assert_eq!(data.effective_outcome(), TaskOutcome::Failed);
    }

    #[test]
    fn task_end_outcome_precedence_over_status() {
        let data: TaskEndData = serde_json::from_value(json!({
            "task_id": "t1",
            "status": "completed",
            "outcome": "partial",
            "duration_secs": 1,
            "iterations": 1,
            "tool_calls_count": 0
        }))
        .expect("deserialize partial completed task end");
        assert_eq!(data.effective_outcome(), TaskOutcome::Partial);
    }

    #[test]
    fn task_end_all_status_outcome_combinations_serialize() {
        for status in ["completed", "failed", "cancelled", "interrupted"] {
            for outcome in ["succeeded", "partial", "failed"] {
                let value = json!({
                    "task_id": "t1",
                    "status": status,
                    "outcome": outcome,
                    "duration_secs": 1,
                    "iterations": 1,
                    "tool_calls_count": 0
                });
                let data: TaskEndData =
                    serde_json::from_value(value).expect("deserialize task end combo");
                assert_eq!(data.outcome.map(|o| o.as_str()), Some(outcome));
            }
        }
    }

    #[test]
    fn task_end_data_roundtrips_efficiency_summary() {
        let data = TaskEndData {
            task_id: "t2".to_string(),
            status: TaskStatus::Completed,
            outcome: Some(TaskOutcome::Succeeded),
            duration_secs: 10,
            iterations: 3,
            tool_calls_count: 2,
            error: None,
            summary: Some("done".to_string()),
            efficiency: Some(TaskEfficiencyData {
                llm_calls: 3,
                attempts: 4,
                fell_back_count: 1,
                p95_latency_ms: 900,
                max_latency_ms: 1200,
                max_latency_iteration: 2,
                input_tokens: 42_000,
                output_tokens: 700,
                failed_est_input_tokens: Some(2_000),
                cached_input_tokens: Some(32_000),
                cache_creation_input_tokens: Some(1_000),
                fresh_input_tokens: Some(10_000),
                est_input_drift: -300,
                final_model: Some("fallback".to_string()),
                reasons: vec!["1 fallback(s)".to_string()],
            }),
            turn_id: None,
            completion_proof: None,
            harness_eval: None,
        };

        let json = serde_json::to_value(&data).expect("serialize");
        let back: TaskEndData = serde_json::from_value(json).expect("deserialize");
        let efficiency = back.efficiency.expect("efficiency summary");
        assert_eq!(efficiency.llm_calls, 3);
        assert_eq!(efficiency.attempts, 4);
        assert_eq!(efficiency.fell_back_count, 1);
        assert_eq!(efficiency.p95_latency_ms, 900);
        assert_eq!(efficiency.max_latency_ms, 1200);
        assert_eq!(efficiency.max_latency_iteration, 2);
        assert_eq!(efficiency.input_tokens, 42_000);
        assert_eq!(efficiency.output_tokens, 700);
        assert_eq!(efficiency.failed_est_input_tokens, Some(2_000));
        assert_eq!(efficiency.cached_input_tokens, Some(32_000));
        assert_eq!(efficiency.cache_creation_input_tokens, Some(1_000));
        assert_eq!(efficiency.fresh_input_tokens, Some(10_000));
        assert_eq!(efficiency.est_input_drift, -300);
        assert_eq!(efficiency.final_model.as_deref(), Some("fallback"));
        assert_eq!(efficiency.reasons, vec!["1 fallback(s)"]);
    }

    #[test]
    fn tool_call_declared_effects_are_optional_and_round_trip() {
        // A row written before the field existed reads as unknown.
        let old = serde_json::json!({
            "tool_call_id": "call-1",
            "name": "terminal",
            "arguments": {"command": "ls"},
            "summary": "ls",
            "task_id": "task-1"
        });
        let parsed: ToolCallData = serde_json::from_value(old).unwrap();
        assert_eq!(parsed.declared_effects, None);

        let effects = ToolCallDeclaredEffects {
            read_only: false,
            egress: true,
            destructive: false,
            mutation_effects: crate::traits::ToolMutationEffects::EXTERNAL_DELIVERY,
            spawns_child_agents: false,
        };
        let call = ToolCallData::from_tool_call(
            "call-2",
            "send_probe",
            serde_json::json!({}),
            Some("task-1".to_string()),
        )
        .with_declared_effects(effects);
        let value = serde_json::to_value(&call).unwrap();
        assert_eq!(
            value["declared_effects"],
            serde_json::json!({
                "read_only": false,
                "egress": true,
                "mutation_effects":
                    crate::traits::ToolMutationEffects::EXTERNAL_DELIVERY.bits(),
            })
        );
        let back: ToolCallData = serde_json::from_value(value).unwrap();
        assert_eq!(back.declared_effects, Some(effects));

        // A read records `read_only` and nothing else.
        let read = serde_json::to_value(ToolCallDeclaredEffects {
            read_only: true,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(read, serde_json::json!({"read_only": true}));
    }

    #[test]
    fn conversation_payloads_turn_id_survives_roundtrip() {
        // UserMessageData
        let um = UserMessageData {
            content: "hi".to_string(),
            message_id: None,
            has_attachments: false,
            annotations: vec![],
            user_role: None,
            execution_origin: Some("mandate".to_string()),
            turn_id: Some("t1".to_string()),
            attachments: vec![],
        };
        let back: UserMessageData =
            serde_json::from_value(serde_json::to_value(&um).unwrap()).unwrap();
        assert_eq!(back.turn_id.as_deref(), Some("t1"));
        assert_eq!(back.execution_origin.as_deref(), Some("mandate"));

        // AssistantResponseData
        let ar = AssistantResponseData {
            message_id: None,
            content: Some("ok".to_string()),
            tool_calls: None,
            model: "m".to_string(),
            input_tokens: None,
            output_tokens: None,
            annotations: vec![],
            turn_id: Some("t1".to_string()),
            task_id: Some("task-1".to_string()),
            referenced_receipts: Vec::new(),
            disposition: AssistantResponseDisposition::Terminal,
            attachments: Vec::new(),
        };
        let back: AssistantResponseData =
            serde_json::from_value(serde_json::to_value(&ar).unwrap()).unwrap();
        assert_eq!(back.turn_id.as_deref(), Some("t1"));

        // ToolCallData
        let tc = ToolCallData {
            tool_call_id: "c1".to_string(),
            name: "read_file".to_string(),
            arguments: json!({"path": "README.md"}),
            summary: None,
            task_id: None,
            idempotency_key: None,
            policy_rev: None,
            risk_score: None,
            stable_operation_key: None,
            obligation_ids: Vec::new(),
            max_operation_attempts: None,
            max_operation_invocations: None,
            operation_lineage: None,
            turn_id: Some("t1".to_string()),
            declared_effects: None,
        };
        let back: ToolCallData =
            serde_json::from_value(serde_json::to_value(&tc).unwrap()).unwrap();
        assert_eq!(back.turn_id.as_deref(), Some("t1"));

        // ToolResultData
        let tr = ToolResultData {
            message_id: None,
            tool_call_id: "c1".to_string(),
            name: "read_file".to_string(),
            result: "data".to_string(),
            success: true,
            duration_ms: 1,
            error: None,
            task_id: None,
            annotations: vec![],
            turn_id: Some("t1".to_string()),
            attachments: vec![],
            receipt: None,
        };
        let back: ToolResultData =
            serde_json::from_value(serde_json::to_value(&tr).unwrap()).unwrap();
        assert_eq!(back.turn_id.as_deref(), Some("t1"));

        // TaskStartData
        let ts = TaskStartData {
            task_id: "task-1".to_string(),
            description: "do x".to_string(),
            parent_task_id: None,
            user_message: None,
            turn_id: Some("t1".to_string()),
            spawned_by: None,
            call_record_coverage: None,
        };
        let back: TaskStartData =
            serde_json::from_value(serde_json::to_value(&ts).unwrap()).unwrap();
        assert_eq!(back.turn_id.as_deref(), Some("t1"));

        // TaskEndData
        let te = TaskEndData {
            task_id: "task-1".to_string(),
            status: TaskStatus::Completed,
            outcome: Some(TaskOutcome::Succeeded),
            duration_secs: 1,
            iterations: 1,
            tool_calls_count: 0,
            error: None,
            summary: None,
            efficiency: None,
            turn_id: Some("t1".to_string()),
            completion_proof: None,
            harness_eval: None,
        };
        let back: TaskEndData = serde_json::from_value(serde_json::to_value(&te).unwrap()).unwrap();
        assert_eq!(back.turn_id.as_deref(), Some("t1"));
    }

    #[test]
    fn conversation_payloads_turn_id_absent_defaults_to_none() {
        // Minimal JSON without a turn_id key deserializes to None (back-compat).
        let um: UserMessageData = serde_json::from_value(json!({"content": "hi"})).unwrap();
        assert!(um.turn_id.is_none());
        assert!(um.execution_origin.is_none());

        let ar: AssistantResponseData = serde_json::from_value(json!({"model": "m"})).unwrap();
        assert!(ar.turn_id.is_none());

        let tc: ToolCallData = serde_json::from_value(json!({
            "tool_call_id": "c1", "name": "read_file", "arguments": {}
        }))
        .unwrap();
        assert!(tc.turn_id.is_none());

        let tr: ToolResultData = serde_json::from_value(json!({
            "tool_call_id": "c1", "name": "read_file", "result": "x",
            "success": true, "duration_ms": 1
        }))
        .unwrap();
        assert!(tr.turn_id.is_none());

        let ts: TaskStartData = serde_json::from_value(json!({
            "task_id": "task-1", "description": "do x"
        }))
        .unwrap();
        assert!(ts.turn_id.is_none());

        let te: TaskEndData = serde_json::from_value(json!({
            "task_id": "task-1", "status": "completed",
            "duration_secs": 1, "iterations": 1, "tool_calls_count": 0
        }))
        .unwrap();
        assert!(te.turn_id.is_none());
    }

    #[test]
    fn tool_receipt_roundtrips_and_legacy_result_has_no_receipt() {
        let metadata = crate::traits::ToolCallMetadata {
            outcome_status: Some(ToolOutcomeStatus::Succeeded),
            exit_code: Some(0),
            http_status: Some(201),
            created_resource_id: Some("synthetic-created-1".to_string()),
            access_enforcement: crate::traits::ToolAccessEnforcement::KernelEnforced,
            access_denial: Some(crate::traits::ToolAccessDenial {
                reason_code: "filesystem_access_denied".to_string(),
                enforcement: crate::traits::ToolAccessEnforcement::KernelEnforced,
                exit_code: Some(1),
                proposed_evidence: Vec::new(),
            }),
            contract_rejected: true,
            effective_tool_name: Some("terminal".to_string()),
            result_provenance: Some(crate::traits::ToolResultProvenance {
                result_id: Some("sha256:synthetic".to_string()),
                sha256: Some("synthetic".to_string()),
                source: crate::traits::ToolResultContentSource::ToolOutput,
                model_view_completeness: crate::traits::ToolResultCompleteness::Complete,
                durable_view_completeness: crate::traits::ToolResultCompleteness::Truncated,
                authoritative_chars: 100,
                model_visible_chars: 100,
                durable_chars: 40,
                requested_range: Some(crate::traits::ReadFileSelectionMetadata::BoundedRange {
                    start_line: 4,
                    end_line: 12,
                }),
                returned_start_line: Some(4),
                returned_end_line: Some(9),
            }),
            semantics: ToolCallSemantics::mutation_with(
                crate::traits::ToolMutationEffects::REMOTE_DEPLOY,
            ),
            ..crate::traits::ToolCallMetadata::default()
        };
        let receipt = ToolReceiptV1::from_metadata(
            &metadata,
            ToolOutcomeStatus::Succeeded,
            ToolOutcomeEvidenceSource::StructuredMetadata,
            Some("exec:e1:deploy:abc".to_string()),
        );
        let roundtrip: ToolReceiptV1 =
            serde_json::from_value(serde_json::to_value(&receipt).unwrap()).unwrap();
        assert_eq!(roundtrip, receipt);
        assert_eq!(roundtrip.schema_version, ToolReceiptV1::SCHEMA_VERSION);
        assert_eq!(roundtrip.schema_version, 7);
        assert_eq!(
            roundtrip.created_resource_id.as_deref(),
            Some("synthetic-created-1")
        );
        assert_eq!(
            roundtrip.to_metadata().created_resource_id.as_deref(),
            Some("synthetic-created-1")
        );
        assert!(
            roundtrip
                .context_header()
                .contains("durable_view=truncated")
        );
        assert!(
            roundtrip
                .context_header()
                .contains("requested_range=lines:4-12")
        );
        assert!(
            roundtrip
                .context_header()
                .contains("returned_range=lines:4-9")
        );
        assert_eq!(
            ToolReceiptV1::outcome_in_context_header(&format!(
                "{}\nError: the output's own words",
                roundtrip.context_header()
            )),
            Some(ToolOutcomeStatus::Succeeded)
        );
        assert_eq!(
            ToolReceiptV1::outcome_in_context_header("outcome=failed_permanent"),
            None
        );
        let replay = roundtrip.to_metadata();
        assert!(replay.receipt_replayed);
        assert_eq!(replay.outcome_status, Some(ToolOutcomeStatus::Succeeded));
        assert_eq!(
            replay.access_enforcement,
            crate::traits::ToolAccessEnforcement::KernelEnforced
        );
        assert_eq!(
            replay
                .access_denial
                .as_ref()
                .map(|denial| denial.reason_code.as_str()),
            Some("filesystem_access_denied")
        );
        assert!(replay.contract_rejected);
        assert_eq!(replay.effective_tool_name.as_deref(), Some("terminal"));
        assert!(
            replay
                .semantics
                .mutation_effects
                .contains(crate::traits::ToolMutationEffects::REMOTE_DEPLOY)
        );

        let legacy: ToolResultData = serde_json::from_value(json!({
            "tool_call_id": "call-legacy",
            "name": "terminal",
            "result": "ok",
            "success": true,
            "duration_ms": 1
        }))
        .unwrap();
        assert!(legacy.receipt.is_none());
        assert!(legacy.succeeded());
        assert!(legacy.completed_observation());

        let negative_metadata = crate::traits::ToolCallMetadata {
            outcome_status: Some(ToolOutcomeStatus::CompletedWithNegativeResult),
            exit_code: Some(1),
            ..crate::traits::ToolCallMetadata::default()
        };
        let negative = ToolResultData {
            message_id: None,
            tool_call_id: "call-negative".to_string(),
            name: "terminal".to_string(),
            result: "[exit code: 1]".to_string(),
            // Deliberately contradictory legacy projection: the receipt must
            // remain authoritative for every new reader.
            success: true,
            duration_ms: 1,
            error: None,
            task_id: None,
            annotations: Vec::new(),
            turn_id: None,
            attachments: Vec::new(),
            receipt: Some(ToolReceiptV1::from_metadata(
                &negative_metadata,
                ToolOutcomeStatus::CompletedWithNegativeResult,
                ToolOutcomeEvidenceSource::StructuredMetadata,
                None,
            )),
        };
        assert!(!negative.succeeded());
        assert!(!negative.failed());
        assert!(negative.completed_observation());
        assert!(!negative.compatibility_success());
    }

    #[test]
    fn receipt_preserves_only_dispatched_exact_observation_evidence() {
        let goal = crate::traits::ToolTargetHint::new(
            crate::traits::ToolTargetHintKind::ResourceId,
            "goal:synthetic-goal-1",
        )
        .unwrap();
        let collection = crate::traits::ToolTargetHint::new(
            crate::traits::ToolTargetHintKind::ResourceId,
            "goal_collection:scheduled_goals",
        )
        .unwrap();
        let observation = crate::traits::ToolObservationEvidence::new(
            goal.clone(),
            &[
                crate::traits::ToolSemanticFacet::Schedule,
                crate::traits::ToolSemanticFacet::Recovery,
            ],
        )
        .with_source_collection(collection.clone());
        let coverage = crate::traits::ToolCollectionObservation::complete(
            collection,
            &[crate::traits::ToolSemanticFacet::Schedule],
            vec![goal],
        );
        let metadata = crate::traits::ToolCallMetadata {
            invocation_stage: crate::traits::ToolInvocationStage::Dispatched,
            observations: vec![observation],
            collection_observations: vec![coverage],
            ..crate::traits::ToolCallMetadata::default()
        };
        let receipt = ToolReceiptV1::from_metadata(
            &metadata,
            ToolOutcomeStatus::Succeeded,
            ToolOutcomeEvidenceSource::StructuredMetadata,
            None,
        );
        assert_eq!(receipt.observations, metadata.observations);
        assert_eq!(
            receipt.collection_observations,
            metadata.collection_observations
        );
        let replay = receipt.to_metadata();
        assert_eq!(replay.observations, metadata.observations);
        assert_eq!(
            replay.collection_observations,
            metadata.collection_observations
        );

        let rejected = crate::traits::ToolCallMetadata {
            invocation_stage: crate::traits::ToolInvocationStage::RejectedBeforeIo,
            observations: metadata.observations,
            collection_observations: metadata.collection_observations,
            ..crate::traits::ToolCallMetadata::default()
        };
        let rejected_receipt = ToolReceiptV1::from_metadata(
            &rejected,
            ToolOutcomeStatus::Blocked,
            ToolOutcomeEvidenceSource::StructuredMetadata,
            None,
        );
        assert!(rejected_receipt.observations.is_empty());
        assert!(rejected_receipt.collection_observations.is_empty());
    }

    #[test]
    fn decision_point_data_serde_roundtrip() {
        let data = DecisionPointData {
            decision_type: DecisionType::IntentGate,
            task_id: "task-123".to_string(),
            iteration: 1,
            severity: DiagnosticSeverity::Warning,
            code: Some("intent_gate".to_string()),
            metadata: json!({"needs_tools": true, "can_answer_now": false}),
            summary: "Intent gate requested tool mode".to_string(),
        };
        let serialized = serde_json::to_string(&data).expect("serialize");
        let parsed: DecisionPointData = serde_json::from_str(&serialized).expect("deserialize");
        assert_eq!(parsed.task_id, "task-123");
        assert_eq!(parsed.iteration, 1);
        assert_eq!(parsed.decision_type, DecisionType::IntentGate);
        assert_eq!(parsed.severity, DiagnosticSeverity::Warning);
        assert_eq!(parsed.code.as_deref(), Some("intent_gate"));
    }

    #[test]
    fn decision_point_data_defaults_new_fields_for_older_rows() {
        let data: DecisionPointData = serde_json::from_value(json!({
            "decision_type": "intent_gate",
            "task_id": "task-123",
            "iteration": 1,
            "metadata": {"needs_tools": true},
            "summary": "Intent gate requested tool mode"
        }))
        .expect("deserialize DecisionPointData");

        assert_eq!(data.severity, DiagnosticSeverity::Info);
        assert!(data.code.is_none());
    }

    #[test]
    fn gate_telemetry_decision_type_has_stable_label() {
        assert_eq!(DecisionType::GateTelemetry.as_str(), "gate_telemetry");
    }

    #[test]
    fn hand_holding_telemetry_decision_type_has_stable_label() {
        assert_eq!(
            DecisionType::HandHoldingTelemetry.as_str(),
            "hand_holding_telemetry"
        );
        let json = serde_json::to_value(DecisionPointData {
            decision_type: DecisionType::HandHoldingTelemetry,
            task_id: "task-handholding".to_string(),
            iteration: 0,
            severity: DiagnosticSeverity::Info,
            code: Some("task_planner_result".to_string()),
            metadata: json!({
                "component": "task_planner",
                "action": "succeeded"
            }),
            summary: "Task planner succeeded".to_string(),
        })
        .expect("serialize decision point");
        let parsed: DecisionPointData =
            serde_json::from_value(json).expect("deserialize decision point");
        assert_eq!(parsed.decision_type, DecisionType::HandHoldingTelemetry);
    }

    #[test]
    fn failure_category_serde_roundtrip() {
        let cat = FailureCategory::SandboxPermissionBlock;
        let serialized = serde_json::to_string(&cat).expect("serialize");
        let parsed: FailureCategory = serde_json::from_str(&serialized).expect("deserialize");
        assert_eq!(parsed, FailureCategory::SandboxPermissionBlock);
    }
}

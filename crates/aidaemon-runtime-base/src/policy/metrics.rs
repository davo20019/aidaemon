//! Policy runtime metrics.
//!
//! The process-wide counters the dashboard and `policy_metrics` read.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use std::sync::LazyLock as Lazy;

use aidaemon_events::{HarnessEvalSnapshot, LlmPayloadInvalidMetric, PolicyMetricsData};

pub struct PolicyRuntimeMetrics {
    pub tool_exposure_samples: AtomicU64,
    pub tool_exposure_before_sum: AtomicU64,
    pub tool_exposure_after_sum: AtomicU64,
    pub tool_schema_contract_rejections_total: AtomicU64,
    pub context_bleed_prevented_total: AtomicU64,
    pub context_mismatch_preflight_drop_total: AtomicU64,
    pub followup_mode_overrides_total: AtomicU64,
    pub tokens_failed_tasks_total: AtomicU64,
    pub est_input_token_samples: AtomicU64,
    pub est_input_tokens_total: AtomicU64,
    pub est_msg_tokens_total: AtomicU64,
    pub est_tool_tokens_total: AtomicU64,
    pub est_tool_tokens_high_share_total: AtomicU64,
    pub est_tool_tokens_high_abs_total: AtomicU64,
    pub llm_payload_invalid_total: AtomicU64,
    pub harness_eval_tasks_total: AtomicU64,
    pub harness_eval_overall_milli_sum: AtomicU64,
}

impl PolicyRuntimeMetrics {
    const fn new() -> Self {
        Self {
            tool_exposure_samples: AtomicU64::new(0),
            tool_exposure_before_sum: AtomicU64::new(0),
            tool_exposure_after_sum: AtomicU64::new(0),
            tool_schema_contract_rejections_total: AtomicU64::new(0),
            context_bleed_prevented_total: AtomicU64::new(0),
            context_mismatch_preflight_drop_total: AtomicU64::new(0),
            followup_mode_overrides_total: AtomicU64::new(0),
            tokens_failed_tasks_total: AtomicU64::new(0),
            est_input_token_samples: AtomicU64::new(0),
            est_input_tokens_total: AtomicU64::new(0),
            est_msg_tokens_total: AtomicU64::new(0),
            est_tool_tokens_total: AtomicU64::new(0),
            est_tool_tokens_high_share_total: AtomicU64::new(0),
            est_tool_tokens_high_abs_total: AtomicU64::new(0),
            llm_payload_invalid_total: AtomicU64::new(0),
            harness_eval_tasks_total: AtomicU64::new(0),
            harness_eval_overall_milli_sum: AtomicU64::new(0),
        }
    }
}

pub static POLICY_METRICS: Lazy<PolicyRuntimeMetrics> = Lazy::new(PolicyRuntimeMetrics::new);
const MAX_LLM_PAYLOAD_INVALID_METRIC_KEYS: usize = 512;
const LLM_PAYLOAD_INVALID_OVERFLOW_PROVIDER: &str = "__other__";
const LLM_PAYLOAD_INVALID_OVERFLOW_MODEL: &str = "__other__";
const LLM_PAYLOAD_INVALID_OVERFLOW_REASON: &str = "__other__";
type PayloadInvalidMetricKey = (String, String, String);
type PayloadInvalidMetricMap = HashMap<PayloadInvalidMetricKey, u64>;
static LLM_PAYLOAD_INVALID_BREAKDOWN: Lazy<std::sync::Mutex<PayloadInvalidMetricMap>> =
    Lazy::new(|| std::sync::Mutex::new(HashMap::new()));

pub fn provider_kind_metric_label(kind: aidaemon_providers::routing::ProviderKind) -> &'static str {
    match kind {
        aidaemon_providers::routing::ProviderKind::OpenaiCompatible => "openai_compatible",
        aidaemon_providers::routing::ProviderKind::XaiNative => "xai_native",
        aidaemon_providers::routing::ProviderKind::GoogleGenai => "google_genai",
        aidaemon_providers::routing::ProviderKind::Anthropic => "anthropic",
        aidaemon_providers::routing::ProviderKind::OpenaiChatgpt => "openai_chatgpt",
        aidaemon_providers::routing::ProviderKind::None => "none",
    }
}

pub fn record_llm_payload_invalid_metric(provider: &str, model: &str, reason: &str) {
    POLICY_METRICS
        .llm_payload_invalid_total
        .fetch_add(1, Ordering::Relaxed);

    let Ok(mut breakdown) = LLM_PAYLOAD_INVALID_BREAKDOWN.lock() else {
        return;
    };
    let key = (provider.to_string(), model.to_string(), reason.to_string());
    if let Some(count) = breakdown.get_mut(&key) {
        *count = count.saturating_add(1);
        return;
    }

    if breakdown.len() >= MAX_LLM_PAYLOAD_INVALID_METRIC_KEYS {
        let overflow_key = (
            LLM_PAYLOAD_INVALID_OVERFLOW_PROVIDER.to_string(),
            LLM_PAYLOAD_INVALID_OVERFLOW_MODEL.to_string(),
            LLM_PAYLOAD_INVALID_OVERFLOW_REASON.to_string(),
        );
        let count = breakdown.entry(overflow_key).or_insert(0);
        *count = count.saturating_add(1);
        return;
    }

    breakdown.insert(key, 1);
}

pub fn llm_payload_invalid_breakdown_snapshot() -> Vec<LlmPayloadInvalidMetric> {
    let Ok(breakdown) = LLM_PAYLOAD_INVALID_BREAKDOWN.lock() else {
        return Vec::new();
    };
    let mut rows: Vec<LlmPayloadInvalidMetric> = breakdown
        .iter()
        .map(
            |((provider, model, reason), count)| LlmPayloadInvalidMetric {
                provider: provider.clone(),
                model: model.clone(),
                reason: reason.clone(),
                count: *count,
            },
        )
        .collect();
    rows.sort_by(|a, b| {
        b.count
            .cmp(&a.count)
            .then_with(|| a.provider.cmp(&b.provider))
            .then_with(|| a.model.cmp(&b.model))
            .then_with(|| a.reason.cmp(&b.reason))
    });
    rows
}

static POLICY_METRICS_BOOT_ID: Lazy<String> = Lazy::new(|| uuid::Uuid::new_v4().to_string());

pub fn policy_metrics_boot_id() -> &'static str {
    POLICY_METRICS_BOOT_ID.as_str()
}

pub fn durable_policy_metrics_snapshot() -> aidaemon_events::PolicyMetricsSnapshotData {
    aidaemon_events::PolicyMetricsSnapshotData {
        schema_version: aidaemon_events::PolicyMetricsSnapshotData::SCHEMA_VERSION,
        boot_id: policy_metrics_boot_id().to_string(),
        metrics: policy_metrics_snapshot(),
    }
}

pub fn policy_metrics_snapshot() -> PolicyMetricsData {
    PolicyMetricsData {
        tool_exposure_samples: POLICY_METRICS.tool_exposure_samples.load(Ordering::Relaxed),
        tool_exposure_before_sum: POLICY_METRICS
            .tool_exposure_before_sum
            .load(Ordering::Relaxed),
        tool_exposure_after_sum: POLICY_METRICS
            .tool_exposure_after_sum
            .load(Ordering::Relaxed),
        tool_schema_contract_rejections_total: POLICY_METRICS
            .tool_schema_contract_rejections_total
            .load(Ordering::Relaxed),
        context_bleed_prevented_total: POLICY_METRICS
            .context_bleed_prevented_total
            .load(Ordering::Relaxed),
        context_mismatch_preflight_drop_total: POLICY_METRICS
            .context_mismatch_preflight_drop_total
            .load(Ordering::Relaxed),
        followup_mode_overrides_total: POLICY_METRICS
            .followup_mode_overrides_total
            .load(Ordering::Relaxed),
        tokens_failed_tasks_total: POLICY_METRICS
            .tokens_failed_tasks_total
            .load(Ordering::Relaxed),
        est_input_token_samples: POLICY_METRICS
            .est_input_token_samples
            .load(Ordering::Relaxed),
        est_input_tokens_total: POLICY_METRICS
            .est_input_tokens_total
            .load(Ordering::Relaxed),
        est_msg_tokens_total: POLICY_METRICS.est_msg_tokens_total.load(Ordering::Relaxed),
        est_tool_tokens_total: POLICY_METRICS.est_tool_tokens_total.load(Ordering::Relaxed),
        est_tool_tokens_high_share_total: POLICY_METRICS
            .est_tool_tokens_high_share_total
            .load(Ordering::Relaxed),
        est_tool_tokens_high_abs_total: POLICY_METRICS
            .est_tool_tokens_high_abs_total
            .load(Ordering::Relaxed),
        llm_payload_invalid_total: POLICY_METRICS
            .llm_payload_invalid_total
            .load(Ordering::Relaxed),
        llm_payload_invalid_breakdown: llm_payload_invalid_breakdown_snapshot(),
        harness_eval_tasks_total: POLICY_METRICS
            .harness_eval_tasks_total
            .load(Ordering::Relaxed),
        harness_eval_overall_avg: {
            let tasks = POLICY_METRICS
                .harness_eval_tasks_total
                .load(Ordering::Relaxed);
            if tasks == 0 {
                0.0
            } else {
                POLICY_METRICS
                    .harness_eval_overall_milli_sum
                    .load(Ordering::Relaxed) as f64
                    / tasks as f64
                    / 1000.0
            }
        },
    }
}

pub fn record_harness_eval_task(snapshot: &HarnessEvalSnapshot) {
    POLICY_METRICS
        .harness_eval_tasks_total
        .fetch_add(1, Ordering::Relaxed);
    let milli = (f64::from(snapshot.scores.overall) * 1000.0).round() as u64;
    POLICY_METRICS
        .harness_eval_overall_milli_sum
        .fetch_add(milli, Ordering::Relaxed);
}

pub fn record_failed_task_tokens(tokens_used: u64) {
    POLICY_METRICS
        .tokens_failed_tasks_total
        .fetch_add(tokens_used, Ordering::Relaxed);
}

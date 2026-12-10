use anyhow::Context;
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::tools::traits::{Tool, ToolCapabilities, ToolRole};

pub struct PolicyMetricsTool;

#[derive(Debug, Deserialize)]
struct PolicyMetricsArgs {
    #[serde(default)]
    format: Option<String>,
}

#[async_trait]
impl Tool for PolicyMetricsTool {
    fn name(&self) -> &str {
        "policy_metrics"
    }

    fn description(&self) -> &str {
        "Read agent-loop metrics since start: tools offered, prompt estimates, guard events, failed-task tokens, invalid payloads, eval scores."
    }

    fn schema(&self) -> Value {
        json!({
            "name": "policy_metrics",
            "description": self.description(),
            "parameters": {
                "type": "object",
                "properties": {
                    "format": {
                        "type": "string",
                        "enum": ["json", "summary"],
                        "description": "Output format. json returns machine-readable JSON (default). summary returns a concise text summary."
                    }
                },
                "additionalProperties": false
            }
        })
    }

    async fn execute(
        &self,
        arguments: &str,
        _facts: &crate::tools::traits::ToolCallContext,
    ) -> anyhow::Result<crate::tools::traits::ToolCallOutcome> {
        let output: anyhow::Result<String> = async move {
            let args_input = if arguments.trim().is_empty() {
                "{}"
            } else {
                arguments
            };
            let args: PolicyMetricsArgs = serde_json::from_str(args_input)
                .with_context(|| "policy_metrics arguments must be valid JSON")?;
            let metrics = crate::policy::metrics::policy_metrics_snapshot();

            let (avg_tools_before, avg_tools_after) = if metrics.tool_exposure_samples > 0 {
                (
                    metrics.tool_exposure_before_sum as f64 / metrics.tool_exposure_samples as f64,
                    metrics.tool_exposure_after_sum as f64 / metrics.tool_exposure_samples as f64,
                )
            } else {
                (0.0, 0.0)
            };
            let est_input_token_samples = metrics.est_input_token_samples;
            let avg_est_input_tokens_per_call = if est_input_token_samples > 0 {
                metrics.est_input_tokens_total as f64 / est_input_token_samples as f64
            } else {
                0.0
            };
            let avg_est_tool_tokens_per_call = if est_input_token_samples > 0 {
                metrics.est_tool_tokens_total as f64 / est_input_token_samples as f64
            } else {
                0.0
            };
            let est_tool_token_share_rate = if metrics.est_input_tokens_total > 0 {
                metrics.est_tool_tokens_total as f64 / metrics.est_input_tokens_total as f64
            } else {
                0.0
            };
            let est_tool_tokens_high_share_rate = if est_input_token_samples > 0 {
                metrics.est_tool_tokens_high_share_total as f64 / est_input_token_samples as f64
            } else {
                0.0
            };
            let est_tool_tokens_high_abs_rate = if est_input_token_samples > 0 {
                metrics.est_tool_tokens_high_abs_total as f64 / est_input_token_samples as f64
            } else {
                0.0
            };

            if args
                .format
                .as_deref()
                .is_some_and(|fmt| fmt.eq_ignore_ascii_case("summary"))
            {
                return Ok(format!(
                    "Policy metrics summary\n\
                 - tool_exposure_samples: {}\n\
                 - avg_tools_offered_before_filter: {:.1}\n\
                 - avg_tools_offered_after_filter: {:.1}\n\
                 - context_bleed_prevented_total: {}\n\
                 - context_mismatch_preflight_drop_total: {}\n\
                 - followup_mode_overrides_total: {}\n\
                 - tool_schema_contract_rejections_total: {}\n\
                 - tokens_failed_tasks_total: {}\n\
                 - est_input_token_samples: {}\n\
                 - est_input_tokens_total: {}\n\
                 - est_tool_tokens_total: {}\n\
                 - avg_est_input_tokens_per_call: {:.1}\n\
                 - avg_est_tool_tokens_per_call: {:.1}\n\
                 - est_tool_token_share_rate: {:.3}\n\
                 - est_tool_tokens_high_share_total: {}\n\
                 - est_tool_tokens_high_share_rate: {:.3}\n\
                 - est_tool_tokens_high_abs_total: {}\n\
                 - est_tool_tokens_high_abs_rate: {:.3}\n\
                 - llm_payload_invalid_total: {}\n\
                 - llm_payload_invalid_breakdown_entries: {}\n\
                 - harness_eval_tasks_total: {}\n\
                 - harness_eval_overall_avg: {:.3}",
                    metrics.tool_exposure_samples,
                    avg_tools_before,
                    avg_tools_after,
                    metrics.context_bleed_prevented_total,
                    metrics.context_mismatch_preflight_drop_total,
                    metrics.followup_mode_overrides_total,
                    metrics.tool_schema_contract_rejections_total,
                    metrics.tokens_failed_tasks_total,
                    metrics.est_input_token_samples,
                    metrics.est_input_tokens_total,
                    metrics.est_tool_tokens_total,
                    avg_est_input_tokens_per_call,
                    avg_est_tool_tokens_per_call,
                    est_tool_token_share_rate,
                    metrics.est_tool_tokens_high_share_total,
                    est_tool_tokens_high_share_rate,
                    metrics.est_tool_tokens_high_abs_total,
                    est_tool_tokens_high_abs_rate,
                    metrics.llm_payload_invalid_total,
                    metrics.llm_payload_invalid_breakdown.len(),
                    metrics.harness_eval_tasks_total,
                    metrics.harness_eval_overall_avg,
                ));
            }

            let payload = json!({
                "metrics": metrics,
                "derived": {
                    "avg_tools_offered_before_filter": avg_tools_before,
                    "avg_tools_offered_after_filter": avg_tools_after,
                    "context_integrity_guard_events_total": metrics.context_bleed_prevented_total
                        + metrics.context_mismatch_preflight_drop_total
                        + metrics.followup_mode_overrides_total,
                    "avg_est_input_tokens_per_call": avg_est_input_tokens_per_call,
                    "avg_est_tool_tokens_per_call": avg_est_tool_tokens_per_call,
                    "est_tool_token_share_rate": est_tool_token_share_rate,
                    "est_tool_tokens_high_share_rate": est_tool_tokens_high_share_rate,
                    "est_tool_tokens_high_abs_rate": est_tool_tokens_high_abs_rate
                }
            });
            Ok(serde_json::to_string_pretty(&payload)?)
        }
        .await;
        output.map(crate::tools::traits::ToolCallOutcome::from_output)
    }
}

impl crate::tools::traits::ToolSemantics for PolicyMetricsTool {
    fn tool_role(&self) -> ToolRole {
        ToolRole::Universal
    }

    fn capabilities(&self) -> ToolCapabilities {
        ToolCapabilities::READ_ONLY
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aidaemon_tools::testing::ToolCalls as _;

    #[tokio::test]
    async fn returns_metrics_json_payload() {
        let tool = PolicyMetricsTool;
        let output = tool.call("{}").await.unwrap();
        let parsed: Value = serde_json::from_str(&output).unwrap();

        assert!(parsed.get("derived").is_some());
        let metrics = parsed.get("metrics").expect("metrics");
        for key in [
            "tool_exposure_samples",
            "tokens_failed_tasks_total",
            "est_input_token_samples",
            "est_tool_tokens_total",
            "context_bleed_prevented_total",
            "llm_payload_invalid_total",
            "harness_eval_tasks_total",
        ] {
            assert!(metrics.get(key).is_some(), "missing {key}");
        }
    }

    #[tokio::test]
    async fn summary_lists_the_live_counters() {
        let tool = PolicyMetricsTool;
        let output = tool.call(r#"{"format":"summary"}"#).await.unwrap();
        assert!(output.starts_with("Policy metrics summary"));
        assert!(output.contains("avg_tools_offered_after_filter"));
        assert!(output.contains("harness_eval_overall_avg"));
    }
}

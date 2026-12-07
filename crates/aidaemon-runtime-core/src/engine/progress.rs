//! A run's progress, from its receipts: a new distinct successful
//! operation (a tool and arguments that had not succeeded before in the
//! run). Repeating a call is neutral, neither progress nor a stall, so
//! re-reading a result the context window cut to a stub costs nothing.
//! The task budget (`TreeBudget::progressed`) and the turn limit
//! ([`TurnLimitOnProgress`]) both judge progress this way.

use std::collections::HashSet;

use aidaemon_core as sdk;
use async_trait::async_trait;
use serde_json::Value;

/// The identity of one operation: the tool and its canonical arguments.
pub fn operation_key(tool: &str, arguments: &Value) -> String {
    format!(
        "{tool}:{}",
        crate::prompt::fingerprint::hash_canonical(arguments)
    )
}

/// Model turns a run is extended by each time it reaches its turn limit
/// while still progressing, and the window of latest turns that must hold
/// new work for it.
pub const TURN_EXTENSION: u32 = 50;

/// Whether a distinct operation first succeeded in the run's turns after
/// `after_turn`, given the run's receipts in order.
pub fn new_work_after<'a>(
    receipts: impl IntoIterator<Item = &'a sdk::Receipt>,
    after_turn: u32,
) -> bool {
    let mut seen = HashSet::new();
    receipts
        .into_iter()
        .filter(|receipt| receipt.succeeded())
        .any(|receipt| {
            seen.insert(operation_key(&receipt.tool, &receipt.arguments))
                && receipt.turn > after_turn
        })
}

/// Extends a run at its turn limit (`SdkEngineSettings::max_turns`) by
/// [`TURN_EXTENSION`] turns while it keeps making progress: a new distinct
/// successful operation in its latest [`TURN_EXTENSION`] turns. A run with
/// none stops at the limit as before. The kernel never raises the turn
/// limit past `aidaemon_core::HARD_TURN_CAP`, so the run stays bounded.
/// Other limits are not this hook's to raise.
#[derive(Debug, Default, Clone, Copy)]
pub struct TurnLimitOnProgress;

#[async_trait]
impl sdk::Hook for TurnLimitOnProgress {
    fn name(&self) -> &'static str {
        "turn_limit_on_progress"
    }

    async fn on_limit(
        &self,
        ctx: &sdk::HookContext<'_>,
        limit: sdk::LimitKind,
    ) -> sdk::LimitDecision {
        if limit != sdk::LimitKind::Turns {
            return sdk::LimitDecision::Stop;
        }
        if new_work_after(ctx.run_receipts(), ctx.turn.saturating_sub(TURN_EXTENSION)) {
            sdk::LimitDecision::Extend {
                amount: u64::from(TURN_EXTENSION),
            }
        } else {
            sdk::LimitDecision::Stop
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn receipt(
        turn: u32,
        tool: &str,
        arguments: Value,
        status: sdk::ReceiptStatus,
    ) -> sdk::Receipt {
        sdk::Receipt {
            run_id: sdk::RunId::new(),
            call_id: format!("call-{turn}"),
            tool: tool.to_string(),
            arguments,
            turn,
            stage: sdk::InvocationStage::Dispatched,
            status,
            read_only: true,
            duration_ms: 1,
            reason: None,
            details: Value::Null,
            source: Default::default(),
            after_untrusted: false,
        }
    }

    fn read(turn: u32, path: &str) -> sdk::Receipt {
        receipt(
            turn,
            "read_file",
            json!({ "path": path }),
            sdk::ReceiptStatus::Succeeded,
        )
    }

    /// New work in the window extends the run; repeats of earlier work in
    /// it (re-reads of stubbed results) and failures do not, and do not
    /// hide earlier new work either.
    #[test]
    fn only_new_distinct_successes_in_the_window_count() {
        let mut receipts: Vec<sdk::Receipt> =
            (1..=100).map(|t| read(t, &format!("f{t}"))).collect();
        assert!(new_work_after(&receipts, 50));

        let mut stalled: Vec<sdk::Receipt> = (1..=40).map(|t| read(t, &format!("f{t}"))).collect();
        stalled.extend((41..=150).map(|t| read(t, &format!("f{}", t % 40 + 1))));
        stalled.push(receipt(
            150,
            "write_file",
            json!({ "path": "out" }),
            sdk::ReceiptStatus::Failed,
        ));
        assert!(!new_work_after(&stalled, 100), "only repeats and a failure");

        // A re-read among new reads changes nothing.
        receipts.push(read(101, "f3"));
        receipts.push(read(102, "f101"));
        assert!(new_work_after(&receipts, 100));
    }

    /// A run reaching its turn limit while progressing gets more turns; a
    /// stalled one (only repeats in the latest window) stops there.
    #[tokio::test]
    async fn a_progressing_run_gets_more_turns() {
        use aidaemon_core::testing::{ScriptedProvider, call, spec, text, tool_calls};
        use std::sync::Arc;

        let run = |replies: Vec<sdk::ModelResponse>, max_turns: u32| async move {
            let tool = sdk::FnTool::new(
                spec("read_file", "Read a file", &[]),
                sdk::ToolAnnotations::default(),
                |_: Value| async { Ok(sdk::ToolOutput::text("contents")) },
            );
            sdk::Agent::builder("a")
                .allow_unguarded()
                .model("m")
                .provider(Arc::new(ScriptedProvider::new(replies)))
                .tool(tool)
                .limits(sdk::Limits {
                    max_turns,
                    ..sdk::Limits::default()
                })
                .hook(TurnLimitOnProgress)
                .build()
                .unwrap()
                .run("s", "read the files")
                .await
                .unwrap()
        };
        let reading = |paths: Vec<String>| -> Vec<sdk::ModelResponse> {
            paths
                .into_iter()
                .enumerate()
                .map(|(i, path)| {
                    tool_calls([call(&format!("c{i}"), "read_file", json!({ "path": path }))])
                })
                .chain([text("done")])
                .collect()
        };

        // 24 distinct reads past a 10-turn limit: finished.
        let out = run(reading((0..24).map(|i| format!("f{i}")).collect()), 10).await;
        assert_eq!(out.final_text.as_deref(), Some("done"));
        assert!(out.state.limit_grants.turns >= TURN_EXTENSION);

        // The same three reads over and over: the limit stands.
        let out = run(
            reading((0..120).map(|i| format!("f{}", i % 3)).collect()),
            60,
        )
        .await;
        assert_eq!(
            out.status,
            sdk::RunStatus::LimitReached {
                limit: sdk::LimitKind::Turns
            }
        );
        assert_eq!(out.state.limit_grants.turns, 0);
    }
}

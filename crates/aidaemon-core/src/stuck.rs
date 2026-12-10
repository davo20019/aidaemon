use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::receipt::{Receipt, ReceiptStatus};

/// Thresholds for loop detection. Configurable on purpose: OpenHands
/// hardcoded theirs and legitimate polling got flagged (their issue #762).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StuckConfig {
    /// Identical call with identical output this many times in a row.
    pub repeat_threshold: usize,
    /// Same tool failing this many times in a row (arguments may differ).
    pub error_threshold: usize,
    /// Strict A, B, A, B alternation of identical calls with identical
    /// results over this many calls. 0 disables.
    pub ping_pong_window: usize,
    /// With the default policy, stop after this many nudges without progress
    /// between them. A successful call the run has not made before is
    /// progress: it restores the full allowance, so a long run that keeps
    /// doing new work is never stopped by signals spread across it.
    pub max_nudges: u32,
}

impl Default for StuckConfig {
    fn default() -> Self {
        Self {
            repeat_threshold: 3,
            error_threshold: 3,
            ping_pong_window: 6,
            max_nudges: 2,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum StuckSignal {
    RepeatedCall { tool: String, count: usize },
    RepeatedError { tool: String, count: usize },
    PingPong { first: String, second: String },
}

impl StuckSignal {
    pub(crate) fn nudge_text(&self) -> String {
        match self {
            Self::RepeatedCall { tool, count } => format!(
                "[harness] You have called `{tool}` {count} times with the same arguments and \
                 received the same result. Repeating it will not change the outcome. Try a \
                 different approach, or explain what is blocking you."
            ),
            Self::RepeatedError { tool, count } => format!(
                "[harness] `{tool}` has failed {count} times in a row. Read the last error \
                 carefully. If it says the service is rate-limiting or temporarily unavailable, \
                 wait as long as it asks before the next call and send fewer calls at a time; \
                 otherwise change approach instead of retrying the same way."
            ),
            Self::PingPong { first, second } => format!(
                "[harness] You are alternating between `{first}` and `{second}` without making \
                 progress. Step back and pick a different approach."
            ),
        }
    }
}

/// One observed call. Fingerprints use FNV-1a so they are stable across
/// processes and survive serialization in [`crate::RunState`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Observation {
    tool: String,
    call_fp: u64,
    pair_fp: u64,
    failed: bool,
}

/// Rolling window over recent calls, and every call the run has made
/// successfully (to tell new work from a repeat).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StuckState {
    history: Vec<Observation>,
    /// Fingerprints of the calls that succeeded in this run. Kept across
    /// [`StuckState::reset`], which clears only the detection window: a call
    /// repeated after a nudge is not new.
    #[serde(default)]
    succeeded: BTreeSet<u64>,
}

/// What one observed call means to the run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Observed {
    pub signal: Option<StuckSignal>,
    /// The call succeeded and the run had not made it successfully before.
    pub new_work: bool,
}

const WINDOW: usize = 32;

impl StuckState {
    /// Record one call. `output` is the tool's own result, before any hook
    /// added to it: a line a hook appends each round (a run meter, a
    /// timestamp) would make every result differ and hide a real repeat.
    pub(crate) fn observe(
        &mut self,
        config: &StuckConfig,
        receipt: &Receipt,
        output: &str,
    ) -> Observed {
        // Canonical, so reordered keys are the same call.
        let args = crate::canonical_json(&receipt.arguments);
        let call_fp = fnv1a(&[receipt.tool.as_bytes(), b"\0", args.as_bytes()]);
        let pair_fp = fnv1a(&[&call_fp.to_le_bytes(), output.as_bytes()]);
        let failed = !matches!(receipt.status, ReceiptStatus::Succeeded);
        let new_work = !failed && self.succeeded.insert(call_fp);
        self.history.push(Observation {
            tool: receipt.tool.clone(),
            call_fp,
            pair_fp,
            failed,
        });
        if self.history.len() > WINDOW {
            self.history.remove(0);
        }
        Observed {
            signal: self.detect(config),
            new_work,
        }
    }

    /// How many distinct calls succeeded in this run.
    pub(crate) fn distinct_successes(&self) -> usize {
        self.succeeded.len()
    }

    /// Clear the detection window (after a nudge, so one signal is not
    /// raised again by the calls that caused it).
    pub(crate) fn reset(&mut self) {
        self.history.clear();
    }

    fn detect(&self, config: &StuckConfig) -> Option<StuckSignal> {
        let h = &self.history;
        let last = h.last()?;

        let n = config.repeat_threshold;
        if n > 1 && h.len() >= n && h[h.len() - n..].iter().all(|o| o.pair_fp == last.pair_fp) {
            return Some(StuckSignal::RepeatedCall {
                tool: last.tool.clone(),
                count: n,
            });
        }

        let n = config.error_threshold;
        if n > 1
            && h.len() >= n
            && h[h.len() - n..]
                .iter()
                .all(|o| o.failed && o.tool == last.tool)
        {
            return Some(StuckSignal::RepeatedError {
                tool: last.tool.clone(),
                count: n,
            });
        }

        let w = config.ping_pong_window;
        if w >= 4 && h.len() >= w {
            let tail = &h[h.len() - w..];
            let (a, b) = (tail[0].call_fp, tail[1].call_fp);
            let alternates = a != b
                && tail
                    .iter()
                    .enumerate()
                    .all(|(i, o)| o.call_fp == if i % 2 == 0 { a } else { b });
            // Results count: alternating two checks whose answers both
            // change (a job's status, then its log) is polling, not a loop.
            // A side that returns the same result every time is a repeat
            // the other side's changing answer does not excuse (a write of
            // the same fact between two status checks).
            let side_repeats = |start: usize| {
                let first = tail[start].pair_fp;
                tail.iter()
                    .skip(start)
                    .step_by(2)
                    .all(|o| o.pair_fp == first)
            };
            if alternates && (side_repeats(0) || side_repeats(1)) {
                return Some(StuckSignal::PingPong {
                    first: tail[0].tool.clone(),
                    second: tail[1].tool.clone(),
                });
            }
        }
        None
    }
}

fn fnv1a(parts: &[&[u8]]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for part in parts {
        for byte in *part {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::receipt::InvocationStage;
    use serde_json::json;

    fn receipt(tool: &str, args: serde_json::Value, status: ReceiptStatus) -> Receipt {
        Receipt {
            run_id: crate::state::RunId::new(),
            call_id: "c".into(),
            tool: tool.into(),
            arguments: args,
            turn: 1,
            stage: InvocationStage::Dispatched,
            status,
            read_only: true,
            duration_ms: 0,
            reason: None,
            details: serde_json::Value::Null,
            source: Default::default(),
            after_untrusted: false,
        }
    }

    #[test]
    fn repeated_identical_pairs_fire() {
        let cfg = StuckConfig::default();
        let mut s = StuckState::default();
        let r = receipt("ls", json!({"p": "."}), ReceiptStatus::Succeeded);
        assert!(s.observe(&cfg, &r, "a b").signal.is_none());
        assert!(s.observe(&cfg, &r, "a b").signal.is_none());
        assert!(matches!(
            s.observe(&cfg, &r, "a b").signal,
            Some(StuckSignal::RepeatedCall { .. })
        ));
    }

    #[test]
    fn same_call_with_changing_output_is_polling_not_stuck() {
        let cfg = StuckConfig::default();
        let mut s = StuckState::default();
        let r = receipt("status", json!({}), ReceiptStatus::Succeeded);
        for i in 0..10 {
            assert!(
                s.observe(&cfg, &r, &format!("progress {i}%"))
                    .signal
                    .is_none()
            );
        }
    }

    #[test]
    fn repeated_errors_fire_even_with_different_args() {
        let cfg = StuckConfig::default();
        let mut s = StuckState::default();
        for i in 0..2 {
            let r = receipt("build", json!({"try": i}), ReceiptStatus::Failed);
            assert!(s.observe(&cfg, &r, &format!("err {i}")).signal.is_none());
        }
        let r = receipt("build", json!({"try": 9}), ReceiptStatus::Failed);
        assert!(matches!(
            s.observe(&cfg, &r, "err 9").signal,
            Some(StuckSignal::RepeatedError { .. })
        ));
    }

    #[test]
    fn ping_pong_fires() {
        let cfg = StuckConfig::default();
        let mut s = StuckState::default();
        let mut last = None;
        for i in 0..6 {
            let (tool, out) = if i % 2 == 0 { ("a", "x") } else { ("b", "y") };
            let r = receipt(tool, json!({}), ReceiptStatus::Succeeded);
            last = s.observe(&cfg, &r, out).signal;
        }
        assert!(matches!(last, Some(StuckSignal::PingPong { .. })));
    }

    #[test]
    fn alternating_with_one_side_repeating_its_result_is_a_loop() {
        let cfg = StuckConfig::default();
        let mut s = StuckState::default();
        let mut last = None;
        for i in 0..6 {
            let (tool, out) = if i % 2 == 0 {
                ("status", format!("uptime {i}"))
            } else {
                ("remember", "stored".to_string())
            };
            let r = receipt(tool, json!({}), ReceiptStatus::Succeeded);
            last = s.observe(&cfg, &r, &out).signal;
        }
        assert!(matches!(last, Some(StuckSignal::PingPong { .. })));
    }

    #[test]
    fn alternating_checks_whose_results_change_are_polling() {
        let cfg = StuckConfig::default();
        let mut s = StuckState::default();
        for i in 0..12 {
            let tool = if i % 2 == 0 { "status" } else { "log" };
            let r = receipt(tool, json!({}), ReceiptStatus::Succeeded);
            assert!(s.observe(&cfg, &r, &format!("line {i}")).signal.is_none());
        }
    }

    #[test]
    fn a_call_is_new_work_only_the_first_time_it_succeeds() {
        let cfg = StuckConfig::default();
        let mut s = StuckState::default();
        let read = receipt("read", json!({"p": "a"}), ReceiptStatus::Succeeded);
        assert!(s.observe(&cfg, &read, "x").new_work);
        assert!(!s.observe(&cfg, &read, "x").new_work);
        // A failure is never new work, and clearing the window after a
        // nudge does not make an earlier success new again.
        let failed = receipt("read", json!({"p": "b"}), ReceiptStatus::Failed);
        assert!(!s.observe(&cfg, &failed, "e").new_work);
        s.reset();
        assert!(!s.observe(&cfg, &read, "x").new_work);
        let other = receipt("read", json!({"p": "c"}), ReceiptStatus::Succeeded);
        assert!(s.observe(&cfg, &other, "y").new_work);
    }
}

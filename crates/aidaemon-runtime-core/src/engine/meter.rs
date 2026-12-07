//! The run meter: after each round of tool calls, one line telling the model
//! where its run stands (model turn, context size against the model's window,
//! the run's tokens, time spent). The window is part of the fact: shown a
//! growing context alone, a model stopped a 24-file read after 4 files
//! "before this session can't hold it", far from its 1M window (live
//! 2026-12-07). Facts only, never what to do about them: the model decides when
//! context is worth trimming or a path costs too much. `[agent.engine] meter
//! = false` leaves it out (to compare runs with and without it).
//!
//! The line is part of the round's last tool result in the run's transcript,
//! so later requests in the run send it unchanged and the prompt cache keeps
//! its prefix. It is added after every other hook has shaped the result, so
//! it never sits inside an untrusted-content block.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use async_trait::async_trait;

use aidaemon_core as sdk;

/// Marks the meter's line: written by the daemon, never by a tool. Shared
/// with the context window, whose stubs leave it out.
pub const METER_MARKER: &str = aidaemon_policies::RUN_METER_MARKER;

pub struct RunMeter {
    started: Instant,
    /// The model's context window in tokens (`ContextWindowConfig::
    /// context_budget_for`), shown beside the context size.
    window: usize,
    /// Input tokens of the last model request (cached ones included): the
    /// context the next request starts from.
    context: AtomicU64,
}

impl RunMeter {
    pub fn new(window: usize) -> Self {
        Self {
            started: Instant::now(),
            window,
            context: AtomicU64::new(0),
        }
    }
}

#[async_trait]
impl sdk::Hook for RunMeter {
    fn name(&self) -> &'static str {
        "run_meter"
    }

    async fn after_model(
        &self,
        _ctx: &sdk::HookContext<'_>,
        response: &mut sdk::ModelResponse,
    ) -> sdk::ModelDecision {
        self.context
            .store(response.usage.input_tokens, Ordering::Relaxed);
        sdk::ModelDecision::Accept
    }

    async fn after_tool(
        &self,
        ctx: &sdk::HookContext<'_>,
        _receipt: &sdk::Receipt,
        output: &mut sdk::ToolOutput,
    ) {
        if !last_of_round(ctx.messages) {
            return;
        }
        let line = meter_line(
            ctx.turn,
            self.context.load(Ordering::Relaxed),
            self.window as u64,
            &ctx.run_usage,
            self.started.elapsed().as_secs(),
        );
        if !output.content.is_empty() {
            output.content.push_str("\n\n");
        }
        output.content.push_str(&line);
    }
}

/// Whether the result being recorded answers the last call of the latest
/// assistant message: results are recorded in call order, one per call
/// (a refused call included), before this one is appended.
fn last_of_round(messages: &[sdk::Message]) -> bool {
    let Some(at) = messages
        .iter()
        .rposition(|message| message.role == sdk::Role::Assistant)
    else {
        return true;
    };
    let calls = messages[at].tool_calls.len();
    let answered = messages[at + 1..]
        .iter()
        .filter(|message| message.role == sdk::Role::Tool)
        .count();
    answered + 1 >= calls
}

fn meter_line(turn: u32, context: u64, window: u64, run: &sdk::Usage, elapsed_secs: u64) -> String {
    let elapsed = if elapsed_secs < 60 {
        "<1 min".to_string()
    } else {
        format!("{} min", elapsed_secs / 60)
    };
    format!(
        "{METER_MARKER} turn {turn} | context {} of {} tokens | this run: in {} ({} cached), out {} | {elapsed}",
        compact(context),
        compact(window),
        compact(run.input_tokens),
        compact(run.cached_input_tokens),
        compact(run.output_tokens),
    )
}

/// A token count in a few characters (`950`, `48.2K`, `1.3M`), by integer
/// arithmetic so it reads the same everywhere.
fn compact(n: u64) -> String {
    match n {
        0..1_000 => n.to_string(),
        1_000..1_000_000 => format!("{}.{}K", n / 1_000, n % 1_000 / 100),
        _ => format!("{}.{}M", n / 1_000_000, n % 1_000_000 / 100_000),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assistant(calls: usize) -> sdk::Message {
        sdk::Message::assistant(
            "",
            (0..calls)
                .map(|i| sdk::ToolCall {
                    id: format!("call-{i}"),
                    name: "terminal".to_string(),
                    arguments: serde_json::json!({}),
                    provider_data: None,
                })
                .collect(),
        )
    }

    fn result(i: usize) -> sdk::Message {
        sdk::Message::tool_result(format!("call-{i}"), "ok")
    }

    #[test]
    fn only_the_rounds_last_result_carries_the_meter() {
        let user = sdk::Message::user("build it");
        assert!(last_of_round(&[user.clone(), assistant(1)]));
        assert!(!last_of_round(&[user.clone(), assistant(3)]));
        assert!(!last_of_round(&[user.clone(), assistant(3), result(0)]));
        assert!(last_of_round(&[
            user.clone(),
            assistant(3),
            result(0),
            result(1)
        ]));
        // An earlier round's results do not count toward this one.
        assert!(!last_of_round(&[
            user,
            assistant(1),
            result(0),
            assistant(2)
        ]));
    }

    #[test]
    fn the_line_states_facts_in_short_numbers() {
        let run = sdk::Usage {
            input_tokens: 1_234_567,
            cached_input_tokens: 987_654,
            output_tokens: 30_412,
            cache_creation_tokens: 0,
        };
        assert_eq!(
            meter_line(7, 48_213, 1_000_000, &run, 754),
            "[meter] turn 7 | context 48.2K of 1.0M tokens | this run: in 1.2M (987.6K cached), out 30.4K | 12 min"
        );
        assert_eq!(
            meter_line(1, 950, 200_000, &sdk::Usage::default(), 5),
            "[meter] turn 1 | context 950 of 200.0K tokens | this run: in 0 (0 cached), out 0 | <1 min"
        );
    }
}

//! The run meter: after each round of tool calls, one line telling the model
//! where its run stands (model turn, context size against the model's window,
//! the run's tokens, time spent working). The window is part of the fact: shown a
//! growing context alone, a model stopped a 24-file read after 4 files
//! "before this session can't hold it", far from its 1M window (live
//! 2026-12-07). Facts only, never what to do about them: the model decides when
//! context is worth trimming or a path costs too much. `[agent.engine] meter
//! = false` leaves it out (to compare runs with and without it).
//!
//! Time spent waiting for the owner to answer a card is not working time:
//! it is left out of the minutes and stated apart, from the turn's
//! [`OwnerWaitClock`]. Counted in, a model told the owner a run took "6 min"
//! when most of it was the owner's approval (live 2026-12-07).
//!
//! The line is part of the round's last tool result in the run's transcript,
//! so later requests in the run send it unchanged and the prompt cache keeps
//! its prefix. It is added after every other hook has shaped the result, so
//! it never sits inside an untrusted-content block.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use aidaemon_channels::owner_wait::OwnerWaitClock;
use async_trait::async_trait;

use aidaemon_core as sdk;

/// Marks the meter's line: written by the daemon, never by a tool. Shared
/// with the context window, whose stubs leave it out.
pub const METER_MARKER: &str = aidaemon_policies::RUN_METER_MARKER;

pub struct RunMeter {
    started: Instant,
    /// The turn's owner-wait clock, when the run is a turn's, and what it
    /// held when the run started (waits before the run are not its own).
    owner_wait: Option<(OwnerWaitClock, std::time::Duration)>,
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
            owner_wait: OwnerWaitClock::current().map(|clock| {
                let before = clock.waited();
                (clock, before)
            }),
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
            self.time(),
        );
        if !output.content.is_empty() {
            output.content.push_str("\n\n");
        }
        output.content.push_str(&line);
    }
}

impl RunMeter {
    /// The run's working time and its time waiting for the owner, so far.
    fn time(&self) -> RunTime {
        let elapsed = self.started.elapsed();
        let waiting = self
            .owner_wait
            .as_ref()
            .map_or(std::time::Duration::ZERO, |(clock, before)| {
                clock.waited().saturating_sub(*before)
            })
            .min(elapsed);
        RunTime {
            working_secs: (elapsed - waiting).as_secs(),
            waiting_secs: waiting.as_secs(),
        }
    }
}

/// How the run's time so far splits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RunTime {
    working_secs: u64,
    /// Waiting for the owner to answer a card.
    waiting_secs: u64,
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

fn minutes(secs: u64) -> String {
    if secs < 60 {
        "<1 min".to_string()
    } else {
        format!("{} min", secs / 60)
    }
}

fn meter_line(turn: u32, context: u64, window: u64, run: &sdk::Usage, time: RunTime) -> String {
    let mut elapsed = format!("{} working", minutes(time.working_secs));
    // Shown once it reaches a minute: a quick Allow is not worth a word.
    if time.waiting_secs >= 60 {
        elapsed.push_str(&format!(
            ", {} more waiting for the owner's answer",
            minutes(time.waiting_secs)
        ));
    }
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
        let time = |working_secs, waiting_secs| RunTime {
            working_secs,
            waiting_secs,
        };
        assert_eq!(
            meter_line(7, 48_213, 1_000_000, &run, time(754, 30)),
            "[meter] turn 7 | context 48.2K of 1.0M tokens | this run: in 1.2M (987.6K cached), out 30.4K | 12 min working"
        );
        assert_eq!(
            meter_line(1, 950, 200_000, &sdk::Usage::default(), time(5, 0)),
            "[meter] turn 1 | context 950 of 200.0K tokens | this run: in 0 (0 cached), out 0 | <1 min working"
        );
        // Waiting for the owner is stated apart, not counted as working.
        assert_eq!(
            meter_line(3, 950, 200_000, &sdk::Usage::default(), time(70, 300)),
            "[meter] turn 3 | context 950 of 200.0K tokens | this run: in 0 (0 cached), out 0 | 1 min working, 5 min more waiting for the owner's answer"
        );
    }

    #[tokio::test]
    async fn the_owners_wait_is_left_out_of_the_working_time() {
        let clock = OwnerWaitClock::default();
        OwnerWaitClock::within(Some(clock.clone()), async {
            let meter = RunMeter::new(200_000);
            let wait = OwnerWaitClock::begin_waiting().expect("a turn clock");
            tokio::time::sleep(std::time::Duration::from_millis(1_100)).await;
            drop(wait);
            let time = meter.time();
            assert_eq!(time.waiting_secs, 1);
            assert_eq!(time.working_secs, 0);
        })
        .await;
    }
}

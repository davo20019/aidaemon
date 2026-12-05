//! A running run's status line ([`RunSummary::status_line`]): the same
//! words for every agent, from typed fields alone.

use aidaemon_client_protocol::{QUIET_AFTER_MS, RunSummary};
use serde_json::json;

const NOW: u64 = 1_800_000_000_000;

fn run(extra: serde_json::Value) -> RunSummary {
    let mut base = json!({
        "id": "cli-agent-1",
        "session_id": "app:s1",
        "label": "Fix the footer",
        "agent": "Synthetic Agent",
        "phase": "running",
        "background": true,
        "started_at_ms": NOW - 600_000,
    });
    for (key, value) in extra.as_object().unwrap() {
        base[key] = value.clone();
    }
    serde_json::from_value(base).unwrap()
}

#[test]
fn an_open_step_shows_for_how_long_once_it_took_a_while() {
    let fresh = run(json!({"step": "Running cargo", "step_since_ms": NOW - 3_000}));
    assert_eq!(fresh.status_line(NOW).words, "Running cargo");
    let long = run(json!({"step": "Running cargo", "step_since_ms": NOW - 240_000}));
    assert_eq!(long.status_line(NOW).words, "Running cargo · 4m");
    // A long step that prints nothing is still working, not quiet.
    let silent = run(json!({
        "step": "Running cargo",
        "step_since_ms": NOW - 600_000,
        "output_at_ms": NOW - 600_000,
    }));
    assert!(!silent.status_line(NOW).quiet);
}

#[test]
fn waiting_on_background_work_is_not_quiet() {
    let waiting = run(json!({
        "step": "Waiting · Wait for CI",
        "step_kind": "wait",
        "step_since_ms": NOW - 420_000,
        "output_at_ms": NOW - 420_000,
    }));
    let line = waiting.status_line(NOW);
    assert_eq!(line.words, "Waiting · Wait for CI · 7m");
    assert!(!line.quiet);
}

#[test]
fn between_steps_it_reads_what_it_last_said_until_it_goes_quiet() {
    let thinking = run(json!({
        "step": "Running grep",
        "between_steps": true,
        "output_at_ms": NOW - 5_000,
    }));
    assert_eq!(thinking.status_line(NOW).words, "Thinking");
    let said = run(json!({
        "step": "Running grep",
        "between_steps": true,
        "said": "\nLocal checks pass.\nWaiting on CI next.",
        "output_at_ms": NOW - 5_000,
    }));
    assert_eq!(said.status_line(NOW).words, "Local checks pass.");
    let quiet = run(json!({
        "step": "Running grep",
        "between_steps": true,
        "output_at_ms": NOW - QUIET_AFTER_MS - 60_000,
    }));
    let line = quiet.status_line(NOW);
    assert_eq!(line.words, "No output for 3m");
    assert!(line.quiet);
}

#[test]
fn an_agent_that_reports_no_steps_is_judged_by_its_output() {
    let plain = run(json!({"output_at_ms": NOW - 10_000}));
    assert_eq!(plain.status_line(NOW).words, "");
    let quiet = run(json!({"output_at_ms": NOW - 3_600_000 - 300_000}));
    assert_eq!(quiet.status_line(NOW).words, "No output for 1h 5m");
}

#[test]
fn an_ended_run_reads_its_step_as_it_is() {
    let ended = run(json!({"phase": "succeeded", "output_at_ms": NOW - 3_600_000}));
    assert!(!ended.status_line(NOW).quiet);
}

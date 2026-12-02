//! Whether a coding agent's account is out of usage, and until when: asked
//! of the agent itself, after a run fails, so a run that stopped on its
//! plan's limit says so instead of reading as a crash.
//!
//! Only the agent's typed answer counts, never the words of its error
//! message.
//!
//! [`usage_report`] reads how much of each usage window is left, for the
//! owner to see ([`crate::CodingAgent::usage_readout`]).

use std::process::Stdio;
use std::time::Duration;

use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

/// How to ask an agent about its usage ([`crate::CodingAgent::usage_check`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UsageCheck {
    /// Codex's app server: `account/rateLimits/read`.
    Codex,
}

/// The agent's account may not do ordinary work until `resets_at_ms`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UsageLimit {
    /// When the window that ran out resets, ms since the epoch; `None`:
    /// the agent did not say.
    pub resets_at_ms: Option<u64>,
}

/// The longest an agent is given to answer.
const ANSWER_WITHIN: Duration = Duration::from_secs(20);

/// Ask the agent launched as `command` (after a launcher's `prefix`)
/// whether its account is out of usage. `None`: it is not, or it could not
/// be asked, or did not say.
pub async fn usage_limit(
    check: UsageCheck,
    command: &str,
    prefix: &[String],
) -> Option<UsageLimit> {
    tokio::time::timeout(ANSWER_WITHIN, ask(check, command, prefix))
        .await
        .ok()
        .flatten()
}

async fn ask(check: UsageCheck, command: &str, prefix: &[String]) -> Option<UsageLimit> {
    let UsageCheck::Codex = check;
    codex_limit(&ask_codex(command, prefix).await?)
}

/// Codex's app server's `account/rateLimits/read` result.
async fn ask_codex(command: &str, prefix: &[String]) -> Option<Value> {
    let mut child = tokio::process::Command::new(command)
        .args(prefix)
        .arg("app-server")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .ok()?;
    let mut stdin = child.stdin.take()?;
    let stdout = child.stdout.take()?;
    for request in [
        json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "clientInfo": {"name": "aidaemon", "title": "AIDaemon", "version": env!("CARGO_PKG_VERSION")},
        }}),
        json!({"jsonrpc": "2.0", "method": "initialized"}),
        // The counts alone: the reset-credit details are a second lookup.
        json!({"jsonrpc": "2.0", "id": 2, "method": "account/rateLimits/read",
            "params": {"excludeResetCreditDetails": true}}),
    ] {
        let mut line = request.to_string();
        line.push('\n');
        stdin.write_all(line.as_bytes()).await.ok()?;
    }
    let mut lines = BufReader::new(stdout).lines();
    while let Ok(Some(line)) = lines.next_line().await {
        let Ok(message) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        if message.get("id").and_then(Value::as_u64) == Some(2) {
            return message.get("result").cloned();
        }
    }
    None
}

/// Codex's `account/rateLimits/read` answer: out of usage when it says
/// ordinary usage is not allowed or names the limit reached; it resets when
/// the latest full window does (`resetsAt`, seconds).
pub(crate) fn codex_limit(answer: &Value) -> Option<UsageLimit> {
    let snapshot = answer.get("rateLimits")?;
    let refused = answer.get("ordinaryUsageAllowed").and_then(Value::as_bool) == Some(false)
        || snapshot
            .get("rateLimitReachedType")
            .is_some_and(|reached| !reached.is_null());
    if !refused {
        return None;
    }
    let resets_at_ms = ["primary", "secondary"]
        .iter()
        .filter_map(|window| snapshot.get(*window))
        .filter(|window| window.get("usedPercent").and_then(Value::as_i64) >= Some(100))
        .filter_map(|window| window.get("resetsAt").and_then(Value::as_u64))
        .max()
        .map(|seconds| seconds.saturating_mul(1000));
    Some(UsageLimit { resets_at_ms })
}

/// How to read an agent's usage windows for the owner
/// ([`crate::CodingAgent::usage_readout`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum UsageReadout {
    /// Antigravity CLI: `agy usage --json`.
    Antigravity,
    /// Codex's app server: `account/rateLimits/read`.
    Codex,
}

/// One usage window of an agent's account and how much of it is left.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UsageWindow {
    /// The models that share it, as the agent names them ("Gemini
    /// Models"); empty when the agent has one group.
    pub group: String,
    /// The window, in plain words ("Weekly", "5-hour").
    pub window: String,
    /// How much of it is left, 0 to 100.
    pub remaining_percent: u8,
    /// When it fully refreshes, ms since the epoch; `None`: not started
    /// (nothing used in it yet) or not said.
    pub resets_at_ms: Option<u64>,
}

/// Read the usage windows of the agent launched as `command` (after a
/// launcher's `prefix`). `None`: it could not be asked or did not say.
pub async fn usage_report(
    readout: UsageReadout,
    command: &str,
    prefix: &[String],
) -> Option<Vec<UsageWindow>> {
    tokio::time::timeout(ANSWER_WITHIN, read_report(readout, command, prefix))
        .await
        .ok()
        .flatten()
}

async fn read_report(
    readout: UsageReadout,
    command: &str,
    prefix: &[String],
) -> Option<Vec<UsageWindow>> {
    match readout {
        UsageReadout::Antigravity => {
            let output = tokio::process::Command::new(command)
                .args(prefix)
                .args(["usage", "--json"])
                .stdin(Stdio::null())
                .stderr(Stdio::null())
                .kill_on_drop(true)
                .output()
                .await
                .ok()?;
            if !output.status.success() {
                return None;
            }
            antigravity_windows(&serde_json::from_slice(&output.stdout).ok()?)
        }
        UsageReadout::Codex => codex_windows(&ask_codex(command, prefix).await?),
    }
}

/// `agy usage --json`'s answer: each group's buckets. A reset at or before
/// the epoch's first day means the window has not started.
pub(crate) fn antigravity_windows(answer: &Value) -> Option<Vec<UsageWindow>> {
    if answer.get("status").and_then(Value::as_str) != Some("SUCCESS") {
        return None;
    }
    let groups = answer.pointer("/command/data/groups")?.as_array()?;
    let mut windows = Vec::new();
    for group in groups {
        let name = group
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or_default();
        for bucket in group
            .get("buckets")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let Some(left) = bucket.get("remaining_fraction").and_then(Value::as_f64) else {
                continue;
            };
            let window = match bucket.get("window").and_then(Value::as_str) {
                Some("weekly") => "Weekly".to_string(),
                Some("5h") => "5-hour".to_string(),
                Some(other) => other.to_string(),
                None => continue,
            };
            let resets_at_ms = bucket
                .get("reset_time")
                .and_then(Value::as_str)
                .and_then(utc_ms)
                .filter(|ms| *ms > 86_400_000);
            windows.push(UsageWindow {
                group: name.to_string(),
                window,
                remaining_percent: percent(left * 100.0),
                resets_at_ms,
            });
        }
    }
    (!windows.is_empty()).then_some(windows)
}

/// Codex's `account/rateLimits/read` answer as windows: its primary and
/// secondary limits, named by their length.
pub(crate) fn codex_windows(answer: &Value) -> Option<Vec<UsageWindow>> {
    let snapshot = answer.get("rateLimits")?;
    let windows: Vec<UsageWindow> = ["primary", "secondary"]
        .iter()
        .filter_map(|key| snapshot.get(*key))
        .filter_map(|window| {
            let used = window.get("usedPercent").and_then(Value::as_f64)?;
            let window_name = match window.get("windowDurationMins").and_then(Value::as_u64) {
                Some(300) => "5-hour".to_string(),
                Some(10_080) => "Weekly".to_string(),
                Some(mins) if mins % 1_440 == 0 => format!("{}-day", mins / 1_440),
                Some(mins) if mins % 60 == 0 => format!("{}-hour", mins / 60),
                Some(mins) => format!("{mins}-minute"),
                None => return None,
            };
            Some(UsageWindow {
                group: String::new(),
                window: window_name,
                remaining_percent: percent(100.0 - used),
                resets_at_ms: window
                    .get("resetsAt")
                    .and_then(Value::as_u64)
                    .map(|seconds| seconds.saturating_mul(1000)),
            })
        })
        .collect();
    (!windows.is_empty()).then_some(windows)
}

/// `2026-12-08T16:01:07Z` (UTC, as agy writes it; fractional seconds
/// dropped) in ms since the epoch.
fn utc_ms(at: &str) -> Option<u64> {
    let at = at.strip_suffix('Z')?;
    let (date, time) = at.split_once('T')?;
    let mut date = date.splitn(3, '-').map(str::parse::<i64>);
    let (year, month, day) = (date.next()?.ok()?, date.next()?.ok()?, date.next()?.ok()?);
    let time = time.split('.').next()?;
    let mut time = time.splitn(3, ':').map(str::parse::<i64>);
    let (hour, minute, second) = (time.next()?.ok()?, time.next()?.ok()?, time.next()?.ok()?);
    if !(1..=12).contains(&month)
        || !(1..=31).contains(&day)
        || hour > 23
        || minute > 59
        || second > 60
    {
        return None;
    }
    // Days from 1970-01-01 to the civil date (Howard Hinnant's algorithm).
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (month + 9) % 12;
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    let seconds = days * 86_400 + hour * 3_600 + minute * 60 + second;
    u64::try_from(seconds).ok().map(|s| s * 1000)
}

fn percent(value: f64) -> u8 {
    // Clamped to 0..=100 first, so the cast cannot truncate.
    value.round().clamp(0.0, 100.0) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The answer Codex 0.170.0 gave on a Plus plan whose 5-hour window ran
    /// out (live, 2026-11-26), trimmed.
    fn limited() -> Value {
        json!({
            "ordinaryUsageAllowed": false,
            "rateLimits": {
                "limitId": "codex",
                "primary": {"usedPercent": 100, "windowDurationMins": 300, "resetsAt": 1_795_666_077},
                "secondary": {"usedPercent": 43, "windowDurationMins": 10080, "resetsAt": 1_796_047_161},
                "credits": {"hasCredits": false, "unlimited": false, "balance": "0"},
                "planType": "plus",
                "rateLimitReachedType": "rate_limit_reached"
            }
        })
    }

    #[test]
    fn a_full_window_is_out_of_usage_until_it_resets() {
        assert_eq!(
            codex_limit(&limited()),
            Some(UsageLimit {
                resets_at_ms: Some(1_795_666_077_000)
            })
        );
    }

    #[test]
    fn usage_left_is_not_a_limit() {
        let mut fine = limited();
        fine["ordinaryUsageAllowed"] = json!(true);
        fine["rateLimits"]["rateLimitReachedType"] = Value::Null;
        fine["rateLimits"]["primary"]["usedPercent"] = json!(62);
        assert_eq!(codex_limit(&fine), None);
    }

    /// `agy usage --json` from Antigravity CLI 1.5.22 (live, 2026-12-02),
    /// trimmed.
    fn agy_answer() -> Value {
        json!({
            "status": "SUCCESS",
            "command": {"name": "usage", "data": {"groups": [
                {"name": "Gemini Models", "buckets": [
                    {"id": "gemini-weekly", "window": "weekly", "remaining_fraction": 0.6352509260177612, "reset_time": "2026-12-08T16:01:07Z"},
                    {"id": "gemini-5h", "window": "5h", "remaining_fraction": 0.9252510666847229, "reset_time": "2026-12-02T22:28:09Z"}
                ]},
                {"name": "Claude and GPT models", "buckets": [
                    {"id": "3p-weekly", "window": "weekly", "remaining_fraction": 1, "reset_time": "1970-01-01T00:00:00Z"}
                ]}
            ]}}
        })
    }

    #[test]
    fn agy_usage_reads_each_groups_windows() {
        let windows = antigravity_windows(&agy_answer()).expect("windows");
        assert_eq!(
            windows,
            vec![
                UsageWindow {
                    group: "Gemini Models".into(),
                    window: "Weekly".into(),
                    remaining_percent: 64,
                    resets_at_ms: Some(1_796_745_667_000),
                },
                UsageWindow {
                    group: "Gemini Models".into(),
                    window: "5-hour".into(),
                    remaining_percent: 93,
                    resets_at_ms: Some(1_796_250_489_000),
                },
                // Not used yet: no window has started, so no reset.
                UsageWindow {
                    group: "Claude and GPT models".into(),
                    window: "Weekly".into(),
                    remaining_percent: 100,
                    resets_at_ms: None,
                },
            ]
        );
    }

    #[test]
    fn a_failed_agy_answer_reads_as_nothing() {
        let mut failed = agy_answer();
        failed["status"] = json!("ERROR");
        assert_eq!(antigravity_windows(&failed), None);
    }

    #[test]
    fn codex_limits_read_as_windows_left() {
        let windows = codex_windows(&limited()).expect("windows");
        assert_eq!(
            windows,
            vec![
                UsageWindow {
                    group: String::new(),
                    window: "5-hour".into(),
                    remaining_percent: 0,
                    resets_at_ms: Some(1_795_666_077_000),
                },
                UsageWindow {
                    group: String::new(),
                    window: "Weekly".into(),
                    remaining_percent: 57,
                    resets_at_ms: Some(1_796_047_161_000),
                },
            ]
        );
    }

    #[test]
    fn a_refusal_with_no_full_window_has_no_reset_time() {
        let mut refused = limited();
        refused["rateLimits"]["primary"]["usedPercent"] = json!(80);
        assert_eq!(
            codex_limit(&refused),
            Some(UsageLimit { resets_at_ms: None })
        );
    }
}

/// Asks the installed Codex for real: run by hand (`--ignored`) while its
/// plan is out of usage to see the typed answer read end to end.
#[cfg(test)]
mod live {
    #[tokio::test]
    #[ignore = "asks the installed Codex's account"]
    async fn the_installed_codex_says_whether_it_is_out_of_usage() {
        let limit = super::usage_limit(super::UsageCheck::Codex, "codex", &[]).await;
        println!("{limit:?}");
    }

    #[tokio::test]
    #[ignore = "asks the installed agy's account"]
    async fn the_installed_agy_reports_its_usage_windows() {
        let windows = super::usage_report(super::UsageReadout::Antigravity, "agy", &[]).await;
        println!("{windows:#?}");
        assert!(windows.is_some());
    }
}

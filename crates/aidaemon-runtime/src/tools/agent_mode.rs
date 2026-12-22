//! The daemon's side of the coding agents it hands work to
//! ([`aidaemon_coding_agents`]): which agents the Settings page lists, and
//! how a hosted agent's request is judged. Each agent's permission mode is
//! the owner's choice in `config.toml`, capped by AIDaemon's level
//! ([`crate::permissions`]).
//!
//! A request is judged as a call of the daemon's own tool for that action
//! (a command is `terminal`, a write `write_file`, a network host a fetch
//! from it), through the kernel's nested-call seam: the owner's grants
//! answer what they cover, a card asks the rest, and a decline binds the
//! run, exactly as for the model's own calls.

use std::sync::{Arc, Mutex, OnceLock};

use aidaemon_coding_agents::{ActionJudge, AgentAction, Verdict};
pub use aidaemon_coding_agents::{
    AgentModel, AgentModels, Checked, CodingAgent, CodingAgents, PermissionMode, Readiness, SignIn,
    SignInMethod, modes_within,
};
use aidaemon_core::{NestedCalls, ToolCall};
use async_trait::async_trait;
use serde_json::json;

/// One agent the daemon can hand work to, by its name among its tools.
#[derive(Clone)]
pub struct AgentInfo {
    pub name: String,
    pub agent: Arc<dyn CodingAgent>,
    /// How it is launched: the command, and what precedes the agent's own
    /// arguments (a launcher's: `env FOO=1 codex`), for asking it whether
    /// it can work.
    pub command: String,
    pub prefix: Vec<String>,
    /// It runs on this machine (only such an agent is asked).
    pub local: bool,
    /// The sign-in it runs with, as the owner chose it (`Err`: it can't
    /// sign in that way now, in words for the owner).
    pub sign_in: Result<aidaemon_coding_agents::SignIn, String>,
}

/// Lists one `cli_agent` tool's agents; empty once the tool is gone.
pub type Lister = Arc<dyn Fn() -> Vec<AgentInfo> + Send + Sync>;

fn registry() -> &'static Mutex<Vec<Lister>> {
    static REGISTRY: OnceLock<Mutex<Vec<Lister>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(Vec::new()))
}

/// Add a tool's agents to the ones listed. Every live tool is read (the
/// daemon builds one; tests build many), so one never hides another's.
pub fn publish(lister: Lister) {
    if let Ok(mut registry) = registry().lock() {
        registry.push(lister);
    }
}

/// The agents the daemon can hand work to now, preferred first (matching
/// [`CodingAgents::builtin`] preference order), then alphabetically by name.
pub fn agents() -> Vec<AgentInfo> {
    let listers = registry()
        .lock()
        .map(|registry| registry.clone())
        .unwrap_or_default();
    let mut agents: Vec<AgentInfo> = Vec::new();
    for lister in listers {
        for info in lister() {
            if !agents.iter().any(|known| known.name == info.name) {
                agents.push(info);
            }
        }
    }
    let preference: Vec<&'static str> = CodingAgents::builtin()
        .all()
        .iter()
        .filter_map(|agent| agent.discovery().map(|found| found.name))
        .collect();
    let rank = |name: &str| {
        preference
            .iter()
            .position(|preferred| preferred.eq_ignore_ascii_case(name))
            .unwrap_or(usize::MAX)
    };
    agents.sort_by(|a, b| {
        rank(&a.name)
            .cmp(&rank(&b.name))
            .then_with(|| a.name.cmp(&b.name))
    });
    agents
}

/// The agent named `name` now, when there is one.
pub fn agent_named(name: &str) -> Option<Arc<dyn CodingAgent>> {
    agents()
        .into_iter()
        .find(|info| info.name == name)
        .map(|info| info.agent)
}

/// An agent's last answer, and when it was given.
struct Answer {
    readiness: Readiness,
    at: std::time::Instant,
}

fn readiness_cache() -> &'static Mutex<std::collections::HashMap<String, Answer>> {
    static CACHE: OnceLock<Mutex<std::collections::HashMap<String, Answer>>> = OnceLock::new();
    CACHE.get_or_init(Mutex::default)
}

/// How long an agent that could be asked but gave no answer (its check
/// timed out or it closed first, as a slow first start does) waits before
/// [`ensure_checked`] asks it again.
const ASK_UNANSWERED_AGAIN_AFTER: std::time::Duration = std::time::Duration::from_secs(60);

/// Whether the agent named `name` can do work, as it last answered
/// (`Unchecked` before it is asked).
pub fn readiness_of(name: &str) -> Readiness {
    readiness_cache()
        .lock()
        .ok()
        .and_then(|cache| cache.get(name).map(|answer| answer.readiness.clone()))
        .unwrap_or(Readiness::Unchecked)
}

fn remember(name: &str, readiness: Readiness) {
    tracing::info!(agent = %name, ?readiness, "A coding agent says whether it can work");
    if let Ok(mut cache) = readiness_cache().lock() {
        cache.insert(
            name.to_string(),
            Answer {
                readiness,
                at: std::time::Instant::now(),
            },
        );
    }
}

/// A run of the agent named `name` finished on its own with success: it
/// can work, whatever its check said (a check that timed out left it
/// unchecked).
pub fn mark_ready_after_run(name: &str) {
    if readiness_of(name) != Readiness::Ready {
        remember(name, Readiness::Ready);
    }
}

/// Whether [`ensure_checked`] asks `info` now: never asked, or it can be
/// asked (it runs here and has a check) yet its last check gave no answer,
/// long enough ago.
fn due_for_check(info: &AgentInfo, now: std::time::Instant) -> bool {
    let Ok(cache) = readiness_cache().lock() else {
        return false;
    };
    match cache.get(&info.name) {
        None => true,
        Some(answer) => {
            answer.readiness == Readiness::Unchecked
                && info.local
                && info.agent.readiness_probe().is_some()
                && now.saturating_duration_since(answer.at) >= ASK_UNANSWERED_AGAIN_AFTER
        }
    }
}

fn models_cache() -> &'static Mutex<std::collections::HashMap<String, AgentModels>> {
    static CACHE: OnceLock<Mutex<std::collections::HashMap<String, AgentModels>>> = OnceLock::new();
    CACHE.get_or_init(Mutex::default)
}

/// The models the agent named `name` listed when it was last asked, and
/// the one it uses unless told otherwise (`None`: it lists none, or was
/// not asked yet).
pub fn models_of(name: &str) -> Option<AgentModels> {
    models_cache()
        .lock()
        .ok()
        .and_then(|cache| cache.get(name).cloned())
}

/// The model a run of an agent that listed `listed` uses: `model`, the
/// owner's choice, else the agent's own default; `None` when it is not
/// among the models it listed.
pub fn model_entry<'a>(listed: &'a AgentModels, model: Option<&str>) -> Option<&'a AgentModel> {
    let id = model.or(listed.current.as_deref())?;
    listed.available.iter().find(|entry| entry.id == id)
}

/// The thinking level a run of the agent named `name` is given: the
/// owner's `chosen` level when the model the run uses (`model`, else the
/// agent's own default) listed it when the agent was last asked; `None`
/// otherwise (no choice, an unlisted model, a level the model does not
/// take, or the agent not asked yet), so it thinks at its own default.
pub fn effort_for_run(name: &str, model: Option<&str>, chosen: Option<&str>) -> Option<String> {
    let chosen = chosen?;
    effort_listed(&models_of(name)?, model, chosen).then(|| chosen.to_string())
}

/// Whether the model a run uses (`model`, else the agent's own default),
/// among those `listed`, takes thinking level `effort`.
pub fn effort_listed(listed: &AgentModels, model: Option<&str>, effort: &str) -> bool {
    model_entry(listed, model)
        .is_some_and(|entry| entry.efforts.iter().any(|offered| offered.id == effort))
}

/// Keep an agent's answer: its readiness, and its models when it listed
/// them (an answer that lists none keeps the ones it listed before).
fn remember_checked(name: &str, checked: Checked) {
    if let Some(models) = checked.models
        && let Ok(mut cache) = models_cache().lock()
    {
        cache.insert(name.to_string(), models);
    }
    remember(name, checked.readiness);
}

/// Ask one agent now (its own probe; one that cannot be asked, or does not
/// run here, is unchecked).
async fn ask(info: &AgentInfo) -> Checked {
    // Asked as a run launches it: with the sign-in the owner chose.
    let signed = match info
        .sign_in
        .clone()
        .and_then(|sign_in| info.agent.signed_in(&sign_in))
    {
        Ok(signed) => signed,
        Err(reason) => return Readiness::NotUsable { reason, fix: None }.into(),
    };
    let mut checked: Checked = match info.agent.readiness_probe() {
        Some(probe) if info.local => {
            aidaemon_coding_agents::check_models(
                &probe.signed(signed),
                &info.command,
                &info.prefix,
                None,
            )
            .await
        }
        _ => Readiness::Unchecked.into(),
    };
    // One whose check does not list its models is asked for them, unless
    // it said it cannot work.
    if checked.models.is_none()
        && info.local
        && checked.readiness.is_usable()
        && let Some(listing) = info.agent.model_listing()
    {
        checked.models =
            aidaemon_coding_agents::list_models(listing, &info.command, &info.prefix, None).await;
    }
    checked
}

/// Ask the agent named `name` again, and keep its answer.
pub async fn recheck(name: &str) -> Readiness {
    let Some(info) = agents().into_iter().find(|info| info.name == name) else {
        return Readiness::Unchecked;
    };
    let checked = ask(&info).await;
    let readiness = checked.readiness.clone();
    remember_checked(name, checked);
    readiness
}

/// Ask every agent again, all at once, and keep their answers.
pub async fn check_all() {
    let checks = agents().into_iter().map(|info| async move {
        let checked = ask(&info).await;
        remember_checked(&info.name, checked);
    });
    futures::future::join_all(checks).await;
}

/// Ask the agents not asked yet, and, without waiting for them, the ones
/// whose last check gave no answer a while ago (a slow first start must
/// not hide an agent until the daemon restarts, nor stall every caller on
/// one that hangs).
pub async fn ensure_checked() {
    let now = std::time::Instant::now();
    let (unasked, unanswered): (Vec<AgentInfo>, Vec<AgentInfo>) = agents()
        .into_iter()
        .filter(|info| due_for_check(info, now))
        .partition(|info| {
            readiness_cache()
                .lock()
                .is_ok_and(|cache| !cache.contains_key(&info.name))
        });
    for info in unanswered {
        // Asked once at a time: until its answer, it reads as asked now.
        remember(&info.name, Readiness::Unchecked);
        tokio::spawn(async move {
            let checked = ask(&info).await;
            remember_checked(&info.name, checked);
        });
    }
    let checks = unasked.into_iter().map(|info| async move {
        let checked = ask(&info).await;
        remember_checked(&info.name, checked);
    });
    futures::future::join_all(checks).await;
}

/// Its last run could not sign in (the run's own typed signal): not usable
/// until it is asked again and answers otherwise.
pub fn mark_not_usable(name: &str, reason: &str, fix: Option<&str>) {
    remember(
        name,
        Readiness::NotUsable {
            reason: reason.to_string(),
            fix: fix.map(str::to_string),
        },
    );
}

fn usage_limits() -> &'static Mutex<std::collections::HashMap<String, chrono::DateTime<chrono::Utc>>>
{
    static LIMITS: OnceLock<
        Mutex<std::collections::HashMap<String, chrono::DateTime<chrono::Utc>>>,
    > = OnceLock::new();
    LIMITS.get_or_init(Mutex::default)
}

/// The agent named `name` said its account is out of usage until
/// `resets_at` (its own typed answer, asked after a run of it failed).
pub fn mark_out_of_usage(name: &str, resets_at: chrono::DateTime<chrono::Utc>) {
    if let Ok(mut limits) = usage_limits().lock() {
        limits.insert(name.to_string(), resets_at);
    }
}

/// Until when the agent named `name` is out of usage, while it still is.
pub fn out_of_usage(name: &str) -> Option<chrono::DateTime<chrono::Utc>> {
    let mut limits = usage_limits().lock().ok()?;
    match limits.get(name).copied() {
        Some(until) if until > chrono::Utc::now() => Some(until),
        Some(_) => {
            limits.remove(name);
            None
        }
        None => None,
    }
}

/// Ask the agent named `name` whether its account is out of usage, when it
/// can be asked ([`aidaemon_coding_agents::CodingAgent::usage_check`], or
/// its usage windows when it only reports those): its name in plain words
/// and when the usage resets. Remembered until then ([`out_of_usage`]).
pub async fn check_usage(name: &str) -> Option<(String, Option<chrono::DateTime<chrono::Utc>>)> {
    let info = agents()
        .into_iter()
        .find(|info| info.name == name && info.local)?;
    let Some(check) = info.agent.usage_check() else {
        // One that only reports its windows: read them afresh, and it is
        // out when every group of them has one spent.
        forget_usage(name);
        let resets_at = spent_until(&usage_of(name).await)?;
        return Some((info.agent.name().to_string(), Some(resets_at)));
    };
    let limit = aidaemon_coding_agents::usage_limit(check, &info.command, &info.prefix).await?;
    let resets_at = ms_time(limit.resets_at_ms);
    if let Some(at) = resets_at {
        mark_out_of_usage(name, at);
    }
    Some((info.agent.name().to_string(), resets_at))
}

/// An agent's usage windows as last read, and when.
struct UsageRead {
    windows: Vec<aidaemon_coding_agents::UsageWindow>,
    at: std::time::Instant,
}

fn usage_reads() -> &'static Mutex<std::collections::HashMap<String, UsageRead>> {
    static READS: OnceLock<Mutex<std::collections::HashMap<String, UsageRead>>> = OnceLock::new();
    READS.get_or_init(Mutex::default)
}

/// How long a usage reading is shown before the agent is asked again.
const USAGE_FRESH_FOR: std::time::Duration = std::time::Duration::from_secs(60);

/// How much of each usage window the agent named `name` has left, for the
/// owner to see ([`aidaemon_coding_agents::CodingAgent::usage_readout`] on
/// the sign-in it runs with). Read at most once a minute; empty when it
/// cannot be read.
pub async fn usage_of(name: &str) -> Vec<aidaemon_coding_agents::UsageWindow> {
    let now = std::time::Instant::now();
    if let Some(windows) = usage_reads().lock().ok().and_then(|reads| {
        reads
            .get(name)
            .filter(|read| now.duration_since(read.at) < USAGE_FRESH_FOR)
            .map(|read| read.windows.clone())
    }) {
        return windows;
    }
    let Some(info) = agents()
        .into_iter()
        .find(|info| info.name == name && info.local)
    else {
        return Vec::new();
    };
    let Ok(sign_in) = &info.sign_in else {
        return Vec::new();
    };
    let Some(readout) = info.agent.usage_readout(sign_in.method()) else {
        return Vec::new();
    };
    let windows = aidaemon_coding_agents::usage_report(readout, &info.command, &info.prefix)
        .await
        .unwrap_or_default();
    if let Ok(mut reads) = usage_reads().lock() {
        reads.insert(
            name.to_string(),
            UsageRead {
                windows: windows.clone(),
                at: now,
            },
        );
    }
    // Spent in every group: no new work goes to it until a window resets.
    if let Some(until) = spent_until(&windows) {
        mark_out_of_usage(name, until);
    }
    windows
}

fn forget_usage(name: &str) {
    if let Ok(mut reads) = usage_reads().lock() {
        reads.remove(name);
    }
}

fn ms_time(ms: Option<u64>) -> Option<chrono::DateTime<chrono::Utc>> {
    ms.and_then(|ms| i64::try_from(ms).ok())
        .and_then(chrono::DateTime::<chrono::Utc>::from_timestamp_millis)
}

/// When an agent whose every group of models has a spent window can work
/// again: the first group to come back, which comes back once its last
/// spent window resets. `None`: some group has usage left, or a spent
/// window did not say when it resets.
fn spent_until(
    windows: &[aidaemon_coding_agents::UsageWindow],
) -> Option<chrono::DateTime<chrono::Utc>> {
    let mut groups: Vec<&str> = windows.iter().map(|window| window.group.as_str()).collect();
    groups.sort_unstable();
    groups.dedup();
    groups
        .into_iter()
        .map(|group| {
            let spent: Vec<_> = windows
                .iter()
                .filter(|window| window.group == group && window.remaining_percent == 0)
                .collect();
            if spent.is_empty() {
                return None;
            }
            spent
                .iter()
                .map(|window| ms_time(window.resets_at_ms))
                .collect::<Option<Vec<_>>>()?
                .into_iter()
                .max()
        })
        .collect::<Option<Vec<_>>>()?
        .into_iter()
        .min()
}

/// Below this share left, a window is named to a lead choosing an agent.
const LOW_USAGE_PERCENT: u8 = 20;

/// The agent named `name`'s windows that are running low, in words for a
/// model choosing who to hand work to ("low usage: its Gemini Models
/// 5-hour window has 8% left, until …"), as last read; `None` when none
/// is low or none was read.
pub fn low_usage_note(name: &str) -> Option<String> {
    let windows = usage_reads()
        .lock()
        .ok()?
        .get(name)
        .map(|read| read.windows.clone())?;
    let low: Vec<String> = windows
        .iter()
        .filter(|window| window.remaining_percent < LOW_USAGE_PERCENT)
        .map(|window| {
            let mut words = if window.group.is_empty() {
                format!("{} window", window.window)
            } else {
                format!("{} {} window", window.group, window.window)
            };
            words.push_str(&format!(" has {}% left", window.remaining_percent));
            if let Some(at) = ms_time(window.resets_at_ms) {
                words.push_str(&format!(
                    ", resets {}",
                    aidaemon_work::schedule::owner_time(&at)
                ));
            }
            words
        })
        .collect();
    (!low.is_empty()).then(|| {
        format!(
            "Low usage on its plan: {}. Prefer another agent for long work.",
            low.join("; ")
        )
    })
}

/// Whether the agent named `name` can take work now: it said it can, and
/// its plan is not out of usage.
pub fn can_take_work(name: &str) -> bool {
    readiness_of(name).is_usable() && out_of_usage(name).is_none()
}

/// Judges a hosted agent's requests through the run's nested-call seam,
/// falling back to a detached safety judge when the launching turn's tool
/// batch has already returned (`async_mode`, queued runs, or timeout detach).
pub struct DaemonJudge {
    nested: Option<NestedCalls>,
    detached: Option<Arc<crate::approvals::DetachedNestedJudge>>,
    /// The run whose agent asks, named on any card its asks raise.
    asker: Option<Asker>,
    /// Cancels any in-flight detached approval card when the hosted run stops.
    cancel: tokio_util::sync::CancellationToken,
    /// Number of approval checks currently awaiting an answer (so the run's
    /// idle watchdog pauses while the owner is deciding).
    in_flight: Arc<std::sync::atomic::AtomicUsize>,
    /// The owner gave its agent full access and the run's device ceiling
    /// held it to a checked mode: its asks at or below the ceiling get that
    /// full-access answer ([`crate::approvals::agent_asks::begin_held`]).
    held_from_full_access: bool,
}

struct InFlightGuard(Arc<std::sync::atomic::AtomicUsize>);

impl InFlightGuard {
    fn enter(counter: &Arc<std::sync::atomic::AtomicUsize>) -> Self {
        counter.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        Self(counter.clone())
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
}

impl DaemonJudge {
    pub fn new(nested: NestedCalls) -> Self {
        Self {
            nested: Some(nested),
            detached: None,
            asker: None,
            cancel: tokio_util::sync::CancellationToken::new(),
            in_flight: Arc::default(),
            held_from_full_access: false,
        }
    }

    /// Its asks name run `asker` on the cards they raise.
    pub fn for_run(nested: NestedCalls, asker: Asker) -> Self {
        Self {
            nested: Some(nested),
            detached: None,
            asker: Some(asker),
            cancel: tokio_util::sync::CancellationToken::new(),
            in_flight: Arc::default(),
            held_from_full_access: false,
        }
    }

    /// Judge via `nested` while the launching turn is active, falling back to
    /// `detached` once the launching tool batch has returned.
    pub fn for_run_with_detached(
        nested: Option<NestedCalls>,
        detached: Option<Arc<crate::approvals::DetachedNestedJudge>>,
        asker: Asker,
    ) -> Self {
        let cancel = detached
            .as_ref()
            .map(|d| d.child_token())
            .unwrap_or_default();
        Self {
            nested,
            detached,
            asker: Some(asker),
            cancel,
            in_flight: Arc::default(),
            held_from_full_access: false,
        }
    }

    /// Its agent was held from full access by the run's device ceiling.
    pub fn held_from_full_access(mut self, held: bool) -> Self {
        self.held_from_full_access = held;
        self
    }

    /// Attach a per-run cancellation token and in-flight approval counter.
    pub fn with_controls(
        mut self,
        cancel: tokio_util::sync::CancellationToken,
        in_flight: Arc<std::sync::atomic::AtomicUsize>,
    ) -> Self {
        self.cancel = cancel;
        self.in_flight = in_flight;
        self
    }

    async fn authorize(&self, call: ToolCall) -> Verdict {
        let _active = InFlightGuard::enter(&self.in_flight);
        if self.cancel.is_cancelled() {
            return Verdict::Deny {
                reason: "the run was stopped before this call could be checked".to_string(),
            };
        }
        if let Some(nested) = &self.nested {
            let verdict = tokio::select! {
                biased;
                () = self.cancel.cancelled() => Verdict::Deny {
                    reason: "the run was stopped before this call could be checked".to_string(),
                },
                verdict = nested.authorize(call.clone()) => verdict,
            };
            let run_gone = matches!(
                &verdict,
                Verdict::Deny { reason } if reason == "the run ended before this call could be checked"
            );
            if !run_gone || self.detached.is_none() {
                return verdict;
            }
        }
        if let Some(detached) = &self.detached {
            return detached.authorize_with_cancel(call, &self.cancel).await;
        }
        Verdict::Deny {
            reason: "the run ended before this call could be checked".to_string(),
        }
    }
}

pub use crate::approvals::agent_asks::{Asker, asker_of};

/// The daemon call an action is judged as: the daemon tool whose judgment
/// applies, with arguments its schema takes.
pub fn daemon_call(action: &AgentAction) -> ToolCall {
    let id = format!("coding-agent-{}", uuid::Uuid::new_v4());
    let (tool, arguments) = match action {
        AgentAction::RunCommand {
            command,
            working_dir,
        } => {
            let mut arguments = json!({"action": "run", "command": command});
            if let Some(dir) = working_dir {
                arguments["working_dir"] = json!(dir);
            }
            ("terminal", arguments)
        }
        // Judged by the terminal's ladder, marked as a name: no grant for a
        // program covers it, and its own grant covers this tool alone.
        AgentAction::CallTool { name, working_dir } => {
            let mut arguments = json!({"action": "run", "command": name, "names_tool": true});
            if let Some(dir) = working_dir {
                arguments["working_dir"] = json!(dir);
            }
            ("terminal", arguments)
        }
        AgentAction::WriteFile { path, content } => {
            ("write_file", json!({"path": path, "content": content}))
        }
        AgentAction::EditFile {
            path,
            edits,
            replace_all,
        } => match edits.as_slice() {
            [edit] => (
                "edit_file",
                json!({
                    "path": path,
                    "old_text": edit.old_text,
                    "new_text": edit.new_text,
                    "replace_all": replace_all,
                }),
            ),
            edits => (
                "edit_file",
                json!({
                    "path": path,
                    "edits": edits
                        .iter()
                        .map(|edit| json!({"old_text": edit.old_text, "new_text": edit.new_text}))
                        .collect::<Vec<_>>(),
                }),
            ),
        },
        AgentAction::ReadFile { path } => ("read_file", json!({"path": path})),
        AgentAction::Search {
            pattern,
            glob,
            path,
        } => {
            let mut arguments = json!({});
            if let Some(pattern) = pattern {
                arguments["pattern"] = json!(pattern);
            }
            if let Some(glob) = glob {
                arguments["glob"] = json!(glob);
            }
            if let Some(path) = path {
                arguments["path"] = json!(path);
            }
            ("search_files", arguments)
        }
        AgentAction::Fetch { url } => ("web_fetch", json!({"url": url})),
        // An egress to that host, judged as a fetch from it.
        AgentAction::ReachHost { host } => {
            ("web_fetch", json!({"url": format!("https://{host}/")}))
        }
    };
    ToolCall::new(id, tool, arguments)
}

#[async_trait]
impl ActionJudge for DaemonJudge {
    async fn judge(&self, action: AgentAction) -> Verdict {
        let call = daemon_call(&action);
        let Some(asker) = &self.asker else {
            return self.authorize(call).await;
        };
        // Dropped when the judgment ends, cancelled or not.
        let _judging = crate::approvals::agent_asks::judging(
            &call.id,
            asker.clone(),
            self.held_from_full_access,
        );
        self.authorize(call).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aidaemon_coding_agents::TextEdit;

    #[test]
    fn a_thinking_level_runs_only_on_a_model_that_lists_it() {
        let level = |id: &str| aidaemon_coding_agents::AgentEffort {
            id: id.to_string(),
            name: id.to_string(),
        };
        let listed = AgentModels {
            current: Some("synthetic-large".to_string()),
            available: vec![
                AgentModel {
                    id: "synthetic-large".to_string(),
                    name: "Synthetic Large".to_string(),
                    efforts: vec![level("low"), level("xhigh")],
                    default_effort: Some("low".to_string()),
                },
                AgentModel {
                    id: "synthetic-small".to_string(),
                    name: "Synthetic Small".to_string(),
                    efforts: Vec::new(),
                    default_effort: None,
                },
            ],
        };
        // No model chosen: the agent's own default model decides.
        assert!(effort_listed(&listed, None, "xhigh"));
        assert!(effort_listed(&listed, Some("synthetic-large"), "low"));
        // A level the model does not list, a model with none, an unlisted
        // model: it thinks at its default.
        assert!(!effort_listed(&listed, None, "max"));
        assert!(!effort_listed(&listed, Some("synthetic-small"), "low"));
        assert!(!effort_listed(&listed, Some("synthetic-typed"), "low"));
        assert_eq!(
            model_entry(&listed, Some("synthetic-small")).map(|m| m.name.as_str()),
            Some("Synthetic Small")
        );
    }

    #[test]
    fn each_action_is_the_daemon_tool_whose_judgment_applies() {
        let call = daemon_call(&AgentAction::RunCommand {
            command: "touch probe.txt".into(),
            working_dir: Some("/w/synthetic".into()),
        });
        assert_eq!(call.name, "terminal");
        assert_eq!(
            call.arguments,
            json!({"action": "run", "command": "touch probe.txt", "working_dir": "/w/synthetic"})
        );
        let call = daemon_call(&AgentAction::WriteFile {
            path: "/w/a.md".into(),
            content: "x".into(),
        });
        assert_eq!(call.name, "write_file");
        assert_eq!(call.arguments, json!({"path": "/w/a.md", "content": "x"}));
        let call = daemon_call(&AgentAction::EditFile {
            path: "/w/a.md".into(),
            edits: vec![TextEdit {
                old_text: "a".into(),
                new_text: "b".into(),
            }],
            replace_all: false,
        });
        assert_eq!(call.name, "edit_file");
        assert_eq!(call.arguments["old_text"], "a");
        let call = daemon_call(&AgentAction::ReadFile {
            path: "/etc/synthetic.conf".into(),
        });
        assert_eq!(call.name, "read_file");
        let call = daemon_call(&AgentAction::Search {
            pattern: None,
            glob: Some("*.rs".into()),
            path: None,
        });
        assert_eq!(call.name, "search_files");
        assert_eq!(call.arguments, json!({"glob": "*.rs"}));
        let call = daemon_call(&AgentAction::ReachHost {
            host: "example.com".into(),
        });
        assert_eq!(call.name, "web_fetch");
        assert_eq!(call.arguments, json!({"url": "https://example.com/"}));
    }

    #[test]
    fn an_agent_is_unchecked_until_it_answers_and_a_failed_sign_in_marks_it() {
        assert_eq!(readiness_of("synthetic-never-asked"), Readiness::Unchecked);
        mark_not_usable(
            "synthetic-signed-out",
            "It couldn't sign in on its last run.",
            None,
        );
        assert!(!readiness_of("synthetic-signed-out").is_usable());
        remember("synthetic-signed-out", Readiness::Ready);
        assert!(readiness_of("synthetic-signed-out").is_usable());
    }

    /// A check that gave no answer (timed out on a slow first start) is
    /// asked again after a while, not kept for the daemon's life; an agent
    /// with no check of its own is not; a finished run marks it ready.
    #[test]
    fn an_unanswered_check_is_asked_again_and_a_finished_run_marks_ready() {
        let info = |name: &str, local: bool| AgentInfo {
            name: name.to_string(),
            agent: Arc::new(aidaemon_coding_agents::acp::AcpAgent::custom(
                "Synthetic ACP",
                "synthetic-acp",
                &["acp"],
            )),
            command: "synthetic-acp".into(),
            prefix: Vec::new(),
            local,
            sign_in: Ok(SignIn::default()),
        };
        let slow = info("synthetic-slow-start", true);
        let now = std::time::Instant::now();
        assert!(due_for_check(&slow, now), "never asked");
        remember(&slow.name, Readiness::Unchecked);
        assert!(!due_for_check(&slow, now), "just asked");
        let later = now + ASK_UNANSWERED_AGAIN_AFTER + std::time::Duration::from_secs(1);
        assert!(due_for_check(&slow, later), "unanswered, a while ago");
        let remote = info("synthetic-remote", false);
        remember(&remote.name, Readiness::Unchecked);
        assert!(!due_for_check(&remote, later), "it can't be asked here");
        mark_ready_after_run(&slow.name);
        assert_eq!(readiness_of(&slow.name), Readiness::Ready);
        assert!(!due_for_check(&slow, later), "answered");
    }

    /// A run's judge names that run while its ask is judged (the card it
    /// raises reads it), and only then.
    #[tokio::test]
    async fn an_ask_names_its_run_while_it_is_judged() {
        let seen = std::sync::Arc::new(std::sync::Mutex::new(None));
        let during = seen.clone();
        let (nested, _asked) = aidaemon_core::testing::nested_calls(move |call| {
            *during.lock().unwrap() = Some((call.id.clone(), asker_of(&call.id)));
            Verdict::Allow
        });
        let judge = DaemonJudge::for_run(
            nested,
            Asker {
                run: "cli-agent-synthetic".into(),
                agent: "Codex".into(),
            },
        );
        let verdict = judge
            .judge(AgentAction::RunCommand {
                command: "pytest".into(),
                working_dir: None,
            })
            .await;
        assert!(verdict.is_allowed());
        let (id, asker) = seen.lock().unwrap().clone().expect("the ask was judged");
        assert_eq!(
            asker.map(|asker| asker.run),
            Some("cli-agent-synthetic".to_string())
        );
        assert_eq!(asker_of(&id), None, "gone once judged");
    }

    #[tokio::test]
    async fn the_judge_asks_the_run() {
        let (nested, asked) = aidaemon_core::testing::nested_calls(|call| {
            if call.name == "terminal" {
                Verdict::Declined {
                    reason: "[OWNER DECLINED] not today".into(),
                }
            } else {
                Verdict::Allow
            }
        });
        let judge = DaemonJudge::new(nested);
        let verdict = judge
            .judge(AgentAction::RunCommand {
                command: "rm -rf /w/x".into(),
                working_dir: None,
            })
            .await;
        assert!(matches!(verdict, Verdict::Declined { .. }));
        assert_eq!(asked.lock().unwrap()[0].name, "terminal");
    }

    /// When a hosted agent runs detached (`async_mode`, queued, or timeout
    /// fallback) and its launching tool batch has already returned (dropping
    /// `NestedCalls`'s receiver), `DaemonJudge` falls back to its owned
    /// `DetachedNestedJudge` instead of failing with `the run ended`.
    #[tokio::test]
    async fn detached_judge_handles_asks_after_nested_channel_closes() {
        use aidaemon_core as sdk;
        struct AllowTool;
        #[async_trait]
        impl sdk::Tool for AllowTool {
            fn spec(&self) -> sdk::ToolSpec {
                sdk::ToolSpec {
                    name: "terminal".into(),
                    description: "terminal".into(),
                    parameters: serde_json::json!({}),
                }
            }
            async fn call(
                &self,
                _arguments: serde_json::Value,
                _ctx: &sdk::ToolContext,
            ) -> Result<sdk::ToolOutput, sdk::ToolError> {
                Ok(sdk::ToolOutput::text("ok"))
            }
        }
        let mut tools: std::collections::HashMap<String, Arc<dyn sdk::Tool>> =
            std::collections::HashMap::new();
        tools.insert("terminal".into(), Arc::new(AllowTool));
        let approvals = Arc::new(crate::approvals::OwnerApprovals::default());
        let rules = Arc::new(crate::approvals::AppApprovalRules::default());
        let detached = Arc::new(crate::approvals::DetachedNestedJudge::new(
            tools,
            Vec::new(),
            approvals,
            rules,
            sdk::SharedDeclines::default(),
            sdk::RunId::new(),
            "app:synthetic".into(),
            "app:synthetic".into(),
            None,
            Arc::new(std::sync::atomic::AtomicBool::new(false)),
            false,
        ));
        let judge = DaemonJudge::for_run_with_detached(
            None,
            Some(detached),
            Asker {
                run: "cli-agent-detached".into(),
                agent: "Codex".into(),
            },
        );
        let verdict = judge
            .judge(AgentAction::RunCommand {
                command: "cargo test".into(),
                working_dir: Some("/w/synthetic".into()),
            })
            .await;
        assert!(
            verdict.is_allowed(),
            "detached judge should allow: {verdict:?}"
        );
    }

    /// Cancelling the run's token immediately aborts an in-flight approval
    /// wait and decrements the `in_flight` counter back to zero.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cancelling_daemon_judge_aborts_pending_approval_and_tracks_in_flight() {
        let (arrived_tx, arrived_rx) = tokio::sync::oneshot::channel::<()>();
        let arrived_tx = std::sync::Mutex::new(Some(arrived_tx));
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let release_rx = std::sync::Mutex::new(release_rx);
        let (nested, _asked) = aidaemon_core::testing::nested_calls(move |_call| {
            if let Some(tx) = arrived_tx.lock().unwrap().take() {
                let _ = tx.send(());
            }
            let _ = release_rx
                .lock()
                .unwrap()
                .recv_timeout(std::time::Duration::from_secs(5));
            Verdict::Allow
        });
        let cancel = tokio_util::sync::CancellationToken::new();
        let in_flight = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let judge = DaemonJudge::new(nested).with_controls(cancel.clone(), in_flight.clone());

        let judge_task = tokio::spawn(async move {
            judge
                .judge(AgentAction::RunCommand {
                    command: "cargo test".into(),
                    working_dir: None,
                })
                .await
        });

        // Wait until the nested call arrives (so the judge is actively waiting).
        tokio::time::timeout(std::time::Duration::from_secs(2), arrived_rx)
            .await
            .expect("nested call should arrive")
            .expect("arrived sender open");
        assert_eq!(
            in_flight.load(std::sync::atomic::Ordering::Acquire),
            1,
            "in_flight should be 1 while waiting for owner approval"
        );

        // Cancel the run's token without ever answering the approval request.
        cancel.cancel();
        let verdict = tokio::time::timeout(std::time::Duration::from_secs(2), judge_task)
            .await
            .expect("cancelled judge should abort promptly")
            .unwrap();
        let _ = release_tx.send(());
        assert!(
            matches!(verdict, Verdict::Deny { ref reason } if reason.contains("stopped")),
            "cancelled judge should deny as stopped: {verdict:?}"
        );
        assert_eq!(
            in_flight.load(std::sync::atomic::Ordering::Acquire),
            0,
            "in_flight should return to 0 after abort"
        );
    }
}

#[cfg(test)]
mod usage_tests {
    use super::*;
    use aidaemon_coding_agents::UsageWindow;

    fn window(group: &str, left: u8, resets_at_ms: Option<u64>) -> UsageWindow {
        UsageWindow {
            group: group.into(),
            window: "5-hour".into(),
            remaining_percent: left,
            resets_at_ms,
        }
    }

    #[test]
    fn an_agent_is_spent_only_when_every_group_has_a_spent_window() {
        // One group spent, the other with usage left: it can still work.
        assert_eq!(
            spent_until(&[
                window("Gemini", 0, Some(2_000)),
                window("Claude", 100, None)
            ]),
            None
        );
        // Every group spent: back when the first group comes back, which
        // is when its last spent window resets.
        assert_eq!(
            spent_until(&[
                window("Gemini", 0, Some(2_000_000)),
                window("Gemini", 0, Some(5_000_000)),
                window("Claude", 0, Some(3_000_000)),
            ]),
            ms_time(Some(3_000_000))
        );
        // A spent window that does not say when it resets is not guessed.
        assert_eq!(spent_until(&[window("", 0, None)]), None);
        assert_eq!(spent_until(&[]), None);
    }
}

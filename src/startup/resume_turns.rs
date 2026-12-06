//! Turns a process stop cut off are finished after the restart.
//!
//! A chat turn the daemon was answering when it stopped (a deploy, a crash,
//! a restart) never replied: the owner saw "Thinking…" and then nothing.
//! At boot each such turn gets one internal continuation in its chat, a
//! turn of that chat with the same delivery as every background
//! continuation (chats are continued side by side). Its
//! message says, from the run's own record, which calls were running and
//! may or may not have taken effect; the turn start settles the old run
//! without running any of them again (`recovery::settle`).
//!
//! Which turns: top-level runs that never ended and were last checkpointed
//! after the previous boot, each still its session's latest run, in a chat
//! the hub can reach. A turn this pass continued that was cut off again is
//! not continued a second time (a turn that crashes the daemon would loop):
//! the chat is told instead.
//!
//! Background sub-agents the stop cut off are started again once, through
//! their chat (whose history holds the launch), told to pick up from what
//! the stopped run left. A job whose run was in the middle of a call that
//! reaches outside the machine (sending, publishing, deploying) or whose
//! effects are unknown is not started again: repeating it could do that
//! twice, so the chat is only told. A job started again that is cut off
//! again is not started a third time.
//!
//! A background run that ended just before the stop, whose chat's answer
//! was still owed (`aidaemon_runtime::owed_reports`), has that answer
//! given now, once.
//!
//! Coding agents left running in the background (`cli_agent`) are on the
//! same record. One that was still waiting for a free slot never ran, so
//! it is started again once through its chat. One whose process had
//! started is first looked for by the tag its processes carry: a stop the
//! daemon did not see coming (a `SIGKILL`, a crash) can leave the agent
//! working on its own, and what still carries the tag is stopped
//! (`stop_tagged_orphan`). If any of it survives, or the system cannot
//! tell, the agent is never started again (two agents in one folder would
//! race) and its chat is told. Otherwise an agent that kept a session it
//! can resume, and was not in the middle of a step that reaches outside
//! the machine (or one whose kind is unknown), goes on from that session
//! once through its chat (`continue_run`); a resumed agent cut off again
//! is not resumed a second time, unless the stop was one the daemon was
//! asked for (a deploy's or the owner's restart: [`mark_stopped_on_request`])
//! and the agent has not yet been resumed [`RESUMES_AFTER_REQUESTED_STOPS`]
//! boots in a row (an agent whose own work restarts the daemon would
//! otherwise loop). Any other is not started again: whatever
//! it changed before the stop is unknown, so its chat is told. Its
//! invocation is closed either way.

use std::collections::HashSet;
use std::sync::{Arc, Weak};

use crate::channels::SessionMap;
use aidaemon_channels::ports::OutboundRouter;
use aidaemon_runtime::engine::recovery;
use aidaemon_runtime::spawn::{ChildAgentRuntime, RunsAnswer};
use aidaemon_store_sqlite::SqliteStore;
use serde::{Deserialize, Serialize};
use tracing::{info, warn};

/// The previous boot's mark and the chats it continued.
const BOOT_KEY: &str = "runtime.resume_cut_off_turns";

#[derive(Default, Serialize, Deserialize)]
struct BootRecord {
    /// The run store's clock when that boot started.
    boot_at: String,
    /// Chats that boot continued; cut off again, they are not continued.
    continued: Vec<String>,
    /// Chats whose background job that boot started again (a record an
    /// older daemon wrote, by chat alone).
    #[serde(default)]
    restarted_jobs: Vec<String>,
    /// The background jobs that boot started again, by chat and mission:
    /// one started again runs under a new id, so its chat and mission are
    /// what the next boot knows it by (another job of the chat is not held
    /// back by it).
    #[serde(default)]
    restarted_job_missions: Vec<(String, String)>,
    /// The coding agents that boot started again, by chat and label: one
    /// started again runs under a new id, so its chat and label are what
    /// the next boot knows it by.
    #[serde(default)]
    restarted_agents: Vec<(String, String)>,
    /// The coding agents that boot resumed from their saved session, by
    /// chat and thread (the first run of the agent's thread): a resumed
    /// run continues that thread under a new id. One entry per boot in a
    /// row that resumed it, so its count is how many times running.
    #[serde(default)]
    resumed_agents: Vec<(String, String)>,
    /// That boot's process stopped because it was asked to (a shutdown
    /// signal: a deploy, a service restart, the owner), not by a crash or a
    /// kill: what it cut off did not stop it.
    #[serde(default)]
    stopped_on_request: bool,
}

/// How many boots in a row a coding agent cut off by stops the daemon was
/// asked for is resumed; after a crash, once.
const RESUMES_AFTER_REQUESTED_STOPS: usize = 3;

/// This process is stopping because it was asked to (a shutdown signal):
/// the next boot may resume what it cuts off again ([`BootRecord`]).
pub async fn mark_stopped_on_request(state: &dyn crate::traits::StateStore) {
    update_record(state, |record| record.stopped_on_request = true).await;
}

/// The previous boot's mark, the chats it continued and the chats whose
/// background jobs (and the coding agents) it started again.
pub struct PreviousBoot {
    since: String,
    continued: Vec<String>,
    /// By chat and mission; an empty mission (an older record) is any job
    /// of the chat.
    restarted_jobs: Vec<(String, String)>,
    restarted_agents: Vec<(String, String)>,
    resumed_agents: Vec<(String, String)>,
    stopped_on_request: bool,
}

/// Stops what is left of a coding agent's run from before the stop
/// ([`aidaemon_runtime::tools::cli_agent::stop_tagged_orphan`]); a seam so
/// the boot's decisions can be tested without real processes.
#[async_trait::async_trait]
pub trait OrphanGuard: Send + Sync {
    async fn stop(
        &self,
        run_tag: String,
        started_at: Option<String>,
    ) -> aidaemon_runtime::tools::cli_agent::OrphanCleanup;
}

/// The real system's processes.
pub struct SystemOrphanGuard;

#[async_trait::async_trait]
impl OrphanGuard for SystemOrphanGuard {
    async fn stop(
        &self,
        run_tag: String,
        started_at: Option<String>,
    ) -> aidaemon_runtime::tools::cli_agent::OrphanCleanup {
        aidaemon_runtime::tools::cli_agent::stop_tagged_orphan(run_tag, started_at.as_deref()).await
    }
}

pub struct ResumeDeps {
    pub store: SqliteStore,
    pub state: Arc<dyn crate::traits::StateStore>,
    pub event_store: Arc<crate::events::EventStore>,
    pub sessions: SessionMap,
    pub hub: Weak<dyn OutboundRouter>,
    pub agent: Arc<dyn ChildAgentRuntime>,
    /// The background sub-agents the last stop cut off, as recorded at
    /// their launch (taken from the store at boot).
    pub interrupted_jobs: Vec<crate::traits::BackgroundSpawn>,
    /// The agent's tools, whose declared effects say whether a call the
    /// stop cut off is safe to repeat.
    pub tools: Vec<Arc<dyn aidaemon_tools::OutcomeTool>>,
    /// Whether a model is connected. With none, a chat whose conversation
    /// needs AIDaemon's model is told so once instead of being continued.
    pub model_connected: bool,
    /// Finds and stops a cut-off coding agent's processes left running.
    pub orphans: Arc<dyn OrphanGuard>,
}

/// Reads the previous boot's record and writes this boot's mark. Called
/// before anything this boot can checkpoint a run, so the next boot's list
/// holds only runs this process started or touched.
pub async fn mark_boot(
    store: &SqliteStore,
    state: &dyn crate::traits::StateStore,
) -> Option<PreviousBoot> {
    let previous = match state.get_setting(BOOT_KEY).await {
        Ok(Some(raw)) => serde_json::from_str::<BootRecord>(&raw).ok(),
        Ok(None) => None,
        Err(error) => {
            warn!(%error, "Could not read the previous boot's mark; no cut-off turn is resumed");
            None
        }
    };
    let boot_at = match store.clock().await {
        Ok(now) => now,
        Err(error) => {
            warn!(%error, "Could not read the run store's clock; no cut-off turn is resumed");
            return None;
        }
    };
    write_record(
        state,
        &BootRecord {
            boot_at,
            ..BootRecord::default()
        },
    )
    .await;
    previous.map(|record| PreviousBoot {
        since: record.boot_at,
        continued: record.continued,
        restarted_jobs: record
            .restarted_job_missions
            .into_iter()
            .chain(
                record
                    .restarted_jobs
                    .into_iter()
                    .map(|chat| (chat, String::new())),
            )
            .collect(),
        restarted_agents: record.restarted_agents,
        resumed_agents: record.resumed_agents,
        stopped_on_request: record.stopped_on_request,
    })
}

/// Read-modify-write of this boot's record, one at a time.
async fn update_record(
    state: &dyn crate::traits::StateStore,
    change: impl FnOnce(&mut BootRecord),
) {
    static RECORD: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
    let _held = RECORD.lock().await;
    let Ok(Some(raw)) = state.get_setting(BOOT_KEY).await else {
        return;
    };
    let Ok(mut record) = serde_json::from_str::<BootRecord>(&raw) else {
        return;
    };
    change(&mut record);
    write_record(state, &record).await;
}

async fn write_record(state: &dyn crate::traits::StateStore, record: &BootRecord) {
    let Ok(raw) = serde_json::to_string(record) else {
        return;
    };
    if let Err(error) = state.set_setting(BOOT_KEY, &raw).await {
        warn!(%error, "Could not record this boot's mark");
    }
}

/// Continues each chat turn the last stop cut off (see the module docs).
///
/// Returns the continuations' tasks with their chats, each of which ends
/// by clearing its chat from this boot's record. Dropping them leaves them running (the
/// daemon does); awaiting them is how a caller knows the record is settled.
pub async fn resume_cut_off_turns(
    mut deps: ResumeDeps,
    previous: Option<PreviousBoot>,
) -> Vec<(String, tokio::task::JoinHandle<()>)> {
    let jobs = std::mem::take(&mut deps.interrupted_jobs);
    let Some(PreviousBoot {
        since,
        continued: continued_last_boot,
        restarted_jobs,
        restarted_agents,
        resumed_agents,
        stopped_on_request,
    }) = previous
    else {
        let mut notices = Notices::default();
        for job in &jobs {
            notices.add(job, JobFate::Lost);
        }
        notices.send(&deps).await;
        return Vec::new();
    };
    let (agent_jobs, jobs): (Vec<_>, Vec<_>) = jobs
        .into_iter()
        .partition(|job| aidaemon_runtime::tools::cli_agent::is_cli_agent_run(&job.id));
    // What became of each job, told once per chat after every job is
    // planned (one restart, one notice).
    let mut notices = Notices::default();
    let JobPlan {
        notes: mut job_notes,
        restarted: restarted_job_missions,
    } = plan_jobs(&deps, jobs, &since, &restarted_jobs, &mut notices).await;
    // The chats whose sub-agent jobs this boot starts again (a coding
    // agent's restart is recorded on its own).
    let restarted_job_chats: Vec<String> = job_notes.keys().cloned().collect();
    let AgentPlan {
        notes: agent_notes,
        restarted: agents_restarted,
        resumed: agents_resumed,
    } = plan_agent_jobs(
        &deps,
        agent_jobs,
        &restarted_agents,
        &resumed_agents,
        stopped_on_request,
        &mut notices,
    )
    .await;
    notices.send(&deps).await;
    for (chat, note) in agent_notes {
        job_notes
            .entry(chat)
            .and_modify(|existing| {
                existing.push_str("\n\n");
                existing.push_str(&note);
            })
            .or_insert(note);
    }
    let runs = match deps.store.unfinished_runs_since(&since).await {
        Ok(runs) => runs,
        Err(error) => {
            warn!(%error, "Could not list the turns the last stop cut off");
            return Vec::new();
        }
    };
    let continued_last_boot: HashSet<String> = continued_last_boot.into_iter().collect();
    let Some(hub) = deps.hub.upgrade() else {
        return Vec::new();
    };
    if !restarted_job_chats.is_empty() || !agents_restarted.is_empty() || !agents_resumed.is_empty()
    {
        update_record(&*deps.state, |record| {
            record.restarted_jobs = Vec::new();
            record.restarted_job_missions = restarted_job_missions;
            record.restarted_agents = agents_restarted;
            record.resumed_agents = agents_resumed;
        })
        .await;
    }
    let mut to_continue = Vec::new();
    for run in runs {
        let chat = run.session_id.clone();
        // Only chats the hub can answer in: a background or goal session has
        // its own recovery.
        if !deps.sessions.read().await.contains_key(&chat) {
            continue;
        }
        if continued_last_boot.contains(&chat) {
            info!(session_id = %chat, "A continued turn was cut off again; telling the chat");
            let note = "\u{26a0}\u{fe0f} The daemon restarted again while I was finishing your \
                        last request, so I stopped retrying it. Send it again, or say continue, \
                        to pick it up.";
            if let Err(error) = hub.send_text(&chat, note).await {
                warn!(session_id = %chat, %error, "Could not tell the chat its turn was cut off");
            }
            continue;
        }
        to_continue.push(run);
    }
    // A chat with both a cut-off turn and jobs to start again gets one
    // continuation, the jobs' note after the turn's.
    // (chat, the turn's task, the follow-up, capped by its device)
    let mut continuations: Vec<(String, Option<String>, String, bool)> = Vec::new();
    for run in &to_continue {
        let mut followup = recovery::resume_note(run);
        if let Some(note) = job_notes.remove(&run.session_id) {
            followup.push_str("\n\n");
            followup.push_str(&note);
        }
        let parent_task_id = deps
            .event_store
            .get_active_task(&run.session_id)
            .await
            .ok()
            .flatten()
            .and_then(|event| event.task_id);
        info!(session_id = %run.session_id, run_id = %run.run_id, "Continuing a turn the last stop cut off");
        let capped =
            aidaemon_runtime::device_cap::capped_session(&*deps.state, &run.session_id).await;
        continuations.push((run.session_id.clone(), parent_task_id, followup, capped));
    }
    for (chat, note) in job_notes {
        info!(session_id = %chat, "Starting again a background job the last stop cut off");
        let capped = aidaemon_runtime::device_cap::capped_session(&*deps.state, &chat).await;
        continuations.push((chat, None, note, capped));
    }
    // Background runs' answers the stop came between their end and their
    // answer: given now, once (taking them clears them, so one that takes
    // the daemon down is not given again).
    for owed in aidaemon_runtime::owed_reports::take_all(&*deps.state).await {
        if !deps.sessions.read().await.contains_key(&owed.chat) {
            continue;
        }
        info!(session_id = %owed.chat, run = %owed.run, "Giving a background run's answer the last stop cut off");
        match continuations
            .iter_mut()
            .find(|(chat, _, _, _)| *chat == owed.chat)
        {
            Some((_, _, followup, capped)) => {
                followup.push_str("\n\n");
                followup.push_str(&owed.followup);
                *capped |= owed.capped;
            }
            None => {
                continuations.push((owed.chat, owed.parent_task_id, owed.followup, owed.capped))
            }
        }
    }
    if !deps.model_connected {
        // No model: a continuation that needs one would fail at once. Its
        // chat is told once and its cut-off run ends with that outcome, so
        // no later boot finds it again.
        let mut kept = Vec::with_capacity(continuations.len());
        for continuation in continuations {
            let chat = &continuation.0;
            if aidaemon_runtime::session_model::needs_model(&*deps.state, chat).await {
                info!(session_id = %chat, "Not continuing a cut-off turn: no model is connected");
                if let Err(error) = hub
                    .send_text(chat, aidaemon_runtime::session_model::NO_MODEL_CHAT_LINE)
                    .await
                {
                    warn!(session_id = %chat, %error, "Could not tell the chat no model is connected");
                }
            } else {
                kept.push(continuation);
            }
        }
        continuations = kept;
        let (kept, dropped): (Vec<_>, Vec<_>) = to_continue.into_iter().partition(|run| {
            continuations
                .iter()
                .any(|(chat, _, _, _)| *chat == run.session_id)
        });
        to_continue = kept;
        for run in dropped {
            let ended = aidaemon_core::Event::Finished {
                status: aidaemon_core::RunStatus::ProviderFailed {
                    error: aidaemon_core::ProviderError::NotConfigured.to_string(),
                },
                usage: Default::default(),
                turns: 0,
                elapsed_ms: 0,
            };
            if let Err(error) = deps.store.append(run.run_id, &ended).await {
                warn!(run_id = %run.run_id, %error, "Could not end a cut-off run with no model");
            }
        }
    }
    if continuations.is_empty() {
        return Vec::new();
    }
    // Recorded before the turns run: if one takes the daemon down, the next
    // boot does not run it again.
    update_record(&*deps.state, |record| {
        record.continued = to_continue
            .iter()
            .map(|run| run.session_id.clone())
            .collect();
    })
    .await;
    let mut tasks = Vec::with_capacity(continuations.len());
    for (chat, parent_task_id, followup, capped) in continuations {
        let agent = deps.agent.clone();
        let hub = Arc::downgrade(&hub);
        let state = deps.state.clone();
        let label = chat.clone();
        // Chats are continued side by side, each on its own task.
        let task = tokio::spawn(async move {
            let answered = agent
                .answer_after_runs(RunsAnswer {
                    hub: Some(hub),
                    chat: chat.clone(),
                    parent_task_id,
                    followup,
                    clock: None,
                    capped,
                })
                .await;
            // The continuation ended on its own: a later cut-off in this
            // chat is a new turn's, and is continued again.
            update_record(&*state, |record| {
                record.continued.retain(|continued| continued != &chat);
            })
            .await;
            match answered {
                Ok(true) => info!(session_id = %chat, "Answered a turn the last stop cut off"),
                Ok(false) => warn!(session_id = %chat, "The continued turn gave no reply"),
                Err(error) => warn!(session_id = %chat, %error, "Continuing a cut-off turn failed"),
            }
        });
        tasks.push((label, task));
    }
    tasks
}

/// What happens to a background job the last stop cut off.
enum JobFate {
    /// Started again through its chat.
    Restarted,
    /// Not started again: its run was in the middle of these calls, which
    /// reach outside the machine or whose effects are unknown.
    RiskyToRepeat(Vec<String>),
    /// Started again last boot and cut off again.
    CutOffAgain,
    /// Its chat cannot be reached, or the boot has nothing to compare with.
    Lost,
    /// A coding agent that was waiting for a free slot: it never ran, and
    /// is started again through its chat.
    AgentNeverStarted,
    /// A coding agent whose process had started: not started again.
    AgentStopped,
    /// A coding agent started again last boot that again never got a slot
    /// before the restart: not started a third time.
    AgentNeverStartedAgain,
    /// A coding agent whose process had started, nothing of it is left
    /// running, and it kept a session it can resume: it goes on from that
    /// session through its chat.
    AgentResumed,
    /// A coding agent resumed last boot that was cut off again: not
    /// resumed a second time.
    AgentResumedAgain,
    /// A coding agent whose processes outlived the stop and could not be
    /// stopped: not started again, so two never work in one folder.
    AgentStillRunning(aidaemon_runtime::tools::cli_agent::LeftRunning),
    /// A coding agent whose processes could not be looked for (the scan
    /// failed, or the system cannot read them): not started again.
    AgentUnverified(String),
}

/// What the boot tells each chat about its cut-off jobs: one notice per
/// chat, however many of its jobs the restart cut off.
#[derive(Default)]
struct Notices {
    /// Per chat in the order first told: each job's line, and whether
    /// every one of them goes on (an update, not a stalled job).
    chats: Vec<ChatNotice>,
}

/// One chat's cut-off jobs: each job's name with what became of it, and
/// whether every one of them goes on.
struct ChatNotice {
    chat: String,
    jobs: Vec<(String, JobNotice)>,
    all_go_on: bool,
}

impl Notices {
    /// Note what became of `job`.
    fn add(&mut self, job: &crate::traits::BackgroundSpawn, fate: JobFate) {
        // An update for a job that goes on, a paused job for one the owner
        // has to pick up: never "Run failed".
        let goes_on = matches!(
            fate,
            JobFate::Restarted | JobFate::AgentNeverStarted | JobFate::AgentResumed
        );
        let line = (job.mission.trim().to_string(), job_notice(job, &fate));
        match self
            .chats
            .iter_mut()
            .find(|told| told.chat == job.session_id)
        {
            Some(told) => {
                told.jobs.push(line);
                told.all_go_on &= goes_on;
            }
            None => self.chats.push(ChatNotice {
                chat: job.session_id.clone(),
                jobs: vec![line],
                all_go_on: goes_on,
            }),
        }
    }

    /// Tell each chat, through the notification queue (held through quiet
    /// hours unless the owner was just there): one job as its own notice,
    /// several as one list.
    async fn send(self, deps: &ResumeDeps) {
        let queue = deps.state.clone() as Arc<dyn aidaemon_runtime::helper_run::HelperResultStore>;
        for ChatNotice {
            chat,
            jobs: lines,
            all_go_on,
        } in self.chats
        {
            let message = match lines.as_slice() {
                [(_, one)] => format!("\u{26a0}\u{fe0f} {}\n\n{}", one.what, one.now),
                _ => format!(
                    "\u{26a0}\u{fe0f} A restart cut off {} jobs in this conversation:\n\n{}",
                    lines.len(),
                    lines
                        .iter()
                        .map(|(mission, notice)| format!("- {mission}: {}", notice.now))
                        .collect::<Vec<_>>()
                        .join("\n")
                ),
            };
            let kind = if all_go_on { "progress" } else { "stalled" };
            aidaemon_runtime::helper_run::delivery::enqueue_background_notification(
                Some(&queue),
                "global",
                &chat,
                kind,
                &message,
                "interrupted background sub-agent notifier",
                true,
            )
            .await;
        }
    }
}

/// What became of one cut-off job: what happened to it (naming it) and
/// what happens now. A chat with one such job reads both; a list of several
/// names each job with what happens now.
struct JobNotice {
    what: String,
    now: String,
}

fn job_notice(job: &crate::traits::BackgroundSpawn, fate: &JobFate) -> JobNotice {
    let mission = job.mission.trim();
    let notice = |what: String, now: &str| JobNotice {
        what,
        now: now.to_string(),
    };
    match fate {
        JobFate::Restarted => notice(
            format!("A restart stopped this background job before it finished: {mission}"),
            "It is picked up again in this conversation, from where it stopped.",
        ),
        JobFate::RiskyToRepeat(calls) => notice(
            format!(
                "A restart stopped this background job while it was running {}: {mission}",
                calls.join(", ")
            ),
            "That step may have gone through, so I did not start the job again. Check what \
             it did, then say continue to pick it up.",
        ),
        JobFate::CutOffAgain => notice(
            format!(
                "The daemon restarted again while this background job was running after its \
                 restart, so I stopped restarting it: {mission}"
            ),
            "Say continue to pick it up.",
        ),
        JobFate::Lost => notice(
            format!("A restart stopped this background job before it finished: {mission}"),
            "It may have done part of the work. Check before running it again.",
        ),
        JobFate::AgentNeverStarted => notice(
            format!(
                "A restart dropped this coding agent while it was waiting for a free slot: \
                 {mission}"
            ),
            "Nothing of it had run, so it is picked up again in this conversation.",
        ),
        JobFate::AgentNeverStartedAgain => notice(
            format!(
                "The daemon restarted again before this coding agent, started again after the \
                 last restart, got a free slot: {mission}"
            ),
            "Nothing of it ran. I stopped starting it again; say continue to start it.",
        ),
        JobFate::AgentStopped => notice(
            format!("A restart stopped this coding agent while it was working: {mission}"),
            "It may have changed files before it stopped, so I did not start it again. Check \
             what it did, then say continue to pick it up.",
        ),
        JobFate::AgentResumed => notice(
            format!("A restart interrupted this coding agent while it was working: {mission}"),
            "It saved its session, so it is resuming from where it left off.",
        ),
        JobFate::AgentResumedAgain => notice(
            format!(
                "The daemon restarted again while this coding agent, resumed after the last \
                 restart, was working: {mission}"
            ),
            "I stopped resuming it. Check what it did, then say continue to pick it up.",
        ),
        JobFate::AgentStillRunning(left) => {
            let processes: Vec<String> = left
                .processes
                .iter()
                .take(5)
                .map(|process| format!("pid {} ({})", process.pid, shorten(&process.command)))
                .collect();
            let more = left.total.saturating_sub(processes.len());
            let more = if more > 0 {
                format!(" and {more} more")
            } else {
                String::new()
            };
            JobNotice {
                what: format!(
                    "The daemon restarted while this coding agent was working, and its \
                     processes are still running: {mission}"
                ),
                now: format!(
                    "Still running: {}{more}. They did not stop when asked, so I did not start \
                     it again: two copies would work in the same folder. Let them finish or \
                     stop them (`kill <pid>`), then say continue to pick it up.",
                    processes.join(", ")
                ),
            }
        }
        JobFate::AgentUnverified(why) => JobNotice {
            what: format!("A restart stopped this coding agent while it was working: {mission}"),
            now: format!(
                "I could not check whether its processes are still running ({why}), so I did \
                 not start it again. Check that it stopped and what it did, then say continue \
                 to pick it up."
            ),
        },
    }
}

/// The calls a cut-off run was in the middle of that are not safe to run
/// twice: a call whose declared effects reach a host outside this machine,
/// or a call whose tool declares nothing about what it does.
fn risky_in_flight_calls(
    run: &aidaemon_core::RunState,
    tools: &[Arc<dyn aidaemon_tools::OutcomeTool>],
) -> Vec<String> {
    let Some(in_flight) = &run.in_flight else {
        return Vec::new();
    };
    in_flight
        .calls
        .iter()
        .filter(|call| in_flight.started.contains(&call.id) && !in_flight.done.contains(&call.id))
        .filter(|call| {
            let Some(tool) = tools.iter().find(|tool| tool.name() == call.name) else {
                return true;
            };
            let effects = tool.call_effects(&call.arguments.to_string());
            let undeclared = effects.keys.is_empty() && !effects.complete;
            undeclared
                || effects.keys.iter().any(|key| {
                    key.class == aidaemon_core::EffectClass::Egress && !loopback_target(&key.target)
                })
        })
        .map(|call| format!("`{}`", call.name))
        .collect()
}

/// Whether an egress target (`host:port`, a bare host or a URL host) names
/// this machine.
fn loopback_target(target: &str) -> bool {
    // Machine format: `host:port`, `[v6]:port` or a bare host.
    let host = target
        .strip_prefix('[')
        .and_then(|rest| rest.split_once(']').map(|(host, _)| host))
        .unwrap_or_else(|| target.rsplit_once(':').map_or(target, |(host, _)| host));
    host.eq_ignore_ascii_case("localhost")
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

/// Each interrupted job's fate, the chat told for each one not started
/// again; returns the note that starts the rest again, per chat.
async fn plan_jobs(
    deps: &ResumeDeps,
    mut jobs: Vec<crate::traits::BackgroundSpawn>,
    since: &str,
    restarted_last_boot: &[(String, String)],
    notices: &mut Notices,
) -> JobPlan {
    let mut plan = JobPlan::default();
    if jobs.is_empty() {
        return plan;
    }
    // The cut-off sub-agent runs, each known by the job it ran for: a job's
    // own child agent's session is built from the job's id
    // (`background_spawn_uuid`), so each job finds its run by type, never
    // by launch or checkpoint order, also when the turn that launched it was
    // cut off too.
    let mut runs_by_job: std::collections::HashMap<uuid::Uuid, aidaemon_core::RunState> =
        Default::default();
    match deps.store.cut_off_child_runs_since(since).await {
        Ok(runs) => {
            for run in runs {
                if let Some(job) =
                    aidaemon_runtime::specialists::compose::specialist_session_uuid(&run.session_id)
                {
                    runs_by_job.insert(job, run);
                }
            }
        }
        Err(error) => warn!(%error, "Could not list the background runs the last stop cut off"),
    }
    jobs.sort_by(|a, b| a.started_at.cmp(&b.started_at));
    for job in jobs {
        let run = aidaemon_runtime::spawn_tool::background_spawn_uuid(&job.id)
            .and_then(|id| runs_by_job.remove(&id));
        let risky = run
            .as_ref()
            .map(|run| risky_in_flight_calls(run, &deps.tools))
            .unwrap_or_default();
        let reachable = deps.sessions.read().await.contains_key(&job.session_id);
        let fate = if !reachable {
            JobFate::Lost
        } else if restarted_last_boot.iter().any(|(chat, mission)| {
            *chat == job.session_id && (mission.is_empty() || *mission == job.mission)
        }) {
            JobFate::CutOffAgain
        } else if !risky.is_empty() {
            JobFate::RiskyToRepeat(risky)
        } else {
            JobFate::Restarted
        };
        if matches!(fate, JobFate::Restarted) {
            let note = restart_note(&job, run.as_ref());
            plan.restarted
                .push((job.session_id.clone(), job.mission.clone()));
            plan.notes
                .entry(job.session_id.clone())
                .and_modify(|existing| {
                    existing.push_str("\n\n");
                    existing.push_str(&note);
                })
                .or_insert(note);
        }
        notices.add(&job, fate);
    }
    plan
}

/// What [`plan_jobs`] decided: the note that starts the jobs going on, per
/// chat, and those jobs by chat and mission for the next boot's
/// [`BootRecord`].
#[derive(Default)]
struct JobPlan {
    notes: std::collections::HashMap<String, String>,
    restarted: Vec<(String, String)>,
}

/// What [`plan_agent_jobs`] decided: the note that starts or resumes the
/// agents going on, per chat, and those agents for the next boot's
/// [`BootRecord`].
struct AgentPlan {
    notes: std::collections::HashMap<String, String>,
    /// Started again (they never ran), by chat and label.
    restarted: Vec<(String, String)>,
    /// Resumed from their session, by chat and thread.
    resumed: Vec<(String, String)>,
}

/// Each cut-off coding agent's fate (see the module docs), its chat told.
/// One this boot started again (or resumed) last time is not started (or
/// resumed) again: known by its chat and label (or thread), a different
/// agent in the same chat is never held back by it.
async fn plan_agent_jobs(
    deps: &ResumeDeps,
    mut jobs: Vec<crate::traits::BackgroundSpawn>,
    restarted_last_boot: &[(String, String)],
    resumed_last_boot: &[(String, String)],
    stopped_on_request: bool,
    notices: &mut Notices,
) -> AgentPlan {
    use aidaemon_runtime::tools::cli_agent::OrphanCleanup;
    let mut plan = AgentPlan {
        notes: Default::default(),
        restarted: Vec::new(),
        resumed: Vec::new(),
    };
    jobs.sort_by(|a, b| a.started_at.cmp(&b.started_at));
    for job in jobs {
        // Its process started if it logged an invocation under its run id.
        let invocation = deps.state.cli_agent_run(&job.id).await.ok().flatten();
        // What is left of it, looked for by the tag its processes carry
        // (an invocation from before tags were kept has none).
        let cleanup = match invocation.as_ref() {
            Some(invocation) => match invocation.run_tag.clone() {
                Some(tag) => {
                    let cleanup = deps.orphans.stop(tag, invocation.started_at.clone()).await;
                    match &cleanup {
                        OrphanCleanup::Clear => {}
                        OrphanCleanup::Stopped(stopped) => info!(
                            run_id = %job.id,
                            processes = stopped.total,
                            "Stopped a coding agent's processes left from before the restart"
                        ),
                        other => warn!(
                            run_id = %job.id,
                            cleanup = ?other,
                            "A coding agent's processes may still be running after the restart"
                        ),
                    }
                    Some(cleanup)
                }
                None => None,
            },
            None => None,
        };
        let survived = matches!(cleanup, Some(OrphanCleanup::StillRunning(_)));
        if let Some(invocation) = invocation
            .as_ref()
            .filter(|invocation| invocation.output_summary.is_none())
        {
            // Survivors are marked apart: a follow-up on the run waits until
            // they are gone (`cli_agent`'s `continue_run`).
            let summary = if survived {
                aidaemon_runtime::tools::cli_agent::LEFT_RUNNING_AT_RESTART
            } else {
                aidaemon_runtime::tools::cli_agent::STOPPED_BY_RESTART
            };
            if let Err(error) = deps
                .state
                .log_cli_agent_complete(invocation.invocation, None, summary, false, 0.0)
                .await
            {
                warn!(%error, run_id = %job.id, "Could not close a coding agent's invocation");
            }
        }
        let reachable = deps.sessions.read().await.contains_key(&job.session_id);
        // The first run of its thread: what a resumed run is known by.
        let thread = invocation
            .as_ref()
            .and_then(|invocation| invocation.thread.clone())
            .unwrap_or_else(|| job.id.clone());
        let restarted_before = restarted_last_boot
            .iter()
            .any(|(chat, label)| *chat == job.session_id && *label == job.mission);
        // How many boots in a row resumed it, and how many it may be.
        let resumed_before = resumed_last_boot
            .iter()
            .filter(|(chat, key)| *chat == job.session_id && *key == thread)
            .count();
        let may_resume = if stopped_on_request {
            RESUMES_AFTER_REQUESTED_STOPS
        } else {
            1
        };
        let fate = match (&invocation, cleanup) {
            (Some(_), Some(OrphanCleanup::StillRunning(left))) => JobFate::AgentStillRunning(left),
            (_, _) if !reachable => JobFate::Lost,
            (Some(_), Some(OrphanCleanup::ScanFailed(error))) => {
                JobFate::AgentUnverified(format!("the process list could not be read: {error}"))
            }
            (Some(_), Some(OrphanCleanup::UnsupportedOs)) => JobFate::AgentUnverified(
                "this system cannot show which processes are the agent's".to_string(),
            ),
            (Some(invocation), cleanup) => {
                let clear = cleanup.as_ref().is_some_and(OrphanCleanup::is_clear);
                if resumed_before >= may_resume {
                    JobFate::AgentResumedAgain
                } else if clear && !restarted_before && resumable(deps, invocation).await {
                    JobFate::AgentResumed
                } else {
                    JobFate::AgentStopped
                }
            }
            (None, _) if restarted_before => JobFate::AgentNeverStartedAgain,
            (None, _) => JobFate::AgentNeverStarted,
        };
        let note = match &fate {
            JobFate::AgentNeverStarted => {
                plan.restarted
                    .push((job.session_id.clone(), job.mission.clone()));
                Some(never_started_note(&job))
            }
            JobFate::AgentResumed => {
                // Counted on: once more than the boots in a row before.
                for _ in 0..=resumed_before {
                    plan.resumed.push((job.session_id.clone(), thread.clone()));
                }
                Some(resume_agent_note(&job))
            }
            _ => None,
        };
        if let Some(note) = note {
            plan.notes
                .entry(job.session_id.clone())
                .and_modify(|existing| {
                    existing.push_str("\n\n");
                    existing.push_str(&note);
                })
                .or_insert(note);
        }
        notices.add(&job, fate);
    }
    plan
}

/// Whether a stopped coding agent can safely go on from its saved
/// session: its agent kept one, and the record of what it did shows no
/// step that was cut off part way and reaches outside the machine.
async fn resumable(deps: &ResumeDeps, invocation: &aidaemon_tools::services::CliAgentRun) -> bool {
    if invocation.kept_session().is_none() {
        return false;
    }
    match deps.state.get_cli_agent_events(invocation.invocation).await {
        Ok(events) => unsafe_steps_in_flight(&events).is_empty(),
        // Unknown: not resumed.
        Err(error) => {
            warn!(%error, invocation = invocation.invocation, "Could not read a coding agent's events");
            false
        }
    }
}

/// The steps a cut-off coding agent was in the middle of whose effects are
/// not known to stay on this machine, by their recorded kind. Resuming its
/// session can repeat the step it was in, so only steps the record types as
/// local (reading, searching, editing a file, updating its plan) are safe:
/// a command (`run`) may push, publish or deploy, a `fetch` reaches a host,
/// and a helper (`delegate`) or a tool of no known kind (`other`) does
/// anything. Read from the typed `step` / `step_ended` / `turn_ended`
/// records the daemon writes ([`aidaemon_coding_agents::AgentEvent`]).
fn unsafe_steps_in_flight(events: &[aidaemon_tools::services::CliAgentEvent]) -> Vec<String> {
    const LOCAL_KINDS: [&str; 4] = ["read", "search", "edit", "plan"];
    let mut open: Vec<(serde_json::Value, String)> = Vec::new();
    for event in events {
        let Ok(data) = serde_json::from_str::<serde_json::Value>(&event.data) else {
            continue;
        };
        match event.kind.as_str() {
            "step" => {
                let id = data.get("id").cloned().unwrap_or(serde_json::Value::Null);
                let kind = data
                    .pointer("/tool/kind")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("other")
                    .to_string();
                open.retain(|(open_id, _)| *open_id != id || id.is_null());
                open.push((id, kind));
            }
            "step_ended" => {
                let id = data.get("id").cloned().unwrap_or(serde_json::Value::Null);
                open.retain(|(open_id, _)| *open_id != id);
            }
            // Its turn ended: nothing of it was still in flight.
            "turn_ended" => open.clear(),
            _ => {}
        }
    }
    open.into_iter()
        .map(|(_, kind)| kind)
        .filter(|kind| !LOCAL_KINDS.contains(&kind.as_str()))
        .collect()
}

/// The internal message that starts a coding agent that never ran again.
fn never_started_note(job: &crate::traits::BackgroundSpawn) -> String {
    // Its launch is found by the task id its result gave, never by its
    // label alone: several launches in one chat can share one.
    let launch = match aidaemon_runtime::tools::cli_agent::cli_agent_task_id(&job.id) {
        Some(task_id) => format!(
            "Its launch is the `cli_agent` call above whose result said it was queued \
             with task_id={task_id}: repeat that call once with exactly the same \
             arguments (agent, prompt, working_dir, paths)."
        ),
        None => "Start it again once, the same way as its launch above.".to_string(),
    };
    format!(
        "The daemon restarted while a coding agent you started in this conversation \
         with `cli_agent` was waiting for a free slot, so it never ran: \"{}\". \
         {launch} The owner was already told it is being started again; reply only if \
         something needs their attention.",
        job.mission.trim()
    )
}

/// The internal message that resumes a stopped coding agent's session.
fn resume_agent_note(job: &crate::traits::BackgroundSpawn) -> String {
    let task = aidaemon_runtime::tools::cli_agent::cli_agent_task_id(&job.id)
        .map(|task_id| format!(" (task_id={task_id})"))
        .unwrap_or_default();
    format!(
        "The daemon restarted while a coding agent you started in this conversation with \
         `cli_agent` was working, and the restart stopped it: \"{mission}\"{task}. Its agent \
         saved its session, so resume it once: call `cli_agent` with action=\"run\", the same \
         agent and working_dir as its launch above, and continue_run=\"{run}\". Tell it in the \
         prompt that a daemon restart stopped it part way: it must first check what it already \
         changed (files, commits, installs) and continue from there instead of redoing it. \
         Programs it left going (servers, watchers) stopped with the restart. The owner was \
         already told it is resuming; reply only if something needs their attention.",
        mission = job.mission.trim(),
        run = job.id,
    )
}

/// A command line cut for the owner's notice.
fn shorten(command: &str) -> String {
    const MAX: usize = 60;
    let command = command.trim();
    if command.chars().count() <= MAX {
        return command.to_string();
    }
    let mut cut: String = command.chars().take(MAX).collect();
    cut.push('…');
    cut
}

/// The internal message that starts a cut-off background job again in its
/// chat.
fn restart_note(
    job: &crate::traits::BackgroundSpawn,
    run: Option<&aidaemon_core::RunState>,
) -> String {
    let mut note = format!(
        "The daemon restarted while a background job you started in this conversation was \
         still running, and the restart stopped it: \"{}\". Start it again once, the same \
         way as its launch above, and add to its task that an earlier run was stopped by a \
         restart: it must first check what that run already did (files, installs, settings) \
         and continue from there instead of redoing it. Programs that run left going \
         (servers, tunnels, watchers) stopped with the restart and need starting again. \
         The owner was already told the job is being started again; reply only if \
         something needs their attention.",
        job.mission.trim()
    );
    if let Some(in_flight) = run.and_then(|run| run.in_flight.as_ref()) {
        let running: Vec<String> = in_flight
            .calls
            .iter()
            .filter(|call| {
                in_flight.started.contains(&call.id) && !in_flight.done.contains(&call.id)
            })
            .map(|call| format!("`{}`", call.name))
            .collect();
        if !running.is_empty() {
            note.push_str(&format!(
                " It was running {} when it stopped; that step may or may not have finished.",
                running.join(", ")
            ));
        }
    }
    note
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::events::EventStore;
    use crate::events::EventStoreForTests as _;
    use crate::state::SqliteStateStore;
    use crate::traits::store_prelude::*;
    use aidaemon_runtime::spawn::{ChildAgentRequest, ChildAgentRun};
    use aidaemon_tools::semantics::AgentRole;
    use async_trait::async_trait;
    use std::collections::HashMap;
    use std::sync::Mutex as StdMutex;

    #[derive(Default)]
    struct Answers(
        StdMutex<Vec<RunsAnswer>>,
        Arc<aidaemon_runtime::run_state::RunStates>,
    );

    #[async_trait]
    impl ChildAgentRuntime for Answers {
        fn depth(&self) -> usize {
            0
        }
        fn max_depth(&self) -> usize {
            3
        }
        fn role(&self) -> AgentRole {
            AgentRole::Orchestrator
        }
        fn specialist_descriptions(&self) -> Vec<(String, String)> {
            Vec::new()
        }
        async fn run_child(&self, _request: ChildAgentRequest) -> anyhow::Result<ChildAgentRun> {
            anyhow::bail!("not used")
        }
        async fn validate_executor_task_for_spawn(
            &self,
            _task_id: &str,
            _expected_goal_id: Option<&str>,
        ) -> anyhow::Result<()> {
            Ok(())
        }
        async fn salvage_executor_task_outcome(
            &self,
            _task_id: &str,
            _timeout_secs: u64,
        ) -> Option<aidaemon_runtime::spawn::SalvagedTaskOutcome> {
            None
        }
        fn helper_runs(&self) -> Arc<aidaemon_runtime::run_state::RunStates> {
            self.1.clone()
        }
        async fn mark_executor_task_timeout(&self, _task_id: &str, _timeout_secs: u64) {}
    }

    #[async_trait]
    impl aidaemon_runtime::helper_run::delivery::RunResultSink for Answers {
        async fn deliver_background_child_result(
            &self,
            _router: Option<&Weak<dyn OutboundRouter>>,
            _parent_session_id: &str,
            _text: &str,
            _trust: aidaemon_core::SourceTrust,
        ) -> anyhow::Result<bool> {
            Ok(false)
        }

        async fn answer_after_runs(&self, answer: RunsAnswer) -> anyhow::Result<bool> {
            self.0.lock().unwrap().push(answer);
            Ok(true)
        }
    }

    #[derive(Default)]
    struct Sent(StdMutex<Vec<(String, String)>>);

    #[async_trait]
    impl OutboundRouter for Sent {
        async fn send_text(&self, session_id: &str, text: &str) -> anyhow::Result<()> {
            self.0
                .lock()
                .unwrap()
                .push((session_id.to_string(), text.to_string()));
            Ok(())
        }
        async fn send_text_tracked(&self, _: &str, _: &str) -> anyhow::Result<Option<String>> {
            Ok(None)
        }
        async fn edit_text(&self, _: &str, _: &str, _: &str) -> anyhow::Result<bool> {
            Ok(false)
        }
        async fn send_media(&self, _: &str, _: &crate::types::MediaMessage) -> anyhow::Result<()> {
            Ok(())
        }
        async fn send_media_strict(
            &self,
            _: &str,
            _: &crate::types::MediaMessage,
        ) -> anyhow::Result<()> {
            Ok(())
        }
        async fn request_inline_approval(
            &self,
            _: &str,
            _: &str,
            _: crate::tools::command_risk::RiskLevel,
            _: &[String],
            _: crate::tools::command_risk::PermissionMode,
        ) -> anyhow::Result<crate::types::ApprovalResponse> {
            anyhow::bail!("no approvals here")
        }
        async fn register_session_route(&self, _: &str, _: &str) -> bool {
            false
        }
        async fn unregister_session_route(&self, _: &str, _: &str) {}
    }

    async fn settings() -> Arc<SqliteStateStore> {
        let db_file = tempfile::NamedTempFile::new().unwrap();
        let path = db_file.path().to_str().unwrap().to_string();
        let embedding = Arc::new(crate::memory::embeddings::EmbeddingService::deterministic());
        let state = Arc::new(
            SqliteStateStore::for_tests(&path, 100, None, embedding)
                .await
                .unwrap(),
        );
        aidaemon_tools::testing::delete_at_exit(db_file.into_temp_path().keep().unwrap());
        state
    }

    async fn boot(
        store: &SqliteStore,
        state: &Arc<SqliteStateStore>,
        sessions: &SessionMap,
        agent: &Arc<Answers>,
        hub: &Arc<Sent>,
    ) {
        boot_with_jobs(store, state, sessions, agent, hub, Vec::new()).await;
    }

    async fn boot_with_jobs(
        store: &SqliteStore,
        state: &Arc<SqliteStateStore>,
        sessions: &SessionMap,
        agent: &Arc<Answers>,
        hub: &Arc<Sent>,
        interrupted_jobs: Vec<crate::traits::BackgroundSpawn>,
    ) {
        boot_as(store, state, sessions, agent, hub, interrupted_jobs, true).await;
    }

    async fn boot_as(
        store: &SqliteStore,
        state: &Arc<SqliteStateStore>,
        sessions: &SessionMap,
        agent: &Arc<Answers>,
        hub: &Arc<Sent>,
        interrupted_jobs: Vec<crate::traits::BackgroundSpawn>,
        model_connected: bool,
    ) {
        boot_with_orphans(
            store,
            state,
            sessions,
            agent,
            hub,
            interrupted_jobs,
            model_connected,
            Arc::new(SystemOrphanGuard),
        )
        .await;
    }

    #[allow(clippy::too_many_arguments)]
    async fn boot_with_orphans(
        store: &SqliteStore,
        state: &Arc<SqliteStateStore>,
        sessions: &SessionMap,
        agent: &Arc<Answers>,
        hub: &Arc<Sent>,
        interrupted_jobs: Vec<crate::traits::BackgroundSpawn>,
        model_connected: bool,
        orphans: Arc<dyn OrphanGuard>,
    ) {
        let dyn_state = state.clone() as Arc<dyn crate::traits::StateStore>;
        let previous = mark_boot(store, &*dyn_state).await;
        let router: Arc<dyn OutboundRouter> = hub.clone();
        let continuations = resume_cut_off_turns(
            ResumeDeps {
                store: SqliteStore::from_pool(store_pool(store)).await.unwrap(),
                state: dyn_state,
                event_store: Arc::new(EventStore::new(state.pool()).await.unwrap()),
                sessions: sessions.clone(),
                hub: Arc::downgrade(&router),
                agent: agent.clone(),
                interrupted_jobs,
                tools: Vec::new(),
                model_connected,
                orphans,
            },
            previous,
        )
        .await;
        // The continuations run on their own tasks; each ends by clearing
        // its chat from the record, which the next boot reads. Wait for
        // them, as a process stop would, rather than for a guessed number
        // of scheduler turns: a clear landing after the test rewrites the
        // record would undo it.
        for (_, continuation) in continuations {
            continuation.await.unwrap();
        }
    }

    fn store_pool(store: &SqliteStore) -> sqlx::SqlitePool {
        store.pool().clone()
    }

    #[tokio::test]
    async fn a_cut_off_chat_turn_is_continued_once_and_then_the_chat_is_told() {
        let store = SqliteStore::open_in_memory().await.unwrap();
        let state = settings().await;
        let chat = "app:synthetic-chat-1";
        let sessions: SessionMap = Arc::new(tokio::sync::RwLock::new(HashMap::from([(
            chat.to_string(),
            "app".to_string(),
        )])));
        let agent = Arc::new(Answers::default());
        let hub = Arc::new(Sent::default());

        // First boot: nothing to compare against, nothing continued.
        boot(&store, &state, &sessions, &agent, &hub).await;
        assert!(agent.0.lock().unwrap().is_empty());

        // A turn in a chat and one in a session no chat routes to, both cut off.
        store
            .upsert_state(&aidaemon_core::RunState::new(
                "aidaemon",
                chat,
                "Draw a logo.",
            ))
            .await
            .unwrap();
        store
            .upsert_state(&aidaemon_core::RunState::new(
                "aidaemon",
                "background:synthetic",
                "Helper work.",
            ))
            .await
            .unwrap();
        boot(&store, &state, &sessions, &agent, &hub).await;
        {
            let answers = agent.0.lock().unwrap();
            assert_eq!(answers.len(), 1, "only the chat is continued");
            assert_eq!(answers[0].chat, chat);
            assert!(answers[0].followup.contains("reply it is still owed"));
        }

        // The continuation was cut off before it ended: the next boot does
        // not run it again, and the chat hears why.
        let mut record: BootRecord =
            serde_json::from_str(&state.get_setting(BOOT_KEY).await.unwrap().unwrap()).unwrap();
        record.continued = vec![chat.to_string()];
        write_record(&*state, &record).await;
        store
            .upsert_state(&aidaemon_core::RunState::new(
                "aidaemon",
                chat,
                "continuation",
            ))
            .await
            .unwrap();
        boot(&store, &state, &sessions, &agent, &hub).await;
        assert_eq!(agent.0.lock().unwrap().len(), 1, "not continued twice");
        let sent = hub.0.lock().unwrap();
        assert_eq!(sent.len(), 1);
        assert!(sent[0].1.contains("stopped retrying"), "{}", sent[0].1);
    }

    /// A turn cut off while a model existed, resumed at a boot with none:
    /// the chat is told once, the turn is not run, and the next boot finds
    /// nothing to resume. A coding-agent conversation is still continued.
    #[tokio::test]
    async fn resumed_turn_with_no_model_ends_once() {
        let store = SqliteStore::open_in_memory().await.unwrap();
        let state = settings().await;
        let chat = "app:synthetic-no-model";
        let coding = "app:synthetic-coding";
        let sessions: SessionMap = Arc::new(tokio::sync::RwLock::new(HashMap::from([
            (chat.to_string(), "app".to_string()),
            (coding.to_string(), "app".to_string()),
        ])));
        aidaemon_runtime::session_model::set(
            &*state,
            coding,
            &aidaemon_runtime::session_model::SessionModelSetting {
                agent: Some("claude".into()),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        let agent = Arc::new(Answers::default());
        let hub = Arc::new(Sent::default());
        boot_as(&store, &state, &sessions, &agent, &hub, Vec::new(), false).await;
        for session in [chat, coding] {
            store
                .upsert_state(&aidaemon_core::RunState::new(
                    "aidaemon",
                    session,
                    "Draw a logo.",
                ))
                .await
                .unwrap();
        }
        boot_as(&store, &state, &sessions, &agent, &hub, Vec::new(), false).await;
        {
            let answers = agent.0.lock().unwrap();
            assert_eq!(answers.len(), 1, "only the coding-agent chat is continued");
            assert_eq!(answers[0].chat, coding);
            let sent = hub.0.lock().unwrap();
            assert_eq!(
                *sent,
                vec![(
                    chat.to_string(),
                    aidaemon_runtime::session_model::NO_MODEL_CHAT_LINE.to_string()
                )]
            );
        }
        // The run ended with the no-model outcome: the next boot finds
        // nothing to resume there and tells nobody again.
        boot_as(&store, &state, &sessions, &agent, &hub, Vec::new(), false).await;
        assert!(agent.0.lock().unwrap().iter().all(|a| a.chat == coding));
        assert_eq!(hub.0.lock().unwrap().len(), 1);
    }

    /// Live 2026-11-23: a coding agent finished three seconds before a
    /// deploy restart, before its chat's answer kept a checkpoint, and the
    /// chat showed "Stopped." with the work done and unreported. An answer
    /// owed when the daemon stops is given at the next boot, once.
    #[tokio::test]
    async fn an_answer_owed_at_the_stop_is_given_once_at_the_next_boot() {
        let store = SqliteStore::open_in_memory().await.unwrap();
        let state = settings().await;
        let chat = "app:synthetic-owed";
        let sessions: SessionMap = Arc::new(tokio::sync::RwLock::new(HashMap::from([(
            chat.to_string(),
            "app".to_string(),
        )])));
        let agent = Arc::new(Answers::default());
        let hub = Arc::new(Sent::default());
        boot(&store, &state, &sessions, &agent, &hub).await;
        aidaemon_runtime::owed_reports::owe(
            &*state,
            aidaemon_runtime::owed_reports::OwedReport {
                run: "77873e4a".into(),
                chat: chat.into(),
                parent_task_id: Some("task-1".into()),
                followup: "[Background command completed] Command: `cli_agent codex`".into(),
                // An e-ink request's answer stays capped after the restart.
                capped: true,
            },
        )
        .await;
        boot(&store, &state, &sessions, &agent, &hub).await;
        {
            let answers = agent.0.lock().unwrap();
            assert_eq!(answers.len(), 1);
            assert_eq!(answers[0].chat, chat);
            assert_eq!(answers[0].parent_task_id.as_deref(), Some("task-1"));
            assert!(answers[0].followup.contains("cli_agent codex"));
            assert!(answers[0].capped, "a capped request's answer stays capped");
        }
        boot(&store, &state, &sessions, &agent, &hub).await;
        assert_eq!(agent.0.lock().unwrap().len(), 1, "given once");
    }

    /// The UUID a synthetic job is known by: its child's session is built
    /// from it, as the daemon builds it from the job's id.
    fn job_uuid(mission: &str) -> uuid::Uuid {
        let hash = mission
            .bytes()
            .fold(0xcbf2_9ce4_8422_2325_u128, |hash, byte| {
                (hash ^ u128::from(byte)).wrapping_mul(0x0100_0000_01b3)
            });
        uuid::Uuid::from_u128(hash)
    }

    fn job(chat: &str, mission: &str, minute: u32) -> crate::traits::BackgroundSpawn {
        crate::traits::BackgroundSpawn {
            id: format!(
                "{}{}",
                aidaemon_runtime::spawn_tool::BACKGROUND_SPAWN_PREFIX,
                job_uuid(mission)
            ),
            session_id: chat.to_string(),
            mission: mission.to_string(),
            started_at: format!("2026-11-21T05:{minute:02}:00+00:00"),
        }
    }

    /// The cut-off sub-agent run of job `mission` started from `chat` by a
    /// turn that has ended, mid `call` when `call` is given.
    async fn cut_off_child(store: &SqliteStore, chat: &str, mission: &str, call: Option<&str>) {
        cut_off_child_of(store, chat, mission, call, true).await;
    }

    /// [`cut_off_child`], its launching turn ended or (`parent_ended`
    /// false) cut off too.
    async fn cut_off_child_of(
        store: &SqliteStore,
        chat: &str,
        mission: &str,
        call: Option<&str>,
        parent_ended: bool,
    ) {
        let parent = aidaemon_core::RunState::new("aidaemon", chat, "Build the site.");
        store.upsert_state(&parent).await.unwrap();
        if parent_ended {
            store
                .append(
                    parent.run_id,
                    &aidaemon_core::Event::Finished {
                        status: aidaemon_core::RunStatus::Completed,
                        usage: Default::default(),
                        turns: 1,
                        elapsed_ms: 0,
                    },
                )
                .await
                .unwrap();
        }
        let session = aidaemon_runtime::specialists::compose::build_specialist_session_id(
            aidaemon_agents::specialist::SpecialistKind::Executor,
            job_uuid(mission),
        );
        let mut child = aidaemon_core::RunState::new("aidaemon", &session, "Build it.")
            .with_parent(parent.run_id);
        if let Some(name) = call {
            child.in_flight = Some(aidaemon_core::InFlight {
                calls: vec![aidaemon_core::ToolCall::new(
                    "call-1",
                    name,
                    serde_json::json!({}),
                )],
                started: vec!["call-1".to_string()],
                done: Vec::new(),
            });
        }
        store.upsert_state(&child).await.unwrap();
    }

    /// Each cut-off job is judged by its own run, found by type (its
    /// child's session is built from the job's id), not by order: in one
    /// chat, a job mid a publish that checkpointed last is still the one
    /// held back, the safe one is started again, and a job whose launching
    /// turn was cut off too is still read. A job started again last boot
    /// holds back only itself, not another job of its chat.
    #[tokio::test]
    async fn each_cut_off_job_is_judged_by_its_own_run() {
        let store = SqliteStore::open_in_memory().await.unwrap();
        let state = settings().await;
        let chat = "app:synthetic-chat-7";
        let sessions: SessionMap = Arc::new(tokio::sync::RwLock::new(HashMap::from([(
            chat.to_string(),
            "app".to_string(),
        )])));
        let agent = Arc::new(Answers::default());
        let hub = Arc::new(Sent::default());
        boot(&store, &state, &sessions, &agent, &hub).await;
        // The safe job checkpointed first, the publishing one (launched
        // first) last, its launching turn cut off too.
        cut_off_child(&store, chat, "Build the synthetic site", None).await;
        cut_off_child_of(
            &store,
            chat,
            "Publish the synthetic post",
            Some("synthetic_publish"),
            false,
        )
        .await;
        boot_with_jobs(
            &store,
            &state,
            &sessions,
            &agent,
            &hub,
            vec![
                job(chat, "Publish the synthetic post", 1),
                job(chat, "Build the synthetic site", 2),
            ],
        )
        .await;
        {
            let answers = agent.0.lock().unwrap();
            assert_eq!(answers.len(), 1);
            assert!(answers[0].followup.contains("Build the synthetic site"));
            assert!(!answers[0].followup.contains("Publish the synthetic post"));
        }
        // Another job of the chat cut off on the next boot is started
        // again: the one started last boot holds back only itself.
        cut_off_child(&store, chat, "Tidy the synthetic notes", None).await;
        boot_with_jobs(
            &store,
            &state,
            &sessions,
            &agent,
            &hub,
            vec![job(chat, "Tidy the synthetic notes", 3)],
        )
        .await;
        let answers = agent.0.lock().unwrap();
        assert_eq!(answers.len(), 2);
        assert!(answers[1].followup.contains("Tidy the synthetic notes"));
    }

    /// Live 2026-11-20: a deploy restart stopped the owner's background
    /// site build, and nothing started it again. A job is started again
    /// once through its chat; one mid a call whose effects are not known
    /// to be safe to repeat, or in a chat no channel reaches, is only told.
    #[tokio::test]
    async fn a_cut_off_background_job_is_started_again_once_unless_risky_to_repeat() {
        let store = SqliteStore::open_in_memory().await.unwrap();
        let state = settings().await;
        let safe = "app:synthetic-chat-1";
        let risky = "app:synthetic-chat-2";
        let sessions: SessionMap = Arc::new(tokio::sync::RwLock::new(HashMap::from([
            (safe.to_string(), "app".to_string()),
            (risky.to_string(), "app".to_string()),
        ])));
        let agent = Arc::new(Answers::default());
        let hub = Arc::new(Sent::default());
        boot(&store, &state, &sessions, &agent, &hub).await;

        cut_off_child(&store, safe, "Build the synthetic site", None).await;
        cut_off_child(
            &store,
            risky,
            "Publish the synthetic post",
            Some("synthetic_publish"),
        )
        .await;
        boot_with_jobs(
            &store,
            &state,
            &sessions,
            &agent,
            &hub,
            vec![
                job(safe, "Build the synthetic site", 1),
                job(risky, "Publish the synthetic post", 2),
                job("goal:synthetic", "Tidy the synthetic notes", 3),
            ],
        )
        .await;
        {
            let answers = agent.0.lock().unwrap();
            assert_eq!(answers.len(), 1, "only the safe job is started again");
            assert_eq!(answers[0].chat, safe);
            assert!(
                answers[0].followup.contains("Build the synthetic site"),
                "{}",
                answers[0].followup
            );
        }
        let notices = state.get_pending_notifications(10).await.unwrap();
        let notice = |chat: &str| {
            notices
                .iter()
                .find(|entry| entry.session_id == chat)
                .map(|entry| entry.message.clone())
                .unwrap_or_default()
        };
        assert!(
            notice(safe).contains("picked up again in this conversation"),
            "{}",
            notice(safe)
        );
        assert!(
            notice(risky).contains("did not start the job again"),
            "{}",
            notice(risky)
        );
        assert!(notice(risky).contains("`synthetic_publish`"));
        assert!(
            notice("goal:synthetic").contains("Check before running it again"),
            "{}",
            notice("goal:synthetic")
        );

        // The job started again is cut off again: told, not started a
        // third time.
        cut_off_child(&store, safe, "Build the synthetic site", None).await;
        boot_with_jobs(
            &store,
            &state,
            &sessions,
            &agent,
            &hub,
            vec![job(safe, "Build the synthetic site", 4)],
        )
        .await;
        assert_eq!(agent.0.lock().unwrap().len(), 1, "not started a third time");
        let notices = state.get_pending_notifications(10).await.unwrap();
        assert!(
            notices
                .iter()
                .any(|entry| entry.message.contains("stopped restarting it")),
            "{notices:#?}"
        );
    }

    /// A coding agent the stop cut off is started again once through its
    /// chat only if it was still waiting for a free slot (it never ran);
    /// one whose process had started is not repeated: its chat is told and
    /// One restart cutting off several jobs of one conversation tells it
    /// once: a list naming each job with what happens to it now.
    #[tokio::test]
    async fn a_conversation_is_told_once_about_every_job_a_restart_cut_off() {
        let store = SqliteStore::open_in_memory().await.unwrap();
        let state = settings().await;
        let chat = "app:synthetic-chat-9";
        let sessions: SessionMap = Arc::new(tokio::sync::RwLock::new(HashMap::from([(
            chat.to_string(),
            "app".to_string(),
        )])));
        let agent = Arc::new(Answers::default());
        let hub = Arc::new(Sent::default());
        boot(&store, &state, &sessions, &agent, &hub).await;
        let invocation = state
            .log_cli_agent_start(Some("w9"), chat, "codex", "Fix the synthetic tests", None)
            .await
            .unwrap();
        state
            .note_cli_agent_run(invocation, "cli-agent-w9", Some("checked"))
            .await
            .unwrap();
        let agent_job = |id: &str, mission: &str, minute: u32| crate::traits::BackgroundSpawn {
            id: id.to_string(),
            ..job(chat, mission, minute)
        };
        boot_with_jobs(
            &store,
            &state,
            &sessions,
            &agent,
            &hub,
            vec![
                agent_job("cli-agent-q9", "Review the synthetic notes", 1),
                agent_job("cli-agent-w9", "Fix the synthetic tests", 2),
            ],
        )
        .await;
        let notices: Vec<_> = state
            .get_pending_notifications(10)
            .await
            .unwrap()
            .into_iter()
            .filter(|entry| entry.session_id == chat)
            .collect();
        assert_eq!(notices.len(), 1, "{notices:?}");
        let message = &notices[0].message;
        assert!(message.contains("cut off 2 jobs"), "{message}");
        assert!(
            message.contains("- Review the synthetic notes: Nothing of it had run"),
            "{message}"
        );
        assert!(
            message.contains("- Fix the synthetic tests: It may have changed files"),
            "{message}"
        );
    }

    /// its open invocation is closed.
    #[tokio::test]
    async fn a_cut_off_coding_agent_is_started_again_only_if_it_never_ran() {
        let store = SqliteStore::open_in_memory().await.unwrap();
        let state = settings().await;
        let waiting = "app:synthetic-chat-3";
        let working = "app:synthetic-chat-4";
        let sessions: SessionMap = Arc::new(tokio::sync::RwLock::new(HashMap::from([
            (waiting.to_string(), "app".to_string()),
            (working.to_string(), "app".to_string()),
        ])));
        let agent = Arc::new(Answers::default());
        let hub = Arc::new(Sent::default());
        boot(&store, &state, &sessions, &agent, &hub).await;

        // The working one started: its invocation is logged under its run id.
        let invocation = state
            .log_cli_agent_start(
                Some("w1"),
                working,
                "codex",
                "Fix the synthetic tests",
                None,
            )
            .await
            .unwrap();
        state
            .note_cli_agent_run(invocation, "cli-agent-w1", Some("checked"))
            .await
            .unwrap();
        let agent_job =
            |chat: &str, id: &str, mission: &str, minute: u32| crate::traits::BackgroundSpawn {
                id: id.to_string(),
                ..job(chat, mission, minute)
            };
        boot_with_jobs(
            &store,
            &state,
            &sessions,
            &agent,
            &hub,
            vec![
                agent_job(waiting, "cli-agent-q1", "Review the synthetic notes", 1),
                agent_job(working, "cli-agent-w1", "Fix the synthetic tests", 2),
            ],
        )
        .await;
        {
            let answers = agent.0.lock().unwrap();
            assert_eq!(
                answers.len(),
                1,
                "only the one that never ran is started again"
            );
            assert_eq!(answers[0].chat, waiting);
            assert!(
                answers[0].followup.contains("never ran")
                    && answers[0].followup.contains("Review the synthetic notes"),
                "{}",
                answers[0].followup
            );
        }
        let notices = state.get_pending_notifications(10).await.unwrap();
        let notice = |chat: &str| {
            notices
                .iter()
                .find(|entry| entry.session_id == chat)
                .map(|entry| entry.message.clone())
                .unwrap_or_default()
        };
        assert!(
            notice(waiting).contains("picked up again in this conversation"),
            "{}",
            notice(waiting)
        );
        assert!(
            notice(working).contains("did not start it again"),
            "{}",
            notice(working)
        );
        assert!(
            agent.0.lock().unwrap()[0].followup.contains("task_id=q1"),
            "its launch is named by the task id its result gave"
        );
        let closed = state.cli_agent_run("cli-agent-w1").await.unwrap().unwrap();
        assert!(closed.output_summary.is_some(), "{closed:?}");

        // Cut off again: the agent started again last boot (known by its
        // chat and label) is not started a third time; another agent in
        // the same chat is, and a sub-agent job there is not held back.
        boot_with_jobs(
            &store,
            &state,
            &sessions,
            &agent,
            &hub,
            vec![
                agent_job(waiting, "cli-agent-q2", "Review the synthetic notes", 3),
                agent_job(waiting, "cli-agent-q3", "Draft the synthetic summary", 4),
                job(waiting, "Build the synthetic site", 5),
            ],
        )
        .await;
        {
            let answers = agent.0.lock().unwrap();
            assert_eq!(answers.len(), 2, "one continuation for the chat");
            let followup = &answers[1].followup;
            assert!(
                followup.contains("Draft the synthetic summary")
                    && followup.contains("Build the synthetic site")
                    && !followup.contains("Review the synthetic notes"),
                "{followup}"
            );
        }
        let notices = state.get_pending_notifications(20).await.unwrap();
        assert!(
            notices.iter().any(
                |entry| entry.message.contains("I stopped starting it again")
                    && entry.message.contains("Review the synthetic notes")
            ),
            "{notices:#?}"
        );
    }

    struct FixedOrphanGuard(aidaemon_runtime::tools::cli_agent::OrphanCleanup);

    #[async_trait]
    impl OrphanGuard for FixedOrphanGuard {
        async fn stop(
            &self,
            _run_tag: String,
            _started_at: Option<String>,
        ) -> aidaemon_runtime::tools::cli_agent::OrphanCleanup {
            self.0.clone()
        }
    }

    #[tokio::test]
    async fn a_cut_off_coding_agent_with_a_saved_session_resumes_once_when_clear() {
        use aidaemon_runtime::tools::cli_agent::OrphanCleanup;
        let store = SqliteStore::open_in_memory().await.unwrap();
        let state = settings().await;
        let chat = "app:synthetic-resume-agent";
        let sessions: SessionMap = Arc::new(tokio::sync::RwLock::new(HashMap::from([(
            chat.to_string(),
            "app".to_string(),
        )])));
        let agent = Arc::new(Answers::default());
        let hub = Arc::new(Sent::default());
        boot(&store, &state, &sessions, &agent, &hub).await;

        let inv = state
            .log_cli_agent_start(Some("r1"), chat, "claude", "Refactor synthetic cache", None)
            .await
            .unwrap();
        state
            .note_cli_agent_run(inv, "cli-agent-r1", Some("checked"))
            .await
            .unwrap();
        state.set_cli_agent_keeps_session(inv, true).await.unwrap();
        state
            .set_cli_agent_session(inv, "sess-synthetic-1")
            .await
            .unwrap();
        state
            .set_cli_agent_thread(inv, "cli-agent-r1")
            .await
            .unwrap();
        state
            .set_cli_agent_run_tag(inv, "tag-synthetic-r1")
            .await
            .unwrap();
        // Verify run_tag and started_at round-trip through cli_agent_run.
        let loaded = state.cli_agent_run("cli-agent-r1").await.unwrap().unwrap();
        assert_eq!(loaded.run_tag.as_deref(), Some("tag-synthetic-r1"));
        assert!(loaded.started_at.is_some());

        // Safe local step in flight does not block auto-resume.
        state
            .record_cli_agent_event(inv, 1, "step", r#"{"id":"s1","tool":{"kind":"edit"}}"#)
            .await
            .unwrap();

        let agent_job = |id: &str, minute: u32| crate::traits::BackgroundSpawn {
            id: id.to_string(),
            ..job(chat, "Refactor synthetic cache", minute)
        };
        boot_with_orphans(
            &store,
            &state,
            &sessions,
            &agent,
            &hub,
            vec![agent_job("cli-agent-r1", 1)],
            true,
            Arc::new(FixedOrphanGuard(OrphanCleanup::Clear)),
        )
        .await;
        {
            let answers = agent.0.lock().unwrap();
            assert_eq!(answers.len(), 1, "saved session should auto-resume");
            assert!(
                answers[0]
                    .followup
                    .contains(r#"continue_run="cli-agent-r1""#),
                "{}",
                answers[0].followup
            );
        }

        // If the resumed run in the same thread is cut off again, stop resuming.
        let inv2 = state
            .log_cli_agent_start(Some("r2"), chat, "claude", "Refactor synthetic cache", None)
            .await
            .unwrap();
        state
            .note_cli_agent_run(inv2, "cli-agent-r2", Some("checked"))
            .await
            .unwrap();
        state.set_cli_agent_keeps_session(inv2, true).await.unwrap();
        state
            .set_cli_agent_session(inv2, "sess-synthetic-1")
            .await
            .unwrap();
        state
            .set_cli_agent_thread(inv2, "cli-agent-r1")
            .await
            .unwrap();
        state
            .set_cli_agent_run_tag(inv2, "tag-synthetic-r2")
            .await
            .unwrap();
        boot_with_orphans(
            &store,
            &state,
            &sessions,
            &agent,
            &hub,
            vec![agent_job("cli-agent-r2", 2)],
            true,
            Arc::new(FixedOrphanGuard(OrphanCleanup::Clear)),
        )
        .await;
        assert_eq!(
            agent.0.lock().unwrap().len(),
            1,
            "resumed thread must not loop on a second restart"
        );
        let notices = state.get_pending_notifications(20).await.unwrap();
        assert!(
            notices
                .iter()
                .any(|entry| entry.message.contains("I stopped resuming it")),
            "{notices:#?}"
        );
    }

    /// Stops the daemon was asked for (deploys) do not cut an agent off
    /// for good: its thread is resumed boots in a row, up to the limit; the
    /// next cut-off is told, not resumed (an agent restarting the daemon
    /// itself would loop).
    #[tokio::test]
    async fn an_agent_cut_off_by_requested_stops_resumes_up_to_the_limit() {
        use aidaemon_runtime::tools::cli_agent::OrphanCleanup;
        let store = SqliteStore::open_in_memory().await.unwrap();
        let state = settings().await;
        let chat = "app:synthetic-deploys";
        let sessions: SessionMap = Arc::new(tokio::sync::RwLock::new(HashMap::from([(
            chat.to_string(),
            "app".to_string(),
        )])));
        let agent = Arc::new(Answers::default());
        let hub = Arc::new(Sent::default());
        boot(&store, &state, &sessions, &agent, &hub).await;
        for n in 1..=RESUMES_AFTER_REQUESTED_STOPS + 1 {
            let run = format!("cli-agent-d{n}");
            let inv = state
                .log_cli_agent_start(
                    Some(&run),
                    chat,
                    "claude",
                    "Review the synthetic repo",
                    None,
                )
                .await
                .unwrap();
            state
                .note_cli_agent_run(inv, &run, Some("checked"))
                .await
                .unwrap();
            state.set_cli_agent_keeps_session(inv, true).await.unwrap();
            state
                .set_cli_agent_session(inv, "sess-synthetic-d")
                .await
                .unwrap();
            state
                .set_cli_agent_thread(inv, "cli-agent-d1")
                .await
                .unwrap();
            state
                .set_cli_agent_run_tag(inv, &format!("tag-synthetic-d{n}"))
                .await
                .unwrap();
            // A deploy: the daemon was asked to stop.
            mark_stopped_on_request(&*state).await;
            boot_with_orphans(
                &store,
                &state,
                &sessions,
                &agent,
                &hub,
                vec![crate::traits::BackgroundSpawn {
                    id: run.clone(),
                    ..job(chat, "Review the synthetic repo", n as u32)
                }],
                true,
                Arc::new(FixedOrphanGuard(OrphanCleanup::Clear)),
            )
            .await;
            let resumed = agent.0.lock().unwrap().len();
            assert_eq!(
                resumed,
                n.min(RESUMES_AFTER_REQUESTED_STOPS),
                "after requested stop {n}"
            );
        }
        let notices = state.get_pending_notifications(20).await.unwrap();
        assert!(
            notices
                .iter()
                .any(|entry| entry.message.contains("I stopped resuming it")),
            "{notices:#?}"
        );
    }

    #[tokio::test]
    async fn a_cut_off_coding_agent_is_held_on_orphans_or_risky_steps() {
        use aidaemon_runtime::tools::cli_agent::{
            LEFT_RUNNING_AT_RESTART, LeftRunning, LeftRunningProcess, OrphanCleanup,
        };
        let store = SqliteStore::open_in_memory().await.unwrap();
        let state = settings().await;
        let chat_alive = "app:synthetic-still-alive";
        let chat_unverified = "app:synthetic-unverified";
        let chat_risky = "app:synthetic-risky-step";
        let sessions: SessionMap = Arc::new(tokio::sync::RwLock::new(HashMap::from([
            (chat_alive.to_string(), "app".to_string()),
            (chat_unverified.to_string(), "app".to_string()),
            (chat_risky.to_string(), "app".to_string()),
        ])));
        let agent = Arc::new(Answers::default());
        let hub = Arc::new(Sent::default());
        boot(&store, &state, &sessions, &agent, &hub).await;

        let setup_inv = |chat: &str, task_id: &str, run_id: &str, tag: &str| {
            let state = state.clone();
            let chat = chat.to_string();
            let task_id = task_id.to_string();
            let run_id = run_id.to_string();
            let tag = tag.to_string();
            async move {
                let inv = state
                    .log_cli_agent_start(Some(&task_id), &chat, "claude", "Synthetic work", None)
                    .await
                    .unwrap();
                state
                    .note_cli_agent_run(inv, &run_id, Some("checked"))
                    .await
                    .unwrap();
                state.set_cli_agent_keeps_session(inv, true).await.unwrap();
                state
                    .set_cli_agent_session(inv, "sess-synthetic")
                    .await
                    .unwrap();
                state.set_cli_agent_run_tag(inv, &tag).await.unwrap();
                inv
            }
        };

        let _inv_alive = setup_inv(chat_alive, "a1", "cli-agent-a1", "tag-a1").await;
        let surviving = LeftRunning {
            processes: vec![LeftRunningProcess {
                pid: 4242,
                command: "claude --resume".into(),
            }],
            total: 1,
        };
        boot_with_orphans(
            &store,
            &state,
            &sessions,
            &agent,
            &hub,
            vec![crate::traits::BackgroundSpawn {
                id: "cli-agent-a1".into(),
                ..job(chat_alive, "Synthetic work", 1)
            }],
            true,
            Arc::new(FixedOrphanGuard(OrphanCleanup::StillRunning(surviving))),
        )
        .await;
        assert!(agent.0.lock().unwrap().is_empty());
        let closed_alive = state.cli_agent_run("cli-agent-a1").await.unwrap().unwrap();
        assert_eq!(
            closed_alive.output_summary.as_deref(),
            Some(LEFT_RUNNING_AT_RESTART)
        );

        let _inv_unv = setup_inv(chat_unverified, "u1", "cli-agent-u1", "tag-u1").await;
        boot_with_orphans(
            &store,
            &state,
            &sessions,
            &agent,
            &hub,
            vec![crate::traits::BackgroundSpawn {
                id: "cli-agent-u1".into(),
                ..job(chat_unverified, "Synthetic work", 2)
            }],
            true,
            Arc::new(FixedOrphanGuard(OrphanCleanup::UnsupportedOs)),
        )
        .await;
        assert!(agent.0.lock().unwrap().is_empty());

        let inv_risky = setup_inv(chat_risky, "k1", "cli-agent-k1", "tag-k1").await;
        state
            .record_cli_agent_event(inv_risky, 1, "step", r#"{"id":"s1","tool":{"kind":"run"}}"#)
            .await
            .unwrap();
        boot_with_orphans(
            &store,
            &state,
            &sessions,
            &agent,
            &hub,
            vec![crate::traits::BackgroundSpawn {
                id: "cli-agent-k1".into(),
                ..job(chat_risky, "Synthetic work", 3)
            }],
            true,
            Arc::new(FixedOrphanGuard(OrphanCleanup::Clear)),
        )
        .await;
        assert!(
            agent.0.lock().unwrap().is_empty(),
            "in-flight run step must block auto-resume"
        );
        let notices = state.get_pending_notifications(20).await.unwrap();
        assert!(
            notices
                .iter()
                .any(|n| n.session_id == chat_alive && n.message.contains("4242"))
        );
        assert!(
            notices
                .iter()
                .any(|n| n.session_id == chat_unverified && n.message.contains("could not check"))
        );
        assert!(
            notices
                .iter()
                .any(|n| n.session_id == chat_risky && n.message.contains("did not start it again"))
        );
    }
}

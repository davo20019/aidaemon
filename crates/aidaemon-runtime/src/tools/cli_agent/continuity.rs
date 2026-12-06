//! Whether a coding agent's run goes on in an earlier session, and how: one
//! place for every path that decides it (the send path, a run that waited
//! for its folder or behind its thread's run, a team member resumed), so a
//! rule changes here once: whether an earlier run can be gone on from
//! ([`CliAgentTool::earlier_run`]), which session a conversation's message
//! to its agent goes on in ([`CliAgentTool::conversation_session_run`],
//! [`CliAgentTool::conversation_working_run`]), a thread's session
//! ([`thread_session_run`]), the folder rule ([`same_folder`]), a team
//! member's run ([`CliAgentTool::run_is_team_member`]), a session from
//! before `/clear`, who is briefed ([`is_briefed`]) and resuming a queued run
//! ([`resume_prepared`]). Whether a run kept its session is
//! [`aidaemon_tools::services::CliAgentRun::kept_session`].

use super::*;
use std::path::Path;

/// Whether an agent's session kept in folder `ran_in` can go on in folder
/// `now`: an agent keeps a session for the folder it ran in, so a run in
/// another one (into or out of its conversation's worktree, a folder that
/// is gone) starts a new session, given the conversation so far instead.
/// Compared as paths (machine format), and as the folders they resolve to
/// when both exist here.
pub(super) fn same_folder(ran_in: &str, now: &str) -> bool {
    if Path::new(ran_in) == Path::new(now) {
        return true;
    }
    match (dunce::canonicalize(ran_in), dunce::canonicalize(now)) {
        (Ok(ran_in), Ok(now)) => ran_in == now,
        _ => false,
    }
}

/// Why a session that ran in `ran_in` cannot go on in `now`, when it
/// cannot ([`same_folder`]); `None` when it can, or either folder is not
/// known. The one folder test every path that continues a session asks.
pub(super) fn other_folder(ran_in: Option<&str>, now: Option<&str>) -> Option<String> {
    let (Some(ran_in), Some(now)) = (ran_in, now) else {
        return None;
    };
    (!same_folder(ran_in, now)).then(|| {
        format!("its session ran in {ran_in}, and an agent's session goes on only in the folder it ran in, not {now}")
    })
}

/// [`same_folder`] for folders that may be unset: two unset ones are the
/// same (the agent's default), an unset and a set one are not.
pub(super) fn same_folder_of(ran_in: Option<&str>, now: Option<&str>) -> bool {
    match (ran_in, now) {
        (Some(ran_in), Some(now)) => same_folder(ran_in, now),
        (None, None) => true,
        _ => false,
    }
}

/// An earlier run a follow-up goes on from ([`CliAgentArgs::continue_run`]).
pub(super) struct EarlierRun {
    /// Its agent's configured name.
    pub(super) agent: String,
    pub(super) working_dir: Option<String>,
    pub(super) continues: crate::helper_run::Continues,
    /// For a run that ended before it finished (a restart stopped it, it
    /// failed part way): what it had done, by the events kept as it ran,
    /// for the follow-up's agent ([`super::RunProgress::note`]).
    pub(super) progress: Option<String>,
}

impl CliAgentTool {
    /// Run `run` of conversation `session_id`, when a follow-up can go on
    /// from it: it ended, and its agent kept its session. `Err`: why not,
    /// in plain words.
    pub(super) async fn earlier_run(
        &self,
        run: &str,
        session_id: &str,
    ) -> Result<EarlierRun, String> {
        let found = self
            .state
            .cli_agent_run(run)
            .await
            .map_err(|error| format!("run `{run}` could not be read: {error}"))?
            .filter(|found| found.session_id == session_id)
            .ok_or_else(|| format!("this conversation has no coding agent run `{run}`"))?;
        if super::continuity::run_still_working(
            &self.run_handles().runs,
            &self.running,
            run,
            &found,
        )
        .await
        {
            return Err(format!(
                "run `{run}` is still working: wait for it to end, or stop it, before following up"
            ));
        }
        // A marker the daemon itself writes: the run's processes outlived
        // the last restart. Two agents in one session (and folder) must
        // never race, so a follow-up waits until a scan finds none left.
        if found.output_summary.as_deref() == Some(super::LEFT_RUNNING_AT_RESTART)
            && let Some(tag) = found.run_tag.clone()
            && let Some(left) = super::tagged_alive(tag).await
            && !left.is_empty()
        {
            let pids: Vec<String> = left
                .processes
                .iter()
                .map(|process| process.pid.to_string())
                .collect();
            return Err(format!(
                "run `{run}`'s agent is still running from before the daemon restarted (pid {}); \
                 it must stop (or be stopped with `kill <pid>`) before a follow-up goes on \
                 from its session",
                pids.join(", ")
            ));
        }
        let Some(agent_session) = found.kept_session().map(str::to_owned) else {
            return Err(format!(
                "{} didn't keep run `{run}`'s session, so nothing can go on from it; start a new \
                 run instead",
                found.agent_name
            ));
        };
        let progress = match found.success {
            Some(false) => {
                let events = self
                    .state
                    .get_cli_agent_events(found.invocation)
                    .await
                    .unwrap_or_default();
                Some(
                    super::RunProgress::of(&events)
                        .note(run, super::why_unfinished(found.output_summary.as_deref())),
                )
            }
            _ => None,
        };
        Ok(EarlierRun {
            progress,
            agent: found.agent_name,
            working_dir: found.working_dir,
            continues: crate::helper_run::Continues {
                run: run.to_string(),
                agent_session,
                thread: found.thread.unwrap_or_else(|| run.to_string()),
            },
        })
    }
}

impl CliAgentTool {
    /// The run of `agent` that conversation `session_id`'s next message to
    /// it goes on from: its latest run there that kept its session. When
    /// that run is a team member's (a peer some lead of the conversation
    /// started; typed: the kept teams' records), its session is the
    /// member's, not the conversation's own with that agent: then the
    /// agent's own lead run there, if it has one.
    pub(super) async fn conversation_session_run(
        &self,
        session_id: &str,
        agent: &str,
    ) -> anyhow::Result<Option<String>> {
        let Some(run) = self
            .state
            .latest_kept_cli_agent_run(session_id, agent)
            .await?
        else {
            return Ok(None);
        };
        // A session from before the owner cleared the conversation holds
        // what was cleared: none goes on.
        if self.started_before_clear(session_id, &run).await {
            return Ok(None);
        }
        if !self.run_is_team_member(session_id, &[run.as_str()]).await {
            return Ok(Some(run));
        }
        let Some(coord) = self.peer_coord.get() else {
            return Ok(None);
        };
        let lead = super::peers::ConversationLead {
            session_id: session_id.to_string(),
            agent: agent.to_string(),
        };
        let own = coord.lead_run(&lead).await;
        info!(%session_id, %agent, member_run = %run, own_run = ?own, "Coding agent conversation: its agent's latest session here is a team member's, not its own");
        Ok(own)
    }

    /// The run of `agent` in conversation `session_id` that still works
    /// (queued, or running), when its latest run there does and is the
    /// conversation's own (not a member of one of its teams): a message to
    /// the agent goes on after it, in its session.
    pub(super) async fn conversation_working_run(
        &self,
        session_id: &str,
        agent: &str,
    ) -> Option<String> {
        // Only an agent that goes on in a session it started can take the
        // message after its run (typed: its kind's `resumes`); any other
        // starts each run anew, so its message starts beside it.
        if !self
            .agent_named(agent)
            .is_some_and(|coding_agent| coding_agent.resumes())
        {
            return None;
        }
        let run = self
            .state
            .latest_cli_agent_run_by(session_id, agent)
            .await
            .ok()
            .flatten()?;
        let working = match self.state.cli_agent_run(&run).await.ok().flatten() {
            Some(found) => {
                super::continuity::run_still_working(
                    &self.run_handles().runs,
                    &self.running,
                    &run,
                    &found,
                )
                .await
            }
            None => false,
        };
        if !working || self.started_before_clear(session_id, &run).await {
            return None;
        }
        if self.run_is_team_member(session_id, &[run.as_str()]).await {
            return None;
        }
        Some(run)
    }

    /// Whether run `run` of conversation `session_id` started before the
    /// owner last cleared the conversation (`/clear`).
    async fn started_before_clear(&self, session_id: &str, run: &str) -> bool {
        let cleared_at = crate::session_model::get(self.state.as_ref(), session_id)
            .await
            .cleared_at;
        if cleared_at.is_none() {
            return false;
        }
        let started_at = self
            .state
            .cli_agent_run(run)
            .await
            .ok()
            .flatten()
            .and_then(|found| found.started_at);
        crate::session_model::started_before_clear(cleared_at.as_deref(), started_at.as_deref())
    }

    /// Whether one of `runs` is a member's run in one of conversation
    /// `session_id`'s teams (typed: the teams kept in memory, and every team
    /// the conversation kept on record, whichever lead and however old):
    /// the one test of "a member's, not the conversation's own agent's".
    pub(super) async fn run_is_team_member(&self, session_id: &str, runs: &[&str]) -> bool {
        if let Some(coord) = self.peer_coord.get() {
            let agents: Vec<String> = self
                .tool_names
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            if coord
                .member_in_conversation(session_id, &agents, runs)
                .await
                .is_some()
            {
                return true;
            }
        }
        self.state
            .is_team_member_run(session_id, runs)
            .await
            .unwrap_or_else(|error| {
                warn!(%session_id, %error, "Could not read whether a run is a team member's");
                false
            })
    }

    /// Whether `continues` goes on in a member of one of conversation
    /// `session_id`'s teams (typed: the kept teams' records, read back after
    /// a restart), by the lookup the owner's follow-up is routed with
    /// ([`super::peers::PeerCoordinator::member_in_conversation`]).
    pub(super) async fn continues_team_member(
        &self,
        session_id: &str,
        continues: &crate::helper_run::Continues,
    ) -> bool {
        self.run_is_team_member(
            session_id,
            &[continues.run.as_str(), continues.thread.as_str()],
        )
        .await
    }
}

/// The run of conversation `session_id`'s thread `thread` a follow-up goes
/// on from: the thread's latest run, unless that one ended without keeping
/// its agent's session (it failed before the agent started), then the
/// thread's latest run that kept one (an agent whose session id changes as
/// it goes on has its newest there). One rule for the owner's follow-up
/// sent now and one that waited behind the thread's working run.
pub(super) async fn thread_session_run(
    store: &dyn CliAgentStore,
    session_id: &str,
    thread: &str,
) -> anyhow::Result<String> {
    let latest = store
        .latest_cli_agent_run_in_thread(session_id, thread)
        .await?
        .unwrap_or_else(|| thread.to_string());
    let ended_unkept = store
        .cli_agent_run(&latest)
        .await?
        .is_some_and(|run| run.success.is_some() && run.kept_session().is_none());
    if ended_unkept
        && let Some(kept) = store
            .latest_kept_cli_agent_run_in_thread(session_id, thread)
            .await?
    {
        if kept != latest {
            info!(%session_id, %thread, skipped = %latest, run = %kept, "A follow-up goes on from its thread's latest run that kept its session");
        }
        return Ok(kept);
    }
    Ok(latest)
}

/// Whether run `run` (its record `found`) still works: its run state has not
/// ended and its record has no outcome, unless its process already
/// finished in the running table (the outcome is being written). A session
/// goes on only from a run that ended.
pub(super) async fn run_still_working(
    runs: &crate::run_state::RunStates,
    running: &Mutex<HashMap<String, RunningCliAgent>>,
    run: &str,
    found: &aidaemon_tools::services::CliAgentRun,
) -> bool {
    let open = runs.get(run).is_some_and(|state| state.ended_at.is_none())
        && found.output_summary.is_none();
    if !open {
        return false;
    }
    let finished_in_table = match cli_agent_task_id(run) {
        Some(id) => running
            .lock()
            .await
            .get(id)
            .is_some_and(|agent| agent.finished.load(Ordering::Acquire)),
        None => false,
    };
    !finished_in_table
}

/// Prepare queued run `prep` again to go on in run `run`'s session (its
/// record `found`, which kept one), in thread `thread`: its launch, its
/// sign-in, its host, and the record that it continues that thread. A run
/// going on in a session is handed no conversation brief (its session
/// holds the conversation). `Err`: why it cannot, in plain words.
pub(super) fn resume_prepared(
    handles: &RunHandles,
    call: &RunCall,
    prep: &mut PreparedRun,
    run: &str,
    found: &aidaemon_tools::services::CliAgentRun,
    thread: &str,
) -> Result<(), String> {
    let Some(agent_session) = found.kept_session().map(str::to_owned) else {
        return Err(format!(
            "{} didn't keep run `{run}`'s session, so the queued follow-up couldn't continue it.",
            found.agent_name
        ));
    };
    let mut launch = prep.base_launch.clone();
    let plan = prep
        .coding_agent
        .prepare(
            &aidaemon_coding_agents::RunRequest {
                mode: prep.mode,
                enforce: prep.enforce_native_access,
                read_only: prep.workspace_mode == CliWorkspaceMode::ReadOnly,
                working_dir: prep.working_dir.as_deref(),
                read_paths: &prep.read_paths,
                write_paths: &prep.write_paths,
                can_host: prep.can_host,
                stdin_open: handles.backend.kind() == aidaemon_tools::backend::BackendKind::Local,
                model: prep.model.as_deref(),
                effort: prep.effort.as_deref(),
                resume: Some(agent_session.as_str()),
                report: !call.direct_agent,
                mcp_servers: &prep.mcp_servers,
            },
            &mut launch,
        )
        .map_err(|why| format!("{} could not continue its session: {why}", found.agent_name))?;
    prep.args = launch.args;
    prep.prompt_placement = plan.prompt;
    prep.env = plan.env;
    prep.env_remove = plan.env_remove;
    // Its sign-in, as its first launch had it.
    prep.args.extend(prep.signed.args.iter().cloned());
    prep.env.extend(prep.signed.env.iter().cloned());
    prep.env_remove
        .extend(prep.signed.env_remove.iter().cloned());
    prep.host = plan.host;
    prep.keep_alive = plan.keep_alive;
    prep.keeps_session = plan.keeps_session;
    prep.continues = Some(crate::helper_run::Continues {
        run: run.to_string(),
        agent_session,
        thread: thread.to_string(),
    });
    prep.drop_prior_context();
    let run_id = cli_run_id(&call.task_id);
    handles.runs.continues(&run_id, run, thread);
    handles.runs.keeps_session(&run_id, prep.keeps_session);
    Ok(())
}

/// Whether `agent` is conversation `session_id`'s own coding agent (the
/// one the conversation is set to, `SessionModelSetting::agent`): the one
/// test of "the conversation's agent", for a call that named its agent or
/// one whose agent was resolved from the run it continues. Whether its run
/// is a team member's is [`CliAgentTool::run_is_team_member`].
pub(super) async fn is_conversation_agent(
    state: &dyn CliAgentStore,
    session_id: &str,
    agent: Option<&str>,
) -> bool {
    let Some(agent) = agent else {
        return false;
    };
    !session_id.trim().is_empty()
        && crate::session_model::get(state, session_id)
            .await
            .agent
            .as_deref()
            == Some(agent)
}

/// Whether a run is handed a conversation brief: a run of the conversation's
/// own agent (`own_agent`, resolved from the run it continues when the call
/// named none), not waiting behind its thread's working run, and not the
/// owner's follow-up going on in the session of the thread it answers
/// (`owner_follow_up` with `continues`), which holds that thread. Which brief
/// is [`CliAgentTool::conversation_brief`]'s. One rule for a run sent now
/// and one that waited for its folder or a slot.
pub(super) fn is_briefed(
    own_agent: bool,
    waits_behind_thread: bool,
    owner_follow_up: bool,
    continues: bool,
) -> bool {
    own_agent && !waits_behind_thread && !(owner_follow_up && continues)
}

/// What a run that ended settles about sessions, from its own record: the
/// one place a run's end changes which session goes on next.
/// - It started its session (typed: its agent reported one, so its record
///   has the id): whose work its conversation's agent took over has been
///   told to it ([`super::prompt::told_handover`]), so that record goes.
/// - It was asked to go on in an earlier session (it continues a thread) and
///   ended failed with no session reported, not for its sign-in: its agent
///   could not load that session (an ACP `session/load` refused, a
///   `--resume` with no such conversation, a `thread/resume` error), so the
///   session is no longer offered to go on in, and the next message starts a
///   new session, briefed, instead of failing the same way each time.
pub(super) async fn settle_run_session(
    state: &dyn CliAgentStore,
    call: &RunCall,
    auth_failed: bool,
) {
    let run = cli_run_id(&call.task_id);
    let Ok(Some(found)) = state.cli_agent_run(&run).await else {
        return;
    };
    // Typed: a run that went on in an earlier session records that
    // session's thread as it starts (a queued run re-prepared to resume
    // included), and only then.
    let continued = found.thread.is_some();
    if found.agent_session.is_some() {
        if super::prompt::told_handover(call.is_peer_run, call.owner_follow_up, continued) {
            super::prompt::clear_handover(state, &call.session_id, &call.tool_name).await;
        }
        return;
    }
    let Some(thread) = found.thread.clone() else {
        return;
    };
    if auth_failed || found.success != Some(false) {
        return;
    }
    let Ok(earlier) = thread_session_run(state, &call.session_id, &thread).await else {
        return;
    };
    let Ok(Some(earlier_found)) = state.cli_agent_run(&earlier).await else {
        return;
    };
    if earlier == run || earlier_found.kept_session().is_none() {
        return;
    }
    match state
        .set_cli_agent_keeps_session(earlier_found.invocation, false)
        .await
    {
        Ok(()) => info!(
            session_id = %call.session_id,
            %run,
            %earlier,
            "A coding agent could not load its earlier session: it is no longer gone on from"
        ),
        Err(error) => {
            warn!(%error, %earlier, "Could not set aside a session its agent cannot load")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::is_briefed;

    /// Who is handed a conversation brief: the conversation's own agent,
    /// sent now or after waiting for its folder, unless it waits behind
    /// its thread's run or is the owner's reply going on in that thread's
    /// session; never another agent.
    #[test]
    fn who_is_briefed() {
        // (own agent, waits behind its thread, owner's follow-up, continues)
        for (own, waits, follow_up, continues, briefed) in [
            (true, false, false, false, true),
            (true, false, false, true, true),
            (true, false, true, false, true),
            (true, false, true, true, false),
            (true, true, false, false, false),
            (false, false, false, false, false),
        ] {
            assert_eq!(
                is_briefed(own, waits, follow_up, continues),
                briefed,
                "own={own} waits={waits} follow_up={follow_up} continues={continues}"
            );
        }
    }
}

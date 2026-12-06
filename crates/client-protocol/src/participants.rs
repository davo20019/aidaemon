//! A conversation's participants: each coding agent session that worked in
//! it, as one row. A participant is a thread of runs (protocol 1.48,
//! `RunSummary::thread`): its first run and every follow-up that went on in
//! the same agent session. Two Claude Code runs started apart are two
//! participants; a follow-up joins the one it continues.
//!
//! Every field comes from the runs' typed records; nothing is read from
//! what an agent wrote.

use crate::{RunPhase, RunSummary};

/// One agent session of a conversation.
#[derive(Debug, Clone, PartialEq)]
pub struct Participant {
    /// Its thread: its first run's id, stable for as long as it lasts.
    pub thread: String,
    /// Its coding agent ("Claude Code").
    pub agent: String,
    /// Its name: the one the owner gave it ("Designer"), else its agent,
    /// numbered when the conversation has several of that agent ("Codex",
    /// "Codex 2"), in the order they started. A task's title would go
    /// stale on the agent's next task.
    pub name: String,
    /// The owner named it.
    pub named: bool,
    /// One of its runs waits on the owner's answer to an approval.
    pub waiting: bool,
    /// It has runs that run and none of them started yet: each waits its
    /// turn ([`RunSummary::queued`], [`lined_up`]). A follow-up lined up
    /// behind a run still working leaves it working.
    pub queued: bool,
    /// What it is doing now: the step of its newest run that started and
    /// runs, else its latest run's (a lined-up run's says what it waits
    /// for).
    pub step: String,
    /// Its latest run: what its row opens, and what a follow-up continues.
    pub latest: RunSummary,
    /// How many runs it took: its first and each follow-up.
    pub runs: usize,
    /// When it last started or ended a run.
    pub last_activity_ms: u64,
}

impl Participant {
    /// It is a member of a team some lead of the conversation started
    /// (typed: its latest run's [`RunSummary::team`] names a member other
    /// than the lead): the owner reaches it in its own thread, and a message
    /// to the conversation's agent goes to the lead, never to it.
    pub fn is_team_member(&self) -> bool {
        self.latest
            .team
            .as_ref()
            .is_some_and(|team| team.peer != crate::TEAM_LEAD)
    }

    /// How a client heads it: its name and agent ("Designer · Codex"), or
    /// its numbered agent alone ("Codex 2") when the owner didn't name it.
    pub fn title(&self) -> String {
        if self.named {
            format!("{} · {}", self.name, self.agent)
        } else {
            self.name.clone()
        }
    }

    /// It is working now.
    pub fn working(&self) -> bool {
        self.latest.phase == RunPhase::Running
    }

    /// A follow-up can go on from it: its latest run ended and its agent
    /// kept its session.
    pub fn can_continue(&self) -> bool {
        self.latest.can_continue
    }

    /// While working, its live host accepts mid-run notes directly into the
    /// active run rather than queuing a follow-up until it finishes.
    pub fn accepts_mid_run(&self) -> bool {
        self.working() && self.latest.accepts_mid_run
    }

    /// Whether the owner can address this session from the composer: either
    /// it accepts mid-run notes now, it is working and keeps its session so a
    /// follow-up can queue after it, or it ended and kept its session.
    pub fn can_address(&self) -> bool {
        self.accepts_mid_run()
            || (self.working() && self.latest.keeps_session != Some(false))
            || self.can_continue()
    }
}

/// Whether a thread's `runs` only wait to start: some run, and every one
/// that runs is lined up ([`RunSummary::queued`]). A follow-up waiting
/// behind its thread's working run leaves the thread working.
pub fn lined_up<'a>(runs: impl IntoIterator<Item = &'a RunSummary>) -> bool {
    let mut any = false;
    for run in runs
        .into_iter()
        .filter(|run| run.phase == RunPhase::Running)
    {
        if !run.queued {
            return false;
        }
        any = true;
    }
    any
}

/// The participants among `runs` (one conversation's): those waiting on the
/// owner first, then working ones, then the most recently active; named as
/// `names` (by thread) says, waiting when one of their runs is among
/// `asking` (the runs an open approval card names). Runs with no coding
/// agent are left out.
pub fn participants(
    runs: &[RunSummary],
    names: &std::collections::BTreeMap<String, String>,
    asking: &std::collections::BTreeSet<String>,
) -> Vec<Participant> {
    let mut threads: Vec<(String, Vec<&RunSummary>)> = Vec::new();
    for run in runs.iter().filter(|run| run.agent.is_some()) {
        let thread = run.thread.clone().unwrap_or_else(|| run.id.clone());
        match threads.iter_mut().find(|(id, _)| *id == thread) {
            Some((_, list)) => list.push(run),
            None => threads.push((thread, vec![run])),
        }
    }
    let mut out: Vec<(u64, Participant)> = threads
        .into_iter()
        .filter_map(|(thread, mut list)| {
            list.sort_by_key(|run| run.started_at_ms);
            // Its first run names it; a thread whose first run is no
            // longer on record is named by its earliest one kept.
            let first = list.iter().find(|run| run.id == thread).or(list.first())?;
            let latest = (*list.last()?).clone();
            let last_activity_ms = list
                .iter()
                .map(|run| run.ended_at_ms.unwrap_or(run.started_at_ms))
                .max()
                .unwrap_or(0);
            let given = names.get(&thread);
            let waiting = list.iter().any(|run| asking.contains(&run.id));
            let queued = lined_up(list.iter().copied());
            let step = list
                .iter()
                .rev()
                .find(|run| run.phase == RunPhase::Running && !run.queued)
                .map_or_else(|| latest.step.clone(), |run| run.step.clone());
            let agent = first.agent.clone().unwrap_or_default();
            Some((
                first.started_at_ms,
                Participant {
                    name: given.cloned().unwrap_or_else(|| agent.clone()),
                    agent,
                    named: given.is_some(),
                    waiting,
                    queued,
                    step,
                    runs: list.len(),
                    thread,
                    latest,
                    last_activity_ms,
                },
            ))
        })
        .collect();
    // Each agent's sessions numbered in the order they started, the first
    // plain: "Codex", "Codex 2".
    out.sort_by(|(a, pa), (b, pb)| a.cmp(b).then(pa.thread.cmp(&pb.thread)));
    let mut seen: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    for (_, p) in &mut out {
        let n = seen.entry(p.agent.clone()).or_default();
        *n += 1;
        if !p.named && *n > 1 {
            p.name = format!("{} {n}", p.agent);
        }
    }
    let mut out: Vec<Participant> = out.into_iter().map(|(_, p)| p).collect();
    out.sort_by(|a, b| {
        b.waiting
            .cmp(&a.waiting)
            .then(b.working().cmp(&a.working()))
            .then(b.last_activity_ms.cmp(&a.last_activity_ms))
            .then(a.thread.cmp(&b.thread))
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(
        id: &str,
        agent: Option<&str>,
        thread: Option<&str>,
        at: u64,
        phase: &str,
    ) -> RunSummary {
        serde_json::from_value(serde_json::json!({
            "id": id,
            "session_id": "app:synthetic",
            "label": format!("label {id}"),
            "agent": agent,
            "phase": phase,
            "background": true,
            "started_at_ms": at,
            "ended_at_ms": (phase != "running").then_some(at + 5),
            "thread": thread,
            "can_continue": phase == "succeeded",
        }))
        .expect("a run")
    }

    /// A follow-up lined up behind its thread's working run leaves the
    /// agent working; a thread whose only running run waits reads as
    /// waiting to start, and as working once that run starts.
    #[test]
    fn a_thread_waits_to_start_only_when_no_run_of_it_started() {
        let names = std::collections::BTreeMap::new();
        let asking = std::collections::BTreeSet::new();
        let working = run("r1", Some("Claude Code"), None, 10, "running");
        let mut follow_up = run("r2", Some("Claude Code"), Some("r1"), 20, "running");
        follow_up.queued = true;
        let mut working = working;
        working.step = "Editing state.rs".into();
        follow_up.step = "Waiting for Claude Code to finish".into();
        let both = [working.clone(), follow_up.clone()];
        assert!(!lined_up(&both));
        let p = &participants(&both, &names, &asking)[0];
        assert_eq!(p.latest.id, "r2");
        assert!(p.working() && !p.queued);
        // What it does is the working run's step, not the waiting one's.
        assert_eq!(p.step, "Editing state.rs");

        let ended = run("r1", Some("Claude Code"), None, 10, "succeeded");
        let only_waiting = [ended, follow_up.clone()];
        assert!(lined_up(&only_waiting));
        let p = &participants(&only_waiting, &names, &asking)[0];
        assert!(p.queued);
        assert_eq!(p.step, "Waiting for Claude Code to finish");

        follow_up.queued = false;
        assert!(!lined_up(std::slice::from_ref(&follow_up)));
        // Nothing running: nothing waits.
        assert!(!lined_up(&[run("r3", Some("Codex"), None, 30, "failed")]));
    }

    /// Two runs of the same agent started apart are two participants; a
    /// follow-up joins the thread it continues, and the latest run speaks
    /// for it.
    #[test]
    fn each_agent_session_is_one_participant() {
        let runs = [
            run("a", Some("Claude Code"), None, 100, "succeeded"),
            run("b", Some("Claude Code"), None, 110, "succeeded"),
            run("a2", Some("Claude Code"), Some("a"), 200, "running"),
            run("h", None, None, 120, "succeeded"),
        ];
        let names = [("b".to_string(), "Designer".to_string())].into();
        let asking = ["b".to_string()].into();
        let list = participants(&runs, &names, &asking);
        assert_eq!(list.len(), 2, "a helper with no coding agent is not one");
        assert_eq!(
            list[0].thread, "b",
            "the one waiting on the owner comes first"
        );
        assert!(list[0].waiting && !list[1].waiting);
        let list = participants(&runs, &names, &Default::default());
        assert_eq!(list[0].thread, "a", "then the working one");
        assert_eq!(list[0].name, "Claude Code", "named by its agent");
        assert_eq!(list[0].title(), "Claude Code");
        assert_eq!(list[0].latest.id, "a2");
        assert_eq!(list[0].runs, 2);
        assert!(list[0].working() && !list[0].can_continue());
        assert_eq!(list[1].thread, "b");
        assert!(list[1].can_continue());
        assert_eq!(list[1].name, "Designer", "the owner's name wins");
        assert_eq!(list[1].title(), "Designer · Claude Code");
        assert!(list[1].named && !list[0].named);
        // Unnamed, the second session of the same agent is numbered.
        let list = participants(&runs, &Default::default(), &Default::default());
        let named = |thread: &str| {
            list.iter()
                .find(|p| p.thread == thread)
                .map(|p| p.name.clone())
        };
        assert_eq!(named("a").as_deref(), Some("Claude Code"));
        assert_eq!(named("b").as_deref(), Some("Claude Code 2"));
    }
}

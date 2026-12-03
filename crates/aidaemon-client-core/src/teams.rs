//! A team of coding agents as one exchange of a conversation shows it
//! (protocol 1.73): the lead and the agents it delegated to while one run
//! of the lead went on, as lanes nested under who delegated to them, the
//! posts their board took meanwhile, and what the owner should know at a
//! glance (who works, who waits on the owner, who failed).
//!
//! Every field comes from typed records: the team's roster
//! ([`TeamSummary`]), each member's run ([`RunSummary`]) and the board's
//! posts ([`BoardPost`]). Nothing is read from what an agent wrote.

use std::collections::BTreeSet;

use aidaemon_client_protocol::participants::Participant;
use aidaemon_client_protocol::{
    BoardPost, RunPhase, RunSummary, TEAM_LEAD, TEAM_OWNER, TeamMember, TeamMemberState,
    TeamSummary,
};

/// The key of the exchange `run` is part of, when it is a member of a
/// team: its team and the lead's run it joined during.
pub fn exchange_key(run: &RunSummary) -> Option<String> {
    let team = run.team.as_ref()?;
    Some(format!(
        "team:{}:{}",
        team.tree,
        team.lead_run.as_deref().unwrap_or_default()
    ))
}

/// Where one lane stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaneState {
    /// Waiting for a free slot or for its run to begin.
    Queued,
    Working,
    /// Its run waits on the owner's answer to an approval.
    NeedsYou,
    /// Blocked waiting on another member, or on new posts.
    Waiting,
    Finished,
    Failed,
    /// Stopped by the owner.
    StoppedByYou,
    /// Stopped by its lead or a restart.
    Stopped,
    /// Stopped because its agent's plan ran out of usage: it can go on once
    /// the usage resets.
    OutOfUsage,
}

impl LaneState {
    /// It still goes on (or waits to).
    pub fn is_live(self) -> bool {
        matches!(
            self,
            Self::Queued | Self::Working | Self::NeedsYou | Self::Waiting
        )
    }
}

/// One member of an exchange.
#[derive(Debug, Clone, PartialEq)]
pub struct Lane {
    /// Its member id ([`TeamMember::peer`]).
    pub peer: String,
    /// How deep it sits: 0 for the lead, 1 for whom the lead delegated to…
    pub depth: usize,
    /// Its name as the owner reads it: the name they gave its agent
    /// session, else its agent ("Codex 2").
    pub name: String,
    /// What it was given to do (its delegator's words); empty for the lead.
    pub task: String,
    pub state: LaneState,
    /// Its run in this exchange, once the app has it: its step, files and
    /// time, and what pressing the lane opens.
    pub run: Option<RunSummary>,
    /// Who or what it waits on, named: another member, or "new posts".
    pub waiting_for: Option<String>,
    /// It may only read (a reviewer): it changes nothing.
    pub read_only: bool,
    /// A build or test of its own that keeps failing: the command and how
    /// many times it failed (two or more, the latest failed).
    pub failing: Option<(String, u32)>,
}

impl Lane {
    pub fn is_lead(&self) -> bool {
        self.peer == TEAM_LEAD
    }
}

/// One exchange of a team.
#[derive(Debug, Clone, PartialEq)]
pub struct TeamView {
    pub tree: String,
    /// The lead's run of this exchange.
    pub lead_run: String,
    /// The lead first, then each member under the one that delegated to it,
    /// in the order they joined.
    pub lanes: Vec<Lane>,
    /// The posts of this exchange, oldest first.
    pub posts: Vec<BoardPost>,
    /// The board's posts in all, every exchange.
    pub posts_in_all: u64,
    /// What was proven by what the members ran, apart from what they say.
    pub verdict: Option<Verdict>,
    /// What the daemon itself told the team (two members writing the same
    /// file), in order.
    pub notices: Vec<String>,
    /// Tokens the members used, when any counted them.
    pub tokens: Option<u64>,
    /// The members whose run ended without counting its tokens (their
    /// agent does not say): the total leaves them out.
    pub uncounted: Vec<String>,
    /// What happened, in order: who joined for what, who ran again, each
    /// post, who ended and how.
    pub moments: Vec<Moment>,
}

/// What the builds and tests the members ran prove, as seen by the daemon.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    /// Every build or test's latest run passed.
    Passed {
        /// The commands, each once ("pytest", "cargo test").
        checks: Vec<String>,
        /// Who ran them, by name.
        by: Vec<String>,
    },
    /// A build or test's latest run failed.
    Failing { check: String, by: String },
    /// Files were changed and nothing was built or tested.
    NotChecked,
}

/// One thing that happened in an exchange, for its timeline.
#[derive(Debug, Clone, PartialEq)]
pub struct Moment {
    pub at_ms: u64,
    pub kind: MomentKind,
}

/// What a [`Moment`] was.
#[derive(Debug, Clone, PartialEq)]
pub enum MomentKind {
    /// `name` joined, given `task` by `by`.
    Joined {
        name: String,
        by: String,
        task: String,
    },
    /// `name` ran again (a follow-up), for `task`.
    RanAgain { name: String, task: String },
    /// A post: who wrote it, for whom, the post.
    Posted {
        from: String,
        to: String,
        post: BoardPost,
    },
    /// `name` ended in `state`; `outcome`: what it wrote and what its
    /// builds and tests showed ("wrote tokens.py · pytest passed").
    Ended {
        name: String,
        state: LaneState,
        outcome: String,
    },
}

impl TeamView {
    /// How many lanes are in `state`.
    pub fn count(&self, state: LaneState) -> usize {
        self.lanes.iter().filter(|lane| lane.state == state).count()
    }

    /// Lanes still at work (or waiting to start, or on the owner).
    pub fn live(&self) -> usize {
        self.lanes
            .iter()
            .filter(|lane| lane.state.is_live())
            .count()
    }

    /// The runs a Stop all stops: each lane still running.
    pub fn running_runs(&self) -> Vec<String> {
        self.lanes
            .iter()
            .filter(|lane| lane.state.is_live())
            .filter_map(|lane| lane.run.as_ref())
            .filter(|run| run.phase.is_running())
            .map(|run| run.id.clone())
            .collect()
    }

    /// It is a team worth showing as one: the lead delegated, or its board
    /// took a post, in this exchange. A lead alone shows as its answer.
    pub fn is_team(&self) -> bool {
        self.lanes.len() > 1 || !self.posts.is_empty()
    }

    /// The lane `peer` is, by id; for a member of another exchange, its
    /// name from the roster.
    pub fn name_of(&self, peer: &str) -> Option<&str> {
        self.lanes
            .iter()
            .find(|lane| lane.peer == peer)
            .map(|lane| lane.name.as_str())
    }
}

/// Who posted, or whom a post was for, as the owner reads it: "You" for
/// the owner, the lane's name for a member of this exchange, else the
/// member's agent; `None` (no recipient): everyone.
pub fn party(view: &TeamView, team: Option<&TeamSummary>, peer: Option<&str>) -> String {
    let Some(peer) = peer else {
        return "everyone".to_string();
    };
    if peer == TEAM_OWNER {
        return "You".to_string();
    }
    if let Some(name) = view.name_of(peer) {
        return name.to_string();
    }
    team.and_then(|team| team.members.iter().find(|m| m.peer == peer))
        .map(|member| member.agent.clone())
        .unwrap_or_else(|| peer.to_string())
}

/// Agent `agent`'s name as the owner reads it ("Claude Code" for
/// `claude`): the client's list of agents, else the name a run of another
/// member running the same agent carries, else the id.
fn display_name(
    members: &[TeamMember],
    runs: &[RunSummary],
    agent: &str,
    agent_name: &dyn Fn(&str) -> String,
) -> String {
    let listed = agent_name(agent);
    if listed != agent {
        return listed;
    }
    members
        .iter()
        .filter(|m| m.agent == agent)
        .filter_map(|m| m.run.as_deref())
        .find_map(|run| runs.iter().find(|r| r.id == run)?.agent.clone())
        .unwrap_or(listed)
}

/// What a lead run was asked, in a line: the owner's request (its first
/// line), else the run's label.
pub fn asked_line(run: &RunSummary) -> String {
    run.asked
        .as_ref()
        .and_then(|asked| asked.text.lines().find(|line| !line.trim().is_empty()))
        .map(|line| line.trim().to_string())
        .unwrap_or_else(|| run.label.clone())
}

/// What a run left, as typed records say: the files it wrote and its
/// builds' and tests' latest outcomes ("wrote tokens.py · pytest
/// passed"); empty when it left neither.
pub fn outcome(run: &RunSummary) -> String {
    let mut parts = Vec::new();
    match run.wrote.as_slice() {
        [] => {}
        [one] => parts.push(format!("wrote {}", file_name(one))),
        many => parts.push(format!("wrote {} files", many.len())),
    }
    for check in &run.seen_checks {
        match check.passed {
            Some(true) => parts.push(format!("{} passed", check.command)),
            Some(false) => parts.push(format!("{} failed", check.command)),
            None => {}
        }
    }
    parts.join(" · ")
}

/// A path's file name.
pub fn file_name(path: &str) -> &str {
    path.rsplit(['/', '\\']).next().unwrap_or(path)
}

/// What the lanes' builds and tests prove: a failing one first; else all
/// passed; else, when files changed, that nothing checked them.
fn verdict(lanes: &[Lane]) -> Option<Verdict> {
    let runs: Vec<(&Lane, &RunSummary)> = lanes
        .iter()
        .filter_map(|lane| Some((lane, lane.run.as_ref()?)))
        .collect();
    let failing = runs.iter().find_map(|(lane, run)| {
        run.seen_checks
            .iter()
            .find(|check| check.passed == Some(false))
            .map(|check| Verdict::Failing {
                check: check.command.clone(),
                by: lane.name.clone(),
            })
    });
    if failing.is_some() {
        return failing;
    }
    let mut checks: Vec<String> = Vec::new();
    let mut by: Vec<String> = Vec::new();
    for (lane, run) in &runs {
        for check in run.seen_checks.iter().filter(|c| c.passed == Some(true)) {
            if !checks.contains(&check.command) {
                checks.push(check.command.clone());
            }
            if !by.contains(&lane.name) {
                by.push(lane.name.clone());
            }
        }
    }
    if !checks.is_empty() {
        return Some(Verdict::Passed { checks, by });
    }
    runs.iter()
        .any(|(_, run)| !run.wrote.is_empty())
        .then_some(Verdict::NotChecked)
}

/// Exchange `lead_run` of team `tree`, from what the client holds: the
/// team's roster, the conversation's runs and participants, the board's
/// posts and the runs waiting on the owner. `None` when nothing of it is
/// known.
#[allow(clippy::too_many_arguments)]
pub fn team_view(
    tree: &str,
    lead_run: &str,
    team: Option<&TeamSummary>,
    runs: &[RunSummary],
    posts: &[&BoardPost],
    participants: &[Participant],
    asking: &BTreeSet<String>,
    agent_name: &dyn Fn(&str) -> String,
) -> Option<TeamView> {
    // This exchange's runs, by member.
    let in_exchange: Vec<&RunSummary> = runs
        .iter()
        .filter(|run| {
            run.team.as_ref().is_some_and(|t| {
                t.tree == tree && t.lead_run.as_deref().unwrap_or_default() == lead_run
            })
        })
        .collect();
    if in_exchange.is_empty() && team.is_none() {
        return None;
    }
    // The latest exchange: members the roster shows starting, whose run
    // the app has not heard of yet, belong to it.
    let latest = team
        .and_then(|team| team.members.iter().find(|m| m.peer == TEAM_LEAD))
        .and_then(|lead| lead.run.as_deref())
        == Some(lead_run);
    let members: Vec<TeamMember> = match team {
        Some(team) => team.members.clone(),
        // No roster yet: the runs say who is in it.
        None => in_exchange
            .iter()
            .filter_map(|run| {
                let t = run.team.as_ref()?;
                Some(TeamMember {
                    peer: t.peer.clone(),
                    parent: (t.peer != TEAM_LEAD).then(|| TEAM_LEAD.to_string()),
                    agent: run.agent.clone().unwrap_or_else(|| run.label.clone()),
                    title: String::new(),
                    state: TeamMemberState::Running,
                    run: Some(run.id.clone()),
                    workspace: aidaemon_client_protocol::TeamWorkspace::Unknown,
                    branch: None,
                    started_at_ms: Some(run.started_at_ms),
                    ended_at_ms: None,
                    waiting_on: None,
                })
            })
            .collect(),
    };
    let lane_of = |member: &TeamMember, depth: usize| -> Option<Lane> {
        // Its run in this exchange: the one the roster says is current (a
        // member resumed in the same exchange has run again), else its
        // latest.
        let mine: Vec<&&RunSummary> = in_exchange
            .iter()
            .filter(|run| run.team.as_ref().is_some_and(|t| t.peer == member.peer))
            .collect();
        let run = mine
            .iter()
            .find(|run| member.run.as_deref() == Some(run.id.as_str()))
            .or_else(|| mine.iter().max_by_key(|run| run.started_at_ms))
            .map(|run| (**run).clone());
        // A member with no run in this exchange is not in it, unless this is
        // the latest exchange and it is about to start.
        if run.is_none() && !(latest && member.peer != TEAM_LEAD && !member.state.is_terminal()) {
            return None;
        }
        let waiting = member.waiting_on.is_some();
        let state = match &run {
            Some(run) if asking.contains(&run.id) => LaneState::NeedsYou,
            Some(run) if run.out_of_usage.is_some() && !run.phase.is_running() => {
                LaneState::OutOfUsage
            }
            Some(run) => match run.phase {
                RunPhase::Running if waiting => LaneState::Waiting,
                RunPhase::Running => LaneState::Working,
                RunPhase::Succeeded => LaneState::Finished,
                RunPhase::Failed => LaneState::Failed,
                RunPhase::Stopped if run.stopped_by_owner => LaneState::StoppedByYou,
                RunPhase::Stopped => LaneState::Stopped,
                RunPhase::Unknown => LaneState::Working,
            },
            None => LaneState::Queued,
        };
        let failing = run.as_ref().and_then(|run| {
            run.seen_checks
                .iter()
                .find(|check| check.passed == Some(false) && check.failures >= 2)
                .map(|check| (check.command.clone(), check.failures))
        });
        let name = run
            .as_ref()
            .and_then(|run| {
                let thread = run.thread.clone().unwrap_or_else(|| run.id.clone());
                participants
                    .iter()
                    .find(|p| p.thread == thread)
                    .map(Participant::title)
                    .or_else(|| run.agent.clone())
            })
            .unwrap_or_else(|| display_name(&members, runs, &member.agent, agent_name));
        Some(Lane {
            peer: member.peer.clone(),
            depth,
            name,
            // The lead's task is what the owner asked it.
            task: match &run {
                Some(run) if member.peer == TEAM_LEAD => asked_line(run),
                // Run again (a follow-up its delegator sent it): that run's
                // own label, not the task it was first given.
                Some(run) if run.continues.is_some() => run.label.clone(),
                _ if member.peer == TEAM_LEAD => String::new(),
                _ => member.title.clone(),
            },
            state,
            run,
            waiting_for: None,
            read_only: member.workspace == aidaemon_client_protocol::TeamWorkspace::ReadOnly,
            failing,
        })
    };
    // The lead, then each member under the one that delegated to it.
    let mut lanes = Vec::new();
    let mut stack: Vec<(String, usize)> = vec![(TEAM_LEAD.to_string(), 0)];
    let mut seen = BTreeSet::new();
    while let Some((peer, depth)) = stack.pop() {
        if !seen.insert(peer.clone()) {
            continue;
        }
        if let Some(member) = members.iter().find(|m| m.peer == peer)
            && let Some(lane) = lane_of(member, depth)
        {
            lanes.push(lane);
        }
        for child in members
            .iter()
            .rev()
            .filter(|m| m.parent.as_deref() == Some(peer.as_str()))
        {
            stack.push((child.peer.clone(), depth + 1));
        }
    }
    // Who each waits on, by name.
    let names: Vec<(String, String)> = lanes
        .iter()
        .map(|lane| (lane.peer.clone(), lane.name.clone()))
        .collect();
    let name_of = |peer: &str| -> String {
        if peer == TEAM_OWNER {
            return "You".to_string();
        }
        if peer == aidaemon_client_protocol::TEAM_DAEMON {
            return "AIDaemon".to_string();
        }
        names
            .iter()
            .find(|(id, _)| id == peer)
            .map(|(_, name)| name.clone())
            .or_else(|| {
                members
                    .iter()
                    .find(|m| m.peer == peer)
                    .map(|m| display_name(&members, runs, &m.agent, agent_name))
            })
            .unwrap_or_else(|| peer.to_string())
    };
    for lane in &mut lanes {
        let on = members
            .iter()
            .find(|m| m.peer == lane.peer)
            .and_then(|m| m.waiting_on.clone());
        lane.waiting_for = on.filter(|_| lane.state == LaneState::Waiting).map(|on| {
            if on == aidaemon_client_protocol::TEAM_BOARD_WAIT {
                "new posts".to_string()
            } else {
                name_of(&on)
            }
        });
    }
    let posts: Vec<BoardPost> = posts
        .iter()
        .filter(|post| post.tree == tree && post.lead_run.as_deref() == Some(lead_run))
        .map(|post| (*post).clone())
        .collect();
    let verdict = verdict(&lanes);
    let notices = posts
        .iter()
        .filter(|post| post.from == aidaemon_client_protocol::TEAM_DAEMON)
        .map(|post| post.body.clone())
        .collect();
    let counted: Vec<u64> = lanes
        .iter()
        .filter_map(|lane| lane.run.as_ref()?.tokens)
        .collect();
    let tokens = (!counted.is_empty()).then(|| counted.iter().sum());
    let uncounted = lanes
        .iter()
        .filter(|lane| {
            lane.run
                .as_ref()
                .is_some_and(|run| run.tokens.is_none() && !run.phase.is_running())
        })
        .map(|lane| lane.name.clone())
        .collect();
    let mut moments = Vec::new();
    for lane in &lanes {
        let Some(run) = &lane.run else {
            continue;
        };
        if !lane.is_lead() {
            let by = members
                .iter()
                .find(|m| m.peer == lane.peer)
                .and_then(|m| m.parent.clone())
                .map(|parent| name_of(&parent))
                .unwrap_or_default();
            moments.push(Moment {
                at_ms: run.started_at_ms,
                kind: if run.continues.is_some() {
                    MomentKind::RanAgain {
                        name: lane.name.clone(),
                        task: lane.task.clone(),
                    }
                } else {
                    MomentKind::Joined {
                        name: lane.name.clone(),
                        by,
                        task: lane.task.clone(),
                    }
                },
            });
        }
        if let Some(ended) = run.ended_at_ms {
            moments.push(Moment {
                at_ms: ended,
                kind: MomentKind::Ended {
                    name: lane.name.clone(),
                    state: lane.state,
                    outcome: outcome(run),
                },
            });
        }
    }
    for post in &posts {
        moments.push(Moment {
            at_ms: post.at_ms.unwrap_or(0),
            kind: MomentKind::Posted {
                from: name_of(&post.from),
                to: post
                    .to
                    .as_deref()
                    .map(name_of)
                    .unwrap_or_else(|| "everyone".to_string()),
                post: post.clone(),
            },
        });
    }
    moments.sort_by_key(|moment| moment.at_ms);
    Some(TeamView {
        tree: tree.to_string(),
        lead_run: lead_run.to_string(),
        lanes,
        posts,
        posts_in_all: team.map(|team| team.posts).unwrap_or(0),
        verdict,
        notices,
        tokens,
        uncounted,
        moments,
    })
}

/// One exchange of a conversation's board, for the board's own view: the
/// lead's run and what it was asked, and its posts with who wrote each and
/// for whom, by name.
#[derive(Debug, Clone, PartialEq)]
pub struct BoardExchange {
    pub tree: String,
    pub lead_run: String,
    /// What the lead was asked (its run's label), or empty.
    pub asked: String,
    /// When it started.
    pub started_at_ms: u64,
    pub posts: Vec<NamedPost>,
    /// What happened in it, in order ([`TeamView::moments`]).
    pub moments: Vec<Moment>,
}

/// A board post with its parties named as the owner reads them.
#[derive(Debug, Clone, PartialEq)]
pub struct NamedPost {
    pub post: BoardPost,
    pub from: String,
    pub to: String,
}

/// Each member's name as the owner reads it, across every exchange: the
/// name of its latest run's agent session, else its agent.
pub fn member_names(
    team: &TeamSummary,
    runs: &[RunSummary],
    participants: &[Participant],
    agent_name: &dyn Fn(&str) -> String,
) -> std::collections::BTreeMap<String, String> {
    team.members
        .iter()
        .map(|member| {
            let run = runs
                .iter()
                .filter(|run| {
                    run.team
                        .as_ref()
                        .is_some_and(|t| t.tree == team.tree && t.peer == member.peer)
                })
                .max_by_key(|run| run.started_at_ms);
            let name = run
                .and_then(|run| {
                    let thread = run.thread.clone().unwrap_or_else(|| run.id.clone());
                    participants
                        .iter()
                        .find(|p| p.thread == thread)
                        .map(Participant::title)
                        .or_else(|| run.agent.clone())
                })
                .unwrap_or_else(|| agent_name(&member.agent));
            (member.peer.clone(), name)
        })
        .collect()
}

/// A conversation's board: each exchange of each team that took a post,
/// oldest first, its posts in order.
pub fn board(
    teams: &[&TeamSummary],
    runs: &[RunSummary],
    posts_of: impl Fn(&str) -> Vec<BoardPost>,
    participants: &[Participant],
    agent_name: &dyn Fn(&str) -> String,
) -> Vec<BoardExchange> {
    let mut exchanges: Vec<BoardExchange> = Vec::new();
    for team in teams {
        let names = member_names(team, runs, participants, agent_name);
        let name = |peer: Option<&str>| match peer {
            None => "everyone".to_string(),
            Some(TEAM_OWNER) => "You".to_string(),
            Some(aidaemon_client_protocol::TEAM_DAEMON) => "AIDaemon".to_string(),
            Some(peer) => names.get(peer).cloned().unwrap_or_else(|| peer.to_string()),
        };
        for post in posts_of(&team.tree) {
            let lead_run = post.lead_run.clone().unwrap_or_default();
            let named = NamedPost {
                from: name(Some(&post.from)),
                to: name(post.to.as_deref()),
                post,
            };
            match exchanges
                .iter_mut()
                .find(|e| e.tree == team.tree && e.lead_run == lead_run)
            {
                Some(exchange) => exchange.posts.push(named),
                None => {
                    let lead = runs.iter().find(|run| run.id == lead_run);
                    exchanges.push(BoardExchange {
                        tree: team.tree.clone(),
                        asked: lead.map(asked_line).unwrap_or_default(),
                        started_at_ms: lead
                            .map(|run| run.started_at_ms)
                            .or(named.post.at_ms)
                            .unwrap_or(0),
                        lead_run,
                        posts: vec![named],
                        moments: Vec::new(),
                    });
                }
            }
        }
    }
    // Exchanges whose lead delegated without a post still belong.
    for team in teams {
        for lead in runs.iter().filter(|run| {
            run.team
                .as_ref()
                .is_some_and(|t| t.tree == team.tree && t.peer == TEAM_LEAD)
        }) {
            if !exchanges
                .iter()
                .any(|e| e.tree == team.tree && e.lead_run == lead.id)
            {
                exchanges.push(BoardExchange {
                    tree: team.tree.clone(),
                    lead_run: lead.id.clone(),
                    asked: asked_line(lead),
                    started_at_ms: lead.started_at_ms,
                    posts: Vec::new(),
                    moments: Vec::new(),
                });
            }
        }
    }
    exchanges.sort_by_key(|e| e.started_at_ms);
    exchanges
}

#[cfg(test)]
mod tests {
    use super::*;
    use aidaemon_client_protocol::{RunTeam, TeamWorkspace};

    fn run(id: &str, peer: &str, phase: RunPhase, lead_run: &str) -> RunSummary {
        serde_json::from_value::<RunSummary>(serde_json::json!({
            "id": id, "session_id": "app:s1", "label": format!("{peer} task"),
            "agent": if peer == TEAM_LEAD { "Lead Agent" } else { "Helper" },
            "phase": phase, "background": true, "started_at_ms": 1,
        }))
        .map(|mut run| {
            run.team = Some(RunTeam {
                tree: "tree-1".into(),
                peer: peer.into(),
                lead_run: Some(lead_run.into()),
            });
            run
        })
        .unwrap()
    }

    fn member(peer: &str, parent: Option<&str>, state: TeamMemberState, run: &str) -> TeamMember {
        TeamMember {
            peer: peer.into(),
            parent: parent.map(str::to_string),
            agent: format!("{peer}-agent"),
            title: format!("Task of {peer}"),
            state,
            run: Some(run.into()),
            workspace: TeamWorkspace::ReadOnly,
            branch: None,
            started_at_ms: Some(1),
            ended_at_ms: None,
            waiting_on: None,
        }
    }

    fn post(seq: u64, from: &str, to: Option<&str>, lead_run: &str) -> BoardPost {
        BoardPost {
            tree: "tree-1".into(),
            session_id: "app:s1".into(),
            seq,
            from: from.into(),
            to: to.map(str::to_string),
            topic: "review".into(),
            body: "synthetic".into(),
            untrusted: from != TEAM_LEAD,
            at_ms: Some(seq),
            lead_run: Some(lead_run.into()),
        }
    }

    #[test]
    fn an_exchange_nests_its_members_and_says_who_needs_the_owner() {
        let team = TeamSummary {
            tree: "tree-1".into(),
            session_id: "app:s1".into(),
            lead_agent: "lead-agent".into(),
            members: vec![
                member(TEAM_LEAD, None, TeamMemberState::Running, "lead-2"),
                member("peer-1", Some(TEAM_LEAD), TeamMemberState::Completed, "r1"),
                member("peer-2", Some(TEAM_LEAD), TeamMemberState::Running, "r2"),
                member("peer-3", Some("peer-1"), TeamMemberState::Running, "r3"),
                // Not yet heard of as a run: about to start.
                member("peer-4", Some(TEAM_LEAD), TeamMemberState::Queued, "r4"),
            ],
            posts: 3,
        };
        let runs = vec![
            // An earlier exchange's run: not in this one.
            run("lead-1", TEAM_LEAD, RunPhase::Succeeded, "lead-1"),
            run("lead-2", TEAM_LEAD, RunPhase::Running, "lead-2"),
            run("r1", "peer-1", RunPhase::Succeeded, "lead-2"),
            run("r2", "peer-2", RunPhase::Running, "lead-2"),
            run("r3", "peer-3", RunPhase::Running, "lead-2"),
        ];
        let posts = [
            post(1, TEAM_LEAD, None, "lead-1"),
            post(2, "peer-1", Some(TEAM_LEAD), "lead-2"),
            post(3, TEAM_OWNER, Some(TEAM_LEAD), "lead-2"),
        ];
        let post_refs: Vec<&BoardPost> = posts.iter().collect();
        let asking: BTreeSet<String> = ["r2".to_string()].into();
        let view = team_view(
            "tree-1",
            "lead-2",
            Some(&team),
            &runs,
            &post_refs,
            &[],
            &asking,
            &|id: &str| id.to_string(),
        )
        .unwrap();
        let shape: Vec<(&str, usize, LaneState)> = view
            .lanes
            .iter()
            .map(|lane| (lane.peer.as_str(), lane.depth, lane.state))
            .collect();
        assert_eq!(
            shape,
            vec![
                (TEAM_LEAD, 0, LaneState::Working),
                ("peer-1", 1, LaneState::Finished),
                ("peer-3", 2, LaneState::Working),
                ("peer-2", 1, LaneState::NeedsYou),
                ("peer-4", 1, LaneState::Queued),
            ]
        );
        assert_eq!(view.count(LaneState::NeedsYou), 1);
        assert_eq!(view.live(), 4);
        assert_eq!(view.running_runs(), vec!["lead-2", "r3", "r2"]);
        assert_eq!(
            view.posts.iter().map(|p| p.seq).collect::<Vec<_>>(),
            vec![2, 3]
        );
        assert_eq!(party(&view, Some(&team), Some(TEAM_OWNER)), "You");
        assert_eq!(party(&view, Some(&team), None), "everyone");
        assert_eq!(party(&view, Some(&team), Some("peer-1")), "Helper");
        assert!(view.is_team());

        // The earlier exchange: the lead alone, with a post.
        let earlier = team_view(
            "tree-1",
            "lead-1",
            Some(&team),
            &runs,
            &post_refs,
            &[],
            &BTreeSet::new(),
            &|id: &str| id.to_string(),
        )
        .unwrap();
        assert_eq!(earlier.lanes.len(), 1);
        assert_eq!(earlier.lanes[0].state, LaneState::Finished);
        assert!(earlier.is_team(), "its board took a post");
    }

    #[test]
    fn a_board_groups_posts_by_exchange_with_their_parties_named() {
        let team = TeamSummary {
            tree: "tree-1".into(),
            session_id: "app:s1".into(),
            lead_agent: "lead-agent".into(),
            members: vec![
                member(TEAM_LEAD, None, TeamMemberState::Running, "lead-2"),
                member("peer-1", Some(TEAM_LEAD), TeamMemberState::Completed, "r1"),
            ],
            posts: 3,
        };
        let runs = vec![
            run("lead-1", TEAM_LEAD, RunPhase::Succeeded, "lead-1"),
            run("lead-2", TEAM_LEAD, RunPhase::Running, "lead-2"),
            run("r1", "peer-1", RunPhase::Succeeded, "lead-2"),
        ];
        let posts = vec![
            post(1, TEAM_LEAD, None, "lead-1"),
            post(2, "peer-1", Some(TEAM_LEAD), "lead-2"),
            post(3, TEAM_OWNER, Some(TEAM_LEAD), "lead-2"),
        ];
        let board = board(&[&team], &runs, |_| posts.clone(), &[], &|id: &str| {
            id.to_string()
        });
        assert_eq!(board.len(), 2);
        assert_eq!(board[0].lead_run, "lead-1");
        assert_eq!(board[0].asked, "peer-root task");
        let second: Vec<(&str, &str)> = board[1]
            .posts
            .iter()
            .map(|p| (p.from.as_str(), p.to.as_str()))
            .collect();
        assert_eq!(
            second,
            vec![("Helper", "Lead Agent"), ("You", "Lead Agent")]
        );
    }

    #[test]
    fn a_member_resumed_in_the_same_exchange_shows_its_new_run() {
        let team = TeamSummary {
            tree: "tree-1".into(),
            session_id: "app:s1".into(),
            lead_agent: "lead-agent".into(),
            members: vec![
                member(TEAM_LEAD, None, TeamMemberState::Running, "lead"),
                member(
                    "peer-1",
                    Some(TEAM_LEAD),
                    TeamMemberState::Running,
                    "r1-again",
                ),
            ],
            posts: 0,
        };
        let mut again = run("r1-again", "peer-1", RunPhase::Running, "lead");
        again.started_at_ms = 5;
        let runs = vec![
            run("lead", TEAM_LEAD, RunPhase::Running, "lead"),
            run("r1", "peer-1", RunPhase::Succeeded, "lead"),
            again,
        ];
        let view = team_view(
            "tree-1",
            "lead",
            Some(&team),
            &runs,
            &[],
            &[],
            &BTreeSet::new(),
            &|id: &str| id.to_string(),
        )
        .unwrap();
        assert_eq!(view.lanes.len(), 2);
        assert_eq!(
            view.lanes[1].run.as_ref().map(|r| r.id.as_str()),
            Some("r1-again")
        );
        assert_eq!(view.lanes[1].state, LaneState::Working);
        assert_eq!(view.lanes[1].task, "Task of peer-1", "a first run's task");
        let mut runs = runs;
        runs[2].continues = Some("r1".into());
        runs[2].label = "Follow-up: Task of peer-1".into();
        let view = team_view(
            "tree-1",
            "lead",
            Some(&team),
            &runs,
            &[],
            &[],
            &BTreeSet::new(),
            &|id: &str| id.to_string(),
        )
        .unwrap();
        assert_eq!(view.lanes[1].task, "Follow-up: Task of peer-1");
    }

    #[test]
    fn an_exchange_says_what_was_proven_who_waits_and_what_happened() {
        use aidaemon_client_protocol::SeenCheck;
        let mut lead_member = member(TEAM_LEAD, None, TeamMemberState::Running, "lead");
        lead_member.waiting_on = Some("peer-1".into());
        let team = TeamSummary {
            tree: "tree-1".into(),
            session_id: "app:s1".into(),
            lead_agent: "lead-agent".into(),
            members: vec![
                lead_member,
                member("peer-1", Some(TEAM_LEAD), TeamMemberState::Running, "r1"),
            ],
            posts: 1,
        };
        let mut lead = run("lead", TEAM_LEAD, RunPhase::Running, "lead");
        lead.wrote = vec!["/w/a.py".into()];
        let mut helper = run("r1", "peer-1", RunPhase::Running, "lead");
        helper.started_at_ms = 3;
        helper.tokens = Some(1_000);
        lead.tokens = Some(500);
        let runs = vec![lead.clone(), helper.clone()];
        let view = |runs: &[RunSummary], posts: &[&BoardPost]| {
            team_view(
                "tree-1",
                "lead",
                Some(&team),
                runs,
                posts,
                &[],
                &BTreeSet::new(),
                &|id: &str| id.to_string(),
            )
            .unwrap()
        };
        let waiting = view(&runs, &[]);
        assert_eq!(waiting.lanes[0].state, LaneState::Waiting);
        assert_eq!(waiting.lanes[0].waiting_for.as_deref(), Some("Helper"));
        assert_eq!(
            waiting.verdict,
            Some(Verdict::NotChecked),
            "a change, nothing ran"
        );
        assert_eq!(waiting.tokens, Some(1_500));

        let check = |passed, failures| SeenCheck {
            command: "pytest".into(),
            passed: Some(passed),
            failures,
        };
        let mut failing = runs.clone();
        failing[1].seen_checks = vec![check(false, 3)];
        let v = view(&failing, &[]);
        assert_eq!(
            v.verdict,
            Some(Verdict::Failing {
                check: "pytest".into(),
                by: "Helper".into()
            })
        );
        assert_eq!(v.lanes[1].failing, Some(("pytest".into(), 3)));

        let mut passing = runs.clone();
        passing[1].seen_checks = vec![check(true, 1)];
        let notice = BoardPost {
            tree: "tree-1".into(),
            session_id: "app:s1".into(),
            seq: 1,
            from: aidaemon_client_protocol::TEAM_DAEMON.into(),
            to: None,
            topic: "same file".into(),
            body: "a.py written by both".into(),
            untrusted: false,
            at_ms: Some(2),
            lead_run: Some("lead".into()),
        };
        let v = view(&passing, &[&notice]);
        assert_eq!(
            v.verdict,
            Some(Verdict::Passed {
                checks: vec!["pytest".into()],
                by: vec!["Helper".into()]
            })
        );
        assert_eq!(v.notices, vec!["a.py written by both".to_string()]);
        let kinds: Vec<&str> = v
            .moments
            .iter()
            .map(|m| match &m.kind {
                MomentKind::Joined { .. } => "joined",
                MomentKind::RanAgain { .. } => "again",
                MomentKind::Posted { .. } => "posted",
                MomentKind::Ended { .. } => "ended",
            })
            .collect();
        assert_eq!(kinds, vec!["posted", "joined"]);
    }

    #[test]
    fn a_runs_exchange_key_names_its_team_and_lead_run() {
        let lead = run("lead-2", TEAM_LEAD, RunPhase::Running, "lead-2");
        let peer = run("r1", "peer-1", RunPhase::Running, "lead-2");
        assert_eq!(exchange_key(&lead), exchange_key(&peer));
        let mut alone = lead.clone();
        alone.team = None;
        assert_eq!(exchange_key(&alone), None);
    }
}

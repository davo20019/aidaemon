//! A coding agents' team as its owner sees it and as it is kept: every
//! change to a [`PeerTree`] (a member joining, starting, ending; a post on
//! its board) is written to the store as it happens and reported to the
//! runtime's watcher (the Client Gateway), so the owner's apps show the team
//! live and a restart or a crash loses none of it.
//!
//! One writer task handles every tree's changes in the order they came, and
//! reads the tree's roster when it writes: a change that raced another is
//! written as the tree stands, never as an older copy.

use std::sync::{Arc, Weak};

use aidaemon_channels::turns::{BoardPostChange, TeamChange, TeamMember, TeamMemberState};
use aidaemon_coding_agents::peer::{
    BoardMessage, PeerRecord, PeerState, PeerTree, PeerTreeObserver, PeerTreeSnapshot,
    PeerWorkspaceMode, ROOT_PEER_ID,
};
use aidaemon_tools::services::{TeamPostRecord, TeamRecord};
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;
use tracing::warn;

use super::CliAgentTool;

/// A tree's own bookkeeping, as kept in its team's record.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(super) struct TeamBookkeeping {
    pub(super) next_peer_num: usize,
    pub(super) next_seq: u64,
    pub(super) owner_seen: u64,
    /// Members writing the same files, as the daemon saw it.
    #[serde(default)]
    pub(super) overlaps: Vec<aidaemon_coding_agents::peer::PeerOverlap>,
    /// What each member wrote, by exchange.
    #[serde(default)]
    pub(super) writes: Vec<aidaemon_coding_agents::peer::PeerWrites>,
    /// Questions members asked the owner.
    #[serde(default)]
    pub(super) questions: Vec<aidaemon_coding_agents::peer::OwnerQuestion>,
    /// The agents that led the team before its lead now.
    #[serde(default)]
    pub(super) earlier_leads: Vec<aidaemon_coding_agents::peer::EarlierLead>,
}

/// One change for the writer.
enum TeamWrite {
    /// Write and report the tree's roster as it stands when written.
    Roster(Arc<TeamWatch>),
    /// Keep and report one post, then the roster (its count changed).
    Post(Arc<TeamWatch>, BoardMessage, Option<String>),
    /// Every change before this one is written.
    Flushed(tokio::sync::oneshot::Sender<()>),
}

/// Where one tree's changes go: its conversation and lead, for the record.
pub(super) struct TeamWatch {
    tree: Weak<PeerTree>,
    session_id: String,
    lead_agent: String,
    writes: mpsc::UnboundedSender<TeamWrite>,
    /// The tool whose runs its members' waits are shown on.
    tool: Weak<CliAgentTool>,
    /// The roster as last reported: an unchanged one is not reported again.
    reported: std::sync::Mutex<Option<TeamChange>>,
}

/// The observer set on a tree ([`TeamWriter::watch`]).
struct TeamObserver(Arc<TeamWatch>);

impl PeerTreeObserver for TeamObserver {
    fn posted(&self, tree: &PeerTree, message: &BoardMessage) {
        let lead_run = tree.peer(ROOT_PEER_ID).and_then(|root| root.run_id);
        let _ = self
            .0
            .writes
            .send(TeamWrite::Post(self.0.clone(), message.clone(), lead_run));
    }

    fn member_changed(&self, tree: &PeerTree, peer: &PeerRecord) {
        // What a member waits on reads on its run's row, from the typed wait.
        if let Some(run) = peer.run_id.as_deref()
            && let Some(tool) = self.0.tool.upgrade()
            && let Some(runs) = tool.runs.get()
        {
            let words = peer
                .waiting_on
                .as_ref()
                .map(|on| wait_words(tree, runs, on));
            runs.waiting(run, words);
        }
        let _ = self.0.writes.send(TeamWrite::Roster(self.0.clone()));
    }
}

/// What a run blocked on `on` reads as on its row: who or what it waits
/// for, named as the owner reads them.
fn wait_words(
    tree: &PeerTree,
    runs: &crate::run_state::RunStates,
    on: &aidaemon_coding_agents::peer::PeerWait,
) -> String {
    use aidaemon_coding_agents::peer::PeerWait;
    match on {
        PeerWait::Member { peer } => {
            let member = tree.peer(peer);
            let name = member
                .as_ref()
                .and_then(|member| member.run_id.as_deref())
                .and_then(|run| runs.get(run))
                .and_then(|run| run.agent)
                .or_else(|| member.map(|member| member.agent))
                .unwrap_or_else(|| peer.clone());
            format!("Waiting for {name}")
        }
        PeerWait::Board => "Waiting for new posts on the board".to_string(),
        PeerWait::Conversation { label, .. } => match short_label(label) {
            Some(label) => format!("Waiting for {label} to answer"),
            None => "Waiting for another conversation to answer".to_string(),
        },
    }
}

/// A conversation's name short enough for a row: its first few words.
fn short_label(label: &str) -> Option<String> {
    const MAX: usize = 32;
    let label = label.trim();
    if label.is_empty() {
        return None;
    }
    if label.chars().count() <= MAX {
        return Some(label.to_string());
    }
    let cut: String = label.chars().take(MAX).collect();
    // At the last word that fits, so no word is cut in two (unless the
    // first word alone is longer than the row).
    let cut = match cut.rfind(char::is_whitespace) {
        Some(at) if at > 0 => &cut[..at],
        _ => cut.as_str(),
    };
    Some(format!(
        "{}…",
        cut.trim_end_matches(|c: char| c.is_whitespace() || c == ',' || c == '.')
    ))
}

/// The daemon's team writer: owns the ordered queue of every tree's changes.
pub(super) struct TeamWriter {
    writes: mpsc::UnboundedSender<TeamWrite>,
    /// The tool whose runs its trees' members' waits are shown on.
    tool: Weak<CliAgentTool>,
    /// Every tree it watches, by id, while it lives: what a note the owner
    /// sends one member is kept on.
    trees: std::sync::Mutex<std::collections::HashMap<String, Weak<PeerTree>>>,
}

impl TeamWriter {
    /// Start the writer task for `tool`'s trees.
    pub(super) fn start(tool: Weak<CliAgentTool>) -> Self {
        let (writes, mut queue) = mpsc::unbounded_channel::<TeamWrite>();
        let writer_tool = tool.clone();
        tokio::spawn(async move {
            let tool = writer_tool;
            while let Some(write) = queue.recv().await {
                let Some(tool) = tool.upgrade() else {
                    break;
                };
                match write {
                    TeamWrite::Roster(watch) => watch.roster(&tool).await,
                    TeamWrite::Post(watch, message, lead_run) => {
                        watch.post(&tool, &message, lead_run).await;
                        watch.roster(&tool).await;
                    }
                    TeamWrite::Flushed(done) => {
                        let _ = done.send(());
                    }
                }
            }
        });
        Self {
            writes,
            tool,
            trees: Default::default(),
        }
    }

    /// The tree `id`, while it lives.
    pub(super) fn tree(&self, id: &str) -> Option<Arc<PeerTree>> {
        let mut trees = self.trees.lock().unwrap_or_else(|e| e.into_inner());
        trees.retain(|_, tree| tree.strong_count() > 0);
        trees.get(id).and_then(Weak::upgrade)
    }

    /// Keep and report `tree`'s changes from now on, as a team of
    /// conversation `session_id` led by `lead_agent`.
    pub(super) fn watch(&self, tree: &Arc<PeerTree>, session_id: &str, lead_agent: &str) {
        let watch = Arc::new(TeamWatch {
            tree: Arc::downgrade(tree),
            session_id: session_id.to_string(),
            lead_agent: lead_agent.to_string(),
            writes: self.writes.clone(),
            tool: self.tool.clone(),
            reported: std::sync::Mutex::new(None),
        });
        tree.set_observer(Arc::new(TeamObserver(watch)));
        self.trees
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(tree.id().to_string(), Arc::downgrade(tree));
    }

    /// Keep `tree`'s roster as it stands now, and return once it and
    /// every change before it are written.
    pub(super) async fn keep_roster(
        &self,
        tree: &Arc<PeerTree>,
        session_id: &str,
        lead_agent: &str,
    ) {
        let watch = Arc::new(TeamWatch {
            tree: Arc::downgrade(tree),
            session_id: session_id.to_string(),
            lead_agent: lead_agent.to_string(),
            writes: self.writes.clone(),
            tool: self.tool.clone(),
            reported: std::sync::Mutex::new(None),
        });
        let _ = self.writes.send(TeamWrite::Roster(watch));
        self.flushed().await;
    }

    /// Return once every change sent so far is written.
    pub(super) async fn flushed(&self) {
        let (done, written) = tokio::sync::oneshot::channel();
        if self.writes.send(TeamWrite::Flushed(done)).is_ok() {
            let _ = written.await;
        }
    }

    /// Keep `tree` whole now (its roster and every post it holds): a tree
    /// read back from an older record, written once in the new one.
    pub(super) fn keep_whole(&self, tree: &Arc<PeerTree>, session_id: &str, lead_agent: &str) {
        let watch = Arc::new(TeamWatch {
            tree: Arc::downgrade(tree),
            session_id: session_id.to_string(),
            lead_agent: lead_agent.to_string(),
            writes: self.writes.clone(),
            tool: self.tool.clone(),
            reported: std::sync::Mutex::new(None),
        });
        for message in tree.snapshot().board {
            let _ = self
                .writes
                .send(TeamWrite::Post(watch.clone(), message, None));
        }
        let _ = self.writes.send(TeamWrite::Roster(watch));
    }
}

/// Whether a tree is a team yet: its lead delegated or posted. A lead alone
/// is no team, and is neither kept nor shown.
pub(super) fn is_team(snapshot: &PeerTreeSnapshot) -> bool {
    snapshot.peers.len() > 1 || snapshot.next_seq > 1
}

impl TeamWatch {
    async fn roster(&self, tool: &CliAgentTool) {
        let Some(tree) = self.tree.upgrade() else {
            return;
        };
        let snapshot = tree.roster_snapshot();
        if !is_team(&snapshot) {
            return;
        }
        let runs = tool.run_handles().runs;
        let lead_run = snapshot
            .peers
            .iter()
            .find(|peer| peer.peer_id == ROOT_PEER_ID)
            .and_then(|root| root.run_id.clone());
        for peer in &snapshot.peers {
            if let Some(run) = &peer.run_id {
                runs.set_team(run, &snapshot.id, &peer.peer_id, lead_run.as_deref());
            }
        }
        let change = team_change(&self.session_id, &self.lead_agent, &snapshot);
        {
            let mut reported = self.reported.lock().unwrap_or_else(|e| e.into_inner());
            // Reported only when something the owner sees changed; kept
            // whole either way (a peer's folder matters to a resume).
            if reported.as_ref() != Some(&change) {
                runs.report_team(&change);
                *reported = Some(change);
            }
        }
        let record = TeamRecord {
            tree_id: snapshot.id.clone(),
            session_id: self.session_id.clone(),
            lead_agent: self.lead_agent.clone(),
            data: serde_json::to_string(&TeamBookkeeping {
                next_peer_num: snapshot.next_peer_num,
                next_seq: snapshot.next_seq,
                owner_seen: snapshot.owner_seen.unwrap_or(0),
                overlaps: snapshot.overlaps.clone(),
                writes: snapshot.writes.clone(),
                questions: snapshot.questions.clone(),
                earlier_leads: snapshot.earlier_leads.clone(),
            })
            .unwrap_or_default(),
            members: snapshot
                .peers
                .iter()
                .map(|peer| {
                    (
                        peer.peer_id.clone(),
                        serde_json::to_string(peer).unwrap_or_default(),
                    )
                })
                .collect(),
        };
        if let Err(error) = tool.state.save_team(&record).await {
            warn!(%error, tree = %snapshot.id, "Could not keep a coding agents' team");
        }
    }

    async fn post(&self, tool: &CliAgentTool, message: &BoardMessage, lead_run: Option<String>) {
        let Some(tree) = self.tree.upgrade() else {
            return;
        };
        let record = TeamPostRecord {
            tree_id: tree.id().to_string(),
            seq: message.seq,
            lead_run: lead_run.clone(),
            at_ms: message.at_ms,
            data: serde_json::to_string(message).unwrap_or_default(),
        };
        if let Err(error) = tool.state.add_team_post(&record).await {
            warn!(%error, tree = %tree.id(), "Could not keep a post on a team's board");
        }
        tool.run_handles().runs.report_post(&BoardPostChange {
            session_id: self.session_id.clone(),
            tree: tree.id().to_string(),
            seq: message.seq,
            from: message.from_peer.clone(),
            to: message.to_peer.clone(),
            topic: message.topic.clone(),
            body: message.body.clone(),
            untrusted: message.untrusted,
            at_ms: message.at_ms,
            lead_run,
        });
    }
}

/// Member `peer_id`'s run `run_id` ended: keep on the tree the files it
/// wrote (each relative to the top of its repository, a copy of its own
/// having its own top, else to its member's folder; resolved first, as the
/// same folder can be written two ways: macOS's `/tmp` is `/private/tmp`),
/// and post to the board each file another member of the same exchange
/// wrote too. The tree keeps what each member wrote, as a run's own record
/// goes once it ends; each overlap is kept once.
pub(super) fn note_overlaps(
    runs: &crate::run_state::RunStates,
    tree: &PeerTree,
    peer_id: &str,
    run_id: &str,
) {
    let Some(mine) = runs.get(run_id) else {
        return;
    };
    note_files(runs, tree, peer_id, run_id, &mine.wrote);
}

/// Member `peer_id`'s run `run_id` wrote `paths`: keep them on the tree
/// and post each new overlap ([`note_overlaps`]), as the write happens or
/// as the run ends.
pub(super) fn note_files(
    runs: &crate::run_state::RunStates,
    tree: &PeerTree,
    peer_id: &str,
    run_id: &str,
    paths: &[String],
) {
    let Some(me) = tree.peer(peer_id) else {
        return;
    };
    let Some(mine) = runs.get(run_id) else {
        return;
    };
    let exchange = mine.team.as_ref().and_then(|t| t.lead_run.clone());
    let resolve = |path: &str| -> std::path::PathBuf {
        std::fs::canonicalize(path).unwrap_or_else(|_| std::path::PathBuf::from(path))
    };
    let folder = me.working_dir.as_deref().map(resolve);
    let files: Vec<String> = paths
        .iter()
        .map(|path| {
            let resolved = resolve(path);
            resolved
                .ancestors()
                .skip(1)
                .find(|dir| dir.join(".git").exists())
                .map(std::path::Path::to_path_buf)
                .or_else(|| folder.clone())
                .and_then(|top| {
                    resolved
                        .strip_prefix(&top)
                        .ok()
                        .map(|p| p.to_string_lossy().into_owned())
                })
                .unwrap_or_else(|| path.clone())
        })
        .collect();
    let name = |peer: &str| -> String {
        let agent = if peer == peer_id {
            mine.agent.clone().unwrap_or_else(|| me.agent.clone())
        } else {
            tree.peer(peer).map(|p| p.agent).unwrap_or_default()
        };
        format!(
            "{agent} ({})",
            aidaemon_coding_agents::peer::shown_peer_id(peer)
        )
    };
    for overlap in tree.note_writes(peer_id, exchange, &files) {
        let names: Vec<String> = overlap.peers.iter().map(|p| name(p)).collect();
        let body = format!(
            "{} written by both {}. Before building on it, each should read the other's change.",
            overlap.files.join(", "),
            names.join(" and ")
        );
        if let Err(why) = tree.post_system_message(None, OVERLAP_TOPIC, body) {
            warn!(%why, "Could not post an overlap to a team's board");
        }
    }
}

/// Of `paths`, those a git repository tracks (each asked in its own
/// folder): changed files that are the work, not what a build left.
pub(super) async fn tracked(paths: &[String]) -> Vec<String> {
    let mut tracked = Vec::new();
    for path in paths {
        let path_ref = std::path::Path::new(path);
        let (Some(dir), Some(name)) = (path_ref.parent(), path_ref.file_name()) else {
            continue;
        };
        let known = tokio::process::Command::new("git")
            .arg("-C")
            .arg(dir)
            .args(["ls-files", "--error-unmatch", "--"])
            .arg(name)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .await
            .is_ok_and(|status| status.success());
        if known {
            tracked.push(path.clone());
        }
    }
    tracked
}

/// The topic of the daemon's post about members writing the same file (a
/// marker the daemon itself writes).
pub(super) const OVERLAP_TOPIC: &str = "same file";

/// The team as its watcher reads it.
fn team_change(session_id: &str, lead_agent: &str, snapshot: &PeerTreeSnapshot) -> TeamChange {
    TeamChange {
        session_id: session_id.to_string(),
        tree: snapshot.id.clone(),
        lead_agent: lead_agent.to_string(),
        posts: snapshot.next_seq.saturating_sub(1),
        members: snapshot.peers.iter().map(team_member).collect(),
        overlaps: snapshot
            .overlaps
            .iter()
            .map(|o| aidaemon_channels::turns::TeamOverlap {
                files: o.files.clone(),
                peers: o.peers.clone(),
                lead_run: o.lead_run.clone(),
            })
            .collect(),
        questions: snapshot
            .questions
            .iter()
            .map(|q| aidaemon_channels::turns::TeamQuestion {
                seq: q.seq,
                from: q.from.clone(),
                question: q.question.clone(),
                options: q.options.clone(),
                lead_run: q.lead_run.clone(),
                answered: q.answered,
            })
            .collect(),
    }
}

fn team_member(peer: &PeerRecord) -> TeamMember {
    TeamMember {
        peer: peer.peer_id.clone(),
        parent: peer.parent_peer_id.clone(),
        agent: peer.agent.clone(),
        title: peer.title.clone(),
        state: match peer.state {
            PeerState::Queued => TeamMemberState::Queued,
            PeerState::Running => TeamMemberState::Running,
            PeerState::Completed => TeamMemberState::Completed,
            PeerState::Failed => TeamMemberState::Failed,
            PeerState::Cancelled => TeamMemberState::Cancelled,
        },
        run: peer.run_id.clone(),
        workspace: match peer.workspace {
            PeerWorkspaceMode::ReadOnly => aidaemon_channels::turns::TeamWorkspace::ReadOnly,
            PeerWorkspaceMode::Worktree => aidaemon_channels::turns::TeamWorkspace::Isolated,
            PeerWorkspaceMode::Subpath => aidaemon_channels::turns::TeamWorkspace::Scoped,
        },
        branch: peer.branch.clone(),
        started_at_ms: peer.started_at_ms,
        ended_at_ms: peer.ended_at_ms,
        waiting_on: peer.waiting_on.as_ref().map(|on| match on {
            aidaemon_coding_agents::peer::PeerWait::Member { peer } => {
                aidaemon_channels::turns::TeamWait::Member(peer.clone())
            }
            aidaemon_coding_agents::peer::PeerWait::Board => {
                aidaemon_channels::turns::TeamWait::Board
            }
            aidaemon_coding_agents::peer::PeerWait::Conversation { label, .. } => {
                aidaemon_channels::turns::TeamWait::Conversation(label.clone())
            }
        }),
    }
}

/// A tree's snapshot from its kept team record: its members, its newest
/// posts and its bookkeeping. `None` when the record cannot be read.
pub(super) fn snapshot_from_record(
    saved: &aidaemon_tools::services::SavedTeam,
) -> Option<PeerTreeSnapshot> {
    let bookkeeping: TeamBookkeeping = serde_json::from_str(&saved.team.data).ok()?;
    let peers: Vec<PeerRecord> = saved
        .team
        .members
        .iter()
        .filter_map(|(_, data)| serde_json::from_str(data).ok())
        .collect();
    let board: Vec<BoardMessage> = saved
        .posts
        .iter()
        .filter_map(|post| serde_json::from_str(&post.data).ok())
        .collect();
    Some(PeerTreeSnapshot {
        id: saved.team.tree_id.clone(),
        peers,
        board,
        next_peer_num: bookkeeping.next_peer_num,
        next_seq: bookkeeping.next_seq,
        owner_seen: Some(bookkeeping.owner_seen),
        overlaps: bookkeeping.overlaps,
        writes: bookkeeping.writes,
        questions: bookkeeping.questions,
        earlier_leads: bookkeeping.earlier_leads,
    })
}

#[cfg(test)]
mod wait_words_tests {
    #[test]
    fn a_long_conversation_name_is_cut_at_a_word() {
        assert_eq!(
            super::short_label("KESTREL-77 conversation. Your codeword is MAPLE-61.").as_deref(),
            Some("KESTREL-77 conversation. Your…")
        );
        assert_eq!(
            super::short_label("Release prep").as_deref(),
            Some("Release prep")
        );
        assert_eq!(super::short_label("  ").as_deref(), None);
    }
}

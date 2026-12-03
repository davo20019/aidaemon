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

    fn member_changed(&self, _tree: &PeerTree, _peer: &PeerRecord) {
        let _ = self.0.writes.send(TeamWrite::Roster(self.0.clone()));
    }
}

/// The daemon's team writer: owns the ordered queue of every tree's changes.
pub(super) struct TeamWriter {
    writes: mpsc::UnboundedSender<TeamWrite>,
    /// Every tree it watches, by id, while it lives: what a note the owner
    /// sends one member is kept on.
    trees: std::sync::Mutex<std::collections::HashMap<String, Weak<PeerTree>>>,
}

impl TeamWriter {
    /// Start the writer task for `tool`'s trees.
    pub(super) fn start(tool: Weak<CliAgentTool>) -> Self {
        let (writes, mut queue) = mpsc::unbounded_channel::<TeamWrite>();
        tokio::spawn(async move {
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
fn is_team(snapshot: &PeerTreeSnapshot) -> bool {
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

/// Member `peer_id`'s run `run_id` ended: post to the board each file it
/// wrote that another member of the same exchange wrote too (paths
/// compared under each member's own folder, so members working in copies
/// of their own compare alike). The daemon's post, once per pair.
pub(super) fn note_overlaps(
    runs: &crate::run_state::RunStates,
    tree: &PeerTree,
    peer_id: &str,
    run_id: &str,
) {
    let Some(me) = tree.peer(peer_id) else {
        return;
    };
    let Some(mine) = runs.get(run_id) else {
        return;
    };
    let exchange = mine.team.as_ref().and_then(|t| t.lead_run.clone());
    // Each path relative to the top of its repository (a worktree's own
    // top for a member working in a copy), else to its member's folder;
    // resolved first, as the same folder can be written two ways (macOS's
    // `/tmp` is `/private/tmp`).
    let resolve = |path: &str| -> std::path::PathBuf {
        std::fs::canonicalize(path).unwrap_or_else(|_| std::path::PathBuf::from(path))
    };
    let repository_top = |path: &std::path::Path| -> Option<std::path::PathBuf> {
        path.ancestors()
            .skip(1)
            .find(|dir| dir.join(".git").exists())
            .map(std::path::Path::to_path_buf)
    };
    let relative = |paths: &[String], dir: Option<&str>| -> Vec<String> {
        let dir = dir.map(resolve);
        paths
            .iter()
            .map(|path| {
                let resolved = resolve(path);
                repository_top(&resolved)
                    .or_else(|| dir.clone())
                    .and_then(|top| {
                        resolved
                            .strip_prefix(&top)
                            .ok()
                            .map(|p| p.to_string_lossy().into_owned())
                    })
                    .unwrap_or_else(|| path.clone())
            })
            .collect()
    };
    let my_files = relative(&mine.wrote, me.working_dir.as_deref());
    let my_files: Vec<String> = {
        let mut all = my_files;
        for run in runs.for_chat(&mine.chat).into_iter().filter(|run| {
            run.id != mine.id
                && run.team.as_ref().is_some_and(|t| {
                    t.tree == tree.id() && t.peer == peer_id && t.lead_run == exchange
                })
        }) {
            for file in relative(&run.wrote, me.working_dir.as_deref()) {
                if !all.contains(&file) {
                    all.push(file);
                }
            }
        }
        all
    };
    if my_files.is_empty() {
        return;
    }
    // A member by the name its agent goes by ("Codex") and its id on the
    // board, which the agents use.
    let name = |peer: &PeerRecord, run: &crate::run_state::RunState| {
        format!(
            "{} ({})",
            run.agent.clone().unwrap_or_else(|| peer.agent.clone()),
            aidaemon_coding_agents::peer::shown_peer_id(&peer.peer_id)
        )
    };
    // Every run of the exchange, a member's earlier ones too (one resumed
    // to re-check what it wrote).
    let exchange_runs: Vec<crate::run_state::RunState> = runs
        .for_chat(&mine.chat)
        .into_iter()
        .filter(|run| {
            run.team
                .as_ref()
                .is_some_and(|t| t.tree == tree.id() && t.lead_run == exchange)
        })
        .collect();
    for other in tree.peers() {
        if other.peer_id == peer_id {
            continue;
        }
        let wrote: Vec<String> = exchange_runs
            .iter()
            .filter(|run| run.team.as_ref().is_some_and(|t| t.peer == other.peer_id))
            .flat_map(|run| run.wrote.iter().cloned())
            .collect();
        let Some(theirs) = exchange_runs
            .iter()
            .filter(|run| run.team.as_ref().is_some_and(|t| t.peer == other.peer_id))
            .max_by_key(|run| run.started_at)
        else {
            continue;
        };
        let their_files = relative(&wrote, other.working_dir.as_deref());
        let both: Vec<&String> = my_files
            .iter()
            .filter(|file| their_files.contains(file))
            .collect();
        if both.is_empty() {
            continue;
        }
        let files = both
            .iter()
            .map(|f| f.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        // The typed record the owner's apps show; the post is the agents'
        // copy, in words they read.
        let mut peers = vec![me.peer_id.clone(), other.peer_id.clone()];
        peers.sort();
        let fresh = tree.note_overlap(aidaemon_coding_agents::peer::PeerOverlap {
            files: both.iter().map(|f| (*f).clone()).collect(),
            peers,
            lead_run: exchange.clone(),
        });
        if !fresh {
            continue;
        }
        let body = format!(
            "{files} written by both {} and {}. Before building on it, each should read the \
             other's change.",
            name(&me, &mine),
            name(&other, &theirs)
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
    })
}

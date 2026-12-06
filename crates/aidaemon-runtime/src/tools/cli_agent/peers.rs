//! Multi-CLI peer coordination for [`CliAgentTool`], built on
//! [`aidaemon_coding_agents::peer`] and [`aidaemon_mcp::LocalMcpServer`].
//!
//! Works identically whether AIDaemon's LLM is in the loop or bypassed in
//! direct-agent mode (`SessionModelSetting::agent`): the daemon hosts a single
//! loopback [`LocalMcpServer`] and injects a scoped MCP endpoint into each CLI
//! run so CLIs can delegate subtasks (in git worktrees, read-only, or narrowed
//! subpaths), exchange messages, resume finished peers, and coordinate through
//! a shared tree board with zero AIDaemon LLM calls.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex as StdMutex, Weak};
use std::time::Duration;

use aidaemon_coding_agents::McpEndpoint;
use aidaemon_coding_agents::peer::{
    PeerAgentInfo, PeerLaunchRequest, PeerLaunchResult, PeerLauncher, PeerLimits, PeerMcpContext,
    PeerMcpHandler, PeerRunStatus, PeerState, PeerTree, PeerWorkspaceMode,
    coordination_prompt_hint,
};
use aidaemon_mcp::{LocalMcpServer, McpToolHandler, ScopedEndpoint, ServerMeta};
use aidaemon_tools::backend::BackendKind;
use aidaemon_tools::{ExecutionBackend, ExecutionRequest};
use async_trait::async_trait;
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc};
use tracing::{info, warn};

use super::shared_files;
use super::{CliAgentTool, CliWorkspaceMode, StatusUpdate, cli_agent_task_id, cli_run_id};

/// Shared permit holder for a running CLI so a blocking peer wait can park its
/// concurrency slot and avoid pool deadlocks.
#[derive(Clone)]
pub(super) struct PermitSlot {
    permit: Arc<StdMutex<Option<OwnedSemaphorePermit>>>,
    limiter: Arc<Semaphore>,
    finished: Arc<AtomicBool>,
    in_flight_waits: Arc<AtomicUsize>,
}

impl PermitSlot {
    pub(super) fn new(
        permit: OwnedSemaphorePermit,
        limiter: Arc<Semaphore>,
        finished: Arc<AtomicBool>,
        in_flight_waits: Arc<AtomicUsize>,
    ) -> Self {
        Self {
            permit: Arc::new(StdMutex::new(Some(permit))),
            limiter,
            finished,
            in_flight_waits,
        }
    }

    /// Release the held permit while the owning CLI blocks inside a peer MCP
    /// call, and pause its idle/wall-clock timer until the returned guard drops.
    pub(super) fn park(&self) -> ParkedPermitGuard {
        self.in_flight_waits.fetch_add(1, Ordering::AcqRel);
        let dropped = self.permit.lock().unwrap_or_else(|e| e.into_inner()).take();
        drop(dropped);
        ParkedPermitGuard { slot: self.clone() }
    }

    /// Release any held permit when the run exits.
    pub(super) fn release(&self) {
        let dropped = self.permit.lock().unwrap_or_else(|e| e.into_inner()).take();
        drop(dropped);
    }
}

/// RAII guard restoring a parked permit and unpausing idle timeouts on drop.
pub(super) struct ParkedPermitGuard {
    slot: PermitSlot,
}

impl Drop for ParkedPermitGuard {
    fn drop(&mut self) {
        self.slot.in_flight_waits.fetch_sub(1, Ordering::AcqRel);
        if self.slot.finished.load(Ordering::Acquire) {
            return;
        }
        if let Ok(permit) = self.slot.limiter.clone().try_acquire_owned() {
            let mut guard = self.slot.permit.lock().unwrap_or_else(|e| e.into_inner());
            if !self.slot.finished.load(Ordering::Acquire) {
                *guard = Some(permit);
            }
            return;
        }
        let slot = self.slot.clone();
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async move {
                if let Ok(permit) = slot.limiter.clone().acquire_owned().await {
                    let mut guard = slot.permit.lock().unwrap_or_else(|e| e.into_inner());
                    if !slot.finished.load(Ordering::Acquire) {
                        *guard = Some(permit);
                    }
                }
            });
        }
    }
}

/// Daemon-wide peer coordination service attached to a [`CliAgentTool`].
pub(super) struct PeerCoordinator {
    tool: Weak<CliAgentTool>,
    mcp: PeerMcpContext,
    limits: PeerLimits,
    /// The daemon's inbox, where a file outside a run's folders (a
    /// screenshot in a temp folder) is staged for delivery; unset, no peer
    /// can send files.
    pub(super) file_inbox: std::sync::OnceLock<PathBuf>,
    /// What the other conversations of a run's project are doing
    /// (`list_conversations`); unset, no run can ask.
    pub(super) conversations:
        std::sync::OnceLock<Arc<dyn aidaemon_coding_agents::conversations::ProjectConversations>>,
    /// Each conversation's coordination tree for its lead agent, which the
    /// conversation's next run of that lead continues: its board and finished
    /// peers carry over from one exchange to the next.
    conversation_trees: StdMutex<HashMap<ConversationLead, Arc<PeerTree>>>,
    /// Keeps and reports every tree's changes ([`super::team`]).
    pub(super) team: super::team::TeamWriter,
    /// Each kept tree's latest lead handler, by tree id: how the owner's
    /// message to a member reaches it as part of its team.
    leads: StdMutex<HashMap<String, TreeLead>>,
    /// Messages between conversations ([`super::conversation_messages`]).
    pub(super) messages: super::conversation_messages::ConversationMessages,
}

/// Whether a conversation's tree led by `lead_agent` is the one its owner
/// talks to now: the conversation's chosen agent (`current`), or any when it
/// chose none (the daemon's own agent delegates).
pub(super) fn lead_is_current(current: Option<&str>, lead_agent: &str) -> bool {
    current.is_none_or(|agent| agent == lead_agent)
}

/// A tree and its latest lead handler ([`PeerCoordinator::owner_to_member`]).
type TreeLead = (Arc<PeerTree>, Arc<PeerMcpHandler>);

/// The most conversations whose trees are kept for a later exchange.
const KEPT_CONVERSATION_TREES: usize = 64;

/// A conversation and the lead agent its runs coordinate from.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(super) struct ConversationLead {
    pub(super) session_id: String,
    pub(super) agent: String,
}

/// Whether a root run continues its conversation's tree.
pub(super) struct TreeContinuity {
    pub(super) lead: ConversationLead,
    /// The owner asked for a fresh start: a new tree takes the old one's place.
    pub(super) fresh: bool,
    /// The run's id, recorded on the continued tree's root.
    pub(super) run_id: String,
    /// The agent that led the conversation before the owner made this
    /// one its lead (`SessionModelSetting::took_over_from`): the group goes
    /// on under this lead once that agent's run has ended
    /// ([`PeerCoordinator::move_team_to`]), with that agent in it as a member.
    pub(super) took_over_from: Option<String>,
    /// That agent's last run as lead: its session as a member.
    pub(super) took_over_run: Option<String>,
}

impl PeerCoordinator {
    /// Bind a local loopback MCP server and construct a coordinator using
    /// `bridge_exe` + `bridge_args` as the stdio MCP bridge command.
    pub(super) async fn start(
        tool: Weak<CliAgentTool>,
        bridge_exe: String,
        bridge_args: Vec<String>,
        limits: PeerLimits,
    ) -> std::io::Result<Arc<Self>> {
        let server = LocalMcpServer::bind(
            ServerMeta::new("aidaemon-peers", env!("CARGO_PKG_VERSION")).with_instructions(
                "Coordinate subtasks, shared board notes, and peer messages across CLI coding agents.",
            ),
        )
        .await?;
        let mcp = PeerMcpContext::new(server, bridge_exe, bridge_args);
        let team = super::team::TeamWriter::start(tool.clone());
        Ok(Arc::new(Self {
            team,
            tool,
            mcp,
            limits,
            file_inbox: std::sync::OnceLock::new(),
            conversations: std::sync::OnceLock::new(),
            conversation_trees: StdMutex::new(HashMap::new()),
            leads: StdMutex::new(HashMap::new()),
            messages: Default::default(),
        }))
    }

    /// The [`PeerTree`] and a scoped MCP endpoint for a root CLI run: its
    /// conversation's tree for this lead when `continuity` says the run
    /// continues it and that tree can continue (same folder, nothing of it
    /// still running), else a fresh one, kept for the conversation's next run.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn start_root_tree(
        self: &Arc<Self>,
        root_agent: &str,
        root_title: &str,
        root_ctx: PeerRootContext,
        available_agents: &[String],
        continuity: Option<TreeContinuity>,
    ) -> RootPeerSession {
        if let Some(c) = continuity.as_ref().filter(|c| !c.fresh) {
            self.move_team_to(c, root_ctx.working_dir.as_deref());
        }
        // The owner's own message (a chat turn of theirs started this run):
        // the conversation may be woken by other conversations again.
        if root_ctx.owner_watches && root_ctx.turn.is_some() {
            self.messages.owner_wrote(&root_ctx.session_id);
        }
        let continued = continuity.as_ref().filter(|c| !c.fresh).and_then(|c| {
            let kept = self
                .conversation_trees
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&c.lead)
                .cloned()?;
            let same_folder = kept.peer("peer-root").is_some_and(|root| {
                super::conversation_worktree::same_folder_of(
                    root.working_dir.as_deref(),
                    root_ctx.working_dir.as_deref(),
                )
            });
            (same_folder && kept.continue_root_as(root_agent, c.run_id.clone())).then_some(kept)
        });
        let continued_any = continued.is_some();
        let conversation_lead = continuity.as_ref().map(|c| c.lead.clone());
        if let Some(tree) = &continued {
            info!(tree_id = %tree.id(), session_id = %root_ctx.session_id, agent = %root_agent, "A lead run continues its conversation's peer tree");
        }
        let tree = continued.unwrap_or_else(|| {
            let tree = PeerTree::new(
                root_agent,
                root_title,
                root_ctx.working_dir.clone(),
                self.limits,
            );
            self.team.watch(&tree, &root_ctx.session_id, root_agent);
            tree
        });
        // The agent that led before stays in the group as a member: here
        // when its own group could not go on under this lead (it had none,
        // or it still runs and this run waits behind it).
        if let Some(c) = continuity.as_ref().filter(|c| !c.fresh)
            && let Some(before) = c.took_over_from.as_deref()
            && before != root_agent
        {
            tree.join_earlier_lead(before, c.took_over_run.clone());
        }
        // A run queued behind its conversation's running lead takes that
        // tree when it starts ([`ActivePeerBinding::adopt_conversation_tree`]):
        // until then the conversation keeps it.
        let rebind = continuity
            .as_ref()
            .filter(|c| !continued_any && !c.fresh)
            .map(|c| {
                Arc::new(RootRebind {
                    coord: self.clone(),
                    root_ctx: root_ctx.clone(),
                    continuity: TreeContinuity {
                        lead: c.lead.clone(),
                        fresh: false,
                        run_id: c.run_id.clone(),
                        took_over_from: c.took_over_from.clone(),
                        took_over_run: c.took_over_run.clone(),
                    },
                    owner_post_seq: std::sync::OnceLock::new(),
                })
            });
        if let Some(continuity) = continuity {
            let mut kept = self
                .conversation_trees
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let lead_running = kept.get(&continuity.lead).is_some_and(|tree| {
                tree.peer("peer-root")
                    .is_some_and(|root| !root.state.is_terminal())
            });
            if lead_running && !continued_any && !continuity.fresh {
                // Leave the running lead's tree as the conversation's. The
                // owner's new message also goes to that lead now, with its
                // next coordination result: this run starts only once the
                // lead ends, and the lead should not work that long without
                // it.
                // A turn another conversation's message woke is not the
                // owner's message (its mark is the daemon's own): it waits
                // for the lead to end instead.
                if root_ctx.owner_watches
                    && let Some(message) = root_ctx.lead_task.as_deref().filter(|task| {
                        !task.starts_with(super::conversation_messages::WOKEN_BY_CONVERSATION_MARK)
                    })
                    && let Some(running) = kept.get(&continuity.lead)
                {
                    match running.post_owner_message(message) {
                        Ok(posted) => {
                            if let Some(rebind) = rebind.as_ref() {
                                let _ = rebind.owner_post_seq.set(posted.seq);
                            }
                            info!(
                                tree_id = %running.id(),
                                seq = posted.seq,
                                "The owner's message reached its conversation's running lead"
                            )
                        }
                        Err(why) => {
                            warn!(%why, "The owner's message could not reach the running lead")
                        }
                    }
                }
            } else {
                Self::keep_conversation_tree(&mut kept, continuity.lead, tree.clone());
            }
        }
        let (launcher, handler, permit_slots) = self.lead_on(&tree, root_ctx);
        let (endpoint, scoped) = self.mcp.endpoint_for(handler);
        let prompt_hint = coordination_prompt_hint("peer-root", None, available_agents);
        RootPeerSession {
            tree,
            endpoint,
            scoped,
            prompt_hint,
            permit_slots,
            launcher,
            rebind,
            conversation: conversation_lead.map(|lead| (self.clone(), lead)),
        }
    }

    /// Keep `tree` as `lead`'s conversation tree, within the kept bound.
    fn keep_conversation_tree(
        kept: &mut HashMap<ConversationLead, Arc<PeerTree>>,
        lead: ConversationLead,
        tree: Arc<PeerTree>,
    ) {
        if kept.len() >= KEPT_CONVERSATION_TREES && !kept.contains_key(&lead) {
            // Drop the one whose lead ended longest ago: it is on record and
            // comes back when its conversation goes on. A tree whose lead
            // still runs is never dropped (it saves when its lead ends), so
            // with every lead running the bound gives way instead.
            let idle = kept
                .iter()
                .filter_map(|(lead, tree)| {
                    let root = tree.peer("peer-root")?;
                    root.state
                        .is_terminal()
                        .then(|| (root.ended_at_ms.unwrap_or(0), lead.clone()))
                })
                .min_by_key(|(ended, _)| *ended)
                .map(|(_, lead)| lead);
            if let Some(idle) = idle {
                kept.remove(&idle);
            }
        }
        kept.insert(lead, tree);
    }

    /// The owner switched `continuity`'s conversation to its lead from
    /// another agent ([`TreeContinuity::took_over_from`]): that agent's team
    /// (its members, their sessions, its board and open questions) becomes
    /// this lead's, so the conversation keeps one team whoever leads it.
    /// Only a team whose lead run has ended and that nothing of still runs
    /// moves (a lead still working keeps its own; a run queued behind it
    /// tries again as it starts). The tree is continued under the new lead
    /// by [`PeerTree::continue_root_as`]; its record follows its lead.
    /// Whether it moved. Load the earlier agent's team first
    /// ([`Self::load_conversation_tree`]) when the daemon may have restarted.
    fn move_team_to(&self, continuity: &TreeContinuity, working_dir: Option<&str>) -> bool {
        let Some(from) = continuity
            .took_over_from
            .as_deref()
            .filter(|from| *from != continuity.lead.agent)
        else {
            return false;
        };
        let from_lead = ConversationLead {
            session_id: continuity.lead.session_id.clone(),
            agent: from.to_string(),
        };
        let mut kept = self
            .conversation_trees
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let Some(tree) = kept.get(&from_lead).cloned() else {
            return false;
        };
        // Only a team that can go on under this lead here moves: one whose
        // lead worked in another folder stays its own agent's (moved, then
        // replaced by a fresh tree, its members, board and questions were
        // lost).
        let same_folder = tree
            .peer(aidaemon_coding_agents::peer::ROOT_PEER_ID)
            .is_some_and(|root| {
                super::conversation_worktree::same_folder_of(
                    root.working_dir.as_deref(),
                    working_dir,
                )
            });
        if !tree.can_continue() || !same_folder {
            return false;
        }
        kept.remove(&from_lead);
        Self::keep_conversation_tree(&mut kept, continuity.lead.clone(), tree.clone());
        drop(kept);
        self.team
            .watch(&tree, &continuity.lead.session_id, &continuity.lead.agent);
        info!(tree_id = %tree.id(), session_id = %continuity.lead.session_id, from = %from, to = %continuity.lead.agent, "A conversation's team goes to the agent the owner switched it to");
        true
    }

    /// `lead`'s tree while its lead runs.
    pub(super) fn running_tree(&self, lead: &ConversationLead) -> Option<Arc<PeerTree>> {
        self.conversation_trees
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(lead)
            .filter(|tree| {
                tree.peer(aidaemon_coding_agents::peer::ROOT_PEER_ID)
                    .is_some_and(|root| !root.state.is_terminal())
            })
            .cloned()
    }

    /// The settings key `lead`'s kept tree is saved under.
    fn conversation_tree_key(lead: &ConversationLead) -> String {
        crate::state::peer_tree_settings_key(&lead.session_id, &lead.agent)
    }

    /// Bring `lead`'s kept team back after a restart, when no tree is kept
    /// in memory: a later run of the lead continues it. A tree kept in
    /// memory whose team has no record (its conversation was wiped) goes.
    /// A tree saved the old way (one settings entry) is moved into the
    /// team records the first time it is read.
    pub(super) async fn load_conversation_tree(&self, lead: &ConversationLead) {
        let kept = self
            .conversation_trees
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(lead)
            .cloned();
        let lead_running = kept.as_ref().is_some_and(|tree| {
            tree.peer("peer-root")
                .is_some_and(|root| !root.state.is_terminal())
        });
        if lead_running {
            return;
        }
        let Some(tool) = self.tool.upgrade() else {
            return;
        };
        let saved = match tool
            .state
            .conversation_team(&lead.session_id, &lead.agent, self.limits.max_messages)
            .await
        {
            Ok(saved) => saved,
            Err(error) => {
                tracing::warn!(%error, "Could not read a conversation's coding agents' team");
                return;
            }
        };
        let legacy_key = Self::conversation_tree_key(lead);
        let legacy = if saved.is_none() {
            tool.state.get_setting(&legacy_key).await.ok().flatten()
        } else {
            None
        };
        if saved.is_some() && kept.is_some() {
            return;
        }
        let snapshot = match (saved, legacy) {
            (Some(saved), _) => super::team::snapshot_from_record(&saved),
            (None, Some(legacy)) => {
                serde_json::from_str::<aidaemon_coding_agents::peer::PeerTreeSnapshot>(&legacy).ok()
            }
            (None, None) => {
                // A kept tree that is a team has a record; one without was
                // wiped with its conversation. A lead alone has none and
                // nothing to continue.
                if let Some(kept) = kept {
                    let mut trees = self
                        .conversation_trees
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    if trees.get(lead).is_some_and(|tree| Arc::ptr_eq(tree, &kept)) {
                        trees.remove(lead);
                        info!(session_id = %lead.session_id, "A conversation's tree with no team on record is dropped");
                    }
                }
                return;
            }
        };
        let Some(tree) = snapshot.and_then(|snapshot| PeerTree::restore(snapshot, self.limits))
        else {
            tracing::warn!(session_id = %lead.session_id, "A conversation's kept team could not be read back");
            return;
        };
        self.team.watch(&tree, &lead.session_id, &lead.agent);
        if tool
            .state
            .get_setting(&legacy_key)
            .await
            .ok()
            .flatten()
            .is_some()
        {
            // Moved into the team records, whole, once.
            self.team.keep_whole(&tree, &lead.session_id, &lead.agent);
            self.team.flushed().await;
            if let Err(error) = tool.state.delete_setting(&legacy_key).await {
                tracing::warn!(%error, "Could not drop a conversation's old peer-tree entry");
            }
        }
        info!(tree_id = %tree.id(), session_id = %lead.session_id, agent = %lead.agent, "Restored a conversation's coding agents' team");
        let mut kept = self
            .conversation_trees
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !kept.contains_key(lead) {
            Self::keep_conversation_tree(&mut kept, lead.clone(), tree);
        }
    }

    /// Keep `tree` as `lead`'s now (its record is otherwise written as it
    /// changes): a lead run ended.
    pub(super) async fn save_conversation_tree(
        &self,
        lead: &ConversationLead,
        tree: &Arc<PeerTree>,
    ) {
        let current = self
            .conversation_trees
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(lead)
            .is_some_and(|kept| Arc::ptr_eq(kept, tree));
        if current {
            self.team
                .keep_roster(tree, &lead.session_id, &lead.agent)
                .await;
        }
    }

    /// The conversation leads whose kept team tree holds a question to the
    /// owner not yet answered.
    pub(super) fn leads_waiting_on_owner(&self) -> Vec<ConversationLead> {
        self.conversation_trees
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|(_, tree)| tree.questions().iter().any(|q| !q.answered))
            .map(|(lead, _)| lead.clone())
            .collect()
    }

    /// Drop every tree kept in memory, as a restart does.
    #[cfg(test)]
    pub(super) fn forget_conversation_trees(&self) {
        self.conversation_trees
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.leads.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }

    /// The lead's launcher and MCP handler on `tree`.
    #[allow(clippy::type_complexity)]
    fn lead_on(
        &self,
        tree: &Arc<PeerTree>,
        root_ctx: PeerRootContext,
    ) -> (
        Arc<RuntimePeerLauncher>,
        Arc<dyn McpToolHandler>,
        Arc<StdMutex<HashMap<String, PermitSlot>>>,
    ) {
        let permit_slots: Arc<StdMutex<HashMap<String, PermitSlot>>> =
            Arc::new(StdMutex::new(HashMap::new()));
        let launcher = Arc::new(RuntimePeerLauncher {
            tool: self.tool.clone(),
            tree: tree.clone(),
            root: Arc::new(root_ctx),
            permit_slots: permit_slots.clone(),
            worktrees: StdMutex::new(Vec::new()),
            files_sent: AtomicUsize::new(0),
            sent_files: StdMutex::new(Vec::new()),
            started: std::time::SystemTime::now(),
        });
        let lead = PeerMcpHandler::new(
            tree.clone(),
            "peer-root",
            launcher.clone(),
            self.mcp.clone(),
        );
        // Kept for the trees still kept, and this one.
        let kept: Vec<String> = self
            .conversation_trees
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|tree| tree.id().to_string())
            .collect();
        {
            let mut leads = self.leads.lock().unwrap_or_else(|e| e.into_inner());
            leads.retain(|id, _| kept.contains(id));
            leads.insert(tree.id().to_string(), (tree.clone(), lead.clone()));
        }
        let handler: Arc<dyn McpToolHandler> = lead;
        (launcher, handler, permit_slots)
    }

    /// The owner writes to member `peer_id` of tree `tree_id`: through the
    /// team, so it goes on as that member ([`PeerMcpHandler::owner_message`]).
    /// `None` when the tree's lead is no longer known here.
    pub(super) async fn owner_to_member(
        &self,
        tree_id: &str,
        peer_id: &str,
        body: &str,
    ) -> Option<Result<aidaemon_coding_agents::peer::OwnerDelivery, String>> {
        let lead = self
            .leads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(tree_id)
            .map(|(_, lead)| lead.clone())?;
        Some(lead.owner_message(peer_id, body).await)
    }

    /// The team member (not a lead) whose latest run is one of `runs`, as
    /// (tree id, peer id): for a run the daemon no longer holds in memory.
    pub(super) fn member_of_run(&self, runs: &[&str]) -> Option<(String, String)> {
        let leads = self.leads.lock().unwrap_or_else(|e| e.into_inner());
        leads.iter().find_map(|(id, (tree, _))| {
            tree.snapshot()
                .peers
                .into_iter()
                .find(|peer| {
                    peer.peer_id != aidaemon_coding_agents::peer::ROOT_PEER_ID
                        && peer
                            .run_id
                            .as_deref()
                            .is_some_and(|run| runs.contains(&run))
                })
                .map(|peer| (id.clone(), peer.peer_id))
        })
    }

    /// The tool this coordinator serves, for work that outlives the call
    /// that began it (a queued run's start).
    pub(super) fn tool(&self) -> Weak<CliAgentTool> {
        self.tool.clone()
    }

    /// The latest run of `lead` itself in its conversation's kept team (read
    /// back from its records when the daemon restarted since), if it has one.
    /// A team another agent took over keeps its earlier leads' runs
    /// ([`PeerTree::earlier_lead_run`]): an agent that led one of the
    /// conversation's teams kept in memory before is found there.
    pub(super) async fn lead_run(&self, lead: &ConversationLead) -> Option<String> {
        self.load_conversation_tree(lead).await;
        let kept = self
            .conversation_trees
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(root) = kept
            .get(lead)
            .and_then(|tree| tree.peer(aidaemon_coding_agents::peer::ROOT_PEER_ID))
            .filter(|root| root.agent == lead.agent)
        {
            return root.run_id;
        }
        kept.iter()
            .filter(|(other, _)| other.session_id == lead.session_id)
            .find_map(|(_, tree)| tree.earlier_lead_run(&lead.agent))
    }

    /// The team agent `from` led in conversation `session_id` before the
    /// owner switched it to `to`: still kept as `from`'s, or already
    /// `to`'s ([`Self::move_team_to`]). `None` when `from` led no team there.
    pub(super) async fn switched_team(
        &self,
        session_id: &str,
        from: &str,
        to: &str,
    ) -> Option<Arc<PeerTree>> {
        for agent in [from, to] {
            let lead = ConversationLead {
                session_id: session_id.to_string(),
                agent: agent.to_string(),
            };
            self.load_conversation_tree(&lead).await;
            let tree = self
                .conversation_trees
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&lead)
                .cloned();
            let Some(tree) = tree else { continue };
            let led = match tree.peer(aidaemon_coding_agents::peer::ROOT_PEER_ID) {
                Some(root) if root.agent == from => true,
                _ => tree.earlier_leads().iter().any(|lead| lead.agent == from),
            };
            if led && super::team::is_team(&tree.roster_snapshot()) {
                return Some(tree);
            }
        }
        None
    }

    /// The member of one of `session_id`'s kept teams (read back from its
    /// records when the daemon restarted since) whose latest run is one of
    /// `runs`, led by one of `agents`: its tree and peer id.
    pub(super) async fn member_in_conversation(
        &self,
        session_id: &str,
        agents: &[String],
        runs: &[&str],
    ) -> Option<(Arc<PeerTree>, String)> {
        for agent in agents {
            let lead = ConversationLead {
                session_id: session_id.to_string(),
                agent: agent.clone(),
            };
            self.load_conversation_tree(&lead).await;
            let Some(tree) = self
                .conversation_trees
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&lead)
                .cloned()
            else {
                continue;
            };
            let member = tree.peers().into_iter().find(|peer| {
                peer.peer_id != aidaemon_coding_agents::peer::ROOT_PEER_ID
                    && peer
                        .run_id
                        .as_deref()
                        .is_some_and(|run| runs.contains(&run))
            });
            if let Some(member) = member {
                return Some((tree, member.peer_id));
            }
        }
        None
    }

    /// `tree`'s lead handler, kept in memory or brought back with
    /// `root_ctx`: the limits a lead run of its conversation would have now
    /// (read afresh from the owner's settings, never saved with the team, so
    /// a mode lowered since holds).
    pub(super) fn lead_of(
        &self,
        tree: &Arc<PeerTree>,
        root_ctx: PeerRootContext,
    ) -> Arc<PeerMcpHandler> {
        if let Some((_, lead)) = self
            .leads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(tree.id())
        {
            return lead.clone();
        }
        info!(tree_id = %tree.id(), session_id = %root_ctx.session_id, "A team's lead is brought back for the owner's message to a member");
        let _ = self.lead_on(tree, root_ctx);
        self.leads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(tree.id())
            .map(|(_, lead)| lead.clone())
            .expect("lead_on keeps the lead of a kept tree")
    }

    /// Member `peer_id` of tree `tree_id` ended: the owner's messages held
    /// for it go to it ([`PeerMcpHandler::deliver_held`]).
    pub(super) fn deliver_held(&self, tree_id: &str, peer_id: &str) {
        let Some(lead) = self
            .leads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(tree_id)
            .map(|(_, lead)| lead.clone())
        else {
            return;
        };
        let peer_id = peer_id.to_string();
        tokio::spawn(async move {
            match lead.deliver_held(&peer_id).await {
                Some(Ok(run)) => {
                    tracing::info!(peer = %peer_id, %run, "The owner's held message went to its member")
                }
                Some(Err(why)) => {
                    tracing::warn!(peer = %peer_id, %why, "The owner's held message could not go to its member")
                }
                None => {}
            }
        });
    }
}

/// What a lead run that could not continue its conversation's tree when it
/// was prepared (that tree's lead still ran: it was queued behind it) needs
/// to take that tree when it starts.
pub(super) struct RootRebind {
    coord: Arc<PeerCoordinator>,
    root_ctx: PeerRootContext,
    continuity: TreeContinuity,
    /// The owner's message, as posted to the running lead while this run
    /// waited: its board sequence number.
    owner_post_seq: std::sync::OnceLock<u64>,
}

/// What a queued lead run does as it starts ([`ActivePeerBinding::adopt_conversation_tree`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Adoption {
    /// It continues its conversation's tree.
    Moved,
    /// It runs on its own tree.
    Stayed,
    /// The lead it waited behind was shown the owner's message while it
    /// worked and finished: that run answered it, so this one need not run.
    LeadTookMessage,
}

/// Authority and routing context captured from a root CLI run and inherited
/// (strictly narrowed, never widened) by every child peer it spawns.
#[derive(Clone)]
pub(super) struct PeerRootContext {
    /// The lead agent's mode, the most any peer in its tree may run in
    /// (`None`: it may not run delegated work, so neither may its peers).
    pub(super) lead_mode: Option<aidaemon_coding_agents::PermissionMode>,
    pub(super) session_id: String,
    pub(super) grant_session: String,
    pub(super) working_dir: Option<String>,
    pub(super) read_paths: Vec<String>,
    pub(super) write_paths: Vec<String>,
    pub(super) enforce_native_access: bool,
    pub(super) project: Option<aidaemon_core::ProjectRef>,
    pub(super) detached_judge: Option<Arc<crate::approvals::DetachedNestedJudge>>,
    pub(super) spawn_family: Option<crate::authority::SpawnFamily>,
    pub(super) status_tx: Option<mpsc::Sender<StatusUpdate>>,
    /// The run works for the owner in their own private conversation, the
    /// only place its peers may send files (`send_file`).
    pub(super) may_send_files: bool,
    /// What the lead run was asked to do, shown to each peer it starts as
    /// background to its own brief ([`lead_context_header`]).
    pub(super) lead_task: Option<String>,
    /// The lead is the owner's own conversation with its agent (Code mode):
    /// the owner drives and watches what its peers are handed.
    pub(super) owner_watches: bool,
    /// The chat turn the lead runs in, when it runs in one: its peers are
    /// part of it (timed from its request, drawn on its card, answered
    /// after it), though the coordination server starts them on a task of
    /// its own.
    pub(super) turn: Option<aidaemon_channels::turns::TurnOver>,
}

/// Active peer-coordination session attached to a root CLI run.
pub(super) struct RootPeerSession {
    pub(super) tree: Arc<PeerTree>,
    pub(super) endpoint: McpEndpoint,
    pub(super) scoped: ScopedEndpoint,
    pub(super) prompt_hint: String,
    pub(super) permit_slots: Arc<StdMutex<HashMap<String, PermitSlot>>>,
    pub(super) launcher: Arc<RuntimePeerLauncher>,
    /// Set when the run may still take its conversation's tree at start.
    pub(super) rebind: Option<Arc<RootRebind>>,
    /// The conversation whose tree this run leads, saved when it ends.
    pub(super) conversation: Option<(Arc<PeerCoordinator>, ConversationLead)>,
}

/// Active peer metadata carried by a running CLI (root or child) so its
/// concurrency permit can be parked during blocking peer waits and its subtree
/// cancelled when it ends or is cancelled.
#[derive(Clone)]
pub(super) struct ActivePeerBinding {
    pub(super) tree: Arc<PeerTree>,
    pub(super) peer_id: String,
    pub(super) permit_slots: Arc<StdMutex<HashMap<String, PermitSlot>>>,
    pub(super) is_root: bool,
    pub(super) launcher: Option<Arc<RuntimePeerLauncher>>,
    pub(super) branch: Option<String>,
    /// A lead run's way onto its conversation's tree at start.
    pub(super) rebind: Option<Arc<RootRebind>>,
    /// The conversation whose tree a lead run leads, saved when it ends.
    pub(super) conversation: Option<(Arc<PeerCoordinator>, ConversationLead)>,
    /// A member's coordinator, for the owner's messages held for it.
    pub(super) coord: Option<Weak<PeerCoordinator>>,
}

/// How much of the lead's task a peer it starts is shown.
const LEAD_TASK_CHARS: usize = 2_000;

/// `brief` after what the peer's lead was asked (`lead_task`, cut to
/// [`LEAD_TASK_CHARS`]), marked as background so the brief stays the task.
pub(super) fn lead_context_header(lead_task: &str, brief: &str) -> String {
    let lead_task = lead_task.trim();
    if lead_task.is_empty() {
        return brief.to_string();
    }
    let mut shown: String = lead_task.chars().take(LEAD_TASK_CHARS).collect();
    if shown.len() < lead_task.len() {
        shown.push_str("…[cut]");
    }
    format!(
        "## What your lead was asked (background only; do your own task below)\n{shown}\n\n\
         ## Your task\n{}",
        brief.trim()
    )
}

/// How much of each board post a lead run's result keeps.
const PEER_RECORD_BODY_CHARS: usize = 2_000;
/// How much of the board, all posts together, a lead run's result keeps.
const PEER_RECORD_BOARD_CHARS: usize = 16_000;

impl ActivePeerBinding {
    /// A lead run starting: move it onto its conversation's tree when it
    /// was prepared on a fresh one only because that tree's lead still ran
    /// (it was queued behind it) and that tree can now go on. `scoped` is
    /// the endpoint the run's agent connects with: it now reaches the
    /// conversation's tree. Whether it moved.
    pub(super) fn adopt_conversation_tree(&mut self, scoped: &ScopedEndpoint) -> Adoption {
        let Some(plan) = self.rebind.take() else {
            return Adoption::Stayed;
        };
        if !self.is_root || self.tree.acted() {
            return Adoption::Stayed;
        }
        // The agent the owner switched from has ended by now: its team is
        // this lead's from here.
        plan.coord
            .move_team_to(&plan.continuity, plan.root_ctx.working_dir.as_deref());
        let kept = plan
            .coord
            .conversation_trees
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&plan.continuity.lead)
            .cloned();
        let Some(kept) = kept.filter(|kept| !Arc::ptr_eq(kept, &self.tree)) else {
            return Adoption::Stayed;
        };
        // The lead was shown the owner's message mid-run (a coordination
        // result carried it) and then finished: its answer covers it. A
        // lead that failed or stopped did not, so this run goes on.
        let lead_completed = kept
            .peer("peer-root")
            .is_some_and(|root| root.state == aidaemon_coding_agents::peer::PeerState::Completed);
        if lead_completed
            && plan
                .owner_post_seq
                .get()
                .is_some_and(|seq| kept.owner_seen() >= *seq)
        {
            info!(tree_id = %kept.id(), "The running lead took the owner's message; its queued run is not needed");
            return Adoption::LeadTookMessage;
        }
        let same_folder = kept.peer("peer-root").is_some_and(|root| {
            super::conversation_worktree::same_folder_of(
                root.working_dir.as_deref(),
                plan.root_ctx.working_dir.as_deref(),
            )
        });
        if !same_folder
            || !kept.continue_root_as(&plan.continuity.lead.agent, plan.continuity.run_id.clone())
        {
            // It stays on its own tree; once the conversation's lead has
            // ended, that tree is the one the next exchange continues.
            let kept_lead_ended = kept
                .peer("peer-root")
                .is_none_or(|root| root.state.is_terminal());
            if kept_lead_ended {
                PeerCoordinator::keep_conversation_tree(
                    &mut plan
                        .coord
                        .conversation_trees
                        .lock()
                        .unwrap_or_else(|e| e.into_inner()),
                    plan.continuity.lead.clone(),
                    self.tree.clone(),
                );
            }
            return Adoption::Stayed;
        }
        let (launcher, handler, permit_slots) = plan.coord.lead_on(&kept, plan.root_ctx.clone());
        scoped.rebind(handler);
        // A permit the run already holds moves with it.
        let held: Vec<(String, PermitSlot)> = self
            .permit_slots
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .drain()
            .collect();
        permit_slots
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .extend(held);
        info!(tree_id = %kept.id(), session_id = %plan.root_ctx.session_id, "A queued lead run continues its conversation's peer tree");
        self.tree = kept;
        self.launcher = Some(launcher);
        self.permit_slots = permit_slots;
        Adoption::Moved
    }

    /// The tree's record for a lead run's result (every peer and board
    /// post): its own report only summarizes them, and this is what its
    /// caller can quote. `None` for a peer, or a tree with nothing in it.
    pub(super) fn lead_record(&self) -> Option<String> {
        if !self.is_root {
            return None;
        }
        let mut record = self
            .tree
            .record(PEER_RECORD_BODY_CHARS, PEER_RECORD_BOARD_CHARS);
        let sent = self
            .launcher
            .as_ref()
            .map(|launcher| {
                launcher
                    .sent_files
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone()
            })
            .unwrap_or_default();
        if !sent.is_empty() {
            let text = record.get_or_insert_with(String::new);
            text.push_str("Files sent to the conversation:\n");
            for (peer, file, caption) in sent {
                text.push_str(&format!("- {file} by {peer}"));
                if !caption.is_empty() {
                    text.push_str(&format!(" (caption: {caption})"));
                }
                text.push('\n');
            }
        }
        record
    }

    /// Whether a lead run acted through its tree: launched a peer, posted
    /// to the board or sent a file. Such a run changed things outside its
    /// folders even when it could not edit them.
    pub(super) fn acted(&self) -> bool {
        self.is_root
            && (self.tree.acted()
                || self.launcher.as_ref().is_some_and(|launcher| {
                    !launcher
                        .sent_files
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .is_empty()
                }))
    }

    pub(super) fn register_permit(&self, slot: PermitSlot) {
        self.permit_slots
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(self.peer_id.clone(), slot);
    }

    pub(super) fn unregister_permit(&self) {
        if let Some(slot) = self
            .permit_slots
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&self.peer_id)
        {
            slot.release();
        }
    }

    /// Run `run_id` of this binding's peer ended without starting (stopped
    /// while queued, its process could not start, or a lead it waited
    /// behind took its message): its record ends with it, and a lead's
    /// tree is kept as one whose lead is not running.
    pub(super) async fn never_started(
        &self,
        run_id: &str,
        end: &crate::run_state::RunEnd,
        report: &str,
    ) {
        use aidaemon_coding_agents::peer::{PeerState, PeerUpdate};
        self.unregister_permit();
        let state = match end {
            crate::run_state::RunEnd::Succeeded => PeerState::Completed,
            crate::run_state::RunEnd::Stopped(_) => PeerState::Cancelled,
            crate::run_state::RunEnd::Failed(_) => PeerState::Failed,
        };
        self.tree.update_peer(
            &self.peer_id,
            PeerUpdate {
                state,
                run_id: Some(run_id.to_string()),
                working_dir: None,
                branch: None,
                output: Some(report.to_string()),
                resumable: Some(false),
            },
        );
        self.save_conversation_tree().await;
    }

    /// A lead run ended: keep its conversation's tree across a restart,
    /// and wake the conversation with the messages from other
    /// conversations its lead was not shown.
    pub(super) async fn save_conversation_tree(&self) {
        if let Some((coord, lead)) = &self.conversation {
            coord.save_conversation_tree(lead, &self.tree).await;
            if self.is_root {
                coord.wake_with_unshown(lead, self.tree.take_conversation_messages());
            }
        }
    }

    /// Cancel any still-running descendant peers when a root CLI (run
    /// `run_id`) ends or is cancelled. Once the next run of its conversation
    /// continued the tree, the root is that run's: only this run's worktrees
    /// are released (it continued only after all of this run's peers ended).
    pub(super) async fn cleanup_children(&self, run_id: &str) {
        if !self.is_root {
            return;
        }
        let Some(launcher) = self.launcher.as_ref() else {
            self.tree.cancel_subtree(&self.peer_id);
            return;
        };
        let continued_by_another = self
            .tree
            .peer(&self.peer_id)
            .and_then(|root| root.run_id)
            .is_some_and(|root_run| root_run != run_id);
        if continued_by_another {
            launcher.release_worktrees().await;
            return;
        }
        let runs = self.tree.cancel_subtree(&self.peer_id);
        for (peer_id, run_id) in runs {
            if peer_id == self.peer_id {
                continue;
            }
            let _ = launcher.cancel(&run_id).await;
        }
        launcher.release_worktrees().await;
    }
}

/// Why run `task_id` stopped when its agent's plan ran out of usage (its
/// run record's typed end), in the run's own words.
fn out_of_usage(tool: &CliAgentTool, task_id: &str) -> Option<String> {
    let state = tool.run_handles().runs.get(&cli_run_id(task_id))?;
    let view = state.view();
    view.out_of_usage.and(view.reason)
}

/// A launch one peer asked for, as the asker's run records it.
struct HandOff {
    requested_by: String,
    /// The launched agent's name in plain words ("Codex").
    agent: String,
    /// It resumes a peer that had finished (`message_peer` with `resume`).
    follow_up: bool,
}

/// Whether a run that has not finished holds a claim on `folder` or a folder
/// inside it.
async fn folder_in_use(tool: &CliAgentTool, folder: &str) -> bool {
    let running = tool.running.lock().await;
    let claims = super::claims::lock_claims(&tool.working_dir_claims);
    claims.iter().any(|(dir, held)| {
        super::claims::holds(folder, dir)
            && held.iter().any(|claim| {
                running
                    .get(&claim.task_id)
                    .is_some_and(|agent| !agent.finished.load(Ordering::Acquire))
            })
    })
}

/// Those of `paths` (relative ones under `cwd`), as canonical files, that
/// were created at or after `since`: each is a root that admits only itself, what a run made outside its folders, an
/// agent's own scratch space (`agy`'s session folder, a temp file). Matched by
/// creation time, so a long-lived file a run only changed (shell history, a
/// browser profile) is not one; a system that does not record creation times
/// matches none. Secrets are refused later wherever they are.
pub(super) fn created_since(
    paths: &[String],
    cwd: Option<&Path>,
    since: std::time::SystemTime,
) -> Vec<PathBuf> {
    paths
        .iter()
        .filter_map(|requested| {
            let expanded = PathBuf::from(shellexpand::tilde(requested.trim()).as_ref());
            let path = match (expanded.is_absolute(), cwd) {
                (false, Some(dir)) => dir.join(expanded),
                _ => expanded,
            };
            let canonical = dunce::canonicalize(&path).ok()?;
            let metadata = std::fs::metadata(&canonical).ok()?;
            let created = metadata.created().ok()?;
            (metadata.is_file() && created >= since).then_some(canonical)
        })
        .collect()
}

/// Host [`PeerLauncher`] implementation bridging [`PeerMcpHandler`] directly
/// onto [`CliAgentTool`].
pub(super) struct RuntimePeerLauncher {
    tool: Weak<CliAgentTool>,
    tree: Arc<PeerTree>,
    root: Arc<PeerRootContext>,
    permit_slots: Arc<StdMutex<HashMap<String, PermitSlot>>>,
    /// Worktrees provisioned in this tree, released when its root ends.
    worktrees: StdMutex<Vec<PeerWorktree>>,
    /// Files this tree's peers sent to the conversation.
    files_sent: AtomicUsize,
    /// Each file sent: the peer, the file's name and its caption.
    sent_files: StdMutex<Vec<(String, String, String)>>,
    /// When the lead run began: files created since are the run's own.
    started: std::time::SystemTime,
}

impl RuntimePeerLauncher {
    /// Lend this tree's lead's folder claim to conversation `to` until the
    /// returned guard drops ([`super::state::RunningCliAgent::lent_to`]).
    async fn lend_folder(&self, tool: &CliAgentTool, to: &str) -> Option<FolderLoan> {
        let run = self
            .tree
            .peer(aidaemon_coding_agents::peer::ROOT_PEER_ID)?
            .run_id?;
        let task = super::state::cli_agent_task_id(&run)?.to_string();
        let lent_to = tool.running.lock().await.get(&task)?.lent_to.clone();
        *lent_to.lock().unwrap_or_else(|e| e.into_inner()) = Some(to.to_string());
        // A run of that conversation waiting for the folder looks again.
        tool.claims_changed.notify_waiters();
        Some(FolderLoan {
            lent_to,
            claims_changed: tool.claims_changed.clone(),
        })
    }

    /// Release every worktree this tree provisioned (its root has ended).
    pub(super) async fn release_worktrees(&self) {
        let worktrees =
            std::mem::take(&mut *self.worktrees.lock().unwrap_or_else(|e| e.into_inner()));
        let Ok(tool) = self.upgrade_tool() else {
            return;
        };
        let tree = self.tree.clone();
        for worktree in worktrees {
            // A run still working in it (the owner's follow-up to the peer,
            // which outlives this tree's root) keeps it until that run ends:
            // released now, its folder would vanish under it.
            if folder_in_use(&tool, &worktree.path).await {
                info!(
                    worktree = %worktree.path,
                    "A peer worktree is still in use: released once its run ends"
                );
                let tool = tool.clone();
                let tree = tree.clone();
                tokio::spawn(async move {
                    while folder_in_use(&tool, &worktree.path).await {
                        let changed = tool.claims_changed.notified();
                        tokio::select! {
                            () = changed => {}
                            () = tokio::time::sleep(Duration::from_secs(10)) => {}
                        }
                    }
                    match release_peer_worktree(tool.backend.as_ref(), &worktree).await {
                        Ok(released) => post_kept_apart(&tree, &worktree, &released),
                        Err(error) => {
                            tracing::warn!(%error, worktree = %worktree.path, "Could not release a peer worktree");
                        }
                    }
                });
                continue;
            }
            match release_peer_worktree(tool.backend.as_ref(), &worktree).await {
                Ok(released) => post_kept_apart(&tree, &worktree, &released),
                Err(error) => {
                    tracing::warn!(%error, worktree = %worktree.path, "Could not release a peer worktree");
                }
            }
        }
    }

    pub(super) fn upgrade_tool(&self) -> Result<Arc<CliAgentTool>, String> {
        self.tool
            .upgrade()
            .ok_or_else(|| "CLI agent runtime is no longer available".to_string())
    }

    /// The folder `peer_id` works in: its own, else the root run's.
    fn peer_dir(&self, peer_id: &str) -> Option<String> {
        self.tree
            .peer(peer_id)
            .and_then(|peer| peer.working_dir)
            .or_else(|| self.root.working_dir.clone())
    }

    /// Those of `paths` created since this lead run started ([`created_since`]): files the run made, wherever its agents
    /// keep their scratch files, may be sent or shared like its own.
    fn made_by_run_roots(&self, caller_peer_id: &str, paths: &[String]) -> Vec<PathBuf> {
        let cwd = self.peer_dir(caller_peer_id).map(PathBuf::from);
        created_since(paths, cwd.as_deref(), self.started)
    }

    /// What this tree's runs may read: the root run's folders and its
    /// peers' worktrees.
    fn run_roots(&self) -> Vec<PathBuf> {
        let mut roots: Vec<PathBuf> = self
            .root
            .working_dir
            .iter()
            .chain(self.root.read_paths.iter())
            .chain(self.root.write_paths.iter())
            .map(PathBuf::from)
            .collect();
        roots.extend(
            self.worktrees
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .map(|worktree| PathBuf::from(&worktree.path)),
        );
        roots
    }

    /// Keep `hand_off`, which started run `run_id`, in the record of the
    /// run that asked for it (a `peer_run` event): its steps show the
    /// hand-off by the agent's name and open that run.
    async fn record_hand_off(&self, tool: &CliAgentTool, hand_off: &HandOff, run_id: &str) {
        let Some(asker_run) = self
            .tree
            .peer(&hand_off.requested_by)
            .and_then(|peer| peer.run_id)
        else {
            return;
        };
        let Ok(Some(asker)) = tool.state.cli_agent_run(&asker_run).await else {
            return;
        };
        // After the asker's latest event: events are read by `seq`, then
        // in the order they were kept.
        let seq = tool
            .state
            .get_cli_agent_events(asker.invocation)
            .await
            .ok()
            .and_then(|events| events.iter().map(|event| event.seq).max())
            .unwrap_or(0);
        let data = serde_json::json!({
            "run_id": run_id,
            "agent": hand_off.agent,
            "follow_up": hand_off.follow_up,
        });
        if let Err(error) = tool
            .state
            .record_cli_agent_event(asker.invocation, seq, "peer_run", &data.to_string())
            .await
        {
            tracing::warn!(%error, "Could not keep a hand-off in the asking run's record");
        }
    }

    /// `agent` as a recipient of shared files, working in `folder`: the
    /// root run in its own mode, a peer in its mode held to the root's.
    fn recipient(
        &self,
        tool: &CliAgentTool,
        agent: &str,
        is_root: bool,
        folder: Option<String>,
    ) -> shared_files::Recipient {
        let cap = if is_root { None } else { self.root.lead_mode };
        shared_files::Recipient {
            folder: folder.map(PathBuf::from),
            reads_anywhere: tool.reads_anywhere(agent, self.root.enforce_native_access, cap),
        }
    }

    /// Check `paths`, which `caller_peer_id` shares, and tell `recipients`
    /// where they are ([`shared_files::share`]): the note for them. A peer
    /// may share what its tree may read, the owner's uploads (the daemon's
    /// inbox) and scratch files in a temp folder.
    async fn share_into(
        &self,
        caller_peer_id: &str,
        paths: &[String],
        recipients: Vec<shared_files::Recipient>,
    ) -> Result<String, String> {
        let mut roots = self.run_roots();
        roots.extend(self.made_by_run_roots(caller_peer_id, paths));
        if let Some(inbox) = self
            .upgrade_tool()?
            .peer_coord
            .get()
            .and_then(|coord| coord.file_inbox.get().cloned())
        {
            roots.push(inbox);
        }
        let cwd = self.peer_dir(caller_peer_id).map(PathBuf::from);
        let sources = shared_files::check_sources(paths, cwd.as_deref(), Some(&roots))?;
        let note = tokio::task::spawn_blocking(move || shared_files::share(&sources, &recipients))
            .await
            .map_err(|error| format!("sharing the files failed: {error}"))??;
        info!(
            peer_id = %caller_peer_id,
            files = paths.len(),
            "Peer shared files"
        );
        Ok(note)
    }
}

#[async_trait]
impl PeerLauncher for RuntimePeerLauncher {
    async fn available_agents(&self) -> Vec<PeerAgentInfo> {
        let Ok(tool) = self.upgrade_tool() else {
            return Vec::new();
        };
        // Each agent's usage, as of the last minute (bounded: a slow answer
        // only leaves its note out).
        let names: Vec<String> = tool
            .tools
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .keys()
            .cloned()
            .collect();
        drop(
            tokio::time::timeout(
                std::time::Duration::from_secs(5),
                futures::future::join_all(
                    names
                        .iter()
                        .map(|name| crate::tools::agent_mode::usage_of(name)),
                ),
            )
            .await,
        );
        let entries: Vec<(String, String)> = {
            let map = tool.tools.read().unwrap_or_else(|e| e.into_inner());
            // An agent that said it cannot work (a dropped plan, a signed-out
            // account) or whose plan is out of usage is not offered: a lead
            // would only be refused. One running low says so.
            let mut list: Vec<(String, String)> = map
                .iter()
                .filter(|(name, _)| crate::tools::agent_mode::can_take_work(name))
                .map(|(name, entry)| {
                    let description = match crate::tools::agent_mode::low_usage_note(name) {
                        Some(note) => format!("{} {note}", entry.description),
                        None => entry.description.clone(),
                    };
                    (name.clone(), description)
                })
                .collect();
            list.sort_by(|a, b| a.0.cmp(&b.0));
            list
        };
        entries
            .into_iter()
            .map(|(name, description)| PeerAgentInfo { name, description })
            .collect()
    }

    async fn launch(&self, request: PeerLaunchRequest) -> Result<PeerLaunchResult, String> {
        if request.cancel.is_cancelled() {
            return Err("peer launch cancelled before start".to_string());
        }
        let tool = self.upgrade_tool()?;
        if tool.backend.kind() != BackendKind::Local {
            return Err("peer CLI coordination requires a local execution backend".to_string());
        }
        if tool.configured_tool(&request.agent).is_none() {
            let names: Vec<String> = tool
                .tool_names
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            return Err(format!(
                "unknown CLI agent `{}`; configured agents: {}",
                request.agent,
                names.join(", ")
            ));
        }

        // Resolve workspace strictly within the root run's authority.
        let (workspace_mode, working_dir, read_paths, write_paths, branch) = match request.workspace
        {
            PeerWorkspaceMode::ReadOnly => (
                CliWorkspaceMode::ReadOnly,
                self.root.working_dir.clone(),
                self.root.read_paths.clone(),
                Vec::new(),
                None,
            ),
            PeerWorkspaceMode::Worktree => {
                // A worktree peer writes: a lead with no write authority
                // (a read-only run) cannot hand one out.
                if self.root.write_paths.is_empty() && self.root.enforce_native_access {
                    return Err(
                        "lead CLI has no write authority; use workspace=\"read_only\"".to_string(),
                    );
                }
                let existing = request
                    .continue_run
                    .as_ref()
                    .and_then(|_| self.tree.peer(&request.peer_id));
                let kept_dir = existing
                    .as_ref()
                    .and_then(|p| p.working_dir.clone())
                    .filter(|dir| Path::new(dir).is_dir());
                if let Some(dir) = kept_dir {
                    // Resuming a worktree peer whose worktree is still there.
                    let branch = existing.and_then(|p| p.branch);
                    (
                        CliWorkspaceMode::ReadWrite,
                        Some(dir.clone()),
                        vec![dir.clone()],
                        vec![dir],
                        branch,
                    )
                } else if let Some(earlier) = existing
                    .as_ref()
                    .and_then(|p| p.working_dir.clone().zip(p.branch.clone()))
                {
                    // Its worktree was released when an earlier lead run
                    // ended: check its branch out again (fresh, when the
                    // branch held nothing and was deleted).
                    let base = self.root.working_dir.as_deref().ok_or_else(|| {
                        "workspace=\"worktree\" requires the lead CLI to have a git working directory"
                            .to_string()
                    })?;
                    let worktree = restore_peer_worktree(
                        tool.backend.as_ref(),
                        base,
                        &request.tree_id,
                        &request.peer_id,
                        &earlier.1,
                    )
                    .await?;
                    let (wt_path, branch_name) = (worktree.path.clone(), worktree.branch.clone());
                    self.worktrees
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(worktree);
                    (
                        CliWorkspaceMode::ReadWrite,
                        Some(wt_path.clone()),
                        vec![wt_path.clone()],
                        vec![wt_path],
                        Some(branch_name),
                    )
                } else {
                    let base = self.root.working_dir.as_deref().ok_or_else(|| {
                        "workspace=\"worktree\" requires the lead CLI to have a git working directory"
                            .to_string()
                    })?;
                    let worktree = provision_peer_worktree(
                        tool.backend.as_ref(),
                        base,
                        &request.tree_id,
                        &request.peer_id,
                    )
                    .await?;
                    let (wt_path, branch_name) = (worktree.path.clone(), worktree.branch.clone());
                    self.worktrees
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(worktree);
                    (
                        CliWorkspaceMode::ReadWrite,
                        Some(wt_path.clone()),
                        vec![wt_path.clone()],
                        vec![wt_path],
                        Some(branch_name),
                    )
                }
            }
            PeerWorkspaceMode::Subpath => {
                if self.root.write_paths.is_empty() && self.root.enforce_native_access {
                    return Err(
                        "lead CLI has no write authority; use workspace=\"read_only\"".to_string(),
                    );
                }
                let validated = validate_narrowed_write_paths(
                    &request.write_paths,
                    self.root.working_dir.as_deref(),
                    &self.root.write_paths,
                    self.root.enforce_native_access,
                )?;
                (
                    CliWorkspaceMode::ReadWrite,
                    self.root.working_dir.clone(),
                    self.root.read_paths.clone(),
                    validated,
                    None,
                )
            }
        };

        // Files the caller gives the new peer go into its own folder, which
        // its sandbox reaches, and its prompt says where.
        let prompt = if request.files.is_empty() {
            request.prompt.clone()
        } else {
            let recipient = self.recipient(&tool, &request.agent, false, working_dir.clone());
            let note = self
                .share_into(&request.parent_peer_id, &request.files, vec![recipient])
                .await?;
            format!("{}\n\n{note}", request.prompt.trim_end())
        };

        // Optional session continuation when `message_peer(resume=true)` resumes a peer:
        // its thread's session, by the one rule follow-ups use (its latest
        // run that kept one), and only in the folder that session ran in;
        // in another folder the peer starts a new session, briefed as a new
        // peer is.
        let continues = match request.continue_run.as_deref() {
            Some(earlier_run_id) => {
                let thread = tool
                    .state
                    .cli_agent_run(earlier_run_id)
                    .await
                    .ok()
                    .flatten()
                    .and_then(|found| found.thread)
                    .unwrap_or_else(|| earlier_run_id.to_string());
                let run = super::state::thread_session_run(
                    tool.state.as_ref(),
                    &self.root.session_id,
                    &thread,
                )
                .await
                .unwrap_or_else(|_| earlier_run_id.to_string());
                match tool.earlier_run(&run, &self.root.session_id).await {
                    Ok(earlier)
                        if super::conversation_worktree::same_folder_of(
                            earlier.working_dir.as_deref(),
                            working_dir.as_deref(),
                        ) =>
                    {
                        Some(earlier.continues)
                    }
                    Ok(earlier) => {
                        info!(
                            peer = %request.peer_id,
                            %run,
                            ran_in = ?earlier.working_dir,
                            now = ?working_dir,
                            "A peer's session ran in another folder: it starts a new one here"
                        );
                        None
                    }
                    Err(why) => return Err(format!("could not resume peer session: {why}")),
                }
            }
            None => None,
        };

        let has_known_agent = tool
            .tools
            .read()
            .ok()
            .and_then(|tools| {
                tools
                    .get(&request.agent)
                    .map(|entry| tool.entry_agent(entry))
            })
            .is_some_and(|agent| agent.launch_arguments().is_some());
        // The hand-off as the asking peer's run records it, once launched.
        let handed_off = HandOff {
            requested_by: request.requested_by.clone(),
            agent: tool
                .tools
                .read()
                .ok()
                .and_then(|tools| {
                    tools
                        .get(&request.agent)
                        .map(|entry| tool.entry_agent(entry).name().to_string())
                })
                .unwrap_or_else(|| request.agent.clone()),
            follow_up: request.continue_run.is_some(),
        };
        // A new peer starts with no context but its brief: it is told what
        // its lead was asked, so a thin brief is not all it knows. A message
        // to a peer that runs on already has it.
        let briefed = match (&self.root.lead_task, &continues) {
            (Some(task), None) => lead_context_header(task, &prompt),
            _ => prompt.clone(),
        };
        let full_prompt = if has_known_agent && request.mcp_endpoint.is_some() {
            let hint =
                coordination_prompt_hint(&request.peer_id, Some(&request.parent_peer_id), &[]);
            format!("{}\n\n{hint}", briefed.trim_end())
        } else {
            briefed
        };

        let spec = crate::helper_run::HelperSpec {
            title: Some(if request.title.trim().is_empty() {
                format!("{} peer task", request.agent)
            } else {
                request.title.clone()
            }),
            mission: prompt.clone(),
            new_folders: Vec::new(),
            scope: write_paths.clone(),
            continues,
            owner_follow_up: false,
            prior_context: None,
        };

        let binding = ActivePeerBinding {
            tree: self.tree.clone(),
            peer_id: request.peer_id.clone(),
            permit_slots: self.permit_slots.clone(),
            is_root: false,
            launcher: None,
            branch: branch.clone(),
            rebind: None,
            conversation: None,
            coord: self
                .upgrade_tool()
                .ok()
                .and_then(|tool| tool.peer_coord.get().map(Arc::downgrade)),
        };

        // A subpath child writes inside its ancestors' folder by their own
        // delegation (its paths were narrowed from theirs above): their claims
        // on that folder don't block it. Anyone else's still do.
        let nests_in = match request.workspace {
            PeerWorkspaceMode::Subpath => ancestor_task_ids(&self.tree, &request.parent_peer_id),
            _ => Vec::new(),
        };

        let turn = self.root.turn.clone();
        let launch = tool.launch_peer_run(PeerLaunchSpec {
            tool_name: request.agent,
            prompt: full_prompt,
            task_prompt: prompt,
            working_dir: working_dir.clone(),
            session_id: self.root.session_id.clone(),
            grant_session: self.root.grant_session.clone(),
            workspace_mode,
            read_paths,
            write_paths,
            enforce_native_access: self.root.enforce_native_access,
            wait: request.wait,
            status_tx: self.root.status_tx.clone(),
            spec,
            project: self.root.project.clone(),
            detached_judge: self.root.detached_judge.clone(),
            spawn_family: self.root.spawn_family.clone(),
            mcp_endpoints: request.mcp_endpoint.into_iter().collect(),
            mcp_keep_alive: request.mcp_keep_alive,
            peer_binding: binding,
            cancel: request.cancel,
            nests_in,
            owner_watches: self.root.owner_watches,
            mode_cap: Some(
                self.root
                    .lead_mode
                    .ok_or("the lead agent may not run delegated work, so its peers may not")?,
            ),
        });
        let launched = match turn {
            Some(turn) => turn.within(launch).await?,
            None => launch.await?,
        };
        self.record_hand_off(&tool, &handed_off, &launched.run_id)
            .await;

        Ok(PeerLaunchResult {
            run_id: launched.run_id,
            working_dir,
            branch,
            finished: launched.finished,
            success: launched.success,
            output: launched.output,
            resumable: launched.resumable,
        })
    }

    async fn check(&self, run_id: &str, wait: bool) -> Result<PeerRunStatus, String> {
        let tool = self.upgrade_tool()?;
        let task_id = cli_agent_task_id(run_id).unwrap_or(run_id);
        if wait {
            tool.wait_for_finish(task_id, Duration::from_secs(300))
                .await;
        }
        let running = tool.running.lock().await;
        if let Some(agent) = running.get(task_id) {
            let finished = agent.finished.load(Ordering::Acquire);
            if !finished {
                let queued = agent.process.is_queued();
                let partial = agent.display_buf.lock().await.clone();
                let preview = if partial.is_empty() {
                    None
                } else {
                    Some(crate::tools::terminal::keep_head_and_tail(&partial, 4000))
                };
                return Ok(PeerRunStatus {
                    run_id: cli_run_id(task_id),
                    state: if queued {
                        PeerState::Queued
                    } else {
                        PeerState::Running
                    },
                    output: preview,
                    working_dir: agent.claim_dir.clone(),
                    branch: None,
                    resumable: false,
                    out_of_usage: None,
                });
            }
            let verdict = agent.verdict.get().cloned();
            let output = match verdict.as_ref() {
                Some(v) => Some(v.text.clone()),
                None => Some(CliAgentTool::build_finished_result(&tool.backend, agent).await),
            };
            let state = match verdict {
                Some(v) if !v.success => PeerState::Failed,
                _ => PeerState::Completed,
            };
            let dir = agent.claim_dir.clone();
            drop(running);
            let resumable = tool
                .state
                .cli_agent_run(&cli_run_id(task_id))
                .await
                .ok()
                .flatten()
                .is_some_and(|r| r.keeps_session && r.agent_session.is_some());
            return Ok(PeerRunStatus {
                run_id: cli_run_id(task_id),
                state,
                output,
                working_dir: dir,
                branch: None,
                resumable,
                out_of_usage: out_of_usage(&tool, task_id),
            });
        }
        drop(running);

        let done = tool.completed.lock().await.get(task_id).cloned();
        let recorded = tool
            .state
            .cli_agent_run(&cli_run_id(task_id))
            .await
            .ok()
            .flatten();
        if let Some(done) = done {
            // Its typed verdict, else its durable record's.
            let success = done
                .success
                .or_else(|| recorded.as_ref().and_then(|run| run.success));
            let state = match success {
                Some(false) => PeerState::Failed,
                _ => PeerState::Completed,
            };
            let resumable = recorded
                .as_ref()
                .is_some_and(|r| r.keeps_session && r.agent_session.is_some());
            return Ok(PeerRunStatus {
                run_id: cli_run_id(task_id),
                state,
                output: Some(done.result),
                working_dir: None,
                branch: None,
                resumable,
                out_of_usage: out_of_usage(&tool, task_id),
            });
        }

        if let Some(found) = recorded {
            // Neither running nor reaped here, with no verdict on record: a
            // run a restart cut off, which ended without one.
            let state = match found.success {
                Some(true) => PeerState::Completed,
                Some(false) => PeerState::Failed,
                None => PeerState::Cancelled,
            };
            return Ok(PeerRunStatus {
                run_id: cli_run_id(task_id),
                state,
                output: found.output_summary,
                working_dir: found.working_dir,
                branch: None,
                resumable: found.keeps_session && found.agent_session.is_some(),
                out_of_usage: out_of_usage(&tool, task_id),
            });
        }

        Err(format!("no CLI peer run matched `{run_id}`"))
    }

    async fn cancel(&self, run_id: &str) -> Result<String, String> {
        let tool = self.upgrade_tool()?;
        let task_id = cli_agent_task_id(run_id).unwrap_or(run_id);
        tool.handle_cancel(task_id)
            .await
            .map_err(|error| error.to_string())
    }

    async fn share_files(
        &self,
        caller_peer_id: &str,
        paths: &[String],
        recipients: &[String],
    ) -> Result<String, String> {
        let tool = self.upgrade_tool()?;
        let mut shared_with = Vec::new();
        for recipient in recipients {
            let peer = self
                .tree
                .peer(recipient)
                .ok_or_else(|| format!("unknown peer `{recipient}`"))?;
            shared_with.push(self.recipient(
                &tool,
                &peer.agent,
                peer.parent_peer_id.is_none(),
                self.peer_dir(recipient),
            ));
        }
        self.share_into(caller_peer_id, paths, shared_with).await
    }

    async fn other_conversations(
        &self,
        _caller_peer_id: &str,
        query: aidaemon_coding_agents::conversations::ConversationsQuery,
    ) -> Result<aidaemon_coding_agents::conversations::OtherWork, String> {
        // The owner's own private conversation only: what other
        // conversations do is the owner's, not a shared chat's.
        if !self.root.may_send_files {
            return Err(
                "other conversations are shown only to the owner's own private conversations, \
                 and this run's conversation is not one"
                    .to_string(),
            );
        }
        let tool = self.upgrade_tool()?;
        let port = tool
            .peer_coord
            .get()
            .and_then(|coord| coord.conversations.get().cloned())
            .ok_or("this daemon does not track other conversations")?;
        let mut work = port.other_work(&self.root.session_id, &query).await?;
        // A conversation whose agent asked the owner something and has not
        // been answered is waiting, not idle: its team tree knows. Only the
        // tree of the agent the conversation has now counts: one the owner
        // switched away from keeps its old question, which the owner's
        // messages no longer reach.
        if let Some(coord) = tool.peer_coord.get() {
            let mut waiting = std::collections::HashSet::new();
            for lead in coord.leads_waiting_on_owner() {
                let current = crate::session_model::get(tool.state.as_ref(), &lead.session_id)
                    .await
                    .agent;
                if lead_is_current(current.as_deref(), &lead.agent) {
                    waiting.insert(lead.session_id);
                }
            }
            for sibling in &mut work.conversations {
                // Which coding agent takes its messages now (the owner can
                // switch it), from the conversation's own setting.
                sibling.agent =
                    crate::session_model::get(tool.state.as_ref(), &sibling.conversation_id)
                        .await
                        .agent;
                if sibling.status == aidaemon_coding_agents::conversations::ConversationStatus::Idle
                    && waiting.contains(&sibling.conversation_id)
                {
                    sibling.status =
                        aidaemon_coding_agents::conversations::ConversationStatus::WaitingOnOwner;
                }
            }
        }
        Ok(work)
    }

    async fn send_file(
        &self,
        caller_peer_id: &str,
        path: &str,
        caption: Option<&str>,
    ) -> Result<String, String> {
        if !self.root.may_send_files {
            return Err(
                "files go only to the owner's own private conversation, and this run's \
                 conversation is not one: name the path in your reply instead"
                    .to_string(),
            );
        }
        if path.is_empty() {
            return Err("give the path of the file to send".to_string());
        }
        let tool = self.upgrade_tool()?;
        let inbox = tool
            .peer_coord
            .get()
            .and_then(|coord| coord.file_inbox.get().cloned())
            .ok_or("this daemon has no file delivery set up")?;
        if self.files_sent.load(Ordering::Acquire) >= MAX_FILES_PER_TREE {
            return Err(format!(
                "this run already sent {MAX_FILES_PER_TREE} files, the most one run may send"
            ));
        }
        // A relative path is the caller's own working folder's.
        let caller_dir = self
            .tree
            .peer(caller_peer_id)
            .and_then(|peer| peer.working_dir)
            .or_else(|| self.root.working_dir.clone());
        let requested = match (Path::new(path).is_absolute(), caller_dir.as_deref()) {
            (false, Some(dir)) => Path::new(dir).join(path).to_string_lossy().into_owned(),
            _ => path.to_string(),
        };
        // What the run may read: its folders and its peers' worktrees. A file
        // elsewhere in a temp folder is staged through the inbox; anything
        // else, and secrets anywhere, is refused (`prepare_delivery`).
        let roots = self.run_roots();
        // A file the run made outside its folders (an agent's scratch
        // space) is sent as a copy of it now, so a later change to it never
        // alters this message.
        let in_folders = dunce::canonicalize(&requested)
            .is_ok_and(|file| roots.iter().any(|root| file.starts_with(root)));
        let requested = match self
            .made_by_run_roots(caller_peer_id, std::slice::from_ref(&requested))
            .first()
        {
            Some(made) if !in_folders && !aidaemon_tools::file_delivery::is_path_blocked(made) => {
                aidaemon_tools::file_delivery::recover_into_inbox(made, &inbox)
                    .map_err(|error| {
                        format!("could not stage `{requested}` for delivery: {error}")
                    })?
                    .to_string_lossy()
                    .into_owned()
            }
            _ => requested,
        };
        let cwd = caller_dir.map(PathBuf::from).unwrap_or_default();
        use aidaemon_tools::file_delivery::{DeliveryError, prepare_delivery};
        let ready = prepare_delivery(&requested, &cwd, &inbox, &roots).map_err(|error| match error {
            DeliveryError::FileNotFound(_) => format!("no file at `{requested}`"),
            DeliveryError::NotRegularFile(_) => format!("`{requested}` is not a regular file"),
            DeliveryError::Blocked(_) => {
                format!("`{requested}` may hold secrets and is never sent")
            }
            DeliveryError::OutsideAllowedDirs(_) => format!(
                "`{requested}` is outside this run's folders; copy it into the working folder first"
            ),
            DeliveryError::RecoveryFailed { error, .. } => {
                format!("could not stage `{requested}` for delivery: {error}")
            }
        })?;
        if ready.size_bytes > MAX_FILE_BYTES {
            return Err(format!(
                "`{}` is {} bytes, more than the {MAX_FILE_BYTES} a run may send",
                ready.filename, ready.size_bytes
            ));
        }
        let hub = tool
            .get_hub()
            .ok_or("the conversation's channel is not connected")?;
        let media = aidaemon_channels::hub::MediaMessage {
            session_id: self.root.session_id.clone(),
            caption: caption.unwrap_or_default().to_string(),
            kind: aidaemon_channels::hub::MediaKind::Document {
                file_path: ready.canonical_path.to_string_lossy().into_owned(),
                filename: ready.filename.clone(),
            },
            result_tx: None,
        };
        hub.send_media_strict(&self.root.session_id, &media)
            .await
            .map_err(|error| format!("the conversation did not take the file: {error}"))?;
        self.files_sent.fetch_add(1, Ordering::AcqRel);
        self.sent_files
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((
                caller_peer_id.to_string(),
                ready.filename.clone(),
                caption.unwrap_or_default().to_string(),
            ));
        info!(
            peer_id = %caller_peer_id,
            file = %ready.filename,
            bytes = ready.size_bytes,
            "A peer CLI sent a file to its conversation"
        );
        Ok(format!(
            "sent {} ({} bytes) to the owner's conversation",
            ready.filename, ready.size_bytes
        ))
    }

    async fn message_conversation(
        &self,
        _caller_peer_id: &str,
        send: aidaemon_coding_agents::conversations::ConversationSend,
    ) -> Result<aidaemon_coding_agents::conversations::ConversationSent, String> {
        use aidaemon_coding_agents::conversations::{ConversationMessage, ConversationsQuery};
        // The owner's own private conversations only, as for reading them.
        if !self.root.may_send_files {
            return Err(
                "only the owner's own private conversations message each other, and this \
                 run's conversation is not one"
                    .to_string(),
            );
        }
        let to = send.conversation_id.trim().to_string();
        let max = super::conversation_messages::MAX_MESSAGE_CHARS;
        if send.message.chars().count() > max {
            return Err(format!(
                "a message to another conversation is at most {max} characters: say it shorter, or name a file it can read"
            ));
        }
        if to == self.root.session_id {
            return Err("that is this conversation".to_string());
        }
        let tool = self.upgrade_tool()?;
        let coord = tool
            .peer_coord
            .get()
            .cloned()
            .ok_or("this daemon does not coordinate conversations")?;
        let port = coord
            .conversations
            .get()
            .cloned()
            .ok_or("this daemon does not track other conversations")?;
        // Another conversation of this one's project, as list_conversations
        // shows it (the host decides which those are).
        let only = |id: &str| ConversationsQuery {
            conversation_id: Some(id.to_string()),
            ..ConversationsQuery::default()
        };
        let reached = port
            .other_work(&self.root.session_id, &only(&to))
            .await?
            .conversations
            .into_iter()
            .find(|other| other.conversation_id == to);
        let Some(reached) = reached else {
            return Err(format!(
                "`{to}` is not another conversation of this project you can reach (list_conversations names them)"
            ));
        };
        // Its coding agent takes it; the host's own assistant cannot answer
        // another conversation yet.
        let Some(agent) = crate::session_model::get(tool.state.as_ref(), &to)
            .await
            .agent
        else {
            return Err(
                "that conversation is answered by the daemon's own assistant, which cannot take \
                 messages from other conversations yet: tell the owner instead"
                    .to_string(),
            );
        };
        // This conversation's name, as the other one sees it.
        let from_label = port
            .other_work(&to, &only(&self.root.session_id))
            .await
            .ok()
            .and_then(|work| {
                work.conversations
                    .into_iter()
                    .find(|other| other.conversation_id == self.root.session_id)
            })
            .map(|me| me.label)
            .unwrap_or_default();
        let message = ConversationMessage {
            id: format!("cmsg-{}", &uuid::Uuid::new_v4().simple().to_string()[..10]),
            from: self.root.session_id.clone(),
            from_label,
            in_reply_to: send.in_reply_to.filter(|id| !id.trim().is_empty()),
            body: send.message,
            at_ms: chrono::Utc::now().timestamp_millis().max(0) as u64,
        };
        let mut sent = coord
            .deliver_conversation_message(&tool, &to, &reached.label, &agent, message)
            .await?;
        sent.label = reached.label;
        Ok(sent)
    }

    async fn await_conversation_answer(
        &self,
        _caller_peer_id: &str,
        message_id: &str,
    ) -> Result<aidaemon_coding_agents::conversations::ConversationMessage, String> {
        let tool = self.upgrade_tool()?;
        let coord = tool
            .peer_coord
            .get()
            .cloned()
            .ok_or("this daemon does not coordinate conversations")?;
        // The message's own record: which conversation it went to.
        let asked = coord
            .messages
            .asked_by(&self.root.session_id, message_id)
            .ok_or("no message with that id was sent from this conversation")?;
        // The lead writes nothing while it waits: the asked conversation's
        // runs may start in its folder meanwhile, so the two do not wait on
        // each other.
        let _lent = self.lend_folder(&tool, &asked).await;
        coord
            .messages
            .answer_to(&self.root.session_id, &asked, message_id)
            .await
    }

    async fn before_blocking_wait(
        &self,
        caller_peer_id: &str,
    ) -> Option<Box<dyn std::any::Any + Send + Sync>> {
        let slot = self
            .permit_slots
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(caller_peer_id)
            .cloned()?;
        Some(Box::new(slot.park()))
    }
}

/// A lead's folder claim lent while it waits for another conversation's
/// answer ([`RuntimePeerLauncher::lend_folder`]); it is its own again on drop.
struct FolderLoan {
    lent_to: Arc<StdMutex<Option<String>>>,
    claims_changed: Arc<tokio::sync::Notify>,
}

impl Drop for FolderLoan {
    fn drop(&mut self) {
        *self.lent_to.lock().unwrap_or_else(|e| e.into_inner()) = None;
        self.claims_changed.notify_waiters();
    }
}

/// The most files one tree's peers may send to its conversation.
const MAX_FILES_PER_TREE: usize = 20;
/// The largest file a peer may send.
const MAX_FILE_BYTES: u64 = 50 * 1024 * 1024;

/// Internal spec passed from [`RuntimePeerLauncher`] to [`CliAgentTool::launch_peer_run`].
pub(super) struct PeerLaunchSpec {
    pub(super) tool_name: String,
    pub(super) prompt: String,
    pub(super) task_prompt: String,
    pub(super) working_dir: Option<String>,
    pub(super) session_id: String,
    pub(super) grant_session: String,
    pub(super) workspace_mode: CliWorkspaceMode,
    pub(super) read_paths: Vec<String>,
    pub(super) write_paths: Vec<String>,
    pub(super) enforce_native_access: bool,
    pub(super) wait: bool,
    pub(super) status_tx: Option<mpsc::Sender<StatusUpdate>>,
    pub(super) spec: crate::helper_run::HelperSpec,
    pub(super) project: Option<aidaemon_core::ProjectRef>,
    pub(super) detached_judge: Option<Arc<crate::approvals::DetachedNestedJudge>>,
    pub(super) spawn_family: Option<crate::authority::SpawnFamily>,
    pub(super) mcp_endpoints: Vec<McpEndpoint>,
    pub(super) mcp_keep_alive: Option<Box<dyn std::any::Any + Send + Sync>>,
    pub(super) peer_binding: ActivePeerBinding,
    pub(super) cancel: tokio_util::sync::CancellationToken,
    /// Runs (task ids) whose folder claims this run may nest inside.
    pub(super) nests_in: Vec<String>,
    /// The lead's mode: the peer runs in no more than this.
    pub(super) mode_cap: Option<aidaemon_coding_agents::PermissionMode>,
    /// Handed off in a session the owner drives and watches
    /// ([`PeerRootContext::owner_watches`]).
    pub(super) owner_watches: bool,
}

/// The task ids of `peer_id` and its ancestors' runs in `tree`.
pub(super) fn ancestor_task_ids(tree: &PeerTree, peer_id: &str) -> Vec<String> {
    let mut ids = Vec::new();
    let mut next = Some(peer_id.to_string());
    // Bounded: a tree is shallow, and a malformed parent chain must not spin.
    for _ in 0..64 {
        let Some(peer) = next.as_deref().and_then(|id| tree.peer(id)) else {
            break;
        };
        if let Some(run_id) = peer.run_id.as_deref() {
            ids.push(cli_agent_task_id(run_id).unwrap_or(run_id).to_string());
        }
        next = peer.parent_peer_id;
    }
    ids
}

/// Result returned by [`CliAgentTool::launch_peer_run`].
pub(super) struct PeerLaunched {
    pub(super) run_id: String,
    pub(super) finished: bool,
    pub(super) success: Option<bool>,
    pub(super) output: Option<String>,
    pub(super) resumable: bool,
}

/// Ensure every requested subpath write target stays strictly inside the root
/// run's allowed write paths (authority narrowing, never widening).
pub(super) fn validate_narrowed_write_paths(
    requested: &[String],
    working_dir: Option<&str>,
    parent_write_paths: &[String],
    enforce: bool,
) -> Result<Vec<String>, String> {
    if requested.is_empty() {
        return Err("workspace=\"subpath\" requires at least one write path".to_string());
    }
    // Compared and handed out as real paths: a symlink inside the lead's
    // folder that points elsewhere would pass a lexical prefix check and
    // then give the peer's sandbox the folder it points to.
    let parent_roots: Vec<PathBuf> = parent_write_paths
        .iter()
        .map(|p| real_path(&normalize_lexically(Path::new(p))))
        .collect();
    let mut out = Vec::with_capacity(requested.len());
    for raw in requested {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let path = Path::new(trimmed);
        let resolved = if path.is_absolute() {
            normalize_lexically(path)
        } else if let Some(cwd) = working_dir {
            normalize_lexically(&Path::new(cwd).join(path))
        } else {
            return Err(format!(
                "relative write path `{trimmed}` requires a working directory"
            ));
        };
        let resolved = real_path(&resolved);
        if enforce && !parent_roots.iter().any(|root| resolved.starts_with(root)) {
            return Err(format!(
                "write path `{}` is outside the lead CLI's allowed write scope",
                resolved.display()
            ));
        }
        out.push(resolved.to_string_lossy().into_owned());
    }
    if out.is_empty() {
        return Err("workspace=\"subpath\" requires at least one non-empty write path".to_string());
    }
    Ok(out)
}

/// `path` with every symlink in its existing part resolved; the part that
/// does not exist yet (a folder the peer will make) is appended as given.
fn real_path(path: &Path) -> PathBuf {
    let mut existing = path.to_path_buf();
    let mut rest = Vec::new();
    loop {
        if let Ok(real) = std::fs::canonicalize(&existing) {
            let mut out = real;
            for part in rest.iter().rev() {
                out.push(part);
            }
            return out;
        }
        match (
            existing.file_name().map(|n| n.to_os_string()),
            existing.parent(),
        ) {
            (Some(name), Some(parent)) => {
                rest.push(name);
                existing = parent.to_path_buf();
            }
            _ => return path.to_path_buf(),
        }
    }
}

fn normalize_lexically(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                normalized.pop();
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    normalized
}

pub(super) async fn git_cmd(
    backend: &dyn ExecutionBackend,
    cwd: &str,
    args: Vec<String>,
) -> Result<String, String> {
    // The repository is one agents write to: its config, hooks and the
    // drivers its attributes select are not the daemon's to run (see
    // `aidaemon_tools::git_guard`). Reading the driver list runs nothing.
    let mut listing_args = vec!["-C".to_string(), cwd.to_string()];
    listing_args.extend(
        aidaemon_tools::git_guard::DRIVER_LISTING_ARGS
            .iter()
            .map(|arg| arg.to_string()),
    );
    let listing = backend
        .execute(
            ExecutionRequest::argv("git", listing_args),
            Duration::from_secs(30),
        )
        .await
        .map(|output| output.stdout)
        .unwrap_or_default();
    let mut full = aidaemon_tools::git_guard::untrusted_repo_config_args(&listing)?;
    full.push("-C".to_string());
    full.push(cwd.to_string());
    full.extend(args);
    let output = backend
        .execute(ExecutionRequest::argv("git", full), Duration::from_secs(30))
        .await
        .map_err(|e| format!("failed to run git: {e}"))?;
    if output.timed_out || output.exit_code != 0 {
        return Err(format!(
            "git command failed: {}",
            output.stderr_lossy().trim()
        ));
    }
    Ok(output.stdout_lossy().trim().to_string())
}

/// Provision an isolated git worktree on a new branch `aidaemon/peer-<tree>-<peer>`
/// off the repository's current `HEAD` so parallel peer CLIs can edit the same
/// repository without triggering working-directory claim conflicts.
pub(super) async fn provision_peer_worktree(
    backend: &dyn ExecutionBackend,
    base_dir: &str,
    tree_id: &str,
    peer_id: &str,
) -> Result<PeerWorktree, String> {
    provision_peer_worktree_from(backend, base_dir, tree_id, peer_id, None).await
}

/// [`provision_peer_worktree`], its branch made off `start` (a branch to
/// build on) when that names a commit, else off `HEAD`.
pub(super) async fn provision_peer_worktree_from(
    backend: &dyn ExecutionBackend,
    base_dir: &str,
    tree_id: &str,
    peer_id: &str,
    start: Option<&str>,
) -> Result<PeerWorktree, String> {
    let git_root = git_cmd(
        backend,
        base_dir,
        vec!["rev-parse".into(), "--show-toplevel".into()],
    )
    .await
    .map_err(|_| {
        format!(
            "cannot provision worktree: `{base_dir}` is not inside a git repository; use workspace=\"read_only\" or \"subpath\""
        )
    })?;
    let start_commit = match start {
        Some(start) => git_cmd(
            backend,
            &git_root,
            vec![
                "rev-parse".into(),
                "--verify".into(),
                "--quiet".into(),
                format!("refs/heads/{start}^{{commit}}"),
            ],
        )
        .await
        .inspect_err(|_| warn!(%start, "The branch to start from is gone; starting from HEAD"))
        .ok(),
        None => None,
    };
    let head = match start_commit {
        Some(commit) => commit,
        None => git_cmd(backend, &git_root, vec!["rev-parse".into(), "HEAD".into()]).await?,
    };

    let safe_tree: String = tree_id
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-')
        .take(12)
        .collect();
    let safe_peer: String = peer_id
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-')
        .take(16)
        .collect();
    let unique = uuid::Uuid::new_v4().simple().to_string();
    let short_uid = &unique[..6];
    let branch_name = format!("aidaemon/peer-{safe_tree}-{safe_peer}-{short_uid}");
    let root = peer_worktrees_root();
    aidaemon_coding_agents::private_files::private_dir(&root)
        .map_err(|e| format!("failed to create the private worktree dir: {e}"))?;
    let worktree_parent = root.join(&safe_tree);
    std::fs::create_dir_all(&worktree_parent)
        .map_err(|e| format!("failed to create worktree parent dir: {e}"))?;
    let worktree_dir = worktree_parent.join(format!("{safe_peer}-{short_uid}"));
    let worktree_path = worktree_dir.to_string_lossy().into_owned();

    git_cmd(
        backend,
        &git_root,
        vec![
            "worktree".into(),
            "add".into(),
            "-b".into(),
            branch_name.clone(),
            worktree_path.clone(),
            head.clone(),
        ],
    )
    .await?;

    info!(
        tree_id = %safe_tree,
        peer_id = %safe_peer,
        branch = %branch_name,
        worktree = %worktree_path,
        "Provisioned isolated git worktree for peer CLI run"
    );
    Ok(PeerWorktree {
        git_root,
        path: worktree_path,
        branch: branch_name,
        base: Some(head),
        peer_id: peer_id.to_string(),
    })
}

/// A worktree for resuming `peer_id` after its earlier one was released:
/// its `branch` checked out again when the branch is still there (it held
/// commits), else a fresh worktree as [`provision_peer_worktree`] makes one.
pub(super) async fn restore_peer_worktree(
    backend: &dyn ExecutionBackend,
    base_dir: &str,
    tree_id: &str,
    peer_id: &str,
    branch: &str,
) -> Result<PeerWorktree, String> {
    let git_root = git_cmd(
        backend,
        base_dir,
        vec!["rev-parse".into(), "--show-toplevel".into()],
    )
    .await
    .map_err(|_| {
        format!("cannot restore the worktree: `{base_dir}` is not inside a git repository")
    })?;
    let kept = git_cmd(
        backend,
        &git_root,
        vec![
            "rev-parse".into(),
            "--verify".into(),
            "--quiet".into(),
            format!("refs/heads/{branch}"),
        ],
    )
    .await
    .is_ok();
    if !kept {
        return provision_peer_worktree(backend, base_dir, tree_id, peer_id).await;
    }
    let head = git_cmd(backend, &git_root, vec!["rev-parse".into(), "HEAD".into()]).await?;
    let safe_tree: String = tree_id
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-')
        .take(12)
        .collect();
    let safe_peer: String = peer_id
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-')
        .take(16)
        .collect();
    let root = peer_worktrees_root();
    aidaemon_coding_agents::private_files::private_dir(&root)
        .map_err(|e| format!("failed to create the private worktree dir: {e}"))?;
    let worktree_parent = root.join(&safe_tree);
    std::fs::create_dir_all(&worktree_parent)
        .map_err(|e| format!("failed to create worktree parent dir: {e}"))?;
    // Back where it was: an agent that resumes its own session (agy over
    // ACP, Codex, Claude Code) keeps working in the folder that session
    // recorded, so a checkout anywhere else leaves it in a folder that no
    // longer exists. A worktree's folder is named as its branch ends
    // (`provision_peer_worktree`); only when that folder is taken does the
    // checkout go elsewhere.
    let worktree_path = match resumed_worktree_dir(&worktree_parent, &safe_tree, branch) {
        Some(dir) if !dir.exists() => {
            // The removed worktree may still be registered (its folder
            // deleted by hand or by a cache sweep): drop the stale entry so
            // `worktree add` can take the path again.
            let _ = git_cmd(backend, &git_root, vec!["worktree".into(), "prune".into()]).await;
            dir
        }
        _ => {
            let unique = uuid::Uuid::new_v4().simple().to_string();
            worktree_parent.join(format!("{safe_peer}-{}", &unique[..6]))
        }
    }
    .to_string_lossy()
    .into_owned();
    git_cmd(
        backend,
        &git_root,
        vec![
            "worktree".into(),
            "add".into(),
            worktree_path.clone(),
            branch.to_string(),
        ],
    )
    .await?;
    bring_back_left_out(backend, &worktree_path, branch).await;
    info!(
        tree_id = %safe_tree,
        peer_id = %safe_peer,
        branch = %branch,
        worktree = %worktree_path,
        "Checked a resumed peer's branch out into a new worktree"
    );
    Ok(PeerWorktree {
        git_root,
        path: worktree_path,
        branch: branch.to_string(),
        base: Some(head),
        peer_id: peer_id.to_string(),
    })
}

/// Put back in `dir` (a fresh checkout of `branch`) the files its last
/// release kept apart ([`keep_apart`]), untracked as they were, and drop the
/// ref. Best effort: a resumed peer works on without them.
async fn bring_back_left_out(backend: &dyn ExecutionBackend, dir: &str, branch: &str) {
    let name = left_out_ref(branch);
    let Ok(files) = git_cmd(
        backend,
        dir,
        vec![
            "diff".into(),
            "--name-only".into(),
            "--diff-filter=A".into(),
            "-z".into(),
            "HEAD".into(),
            name.clone(),
        ],
    )
    .await
    else {
        return;
    };
    let files: Vec<String> = files
        .split('\0')
        .filter(|f| !f.is_empty())
        .map(str::to_string)
        .collect();
    if !files.is_empty() {
        let mut checkout = vec!["checkout".into(), name.clone(), "--".into()];
        checkout.extend(files.iter().cloned());
        if let Err(error) = git_cmd(backend, dir, checkout).await {
            warn!(%error, "Could not bring back a resumed peer's left-out files");
            return;
        }
        let mut unstage = vec!["reset".into(), "-q".into(), "--".into()];
        unstage.extend(files);
        let _ = git_cmd(backend, dir, unstage).await;
    }
    let _ = git_cmd(backend, dir, vec!["update-ref".into(), "-d".into(), name]).await;
}

/// The folder a kept peer branch was checked out in, under `parent`:
/// `aidaemon/peer-<tree>-<peer>-<uid>` was made at `<tree>/<peer>-<uid>`.
/// None for a branch not named that way.
fn resumed_worktree_dir(
    parent: &std::path::Path,
    safe_tree: &str,
    branch: &str,
) -> Option<std::path::PathBuf> {
    // A machine format: the branch name this module itself writes.
    let name = branch.strip_prefix(&format!("aidaemon/peer-{safe_tree}-"))?;
    let safe = !name.is_empty()
        && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-')
        && !name.starts_with('-');
    safe.then(|| parent.join(name))
}

/// The root of every peer worktree this daemon provisions.
///
/// The user's own cache directory, owner-only: a peer's checkout holds the
/// repository's source, and a fixed name in the shared temp directory could
/// be read, or made first, by another local user.
pub(super) fn peer_worktrees_root() -> PathBuf {
    dirs::cache_dir()
        .map(|cache| cache.join("aidaemon").join("peer-worktrees"))
        .unwrap_or_else(|| std::env::temp_dir().join("aidaemon-peer-worktrees"))
}

/// A git worktree provisioned for one peer, released when its tree ends.
#[derive(Debug, Clone)]
pub(super) struct PeerWorktree {
    pub(super) git_root: String,
    pub(super) path: String,
    pub(super) branch: String,
    /// The commit it was branched from; `None` when unknown (a worktree left
    /// by an earlier daemon), so its branch is always kept.
    pub(super) base: Option<String>,
    pub(super) peer_id: String,
}

/// What releasing a peer worktree kept.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ReleasedWorktree {
    /// The branch still holding the peer's work; `None` when it had none and
    /// was deleted.
    pub(super) kept_branch: Option<String>,
    /// Whether uncommitted changes were committed to the branch first.
    pub(super) committed: bool,
    /// Where new links it left to paths outside the worktree were kept
    /// apart from its branch: a ref a resume brings them back from
    /// ([`restore_peer_worktree`]). `None` when there were none.
    pub(super) left_out: Option<String>,
    /// The files kept there, relative to the worktree.
    pub(super) left_out_files: Vec<String>,
}

/// The topic of the daemon's post naming links a member left that were
/// kept off its branch (a marker the daemon itself writes).
const KEPT_APART_TOPIC: &str = "kept off branch";

/// Tell the team on `tree` what releasing `worktree` kept off its branch
/// (`released`): the links and how to take one, so the lead or the owner
/// can if one was meant.
pub(super) fn post_kept_apart(
    tree: &PeerTree,
    worktree: &PeerWorktree,
    released: &ReleasedWorktree,
) {
    let Some(name) = released.left_out.as_deref() else {
        return;
    };
    const SHOWN: usize = 10;
    let mut files = released
        .left_out_files
        .iter()
        .take(SHOWN)
        .cloned()
        .collect::<Vec<_>>()
        .join(", ");
    let more = released.left_out_files.len().saturating_sub(SHOWN);
    if more > 0 {
        files.push_str(&format!(" and {more} more"));
    }
    let body = format!(
        "{} left new links to paths outside its worktree: {files}. They are kept off branch {} \
         (a path on this machine is not work to merge), at `{name}`. To take one anyway: \
         `git checkout {name} -- <file>`.",
        aidaemon_coding_agents::peer::shown_peer_id(&worktree.peer_id),
        worktree.branch,
    );
    if let Err(why) = tree.post_system_message(None, KEPT_APART_TOPIC, body) {
        warn!(%why, "Could not tell a team what was kept off a member's branch");
    }
}

/// The ref that keeps the links a peer's worktree on `branch` left to paths
/// outside it, out of the branch the lead merges.
fn left_out_ref(branch: &str) -> String {
    format!("refs/aidaemon/left-out/{branch}")
}

/// Release a peer worktree: commit what the peer left uncommitted to its own
/// branch (its work is never discarded), remove the worktree, and delete the
/// branch when it holds nothing beyond the commit it started from. The
/// branch takes every change but a new link to a path outside the worktree
/// (an agent's `ln -s` to the main checkout's `node_modules`, say), which
/// would not resolve, or would clash, where the branch is merged: those go
/// to [`left_out_ref`], kept but not merged with the branch.
pub(super) async fn release_peer_worktree(
    backend: &dyn ExecutionBackend,
    worktree: &PeerWorktree,
) -> Result<ReleasedWorktree, String> {
    let mut committed = false;
    let mut left_out = None;
    let mut left_out_files = Vec::new();
    if Path::new(&worktree.path).is_dir() {
        let dirty = git_cmd(
            backend,
            &worktree.path,
            vec!["status".into(), "--porcelain".into()],
        )
        .await?;
        if !dirty.is_empty() {
            let message = format!(
                "aidaemon peer {}: work left uncommitted when its run ended",
                worktree.peer_id
            );
            let leftover = stage_work(backend, &worktree.path).await?;
            let staged = !git_cmd(
                backend,
                &worktree.path,
                vec!["diff".into(), "--cached".into(), "--name-only".into()],
            )
            .await?
            .is_empty();
            let commit = |identity: bool| {
                let mut args: Vec<String> = Vec::new();
                if identity {
                    // Only when the repository has no identity of its own.
                    args.extend([
                        "-c".into(),
                        "user.name=aidaemon".into(),
                        "-c".into(),
                        "user.email=aidaemon@localhost".into(),
                    ]);
                }
                args.extend([
                    "commit".into(),
                    "--no-verify".into(),
                    "-q".into(),
                    "-m".into(),
                    message.clone(),
                ]);
                args
            };
            if staged {
                if git_cmd(backend, &worktree.path, commit(false))
                    .await
                    .is_err()
                {
                    git_cmd(backend, &worktree.path, commit(true)).await?;
                }
                committed = true;
            }
            if !leftover.is_empty() {
                left_out = Some(keep_apart(backend, worktree, &leftover).await?);
                left_out_files = leftover;
            }
        }
        git_cmd(
            backend,
            &worktree.git_root,
            vec![
                "worktree".into(),
                "remove".into(),
                "--force".into(),
                worktree.path.clone(),
            ],
        )
        .await?;
    } else {
        // Its folder is gone already: drop git's record of it.
        let _ = git_cmd(
            backend,
            &worktree.git_root,
            vec!["worktree".into(), "prune".into()],
        )
        .await;
    }
    if let Some(parent) = Path::new(&worktree.path).parent() {
        // Removes the tree's folder only once its last worktree is gone.
        let _ = std::fs::remove_dir(parent);
    }

    let empty = match worktree.base.as_deref() {
        Some(base) => git_cmd(
            backend,
            &worktree.git_root,
            vec![
                "rev-list".into(),
                "--count".into(),
                format!("{base}..{}", worktree.branch),
            ],
        )
        .await
        .is_ok_and(|count| count == "0"),
        None => false,
    };
    if empty {
        git_cmd(
            backend,
            &worktree.git_root,
            vec!["branch".into(), "-D".into(), worktree.branch.clone()],
        )
        .await?;
    }
    info!(
        peer_id = %worktree.peer_id,
        branch = %worktree.branch,
        committed,
        kept = !empty,
        left_out = left_out.as_deref().unwrap_or(""),
        "Released peer worktree"
    );
    Ok(ReleasedWorktree {
        kept_branch: (!empty).then(|| worktree.branch.clone()),
        committed,
        left_out,
        left_out_files,
    })
}

/// Stage in `dir` every change to a tracked file and every new file but a
/// link to a path outside `dir` ([`release_peer_worktree`]); those links,
/// left unstaged, relative to `dir`.
async fn stage_work(backend: &dyn ExecutionBackend, dir: &str) -> Result<Vec<String>, String> {
    git_cmd(backend, dir, vec!["add".into(), "-u".into()]).await?;
    let untracked = git_cmd(
        backend,
        dir,
        vec![
            "ls-files".into(),
            "--others".into(),
            "--exclude-standard".into(),
            "-z".into(),
        ],
    )
    .await?;
    let top = Path::new(dir);
    let mut leftover = Vec::new();
    for file in untracked.split('\0').filter(|f| !f.is_empty()) {
        if links_outside(top, file) {
            leftover.push(file.to_string());
        } else {
            git_cmd(
                backend,
                dir,
                vec!["add".into(), "--".into(), file.to_string()],
            )
            .await?;
        }
    }
    Ok(leftover)
}

/// Whether `file` (relative to `top`) is a symbolic link whose target, as
/// written, lies outside `top`: an absolute path elsewhere, or a relative
/// one that climbs out. Judged on the link's text, so a dangling link is
/// judged too.
fn links_outside(top: &Path, file: &str) -> bool {
    use std::path::Component;
    let path = top.join(file);
    let Ok(target) = std::fs::read_link(&path) else {
        return false;
    };
    let tops = [
        top.to_path_buf(),
        std::fs::canonicalize(top).unwrap_or_else(|_| top.to_path_buf()),
    ];
    if target.is_absolute() {
        return !tops.iter().any(|top| target.starts_with(top));
    }
    // Relative: walk it from the link's folder; outside once it climbs
    // above `top`.
    let mut depth = Path::new(file)
        .parent()
        .map_or(0, |parent| parent.components().count());
    for part in target.components() {
        match part {
            Component::ParentDir => {
                if depth == 0 {
                    return true;
                }
                depth -= 1;
            }
            Component::Normal(_) => depth += 1,
            _ => {}
        }
    }
    false
}

/// Keep `files` (new, unstaged, relative to the worktree) on a commit off
/// the worktree's `HEAD` that only [`left_out_ref`] names, then unstage
/// them: the branch the lead merges never holds them, and nothing is lost.
async fn keep_apart(
    backend: &dyn ExecutionBackend,
    worktree: &PeerWorktree,
    files: &[String],
) -> Result<String, String> {
    let dir = &worktree.path;
    let mut add = vec!["add".into(), "-f".into(), "--".into()];
    add.extend(files.iter().cloned());
    git_cmd(backend, dir, add).await?;
    let tree = git_cmd(backend, dir, vec!["write-tree".into()]).await?;
    let commit = git_cmd(
        backend,
        dir,
        vec![
            "-c".into(),
            "user.name=aidaemon".into(),
            "-c".into(),
            "user.email=aidaemon@localhost".into(),
            "commit-tree".into(),
            tree,
            "-p".into(),
            "HEAD".into(),
            "-m".into(),
            format!(
                "aidaemon peer {}: links its run left to paths outside its worktree",
                worktree.peer_id
            ),
        ],
    )
    .await?;
    let name = left_out_ref(&worktree.branch);
    git_cmd(
        backend,
        dir,
        vec!["update-ref".into(), name.clone(), commit],
    )
    .await?;
    git_cmd(backend, dir, vec!["reset".into(), "-q".into()]).await?;
    Ok(name)
}

/// Release worktrees an earlier daemon left behind (it ended before their
/// trees did). Their work is committed to their branches, which are kept.
pub(super) async fn sweep_orphaned_peer_worktrees(backend: &dyn ExecutionBackend) {
    let Ok(trees) = std::fs::read_dir(peer_worktrees_root()) else {
        return;
    };
    for tree in trees.flatten() {
        // A conversation's own worktrees are where it works, not an ended
        // run's leftovers: they stay until their branch is merged.
        if tree.file_name() == super::conversation_worktree::CONVERSATION_TREE {
            continue;
        }
        let Ok(peers) = std::fs::read_dir(tree.path()) else {
            continue;
        };
        for peer in peers.flatten() {
            let path = peer.path().to_string_lossy().into_owned();
            let branch = git_cmd(
                backend,
                &path,
                vec!["rev-parse".into(), "--abbrev-ref".into(), "HEAD".into()],
            )
            .await;
            let common = git_cmd(
                backend,
                &path,
                vec![
                    "rev-parse".into(),
                    "--path-format=absolute".into(),
                    "--git-common-dir".into(),
                ],
            )
            .await;
            let (Ok(branch), Ok(common)) = (branch, common) else {
                // Not a git worktree any more: nothing of a peer's to keep.
                let _ = std::fs::remove_dir_all(peer.path());
                continue;
            };
            let Some(git_root) = Path::new(&common)
                .parent()
                .map(|root| root.to_string_lossy().into_owned())
            else {
                continue;
            };
            let worktree = PeerWorktree {
                git_root,
                path,
                branch,
                base: None,
                peer_id: peer.file_name().to_string_lossy().into_owned(),
            };
            if let Err(error) = release_peer_worktree(backend, &worktree).await {
                tracing::warn!(%error, worktree = %worktree.path, "Could not release an orphaned peer worktree");
            }
        }
        let _ = std::fs::remove_dir(tree.path());
    }
}

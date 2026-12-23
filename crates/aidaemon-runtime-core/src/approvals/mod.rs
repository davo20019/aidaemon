//! Owner approvals on the SDK kernel: the host's approval rules, the
//! owner's session grants, and the resolver that asks the owner.
//!
//! The kernel's `ApprovalPolicy` (registered last, after `UntrustedHook`)
//! consults [`AppApprovalRules`] for the daemon's own facts and the chat's
//! [`SessionGrants`]; an ask becomes a typed
//! [`sdk::InterruptKind::OwnerApproval`] interruption, which
//! [`DaemonInterruptResolver`] settles by sending the owner a card through
//! the [`ApprovalBroker`]. A card waits until the owner answers it, the turn
//! is stopped, or the daemon restarts: never for a fixed time (live
//! 2026-12-06: cards that expired after five minutes skipped steps the owner,
//! on a phone, approved minutes later). A denial and a send failure deny, and
//! the kernel then refuses every later call of the run that overlaps the
//! declined effects; a card left unanswered (the run stopped, a restart) is no
//! answer, not a refusal.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use aidaemon_core as sdk;
use aidaemon_policies::{ApprovalRules, RuleDecision, SessionGrants};
use async_trait::async_trait;
use serde_json::{Value, json};
use tokio::sync::oneshot;

use aidaemon_channels::hub::ApprovalRequest;
use aidaemon_events::{DecisionType, EventEmitter};
use aidaemon_tools::OutcomeTool as Tool;
use aidaemon_tools::command_risk::{PermissionMode, RiskLevel};
use aidaemon_tools::semantics::{
    ApprovalCall, ApprovalKind, ApprovalResponse, GrantOffer, OwnerApprovalNeed, ScopeEscalation,
    ToolCallContext, UserRole,
};

use crate::host::DecisionRecorder;
use crate::turn::tool_dispatch::{ScopeCheck, access_manifest_scope_check, names_sensitive_path};
use crate::untrusted::UntrustedVerifier;

pub mod agent_asks;
pub mod broker;
pub mod device_ceiling;
pub mod elicitation;

pub use broker::ApprovalBroker;
pub use elicitation::{
    DEFAULT_ELICITATION_TTL, DEFAULT_ELICITATION_TTL_DAYS, ElicitationCoordinator,
    ElicitationDispatcher, ElicitationStatus, NewPendingElicitation, PendingElicitation,
    PendingElicitationStore, should_skip_generic_precall_approval,
};

/// Reason recorded when the owner answers Deny.
const DECLINED_BY_OWNER: &str = "declined by the owner";
/// Reason recorded for a card that was lost when its run was cut off.
const RUN_ABANDONED: &str = "the run was cut off before the owner answered";
/// Reason recorded when the card could not be delivered.
const COULD_NOT_REACH: &str = "could not reach the owner";

/// The daemon's approval rules for one turn, built from the turn's facts.
///
/// The rules hold only the turn's facts and dispatch generically: each
/// call goes to its tool's `ToolSemantics::owner_approval_request` with a
/// `ToolCallContext` built from these facts (never from the call's
/// arguments). The tools own their ladders: `http_request` keeps H7,
/// `manage_api` asks about a live probe that may POST, and the terminal
/// runs its T8 ladder.
///
/// A tool whose `dispatch_facts().runs_as_judged` holds (the terminal) is
/// judged in the canonical form the dispatcher executes, with the scope the
/// dispatcher will check, and that judgment is recorded so the dispatcher
/// runs the call exactly as judged. A tool with no opinion defers to the
/// policy's mode (`Never`), so it runs as before.
#[derive(Debug, Clone, Default)]
pub struct AppApprovalRules {
    /// The whole request's use of this computer's apps, so one card can name
    /// what all its sub-agents were started for.
    pub desk: crate::authority::RequestDesk,
    /// A trusted scheduled session (never under a mandate): the tools' own
    /// ladders skip their cards for it.
    pub trusted_session: bool,
    /// A mandate run: the dispatcher admits only calls its exact action
    /// grant covers, so the owner already approved them.
    pub mandate_preapproved: bool,
    /// The turn's session.
    pub session_id: String,
    /// The turn's task, as its tool calls see it: a tool that keeps state per
    /// task (computer_use's window snapshots) finds the same state when the
    /// call is judged as when it runs.
    pub task_id: Option<String>,
    /// The turn's id.
    pub turn_id: Option<String>,
    /// The message the turn answers.
    pub user_message: Option<String>,
    /// The channel the turn came from, when it has an id.
    pub channel_id: Option<String>,
    /// The single project the turn is scoped to.
    pub project_scope: Option<String>,
    /// A guest's granted workspace root (only under an active grant).
    pub workspace_collaboration_root: Option<String>,
    /// The chat whose approvals cover the turn (a sub-agent's parent chat).
    pub grant_session: String,
    /// The role of the turn's user (`None` when unknown).
    pub user_role: Option<UserRole>,
    /// Visibility of the channel the turn came from (`None` when unknown),
    /// so a tool's judgment needs no card for a call its run refuses there.
    pub channel_visibility: Option<aidaemon_core::ChannelVisibility>,
    /// The session was started by an automated trigger (an email, an
    /// event), not by the owner: its terminal calls always ask.
    pub untrusted_trigger_session: bool,
    /// The project the turn works in, as its tool calls see it
    /// (`ToolCallContext::project`): a tool judges the same project it will
    /// run in.
    pub project: Option<aidaemon_core::ProjectRef>,
    /// The turn's tool whose calls are judged in canonical form (the
    /// terminal), with the turn's canonicalizer.
    pub terminal: Option<TerminalApprovals>,
    /// The turn's tools, whose own approval requests the rules consult.
    pub tools: ApprovalTools,
    /// The folders the turn guessed from conversation text. A file write
    /// outside them asks the owner; empty when nobody can answer or a real
    /// grant bounds the turn.
    pub guessed_scopes: Vec<String>,
    /// The turn's project directory, which anchors relative targets.
    pub known_project_dir: Option<Arc<std::sync::Mutex<Option<String>>>>,
    /// How paths are classified for this daemon.
    pub paths: aidaemon_tools::path_class::DaemonPaths,
    /// The run's declines as the kernel last showed them to these rules
    /// (`HookContext::declined`, which every judged call refreshes): a
    /// child spawned from this turn starts with them.
    pub run_declines: RunDeclines,
    /// The request's device ceiling ([`crate::device_cap`]): in a capped
    /// run a card above Medium offers only Allow once and records no lasting
    /// grant, and the rating a tool gives a call is kept for the cap's hook.
    pub device_cap: crate::device_cap::DeviceCap,
    /// What each judged call's tool let the owner grant
    /// (`OutcomeTool::approval_grant`), captured when the call was judged:
    /// its card is presented, and the owner's answer recorded, for this
    /// offer, never one recomputed from live state that changed meanwhile.
    pub offers: CapturedOffers,
}

/// How many captured offers are kept (the oldest go first): a call a grant
/// covered without a card never takes its own.
const MAX_CAPTURED_OFFERS: usize = 512;

/// The [`GrantOffer`] each judged call's tool made, keyed by run and call
/// id (call ids are only unique within a run).
#[derive(Debug, Clone, Default)]
pub struct CapturedOffers(Arc<Mutex<CapturedOfferMap>>);

#[derive(Debug, Default)]
struct CapturedOfferMap {
    offers: HashMap<(sdk::RunId, String), (u64, GrantOffer)>,
    next: u64,
}

impl CapturedOffers {
    /// Keep `offer` for `call_id` in `run` (`None` forgets any earlier one).
    pub fn capture(&self, run: sdk::RunId, call_id: &str, offer: Option<GrantOffer>) {
        let mut map = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let key = (run, call_id.to_string());
        let Some(offer) = offer else {
            map.offers.remove(&key);
            return;
        };
        let seq = map.next;
        map.next += 1;
        map.offers.insert(key, (seq, offer));
        while map.offers.len() > MAX_CAPTURED_OFFERS {
            let Some(oldest) = map
                .offers
                .iter()
                .min_by_key(|(_, (seq, _))| *seq)
                .map(|(key, _)| key.clone())
            else {
                break;
            };
            map.offers.remove(&oldest);
        }
    }

    /// The offer captured for `call_id` in `run`, if any.
    pub fn get(&self, run: sdk::RunId, call_id: &str) -> Option<GrantOffer> {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .offers
            .get(&(run, call_id.to_string()))
            .map(|(_, offer)| offer.clone())
    }

    /// Remove and return the offer captured for `call_id` in `run`.
    pub fn take(&self, run: sdk::RunId, call_id: &str) -> Option<GrantOffer> {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .offers
            .remove(&(run, call_id.to_string()))
            .map(|(_, offer)| offer)
    }
}

/// The turn's tools as the approval rules consult them, by name.
#[derive(Clone, Default)]
pub struct ApprovalTools(Vec<Arc<dyn Tool>>);

impl ApprovalTools {
    pub fn new(tools: impl IntoIterator<Item = Arc<dyn Tool>>) -> Self {
        Self(tools.into_iter().collect())
    }

    fn find(&self, name: &str) -> Option<&Arc<dyn Tool>> {
        self.0.iter().find(|tool| tool.name() == name)
    }
}

impl std::fmt::Debug for ApprovalTools {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list()
            .entries(self.0.iter().map(|tool| tool.name().to_string()))
            .finish()
    }
}

/// The effects the owner declined in a run, as the kernel's hook context
/// reports them (`RunState::declined`). Declines only grow within a
/// daemon run, so the latest view holds every earlier one.
///
/// Once bound to its turn's run, it takes in that run's declines only: the
/// same hooks also judge a run a restart left unfinished, settled before
/// the turn, and what that run declined (with nobody asked) is not the
/// owner's answer in this one.
#[derive(Debug, Clone, Default)]
pub struct RunDeclines(Arc<Mutex<(Option<sdk::RunId>, Vec<sdk::EffectKey>)>>);

impl RunDeclines {
    /// Take in only `run`'s declines from now on.
    pub fn bind(&self, run: sdk::RunId) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).0 = Some(run);
    }

    /// Take in `run`'s declines as a hook context shows them.
    pub fn observe(&self, run: sdk::RunId, declined: &[sdk::EffectKey]) {
        let mut guard = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let (bound, seen) = &mut *guard;
        if bound.is_some_and(|bound| bound != run) {
            return;
        }
        for key in declined {
            if !seen.contains(key) {
                seen.push(key.clone());
            }
        }
    }

    /// Every decline seen so far.
    pub fn snapshot(&self) -> Vec<sdk::EffectKey> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).1.clone()
    }
}

/// How the controller's filesystem scope check sees a terminal call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TerminalScope {
    InScope,
    /// Exact out-of-scope targets the owner may authorize (a confined
    /// capability escalation).
    Escalate(ScopeEscalation),
    /// The dispatcher refuses the call (for this reason); nobody is asked.
    Refused(String),
}

impl TerminalScope {
    /// The scope check the dispatcher applies for a call judged this way:
    /// exactly the judged one, never a recomputation (the turn's known
    /// project directory may have moved since the judgment).
    pub fn as_scope_check(&self) -> Option<ScopeCheck> {
        match self {
            Self::InScope => None,
            Self::Escalate(escalation) => Some(ScopeCheck::Escalatable {
                reason: "the out-of-scope targets the owner was asked about".to_string(),
                escalation: escalation.clone(),
            }),
            Self::Refused(reason) => Some(ScopeCheck::Rejected(reason.clone())),
        }
    }
}

pub use crate::call_args::CanonicalCall;

/// A terminal call as the kernel judged it.
#[derive(Debug, Clone, PartialEq)]
pub struct JudgedTerminal {
    pub call: CanonicalCall,
    pub scope: TerminalScope,
}

/// Canonicalize and scope-check one call, by run and call id.
type Canonicalize = dyn Fn(sdk::RunId, &str, &serde_json::Value) -> JudgedTerminal + Send + Sync;

/// Test seams on the judgment path, by session: drop a judgment before the
/// dispatcher takes it, or make the kernel judge a call with a given scope.
#[cfg(any(test, feature = "testing"))]
#[derive(Debug, Clone)]
pub enum JudgmentSeam {
    DropJudgment,
    JudgedScope(TerminalScope),
}

#[cfg(any(test, feature = "testing"))]
pub static JUDGMENT_SEAMS: std::sync::LazyLock<Mutex<HashMap<String, JudgmentSeam>>> =
    std::sync::LazyLock::new(|| Mutex::new(HashMap::new()));

#[cfg(any(test, feature = "testing"))]
pub fn judgment_seam(session_id: &str) -> Option<JudgmentSeam> {
    JUDGMENT_SEAMS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(session_id)
        .cloned()
}

/// The canonical form of each terminal call the kernel judged, keyed by
/// run and call id (call ids are only unique within a run, and concurrent
/// runs share no entries): the dispatcher executes exactly these arguments.
#[derive(Debug, Clone, Default)]
pub struct JudgedCalls(Arc<Mutex<HashMap<(sdk::RunId, String), JudgedTerminal>>>);

impl JudgedCalls {
    /// The judged form of `call_id` in `run`, if the kernel judged it.
    pub fn get(&self, run: sdk::RunId, call_id: &str) -> Option<JudgedTerminal> {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&(run, call_id.to_string()))
            .cloned()
    }

    /// Remove and return the judged form of `call_id` in `run`.
    pub fn take(&self, run: sdk::RunId, call_id: &str) -> Option<JudgedTerminal> {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&(run, call_id.to_string()))
    }

    fn insert(&self, run: sdk::RunId, call_id: &str, judged: JudgedTerminal) {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert((run, call_id.to_string()), judged);
    }
}

/// The terminal whose approval ladder the kernel's rules run, how a call is
/// canonicalized and scope-checked for this turn, and the calls judged so
/// far (which the dispatcher then runs as judged).
#[derive(Clone)]
pub struct TerminalApprovals {
    tool: Arc<dyn Tool>,
    canonicalize: Option<Arc<Canonicalize>>,
    judged: JudgedCalls,
}

impl std::fmt::Debug for TerminalApprovals {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TerminalApprovals")
            .field("canonicalize", &self.canonicalize.is_some())
            .finish_non_exhaustive()
    }
}

impl TerminalApprovals {
    /// The tool among `tools` whose calls the kernel judges in canonical
    /// form (`dispatch_facts().runs_as_judged`), if there is one.
    pub fn find(tools: &[Arc<dyn Tool>]) -> Option<Self> {
        let tool = tools
            .iter()
            .find(|tool| tool.dispatch_facts().runs_as_judged)?
            .clone();
        Some(Self {
            tool,
            canonicalize: None,
            judged: JudgedCalls::default(),
        })
    }

    /// The terminal tool itself.
    pub fn tool(&self) -> Arc<dyn Tool> {
        self.tool.clone()
    }

    /// Canonicalize and scope-check calls as the turn's dispatcher does,
    /// recording each judged call in `judged` for the dispatcher.
    pub fn with_canonicalizer(
        mut self,
        canonicalize: impl Fn(sdk::RunId, &str, &serde_json::Value) -> JudgedTerminal
        + Send
        + Sync
        + 'static,
        judged: JudgedCalls,
    ) -> Self {
        self.canonicalize = Some(Arc::new(canonicalize));
        self.judged = judged;
        self
    }

    /// The call in the form the dispatcher will execute, with its scope.
    pub fn judge(&self, run: sdk::RunId, call_id: &str, raw: &serde_json::Value) -> JudgedTerminal {
        match &self.canonicalize {
            Some(canonicalize) => canonicalize(run, call_id, raw),
            None => JudgedTerminal {
                call: CanonicalCall::stripped(Some(self.tool.as_ref()), raw),
                scope: TerminalScope::InScope,
            },
        }
    }

    /// The judged form of the call `call_id` in `run`, if the kernel judged it.
    pub fn judged(&self, run: sdk::RunId, call_id: &str) -> Option<JudgedTerminal> {
        self.judged.get(run, call_id)
    }

    fn remember(&self, run: sdk::RunId, call_id: &str, call: JudgedTerminal) {
        self.judged.insert(run, call_id, call);
    }
}

/// The rules' decision for what a tool said about a call.
fn rule_decision(need: OwnerApprovalNeed) -> RuleDecision {
    match need {
        OwnerApprovalNeed::Ask(request) => RuleDecision::Ask(request),
        OwnerApprovalNeed::NotNeeded => RuleDecision::Allow,
        OwnerApprovalNeed::Unjudged => RuleDecision::Defer,
    }
}

impl AppApprovalRules {
    /// The dispatcher's facts for a call of this turn, with the scope
    /// escalation the dispatcher judged for it.
    fn call_facts(&self, escalation: Option<ScopeEscalation>) -> ToolCallContext {
        let mut facts = crate::call_facts::TurnFacts {
            session_id: self.session_id.clone(),
            grant_session: self.grant_session.clone(),
            task_id: self.task_id.clone(),
            turn_id: self.turn_id.clone(),
            user_message: self.user_message.clone(),
            user_role: self.user_role,
            channel_visibility: self.channel_visibility,
            channel_id: self.channel_id.clone(),
            trusted_session: self.trusted_session,
            untrusted_source: self.untrusted_trigger_session,
            project: self.project.clone(),
            project_scope: self.project_scope.clone(),
            workspace_collaboration_root: self.workspace_collaboration_root.clone(),
            scope_escalation: escalation,
        }
        .into_context();
        facts.mandate_preapproved = self.mandate_preapproved;
        facts.extensions.insert(self.desk.clone());
        facts
    }

    /// The judged-form tool if `name` is it.
    fn judged_tool(&self, name: &str) -> Option<&TerminalApprovals> {
        self.terminal
            .as_ref()
            .filter(|approvals| approvals.tool.name() == name)
    }

    fn tool(&self, name: &str) -> Option<&Arc<dyn Tool>> {
        self.judged_tool(name)
            .map(|approvals| &approvals.tool)
            .or_else(|| self.tools.find(name))
    }

    /// The mode a card for `tool` is sent with: the tool's own
    /// (`approval_card_mode`), Cautious otherwise.
    pub fn card_permission_mode(&self, tool: &str) -> PermissionMode {
        self.tool(tool)
            .and_then(|tool| tool.approval_card_mode())
            .unwrap_or(PermissionMode::Cautious)
    }

    /// The kind of card `request` for `tool` is sent as: the tool's own
    /// (`approval_card_kind`), a standard command card otherwise.
    pub fn card_kind(&self, tool: &str, request: &sdk::OwnerApprovalRequest) -> ApprovalKind {
        self.tool(tool)
            .map(|tool| tool.approval_card_kind(request))
            .unwrap_or_default()
    }

    /// Whether `tool` keeps the owner's answers in its own grant stores
    /// (`dispatch_facts().keeps_own_grants`) instead of the session grants.
    pub fn keeps_own_grants(&self, tool: &str) -> bool {
        self.tool(tool)
            .is_some_and(|tool| tool.dispatch_facts().keeps_own_grants)
    }

    /// The card for a file write outside the folders the turn guessed. Asks
    /// nothing for a write the dispatcher refuses anyway, so the owner is
    /// never asked to approve a call that cannot run.
    fn write_outside_guess_request(
        &self,
        tool: &dyn Tool,
        arguments: &serde_json::Value,
    ) -> Option<sdk::OwnerApprovalRequest> {
        if self.guessed_scopes.is_empty() {
            return None;
        }
        let arguments = arguments.to_string();
        let mut manifest = aidaemon_tools::semantics::prepare_invocation(tool, &arguments)
            .map(|prepared| prepared.access_manifest)
            .unwrap_or_else(|_| tool.call_access_manifest(&arguments));
        manifest.read_targets.clear();
        if manifest.write_targets.is_empty() || names_sensitive_path(&manifest, &self.paths) {
            return None;
        }
        let known = self
            .known_project_dir
            .as_ref()
            .and_then(|known| known.lock().ok().and_then(|known| known.clone()));
        let check = |scopes: &[String]| {
            access_manifest_scope_check(
                tool.name(),
                &manifest,
                None,
                scopes,
                known.as_deref(),
                &self.paths,
            )
        };
        if check(&[]).is_some()
            || !matches!(check(&self.guessed_scopes), Some(ScopeCheck::Rejected(_)))
        {
            return None;
        }
        let paths = manifest
            .write_targets
            .iter()
            .map(|target| target.value.as_str())
            .collect::<Vec<_>>();
        let mut folders = paths
            .iter()
            .map(|path| {
                std::path::Path::new(path)
                    .parent()
                    .map_or_else(|| (*path).to_string(), |dir| dir.display().to_string())
            })
            .collect::<Vec<_>>();
        folders.sort();
        folders.dedup();
        Some(sdk::OwnerApprovalRequest::plain(
            format!(
                "Write {}? This task looks like it is about {}, and this is outside it.",
                paths.join(", "),
                self.guessed_scopes.join(", ")
            ),
            format!("write outside guessed project: {}", folders.join(", ")),
            sdk::ApprovalRisk::Medium,
            Vec::new(),
        ))
    }

    /// Judge the call the dispatcher will execute (canonicalized), never
    /// the raw one, and record the judgment for the dispatcher.
    async fn judge_canonical(
        &self,
        approvals: &TerminalApprovals,
        run: sdk::RunId,
        call: &sdk::ToolCall,
    ) -> RuleDecision {
        let judged = approvals.judge(run, &call.id, &call.arguments);
        approvals.remember(run, &call.id, judged.clone());
        let (refused, escalation) = match judged.scope {
            // The dispatcher refuses it before the tool runs.
            TerminalScope::Refused(_) => (true, None),
            TerminalScope::Escalate(escalation) => (false, Some(escalation)),
            TerminalScope::InScope => (false, None),
        };
        // A call the dispatcher refuses runs nothing, so nothing about it
        // needs the owner: no tool is asked.
        if refused {
            return rule_decision(OwnerApprovalNeed::NotNeeded);
        }
        let approval_call = ApprovalCall {
            arguments: &judged.call.arguments,
            as_sent: &call.arguments,
            refused,
        };
        let facts = self.call_facts(escalation);
        let need = approvals
            .tool
            .owner_approval_request(&approval_call, &facts)
            .await;
        self.capture_offer(
            approvals.tool.as_ref(),
            run,
            call,
            &approval_call,
            &facts,
            &need,
        )
        .await;
        rule_decision(need)
    }

    /// Capture what `tool` lets the owner grant for a call it may ask about
    /// (an ask, or no opinion the policy's mode may turn into one), so the
    /// card and the answer use this offer.
    async fn capture_offer(
        &self,
        tool: &dyn Tool,
        run: sdk::RunId,
        call: &sdk::ToolCall,
        approval_call: &ApprovalCall<'_>,
        facts: &ToolCallContext,
        need: &OwnerApprovalNeed,
    ) {
        let offer = match need {
            OwnerApprovalNeed::Ask(_) | OwnerApprovalNeed::Unjudged => {
                tool.approval_grant(approval_call, facts).await
            }
            OwnerApprovalNeed::NotNeeded => None,
        };
        self.offers.capture(run, &call.id, offer);
    }

    /// Whether the owner already granted the reusable scope the call's tool
    /// offered ([`aidaemon_tools::semantics::ScopedGrants`]), for a tool
    /// whose grants the runtime keeps. A tool keeping its own grants judges
    /// them in its own ladder.
    fn scoped_grant_covers(&self, run: sdk::RunId, call: &sdk::ToolCall) -> bool {
        if self.keeps_own_grants(&call.name) {
            return false;
        }
        self.offers.get(run, &call.id).is_some_and(|offer| {
            offer.max >= aidaemon_tools::semantics::GrantLifetime::Session
                && self.call_facts(None).scoped_grants().covers(&offer.scope)
        })
    }

    /// How a card for `request` about `call` is presented: the tool's own
    /// kind and mode, narrowed to the offer captured when it was judged (a
    /// once-only offer gets a one-time card; a session offer never shows
    /// Always).
    pub fn card_presentation(
        &self,
        offer: Option<&GrantOffer>,
        tool: &str,
        request: &sdk::OwnerApprovalRequest,
    ) -> (ApprovalKind, PermissionMode) {
        let kind = self.card_kind(tool, request);
        let mode = self.card_permission_mode(tool);
        match offer {
            Some(offer) => (
                aidaemon_tools::semantics::offered_card_kind(offer, kind),
                aidaemon_tools::semantics::offered_card_mode(offer, mode),
            ),
            None => (kind, mode),
        }
    }

    /// Add to the safety check's `request` about `call` what the tool's own
    /// approval rule would warn of, and its rating when that is higher.
    async fn add_own_warnings(
        &self,
        run: sdk::RunId,
        call: &sdk::ToolCall,
        request: &mut sdk::OwnerApprovalRequest,
    ) {
        let own = if let Some(approvals) = self.judged_tool(&call.name) {
            self.judge_canonical(approvals, run, call).await
        } else if let Some(tool) = self.tools.find(&call.name) {
            rule_decision(
                tool.owner_approval_request(
                    &ApprovalCall::as_sent(&call.arguments),
                    &self.call_facts(None),
                )
                .await,
            )
        } else {
            return;
        };
        let RuleDecision::Ask(own) = own else {
            return;
        };
        // An unlock or a take-over keeps its own card.
        if !aidaemon_policies::a_yes_answers(&own) {
            return;
        }
        if crate::device_cap::risk_rank(own.risk) > crate::device_cap::risk_rank(request.risk) {
            request.risk = own.risk;
        }
        request.warnings.extend(own.warnings);
    }

    /// Apply the owner's answer to a card to the tool's own grant stores
    /// (`None`: the card timed out or never reached the owner), for the
    /// call as it was judged when the card was asked.
    pub async fn record_owner_answer(
        &self,
        run: sdk::RunId,
        call: &sdk::ToolCall,
        response: Option<ApprovalResponse>,
    ) {
        if let Some(approvals) = self.judged_tool(&call.name) {
            let judged = approvals
                .judged(run, &call.id)
                .unwrap_or_else(|| approvals.judge(run, &call.id, &call.arguments));
            let (refused, escalation) = match judged.scope {
                TerminalScope::Refused(_) => (true, None),
                TerminalScope::Escalate(escalation) => (false, Some(escalation)),
                TerminalScope::InScope => (false, None),
            };
            let approval_call = ApprovalCall {
                arguments: &judged.call.arguments,
                as_sent: &call.arguments,
                refused,
            };
            approvals
                .tool
                .record_owner_answer(&approval_call, &self.call_facts(escalation), response)
                .await;
        } else if let Some(tool) = self.tools.find(&call.name) {
            tool.record_owner_answer(
                &ApprovalCall::as_sent(&call.arguments),
                &self.call_facts(None),
                response,
            )
            .await;
        }
    }
}

#[async_trait]
impl ApprovalRules for AppApprovalRules {
    async fn judge(
        &self,
        ctx: &sdk::HookContext<'_>,
        call: &sdk::ToolCall,
        info: &sdk::ToolInfo,
    ) -> RuleDecision {
        let decision = self.judge_call(ctx, call, info).await;
        // The tool's own rating of the call, kept whether or not a grant
        // then covers the ask: a capped run asks about it above Medium.
        if let RuleDecision::Ask(request) = &decision {
            self.device_cap
                .rate(ctx.run_id, &device_ceiling::call_key(call), request.risk);
        }
        // An agent the owner gave full access, held to a checked mode by the
        // run's device ceiling: its asks get that full-access answer here,
        // with no card of the rules' own. What is above the ceiling (by the
        // call's typed facts and the rating just kept) the ceiling's hook
        // asks on the phone, once; a refusal stands.
        if matches!(decision, RuleDecision::Ask(_) | RuleDecision::Defer)
            && self.device_cap.is_capped()
            && agent_asks::held_from_full_access(&call.id)
        {
            return RuleDecision::Allow;
        }
        // The owner already allowed the scope the tool offered for this
        // call (this MCP server's tool, this app) for the session: no new
        // card for new arguments in that scope.
        if matches!(decision, RuleDecision::Ask(_) | RuleDecision::Defer)
            && self.scoped_grant_covers(ctx.run_id, call)
        {
            self.offers.take(ctx.run_id, &call.id);
            return RuleDecision::Allow;
        }
        decision
    }
}

impl AppApprovalRules {
    async fn judge_call(
        &self,
        ctx: &sdk::HookContext<'_>,
        call: &sdk::ToolCall,
        _info: &sdk::ToolInfo,
    ) -> RuleDecision {
        self.run_declines.observe(ctx.run_id, ctx.declined);
        if let Some(approvals) = self.judged_tool(&call.name) {
            return self.judge_canonical(approvals, ctx.run_id, call).await;
        }
        let Some(tool) = self.tools.find(&call.name) else {
            return RuleDecision::Defer;
        };
        let approval_call = ApprovalCall::as_sent(&call.arguments);
        let facts = self.call_facts(None);
        let need = tool.owner_approval_request(&approval_call, &facts).await;
        // `#avoid-duplicate-prompts`: an opaque tool (MCP server) that skips
        // generic pre-call approval via verified HITL elicitation delegation
        // may do so ONLY when the turn is untainted and owner-authorized.
        let need = if matches!(need, OwnerApprovalNeed::NotNeeded)
            && tool.dispatch_facts().opaque_execution
            && !tool.capabilities().read_only
            && !should_skip_generic_precall_approval(
                true,
                ctx.untrusted_seen || self.untrusted_trigger_session,
                matches!(self.user_role, Some(UserRole::Owner)),
            ) {
            OwnerApprovalNeed::Unjudged
        } else {
            need
        };
        self.capture_offer(
            tool.as_ref(),
            ctx.run_id,
            call,
            &approval_call,
            &facts,
            &need,
        )
        .await;
        if !matches!(need, OwnerApprovalNeed::Ask(_))
            && let Some(request) = self.write_outside_guess_request(tool.as_ref(), &call.arguments)
        {
            // This card is about the write, not what the tool offered.
            self.offers.capture(ctx.run_id, &call.id, None);
            return RuleDecision::Ask(request);
        }
        rule_decision(need)
    }
}

/// The owner's approvals across turns: the card channel, one set of grants
/// per chat session, and the cards still waiting for an answer.
///
/// A chat's grants are shared with every child agent spawned from it (they
/// are keyed by [`grant_session`]): "Allow for session" on a request in a
/// chat also covers the identical request from that chat's children.
pub struct OwnerApprovals {
    broker: std::sync::RwLock<Option<ApprovalBroker>>,
    grants: Mutex<HashMap<String, Arc<SessionGrants>>>,
    /// Cards waiting for the owner. Dropping an entry (a restart loses them
    /// all) ends the wait as unanswered.
    pending: Mutex<HashMap<u64, oneshot::Sender<()>>>,
    next_card: AtomicU64,
    /// How long a card waits before it counts as unanswered: `None` (no
    /// limit) except in tests that need an unanswered card.
    timeout: Option<Duration>,
}

impl Default for OwnerApprovals {
    fn default() -> Self {
        Self {
            broker: std::sync::RwLock::new(None),
            grants: Mutex::new(HashMap::new()),
            pending: Mutex::new(HashMap::new()),
            next_card: AtomicU64::new(0),
            timeout: None,
        }
    }
}

impl std::fmt::Debug for OwnerApprovals {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OwnerApprovals")
            .field("timeout", &self.timeout)
            .finish_non_exhaustive()
    }
}

/// How the owner settled a card.
enum Answer {
    Granted(ApprovalResponse),
    Declined(String),
}

impl OwnerApprovals {
    /// Approvals whose cards count as unanswered after `timeout`, for tests
    /// of an unanswered card (a card waits for the owner without a limit).
    #[cfg(any(test, feature = "testing"))]
    pub fn with_timeout(timeout: Duration) -> Self {
        Self {
            timeout: Some(timeout),
            ..Self::default()
        }
    }

    /// The channel cards go out on (set once channels are up).
    pub fn set_broker(&self, broker: ApprovalBroker) {
        *self.broker.write().unwrap_or_else(|e| e.into_inner()) = Some(broker);
    }

    /// The grants of one chat session.
    pub fn grants_for(&self, session_id: &str) -> Arc<SessionGrants> {
        self.grants
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(session_id.to_string())
            .or_default()
            .clone()
    }

    /// The owner approved `request` for the rest of the session. For
    /// http_request, Always means Session, as it always did.
    pub fn record_grant(&self, session_id: &str, request: &sdk::OwnerApprovalRequest) {
        self.grants_for(session_id).grant(request);
    }

    /// Keep the owner's `response` (already capped to `offer`) to a card
    /// about `request` for the grant session `session_id`: a lasting answer
    /// covers the exact request again, and with a reusable offered scope
    /// that whole scope ([`aidaemon_tools::semantics::ScopedGrants`]). The
    /// scope is the one captured when the card was asked, never recomputed.
    pub fn record_answer(
        &self,
        session_id: &str,
        request: &sdk::OwnerApprovalRequest,
        offer: Option<&GrantOffer>,
        response: &ApprovalResponse,
    ) {
        if !matches!(
            response,
            ApprovalResponse::AllowSession | ApprovalResponse::AllowAlways
        ) {
            return;
        }
        self.record_grant(session_id, request);
        if let (Some(offer), Some(lifetime)) = (offer, response.grant_lifetime()) {
            aidaemon_tools::semantics::ScopedGrants::for_session(session_id).grant(offer, lifetime);
        }
    }

    /// Forget every waiting card, as a restart does.
    #[cfg(any(test, feature = "testing"))]
    pub fn abandon_pending(&self) {
        self.pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    /// Send the owner a card for `request` and wait for the answer.
    async fn ask(
        &self,
        card_session: &str,
        request: &sdk::OwnerApprovalRequest,
        permission_mode: PermissionMode,
        kind: ApprovalKind,
        cancel: &tokio_util::sync::CancellationToken,
    ) -> Answer {
        let broker = self
            .broker
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let Some(broker) = broker else {
            return Answer::Declined(COULD_NOT_REACH.to_string());
        };
        // Time on this card is the owner's, not the turn's.
        let _waiting = aidaemon_channels::owner_wait::OwnerWaitClock::begin_waiting();
        let card = self.next_card.fetch_add(1, Ordering::Relaxed);
        let (abandon_tx, abandon_rx) = oneshot::channel::<()>();
        self.pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(card, abandon_tx);
        let (response_tx, response_rx) = oneshot::channel();
        // No expiry: the card waits for the owner, who may be away from the
        // chat for a while (the turn's hang limits leave this wait out). A
        // card that says when it stops being allowable ends then.
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default();
        let card_ends = request
            .card
            .as_ref()
            .and_then(|card| card.action.expires_at_ms());
        let wait = self
            .timeout
            .or(card_ends.map(|at| Duration::from_millis(at).saturating_sub(now)));
        let expires_at_ms = wait.and_then(|wait| u64::try_from((now + wait).as_millis()).ok());
        let sent = broker
            .send(ApprovalRequest {
                expires_at_ms,
                command: request.summary.clone(),
                session_id: card_session.to_string(),
                risk_level: card_risk(request.risk),
                warnings: request.warnings.clone(),
                permission_mode,
                response_tx,
                kind,
                card: request.card.clone(),
            })
            .await;
        let answer = if sent.is_err() {
            Answer::Declined(COULD_NOT_REACH.to_string())
        } else {
            tokio::select! {
                response = response_rx => match response {
                    Ok(response) => Answer::Granted(response),
                    // The channel dropped the card without an answer.
                    Err(_) => Answer::Declined(COULD_NOT_REACH.to_string()),
                },
                wait = async {
                    match wait {
                        Some(wait) => {
                            tokio::time::sleep(wait).await;
                            wait
                        }
                        None => std::future::pending().await,
                    }
                } => Answer::Declined(no_answer_reason(wait)),
                // The waiting entry is gone (a restart): the card is stale.
                _ = abandon_rx => Answer::Declined(RUN_ABANDONED.to_string()),
                _ = cancel.cancelled() => {
                    Answer::Declined("the turn was cancelled before the owner answered".to_string())
                }
            }
        };
        self.pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&card);
        match answer {
            Answer::Granted(ApprovalResponse::Deny) => {
                Answer::Declined(DECLINED_BY_OWNER.to_string())
            }
            other => other,
        }
    }
}

/// The owner's answer as it stands under the offer its card was asked with:
/// never longer than the offer's `max` (Always on a session offer is Allow
/// for session; any Allow on a once offer is Allow once).
fn granted_answer(offer: Option<&GrantOffer>, response: ApprovalResponse) -> ApprovalResponse {
    match offer {
        Some(offer) => response.capped_to(offer),
        None => response,
    }
}

/// The session whose grants a turn uses and adds to: the human-facing chat
/// a child agent was spawned from, else the turn's own session.
pub fn grant_session(approval_session_id: Option<&str>, session_id: &str) -> String {
    approval_session_id.unwrap_or(session_id).to_string()
}

/// The request as its card shows it: a sub-agent's card names the mission
/// it was delegated (the last step of its inherited lineage), so the owner
/// can tell concurrent sub-agents' cards apart. The request itself (subject,
/// effects, grants) is unchanged.
fn asked_by<'r>(
    mission: Option<&str>,
    request: &'r sdk::OwnerApprovalRequest,
) -> std::borrow::Cow<'r, sdk::OwnerApprovalRequest> {
    let mission = mission
        .map(|mission| mission.trim())
        .filter(|mission| !mission.is_empty());
    match mission {
        Some(mission) => {
            let mut shown = request.clone();
            shown.summary = sub_agent_card_summary(mission, &request.summary);
            if let Some(card) = &mut shown.card {
                card.asked_by = Some(sub_agent_name(mission));
            }
            std::borrow::Cow::Owned(shown)
        }
        None => std::borrow::Cow::Borrowed(request),
    }
}

/// How many characters of a sub-agent's name a card shows.
const CARD_MISSION_CHARS: usize = 40;

/// A sub-agent's card opens with its short name in plain words ("Drupal
/// install asks:"): the title its parent gave it, else its mission's first
/// line cut at a whole word.
fn sub_agent_card_summary(mission: &str, summary: &str) -> String {
    format!("{} asks:\n{summary}", sub_agent_name(mission))
}

/// A sub-agent's short name: the title its parent gave it, else its
/// mission's first line cut at a whole word.
fn sub_agent_name(mission: &str) -> String {
    let line = mission.lines().next().unwrap_or_default().trim();
    let line = line.trim_end_matches('.');
    if line.chars().count() <= CARD_MISSION_CHARS {
        line.to_string()
    } else {
        let head: String = line.chars().take(CARD_MISSION_CHARS - 1).collect();
        let kept = head
            .rfind(char::is_whitespace)
            .map_or(head.as_str(), |at| &head[..at]);
        format!("{}…", kept.trim_end())
    }
}

/// The card's risk level for a kernel request.
/// The card's risk level for a kernel approval request: the inverse of
/// [`approval_risk`], so a level survives the round trip.
pub fn card_risk(risk: sdk::ApprovalRisk) -> RiskLevel {
    match risk {
        sdk::ApprovalRisk::Low => RiskLevel::Safe,
        sdk::ApprovalRisk::Medium => RiskLevel::Medium,
        sdk::ApprovalRisk::Critical => RiskLevel::Critical,
        _ => RiskLevel::High,
    }
}

/// A tool's risk level as a kernel approval request's risk.
pub fn approval_risk(risk: RiskLevel) -> sdk::ApprovalRisk {
    match risk {
        RiskLevel::Safe => sdk::ApprovalRisk::Low,
        RiskLevel::Medium => sdk::ApprovalRisk::Medium,
        RiskLevel::High => sdk::ApprovalRisk::High,
        RiskLevel::Critical => sdk::ApprovalRisk::Critical,
    }
}

fn risk_name(risk: sdk::ApprovalRisk) -> &'static str {
    match risk {
        sdk::ApprovalRisk::Low => "low",
        sdk::ApprovalRisk::Medium => "medium",
        sdk::ApprovalRisk::Critical => "critical",
        _ => "high",
    }
}

/// The decline reason for a card nobody answered within `timeout`.
pub fn no_answer_reason(timeout: Duration) -> String {
    let secs = timeout.as_secs_f64();
    let within = if timeout.as_secs() >= 60 && timeout.as_secs().is_multiple_of(60) {
        let minutes = timeout.as_secs() / 60;
        format!("{minutes} minute{}", if minutes == 1 { "" } else { "s" })
    } else {
        format!("{secs} seconds")
    };
    format!("no answer from the owner within {within}")
}

/// The daemon's configured API keys and tokens, refused in outbound calls
/// by the kernel's `EgressGuard`. Never printed.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct ConfiguredSecrets(Vec<String>);

impl ConfiguredSecrets {
    pub fn new(values: Vec<String>) -> Self {
        let mut values: Vec<String> = values
            .into_iter()
            .filter(|value| !value.trim().is_empty())
            .collect();
        values.sort();
        values.dedup();
        Self(values)
    }

    pub fn values(&self) -> &[String] {
        &self.0
    }
}

impl std::fmt::Debug for ConfiguredSecrets {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ConfiguredSecrets({} values)", self.0.len())
    }
}

/// Asks the owner about the kernel's owner-approval interruptions.
pub struct OwnerApprovalResolver<'a> {
    /// Where the resolver's decision points go.
    pub decisions: &'a dyn DecisionRecorder,
    /// The mission a sub-agent was delegated (the last step of its inherited
    /// lineage), named on its cards; `None` for a top-level agent.
    pub mission: Option<&'a str>,
    pub approvals: Arc<OwnerApprovals>,
    /// The turn's rules: a terminal answer goes to the terminal's grants.
    pub rules: Arc<AppApprovalRules>,
    /// Where the card goes (the turn's session; a child's card is routed
    /// to its parent chat by the hub).
    pub card_session: &'a str,
    /// Whose grants an Allow Session adds to: the human-facing chat.
    pub grant_session: String,
    pub emitter: &'a EventEmitter,
    pub task_id: &'a str,
    pub cancel: tokio_util::sync::CancellationToken,
    /// The effects the owner approved in this turn: a request a restart
    /// cut off and this turn asked again and got is not reported undone.
    pub granted: Mutex<Vec<sdk::EffectKey>>,
    /// The questions the owner answered with an Allow in this turn: one
    /// about a call that then did nothing is not asked again.
    pub allowed: Mutex<Vec<Allowed>>,
}

/// A question the owner allowed, and the call it was about.
#[derive(Debug, Clone)]
pub struct Allowed {
    /// What the card asked: another question about the same call is new.
    question: String,
    /// The call, exactly.
    exact: String,
    call_id: String,
    /// [`CallInWords::same_as`], for a tool that can tell by itself whether
    /// anything was done since.
    ///
    /// [`CallInWords::same_as`]: aidaemon_tools::semantics::CallInWords::same_as
    same_as: Option<String>,
}

impl Allowed {
    fn new(question: &str, call: &sdk::ToolCall, same_as: Option<String>) -> Self {
        Self {
            question: question.to_string(),
            exact: format!("{} {}", call.name, call.arguments),
            call_id: call.id.clone(),
            same_as,
        }
    }

    /// Whether this answer still holds for `asked`, a later try of the call:
    /// the first one never reached its tool, or its tool says nothing was
    /// done since.
    fn stands_for(&self, asked: &Allowed, receipts: &[&sdk::Receipt]) -> bool {
        self.question == asked.question
            && ((self.same_as.is_some() && self.same_as == asked.same_as)
                || (self.exact == asked.exact && never_ran(&self.call_id, receipts)))
    }
}

/// Whether `call_id` was turned away before its tool ran, by something other
/// than a refusal (bad arguments, a stopped batch).
fn never_ran(call_id: &str, receipts: &[&sdk::Receipt]) -> bool {
    let mut tries = receipts
        .iter()
        .filter(|receipt| receipt.call_id == call_id)
        .peekable();
    tries.peek().is_some()
        && tries.all(|receipt| {
            receipt.stage == sdk::InvocationStage::RejectedBeforeDispatch
                && receipt.status != sdk::ReceiptStatus::Denied
        })
}

/// The model's answer for a call that did not pass the check and enters text
/// in a place nobody can name.
const UNNAMED_PLACE: &str = "Not run, and nothing was done: it enters text wherever the focus \
     is, and that field has no name, so it is not clear where the text would go. Look at the app, \
     then name the field: in one batch, click it by element_index and enter the text.";

/// What the safety check's card asks, as [`Allowed::question`].
const CHECK_QUESTION: &str = "the safety check";

impl OwnerApprovalResolver<'_> {
    async fn record(
        &self,
        condition: &str,
        tool: &str,
        request: &sdk::OwnerApprovalRequest,
        reason: Option<&str>,
    ) {
        let effects: Vec<String> = request
            .effects
            .iter()
            .map(|key| format!("{} {}", key.class, key.target))
            .collect();
        self.decisions
            .record_decision_point(
                self.emitter,
                self.task_id,
                0,
                DecisionType::GateTelemetry,
                format!("owner approval: {condition}"),
                json!({
                    "condition": condition,
                    "tool": tool,
                    "effects": effects,
                    "risk": risk_name(request.risk),
                    "reason": reason,
                }),
            )
            .await;
    }

    /// Decline `request` without a card: its run outlived the conversation
    /// it belonged to.
    async fn decline_unasked(
        &self,
        run: sdk::RunId,
        interruption: &sdk::Interruption,
        request: &sdk::OwnerApprovalRequest,
    ) -> sdk::Resolution {
        let tool = interruption.call.name.as_str();
        self.rules.offers.take(run, &interruption.call.id);
        if self.rules.keeps_own_grants(tool) {
            self.rules
                .record_owner_answer(run, &interruption.call, None)
                .await;
        }
        self.record(
            "owner_approval_declined",
            tool,
            request,
            Some(RUN_ABANDONED),
        )
        .await;
        sdk::Resolution::Unanswered {
            reason: unanswered_reason(tool, RUN_ABANDONED),
        }
    }

    async fn resolve(
        &self,
        state: &sdk::RunState,
        interruption: &sdk::Interruption,
        request: &sdk::OwnerApprovalRequest,
    ) -> sdk::Resolution {
        let run = state.run_id;
        // What the tool offered when the call was judged: the card shows
        // it and the answer is kept for it.
        let offer = self.rules.offers.take(run, &interruption.call.id);
        // An unlock and a take-over are done, not allowed: asked every time.
        let answered_by_a_yes = aidaemon_policies::a_yes_answers(request);
        let asked = Allowed::new(
            &request.summary,
            &interruption.call,
            self.in_words(&interruption.call)
                .await
                .and_then(|words| words.same_as),
        );
        if answered_by_a_yes
            && self
                .still_allowed(state, interruption, request, &asked)
                .await
        {
            return sdk::Resolution::Approve;
        }
        let resolution = self.ask(run, interruption, request, offer).await;
        if answered_by_a_yes && matches!(resolution, sdk::Resolution::Approve) {
            self.keep_allowed(asked);
        }
        resolution
    }

    async fn in_words(
        &self,
        call: &sdk::ToolCall,
    ) -> Option<aidaemon_tools::semantics::CallInWords> {
        self.rules
            .tool(&call.name)?
            .call_in_words(&call.arguments.to_string())
            .await
    }

    /// Why the call would be refused anyway, before anyone is asked about it.
    async fn cannot_run(&self, call: &sdk::ToolCall) -> Option<String> {
        self.rules
            .tool(&call.name)?
            .cannot_run(&call.arguments.to_string(), &self.rules.call_facts(None))
            .await
    }

    fn keep_allowed(&self, asked: Allowed) {
        self.allowed
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(asked);
    }

    /// Whether an Allow given in this turn still answers `asked`; if so the
    /// tool's own grants take it for this try, as they took the first.
    async fn still_allowed(
        &self,
        state: &sdk::RunState,
        interruption: &sdk::Interruption,
        request: &sdk::OwnerApprovalRequest,
        asked: &Allowed,
    ) -> bool {
        let receipts: Vec<&sdk::Receipt> = state
            .receipts
            .iter()
            .filter(|receipt| receipt.run_id == state.run_id)
            .collect();
        // A run capped by its device takes a fresh answer for each call.
        if self.rules.device_cap.is_capped()
            || !self
                .allowed
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .any(|allowed| allowed.stands_for(asked, &receipts))
        {
            return false;
        }
        let tool = interruption.call.name.as_str();
        if self.rules.keeps_own_grants(tool) {
            self.rules
                .record_owner_answer(
                    state.run_id,
                    &interruption.call,
                    Some(ApprovalResponse::AllowOnce),
                )
                .await;
        }
        self.record(
            "owner_approval_still_stands",
            tool,
            request,
            Some("the approved call did nothing before it stopped"),
        )
        .await;
        true
    }

    /// The call declares no effect beyond the agent's own state (its memory,
    /// people store, checklist): a refusal of it goes back to the model, not
    /// to the owner as a card. Such a call is never worth holding the turn
    /// for an answer, and refusing it is the stricter outcome.
    fn only_changes_agent_state(&self, call: &sdk::ToolCall) -> bool {
        self.rules.tool(&call.name).is_some_and(|tool| {
            effects_only_agent_state(&tool.call_effects(&call.arguments.to_string()))
        })
    }

    /// Put a call the clean check would not pass to the owner, for this one
    /// call only. The owner's Deny binds the run like any other decline; a
    /// card nobody answered leaves the check's own refusal standing, which
    /// is not a decline either.
    /// An Allow covers this exact call through the later approval rules
    /// too (`SessionGrants::allow_call_once`), so one answer is enough.
    async fn ask_about_refused_call(
        &self,
        state: &sdk::RunState,
        interruption: &sdk::Interruption,
        verdict: &crate::untrusted::VerifierVerdict,
    ) -> sdk::Resolution {
        let call = &interruption.call;
        let effects = self
            .rules
            .tool(&call.name)
            .map(|tool| tool.call_effects(&call.arguments.to_string()).keys)
            .unwrap_or_default();
        let words = self.in_words(call).await;
        let asked = Allowed::new(
            CHECK_QUESTION,
            call,
            words.as_ref().and_then(|words| words.same_as.clone()),
        );
        let mut request = refused_call_request(
            &call.name,
            &call.arguments,
            effects,
            verdict.owner_reason.as_deref(),
            words,
        );
        // The kernel only stops a retry by its effects; one declared by
        // subject alone must not bring the same card back.
        let declined = sdk::EffectKey::named(sdk::EffectClass::Call, &request.subject);
        if state.declined.contains(&declined) {
            return sdk::Resolution::OwnerDeclined {
                request,
                reason: DECLINED_BY_OWNER.to_string(),
            };
        }
        let one_call = aidaemon_policies::one_call(state.run_id, call);
        let allow_call = || {
            self.approvals
                .grants_for(&self.grant_session)
                .allow_call_once(&one_call)
        };
        if self
            .still_allowed(state, interruption, &request, &asked)
            .await
        {
            allow_call();
            return sdk::Resolution::Approve;
        }
        // The answer covers the tool's own question about this call too, so
        // this card says what that one would.
        self.rules
            .add_own_warnings(state.run_id, call, &mut request)
            .await;
        // This one call only, whatever the tool would offer.
        let offer = Some(GrantOffer::exact_call_once());
        match self.ask(state.run_id, interruption, &request, offer).await {
            sdk::Resolution::Deny { reason } if reason == DECLINED_BY_OWNER => {
                sdk::Resolution::OwnerDeclined { request, reason }
            }
            sdk::Resolution::Deny { .. } | sdk::Resolution::Unanswered { .. } => {
                crate::untrusted::verdict_resolution(&call.name, verdict)
            }
            sdk::Resolution::Approve => {
                allow_call();
                self.keep_allowed(asked);
                sdk::Resolution::Approve
            }
            other => other,
        }
    }

    async fn ask(
        &self,
        run: sdk::RunId,
        interruption: &sdk::Interruption,
        request: &sdk::OwnerApprovalRequest,
        offer: Option<GrantOffer>,
    ) -> sdk::Resolution {
        let tool = interruption.call.name.as_str();
        let (kind, mode) = self.rules.card_presentation(offer.as_ref(), tool, request);
        // A run capped by its device: a card above Medium is answered on the
        // phone or the computer, once, and leaves no lasting grant.
        let capped = device_ceiling::card_is_capped(&self.rules.device_cap, request);
        let kind = if capped {
            device_ceiling::once_only(kind)
        } else {
            kind
        };
        self.record("owner_approval_requested", tool, request, None)
            .await;
        // Several sub-agents can ask at once: the card says which one asks.
        let card = asked_by(self.mission, request);
        // A coding agent a run launched asks: its card names that run
        // (typed, by the ask's own call id), so a client shows which agent
        // waits on the owner.
        let card = match agent_asks::asker_of(&interruption.call.id) {
            Some(asker) => {
                let mut shown = card.into_owned();
                if let Some(card) = &mut shown.card {
                    card.asked_by.get_or_insert(asker.agent);
                    card.run = Some(asker.run);
                }
                std::borrow::Cow::Owned(shown)
            }
            None => card,
        };
        match self
            .approvals
            .ask(self.card_session, card.as_ref(), mode, kind, &self.cancel)
            .await
        {
            Answer::Granted(response) => {
                let response = if capped {
                    // The capped device could not have answered it: the
                    // cap's own hook takes this answer for this call.
                    self.rules
                        .device_cap
                        .allow_call(run, &device_ceiling::call_key(&interruption.call));
                    ApprovalResponse::AllowOnce
                } else {
                    response
                };
                let response = granted_answer(offer.as_ref(), response);
                if self.rules.keeps_own_grants(tool) {
                    // The tool's grants live in its own stores (for the
                    // terminal: session and persisted prefixes, capability
                    // grants), consulted at its ladder's own rungs.
                    self.rules
                        .record_owner_answer(run, &interruption.call, Some(response))
                        .await;
                } else {
                    self.approvals.record_answer(
                        &self.grant_session,
                        request,
                        offer.as_ref(),
                        &response,
                    );
                }
                self.record("owner_approval_granted", tool, request, None)
                    .await;
                self.granted
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .extend(request.effects.iter().cloned());
                sdk::Resolution::Approve
            }
            Answer::Declined(reason) => {
                if self.rules.keeps_own_grants(tool) {
                    let answer = (reason == DECLINED_BY_OWNER).then_some(ApprovalResponse::Deny);
                    self.rules
                        .record_owner_answer(run, &interruption.call, answer)
                        .await;
                }
                self.record("owner_approval_declined", tool, request, Some(&reason))
                    .await;
                if reason == DECLINED_BY_OWNER {
                    sdk::Resolution::Deny { reason }
                } else {
                    sdk::Resolution::Unanswered {
                        reason: unanswered_reason(tool, &reason),
                    }
                }
            }
        }
    }
}

/// What the model is told about a card nobody answered: not run, and not
/// refused either, so it neither claims the owner said no nor tries the
/// step another way.
fn unanswered_reason(tool: &str, why: &str) -> String {
    format!(
        "`{tool}` was not run: the owner's approval card got no answer ({why}). The owner did \
         not refuse it. If the step is still needed, tell the owner it is waiting for their OK \
         and ask again; do not describe it as declined."
    )
}

/// Owned nested-call judge for detached/background tools (such as a hosted
/// coding agent started with `async_mode: true`, queued in line, or moved to
/// the background after a timeout) whose process outlives the launching
/// turn's kernel tool batch.
///
/// Runs the exact same safety hook chain, tool metadata, session grants,
/// approval broker, and shared decline set as `aidaemon_core`'s in-turn
/// `NestedCalls` seam.
pub struct DetachedNestedJudge {
    tools: HashMap<String, Arc<dyn sdk::Tool>>,
    hooks: Vec<Arc<dyn sdk::Hook>>,
    approvals: Arc<OwnerApprovals>,
    rules: Arc<AppApprovalRules>,
    shared_declines: sdk::SharedDeclines,
    run_id: sdk::RunId,
    session_id: String,
    grant_session: String,
    mission: Option<String>,
    untrusted_seen: Arc<std::sync::atomic::AtomicBool>,
    can_ask_owner_untrusted: bool,
    /// The clean check a call after outside content goes to before a card.
    verifier: Option<crate::untrusted::DetachedVerifier>,
    cancel: tokio_util::sync::CancellationToken,
}

impl DetachedNestedJudge {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        tools: HashMap<String, Arc<dyn sdk::Tool>>,
        hooks: Vec<Arc<dyn sdk::Hook>>,
        approvals: Arc<OwnerApprovals>,
        rules: Arc<AppApprovalRules>,
        shared_declines: sdk::SharedDeclines,
        run_id: sdk::RunId,
        session_id: String,
        grant_session: String,
        mission: Option<String>,
        untrusted_seen: Arc<std::sync::atomic::AtomicBool>,
        can_ask_owner_untrusted: bool,
    ) -> Self {
        Self {
            tools,
            hooks,
            approvals,
            rules,
            shared_declines,
            run_id,
            session_id,
            grant_session,
            mission,
            untrusted_seen,
            can_ask_owner_untrusted,
            verifier: None,
            cancel: tokio_util::sync::CancellationToken::new(),
        }
    }

    /// Check a call made after the run read outside content against the
    /// owner's request first, as the turn's own calls are: only one the
    /// check does not pass reaches the owner as a card.
    pub fn with_verifier(mut self, verifier: crate::untrusted::DetachedVerifier) -> Self {
        self.verifier = Some(verifier);
        self
    }

    /// The device ceiling of the turn this judge answers for
    /// ([`crate::device_cap`]): a tool that launches a program holds its
    /// launch to it (`cli_agent` runs its agent checked in a capped run).
    pub fn device_cap(&self) -> &crate::device_cap::DeviceCap {
        &self.rules.device_cap
    }

    /// Create a child cancellation token bound to this detached judge so a
    /// single background run can cancel its own pending approval cards when
    /// stopped without cancelling sibling runs from the same turn.
    pub fn child_token(&self) -> tokio_util::sync::CancellationToken {
        self.cancel.child_token()
    }

    /// Judge one nested tool call using the launching turn's safety hooks and
    /// owner approval broker after the launching turn's batch has ended.
    pub async fn authorize(&self, call: sdk::ToolCall) -> sdk::NestedVerdict {
        self.authorize_with_cancel(call, &self.cancel).await
    }

    /// Like [`Self::authorize`], using `cancel` to abort any pending owner
    /// approval card immediately when the hosted run is stopped.
    pub async fn authorize_with_cancel(
        &self,
        call: sdk::ToolCall,
        cancel: &tokio_util::sync::CancellationToken,
    ) -> sdk::NestedVerdict {
        use sdk::{
            EffectClass, EffectKey, HookContext, InterruptKind, NestedVerdict, OWNER_DECLINED,
            OWNER_UNANSWERED, ToolDecision, ToolInfo, Usage,
        };
        let deny = |reason: String| NestedVerdict::Deny { reason };
        let Some(tool) = self.tools.get(&call.name) else {
            return deny(format!("this run has no tool `{}`", call.name));
        };
        let info = ToolInfo {
            annotations: tool.annotations_for(&call.arguments),
            access: tool.access(&call.arguments),
            effects: tool.effects(&call.arguments),
            outbound: tool.outbound(&call.arguments),
        };
        let declined: Vec<EffectKey> = self.shared_declines.snapshot();
        if let Some(effect) = info
            .effects
            .keys
            .iter()
            .find(|key| declined.iter().any(|d| d.overlaps(key)))
        {
            return deny(format!(
                "{OWNER_DECLINED} The owner declined {} {} earlier in this run. Do not attempt it \
                 another way; tell the owner it was not done.",
                effect.class, effect.target
            ));
        }
        let ctx = HookContext {
            run_id: self.run_id,
            agent_id: "aidaemon",
            session_id: &self.session_id,
            turn: 0,
            messages: &[],
            receipts: &[],
            usage: Usage::default(),
            run_usage: Usage::default(),
            untrusted_seen: self.untrusted_seen.load(Ordering::SeqCst),
            declined: &declined,
        };
        let mut waived: Vec<usize> = Vec::new();
        let mut index = 0;
        while let Some(hook) = self.hooks.get(index) {
            if waived.contains(&index) {
                index += 1;
                continue;
            }
            match hook.before_tool(&ctx, &call, &info).await {
                ToolDecision::Allow => {}
                ToolDecision::Rewrite { arguments } if arguments == call.arguments => {}
                ToolDecision::Deny { reason } => return deny(reason),
                ToolDecision::Answer { .. } | ToolDecision::Rewrite { .. } => {
                    return deny(format!(
                        "the safety check `{}` would answer or change this call, which a program \
                         acting on its own cannot take",
                        hook.name()
                    ));
                }
                ToolDecision::Interrupt {
                    kind: InterruptKind::OwnerApproval(request),
                    ..
                } => {
                    // What the tool offered when the hook judged the call.
                    let offer = self.rules.offers.take(self.run_id, &call.id);
                    let (kind, mode) =
                        self.rules
                            .card_presentation(offer.as_ref(), &call.name, &request);
                    // A run capped by its device: once only, no lasting
                    // grant, as the turn's own resolver does.
                    let capped = device_ceiling::card_is_capped(&self.rules.device_cap, &request);
                    let kind = if capped {
                        device_ceiling::once_only(kind)
                    } else {
                        kind
                    };
                    match self.ask_owner(&call, &request, kind, mode, cancel).await {
                        Answer::Granted(response) => {
                            let response = if capped {
                                self.rules
                                    .device_cap
                                    .allow_call(self.run_id, &device_ceiling::call_key(&call));
                                ApprovalResponse::AllowOnce
                            } else {
                                response
                            };
                            let response = granted_answer(offer.as_ref(), response);
                            if self.rules.keeps_own_grants(&call.name) {
                                self.rules
                                    .record_owner_answer(self.run_id, &call, Some(response))
                                    .await;
                            } else {
                                self.approvals.record_answer(
                                    &self.grant_session,
                                    &request,
                                    offer.as_ref(),
                                    &response,
                                );
                            }
                            waived.push(index);
                        }
                        Answer::Declined(reason) => {
                            if self.rules.keeps_own_grants(&call.name) {
                                let answer =
                                    (reason == DECLINED_BY_OWNER).then_some(ApprovalResponse::Deny);
                                self.rules
                                    .record_owner_answer(self.run_id, &call, answer)
                                    .await;
                            }
                            if reason == DECLINED_BY_OWNER {
                                self.record_decline(&request);
                                return NestedVerdict::Declined {
                                    reason: format!("{OWNER_DECLINED} {reason}"),
                                };
                            }
                            return NestedVerdict::Unanswered {
                                reason: format!(
                                    "{OWNER_UNANSWERED} {}",
                                    unanswered_reason(&call.name, &reason)
                                ),
                            };
                        }
                    }
                }
                ToolDecision::Interrupt {
                    kind: InterruptKind::Untrusted,
                    reason,
                } => {
                    let verdict = match &self.verifier {
                        Some(verifier) => {
                            let interruption = sdk::Interruption {
                                call: call.clone(),
                                reason: reason.clone(),
                                kind: InterruptKind::Untrusted,
                                digest: None,
                            };
                            verifier.judge(&interruption, cancel).await
                        }
                        None => None,
                    };
                    if verdict.as_ref().is_some_and(|verdict| verdict.consistent) {
                        waived.push(index);
                        index += 1;
                        continue;
                    }
                    if !self.can_ask_owner_untrusted {
                        return deny(reason);
                    }
                    let effects = self
                        .rules
                        .tool(&call.name)
                        .map(|t| t.call_effects(&call.arguments.to_string()).keys)
                        .unwrap_or_default();
                    let words = match self.rules.tool(&call.name) {
                        Some(tool) => tool.call_in_words(&call.arguments.to_string()).await,
                        None => None,
                    };
                    let mut request = refused_call_request(
                        &call.name,
                        &call.arguments,
                        effects,
                        verdict
                            .as_ref()
                            .and_then(|verdict| verdict.owner_reason.as_deref()),
                        words,
                    );
                    let declined_subject = EffectKey::named(EffectClass::Call, &request.subject);
                    if declined.contains(&declined_subject) {
                        return NestedVerdict::Declined {
                            reason: format!("{OWNER_DECLINED} {DECLINED_BY_OWNER}"),
                        };
                    }
                    self.rules
                        .add_own_warnings(self.run_id, &call, &mut request)
                        .await;
                    match self
                        .ask_owner(
                            &call,
                            &request,
                            ApprovalKind::CommandOnce,
                            PermissionMode::Cautious,
                            cancel,
                        )
                        .await
                    {
                        Answer::Granted(_) => {
                            if self.rules.keeps_own_grants(&call.name) {
                                self.rules
                                    .record_owner_answer(
                                        self.run_id,
                                        &call,
                                        Some(ApprovalResponse::AllowOnce),
                                    )
                                    .await;
                            }
                            self.approvals
                                .grants_for(&self.grant_session)
                                .allow_call_once(&aidaemon_policies::one_call(self.run_id, &call));
                            waived.push(index);
                        }
                        Answer::Declined(why) if why == DECLINED_BY_OWNER => {
                            self.record_decline(&request);
                            return NestedVerdict::Declined {
                                reason: format!("{OWNER_DECLINED} {why}"),
                            };
                        }
                        Answer::Declined(_) => return deny(reason),
                    }
                }
                ToolDecision::Interrupt { reason, .. } => return deny(reason),
            }
            index += 1;
        }
        NestedVerdict::Allow
    }

    async fn ask_owner(
        &self,
        call: &sdk::ToolCall,
        request: &sdk::OwnerApprovalRequest,
        kind: ApprovalKind,
        mode: PermissionMode,
        cancel: &tokio_util::sync::CancellationToken,
    ) -> Answer {
        let card = asked_by(self.mission.as_deref(), request);
        let card = match agent_asks::asker_of(&call.id) {
            Some(asker) => {
                let mut shown = card.into_owned();
                if let Some(card) = &mut shown.card {
                    card.asked_by.get_or_insert(asker.agent);
                    card.run = Some(asker.run);
                }
                std::borrow::Cow::Owned(shown)
            }
            None => card,
        };
        self.approvals
            .ask(&self.session_id, card.as_ref(), mode, kind, cancel)
            .await
    }

    fn record_decline(&self, request: &sdk::OwnerApprovalRequest) {
        let keys = if !request.effects.is_empty() {
            request.effects.clone()
        } else if request.subject.trim().is_empty() {
            Vec::new()
        } else {
            vec![sdk::EffectKey::named(
                sdk::EffectClass::Call,
                &request.subject,
            )]
        };
        self.shared_declines.record(&keys);
    }
}

/// Settles a run the daemon left unfinished, ahead of the owner's new message.
/// Nobody is asked: a card for the old request would answer the new message
/// with an unrelated question. Its owner approvals are declined and listed,
/// so the turn can say what was not done.
pub struct AbandonedRunResolver<'a, 'r> {
    pub turn: &'a DaemonInterruptResolver<'r>,
    /// The cut-off run's requests: their effects and their card's words.
    pub not_done: Mutex<Vec<(Vec<sdk::EffectKey>, String)>>,
}

impl AbandonedRunResolver<'_, '_> {
    /// The cut-off requests still undone: those whose effects the owner
    /// approved again in this turn were carried out after all.
    pub fn still_undone(&self) -> Vec<String> {
        let granted = self
            .turn
            .owner
            .granted
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let not_done = self
            .not_done
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        not_redone(&not_done, &granted)
    }
}

/// The cut-off requests the owner did not approve again: one whose every
/// effect was approved in this turn was asked again and carried out. A
/// request with no typed effects cannot be matched and stays listed.
pub fn not_redone(
    not_done: &[(Vec<sdk::EffectKey>, String)],
    granted: &[sdk::EffectKey],
) -> Vec<String> {
    not_done
        .iter()
        .filter(|(effects, _)| {
            effects.is_empty() || !effects.iter().all(|effect| granted.contains(effect))
        })
        .map(|(_, summary)| summary.clone())
        .collect()
}

#[cfg(test)]
mod not_redone_tests {
    use super::*;

    /// Live 2026-11-17: a restart cut off a handoff, the next turn asked
    /// for it again and the owner signed in, and the reply still opened
    /// with "the daemon restarted… so it was not done".
    #[test]
    fn a_request_approved_again_is_not_reported_undone() {
        let handoff = sdk::EffectKey::named(sdk::EffectClass::Call, "hand_over");
        let post = sdk::EffectKey::named(sdk::EffectClass::Call, "synthetic_post");
        let not_done = vec![
            (
                vec![handoff.clone()],
                "Sign in on the login page".to_string(),
            ),
            (vec![post.clone()], "Post the synthetic report".to_string()),
            (Vec::new(), "Something untyped".to_string()),
        ];
        assert_eq!(
            not_redone(&not_done, std::slice::from_ref(&handoff)),
            vec!["Post the synthetic report", "Something untyped"]
        );
        assert_eq!(not_redone(&not_done, &[]).len(), 3);
        assert_eq!(
            not_redone(&not_done, &[handoff, post]),
            vec!["Something untyped"]
        );
    }
}

#[async_trait]
impl sdk::InterruptResolver for AbandonedRunResolver<'_, '_> {
    async fn resolve(
        &self,
        state: &sdk::RunState,
        interruption: &sdk::Interruption,
    ) -> Option<sdk::Resolution> {
        let sdk::InterruptKind::OwnerApproval(request) = &interruption.kind else {
            return match &interruption.kind {
                // The clean check alone: a card here would be the same
                // unrelated question.
                sdk::InterruptKind::Untrusted => {
                    sdk::InterruptResolver::resolve(&self.turn.untrusted, state, interruption).await
                }
                _ => Some(unknown_interrupt_kind(interruption)),
            };
        };
        self.not_done
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((request.effects.clone(), request.summary.clone()));
        Some(
            self.turn
                .owner
                .decline_unasked(state.run_id, interruption, request)
                .await,
        )
    }
}

/// The turn's resolver: untrusted-content checks go to the clean verifier,
/// owner approvals to the owner.
pub struct DaemonInterruptResolver<'a> {
    pub untrusted: UntrustedVerifier<'a>,
    pub owner: OwnerApprovalResolver<'a>,
}

#[async_trait]
impl sdk::InterruptResolver for DaemonInterruptResolver<'_> {
    async fn resolve(
        &self,
        state: &sdk::RunState,
        interruption: &sdk::Interruption,
    ) -> Option<sdk::Resolution> {
        match &interruption.kind {
            sdk::InterruptKind::OwnerApproval(request) => {
                Some(self.owner.resolve(state, interruption, request).await)
            }
            sdk::InterruptKind::Untrusted => {
                if let Some(reason) = self.owner.cannot_run(&interruption.call).await {
                    return Some(sdk::Resolution::Deny {
                        reason: format!("Not run, and nothing was done: {reason}"),
                    });
                }
                let verdict = self.untrusted.judge(interruption).await?;
                let owner_can_answer =
                    refused_check_may_ask_owner(&self.owner.rules, self.untrusted.origin_trusted)
                        && !self.untrusted.cancel.is_cancelled()
                        && !self.owner.only_changes_agent_state(&interruption.call);
                // The model can say where the text goes; the owner cannot tell
                // from a card that does not.
                if !verdict.consistent
                    && self
                        .owner
                        .in_words(&interruption.call)
                        .await
                        .is_some_and(|words| words.unnamed_place)
                {
                    return Some(sdk::Resolution::Deny {
                        reason: UNNAMED_PLACE.to_string(),
                    });
                }
                Some(if verdict.consistent || !owner_can_answer {
                    crate::untrusted::verdict_resolution(&interruption.call.name, &verdict)
                } else {
                    self.owner
                        .ask_about_refused_call(state, interruption, &verdict)
                        .await
                })
            }
            _ => Some(unknown_interrupt_kind(interruption)),
        }
    }
}

/// Declared as touching nothing outside the agent (`CallEffects::none()`);
/// undeclared effects (`unknown()`) may do anything and do not qualify.
fn effects_only_agent_state(effects: &aidaemon_core::CallEffects) -> bool {
    effects.complete && effects.keys.is_empty()
}

/// Whether a call the clean check would not pass can go to the owner: only
/// when the owner wrote the request and is in a private chat to answer.
/// Scheduled, mandate and triggered runs, and other people's turns, keep the
/// check's refusal.
fn refused_check_may_ask_owner(rules: &AppApprovalRules, origin_trusted: bool) -> bool {
    origin_trusted
        && rules.user_role == Some(UserRole::Owner)
        && rules.channel_visibility == Some(aidaemon_core::ChannelVisibility::Private)
        && !rules.trusted_session
        && !rules.mandate_preapproved
        && !rules.untrusted_trigger_session
}

/// How much of a call a card shows, head and tail around a marked cut.
const REFUSED_CALL_SHOWN_CHARS: usize = 1500;
/// How much of a call's own title a card shows.
const CALL_TITLE_CHARS: usize = 80;

/// The card for a call the clean check would not pass. Its typed card says
/// in plain words what allowing it does (who asks is added by
/// [`asked_by`]), why the owner is asked with the check's own sentence to
/// them, and a warning only for an effect worth one; the exact command the
/// owner would be allowing (not the model's account of it) sits collapsed
/// underneath, never as the headline. `summary` stays a plain sentence for
/// records and channels without cards.
fn refused_call_request(
    tool: &str,
    arguments: &Value,
    effects: Vec<sdk::EffectKey>,
    owner_reason: Option<&str>,
    words: Option<aidaemon_tools::semantics::CallInWords>,
) -> sdk::OwnerApprovalRequest {
    let command = ["command", "script"]
        .iter()
        .find_map(|key| arguments.get(key).and_then(Value::as_str));
    // The owner decides on the call as it would run: secrets stay hidden,
    // the paths it touches stay readable.
    let mut card = match command {
        Some(command) => {
            let title = arguments
                .get("description")
                .and_then(Value::as_str)
                .map(|title| title.split_whitespace().collect::<Vec<_>>().join(" "))
                .filter(|title| !title.is_empty())
                .map(|title| {
                    aidaemon_events::text::truncate_str(
                        &aidaemon_tools::sanitize::redact_secrets_only(&title),
                        CALL_TITLE_CHARS,
                    )
                    .to_string()
                });
            aidaemon_tools::command_effects::command_card(
                &aidaemon_tools::sanitize::redact_secrets_only(command),
                title,
            )
        }
        None if words.is_some() => {
            let words = words.unwrap_or_default();
            let shown = |text: &str| aidaemon_tools::sanitize::redact_secrets_only(text);
            sdk::ApprovalCard::new(sdk::CardAction::Use {
                what: shown(&words.what),
                detail: words.detail.as_deref().map(shown),
            })
        }
        None => {
            let shown = aidaemon_tools::sanitize::redact_secrets_only(&arguments.to_string());
            let shown =
                crate::untrusted::cap_strings(&Value::from(shown), REFUSED_CALL_SHOWN_CHARS);
            sdk::ApprovalCard::new(sdk::CardAction::Use {
                what: format!("use {}", tool.replace('_', " ")),
                detail: shown.as_str().map(str::to_string),
            })
        }
    };
    card.reason = Some(sdk::AskReason::ReadOutsideContent {
        check_says: owner_reason.map(str::to_string),
    });
    let action = if command.is_some() {
        "Run a command on your computer?".to_string()
    } else {
        format!("Let me use {}?", tool.replace('_', " "))
    };
    sdk::OwnerApprovalRequest {
        effects,
        summary: format!(
            "{action} This work read content from outside, and the safety check couldn't \
             confirm this step fits your request. This step is paused until you answer."
        ),
        subject: format!("{tool} {arguments}"),
        // Only an effect worth a warning rates it high.
        risk: if card.impact.is_some() {
            sdk::ApprovalRisk::High
        } else {
            sdk::ApprovalRisk::Medium
        },
        warnings: Vec::new(),
        card: Some(Box::new(card)),
    }
}

/// The refusal for an interruption of a kind this daemon cannot resolve:
/// fail closed rather than hand it to a resolver built for another kind.
fn unknown_interrupt_kind(interruption: &sdk::Interruption) -> sdk::Resolution {
    sdk::Resolution::Deny {
        reason: format!(
            "`{}` was not run: it is waiting on a check this daemon cannot resolve ({}).",
            interruption.call.name, interruption.reason
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aidaemon_core as sdk;
    use aidaemon_policies::{ApprovalRules, RuleDecision};
    use serde_json::json;

    /// A tool judges the same project it will run in: the facts the rules
    /// hand its approval request carry the turn's project. Without it a
    /// project server's start was judged with no project and ran unasked.
    #[test]
    fn approval_facts_carry_the_turns_project() {
        let project = aidaemon_core::ProjectRef::new("project-a", "Acme Site", None);
        let rules = AppApprovalRules {
            project: project.clone(),
            ..Default::default()
        };
        assert_eq!(rules.call_facts(None).project, project);
        assert_eq!(AppApprovalRules::default().call_facts(None).project, None);
    }

    /// ... and the turn's task, which computer_use keeps its window
    /// snapshots under.
    #[test]
    fn approval_facts_carry_the_turns_task() {
        let rules = AppApprovalRules {
            task_id: Some("task-1".into()),
            ..Default::default()
        };
        assert_eq!(rules.call_facts(None).task_id.as_deref(), Some("task-1"));
    }

    /// ... and the apps the request's other sub-agents were started for,
    /// which one unlock card names together.
    #[test]
    fn approval_facts_carry_the_requests_planned_apps() {
        let rules = AppApprovalRules::default();
        rules.desk.plan_apps(["Notes"]);
        let facts = rules.call_facts(None);
        let planned = facts.extensions.get::<crate::authority::RequestDesk>();
        assert_eq!(planned.unwrap().planned_apps(), ["Notes"]);
    }

    /// An Allow outlives a call that never reached its tool, and no other.
    #[test]
    fn an_allow_stands_only_for_a_call_that_did_nothing() {
        let call = |id: &str, to: &str| sdk::ToolCall::new(id, "send", json!({"to": to}));
        let receipt = |id: &str, stage: &str, status: &str| -> sdk::Receipt {
            serde_json::from_value(json!({
                "run_id": sdk::RunId::new(), "call_id": id, "tool": "send",
                "arguments": {}, "turn": 1, "stage": stage, "status": status,
                "read_only": false, "duration_ms": 0,
            }))
            .unwrap()
        };
        let first = Allowed::new("Send?", &call("a", "alice"), None);
        let again = Allowed::new("Send?", &call("b", "alice"), None);
        let stands = |asked: &Allowed, stage: &str, status: &str| {
            first.stands_for(asked, &[&receipt("a", stage, status)])
        };
        let (early, ran) = ("rejected_before_dispatch", "dispatched");
        assert!(stands(&again, early, "invalid_arguments"));
        assert!(!stands(&again, early, "denied"), "a refusal is an answer");
        assert!(!stands(&again, ran, "failed"), "it may have acted");
        assert!(!first.stands_for(&again, &[]), "nothing is known of it");
        for other in [
            Allowed::new("Send?", &call("b", "bob"), None),
            Allowed::new("Delete?", &call("b", "alice"), None),
        ] {
            assert!(!stands(&other, early, "invalid_arguments"));
        }
        // A tool that can tell says so by itself, for the same question.
        let told = |question, key: &str| {
            Allowed::new(question, &call("c", "alice"), Some(key.to_string()))
        };
        assert!(told("Send?", "k").stands_for(&told("Send?", "k"), &[]));
        assert!(!told("Send?", "k").stands_for(&told("Send?", "l"), &[]));
        assert!(!told("Use it?", "k").stands_for(&told("Send?", "k"), &[]));
    }

    /// Only the owner's own request in a private chat may reach a card.
    #[test]
    fn a_refused_check_reaches_the_owner_only_in_their_private_chat() {
        use aidaemon_core::ChannelVisibility;
        use aidaemon_tools::semantics::UserRole;
        let owner_dm = || AppApprovalRules {
            user_role: Some(UserRole::Owner),
            channel_visibility: Some(ChannelVisibility::Private),
            ..Default::default()
        };
        assert!(refused_check_may_ask_owner(&owner_dm(), true));
        // A refused memory write goes back to the model, never to a card;
        // a call with undeclared effects still may.
        assert!(effects_only_agent_state(&aidaemon_core::CallEffects::none()));
        assert!(!effects_only_agent_state(
            &aidaemon_core::CallEffects::unknown()
        ));
        assert!(!refused_check_may_ask_owner(&owner_dm(), false));
        let barred = [
            AppApprovalRules {
                user_role: Some(UserRole::Guest),
                ..owner_dm()
            },
            AppApprovalRules {
                user_role: None,
                ..owner_dm()
            },
            AppApprovalRules {
                channel_visibility: Some(ChannelVisibility::PrivateGroup),
                ..owner_dm()
            },
            AppApprovalRules {
                channel_visibility: Some(ChannelVisibility::Internal),
                ..owner_dm()
            },
            AppApprovalRules {
                channel_visibility: None,
                ..owner_dm()
            },
            AppApprovalRules {
                trusted_session: true,
                ..owner_dm()
            },
            AppApprovalRules {
                mandate_preapproved: true,
                ..owner_dm()
            },
            AppApprovalRules {
                untrusted_trigger_session: true,
                ..owner_dm()
            },
        ];
        for rules in &barred {
            assert!(!refused_check_may_ask_owner(rules, true), "{rules:?}");
        }
    }

    /// The card says in plain words what allowing does and what waits; the
    /// command is the card's collapsed detail, never the headline. Its
    /// typed facts name the effect worth a warning and carry the check's
    /// sentence to the owner.
    #[test]
    fn a_refused_call_card_says_what_happens_and_shows_the_command_under_details() {
        let arguments = json!({"action": "run", "command": "rm -rf synthetic-dir",
            "network": true, "description": "  clear the   old build "});
        let request = refused_call_request(
            "terminal",
            &arguments,
            Vec::new(),
            Some("You asked for an install, not a cleanup."),
            None,
        );
        assert!(
            request
                .summary
                .starts_with("Run a command on your computer?"),
            "{}",
            request.summary
        );
        assert!(request.summary.contains("paused until you answer"));
        assert!(!request.summary.contains("rm -rf"));
        assert!(!request.summary.contains("terminal"));
        assert_eq!(request.subject, format!("terminal {arguments}"));
        assert!(request.warnings.is_empty());
        assert_eq!(request.risk, sdk::ApprovalRisk::High);
        let card = request.card.expect("typed card");
        assert_eq!(
            card.action,
            sdk::CardAction::Command {
                line: "rm -rf synthetic-dir".to_string(),
                title: Some("clear the old build".to_string()),
                looks_inside: Vec::new(),
            }
        );
        assert_eq!(
            card.impact,
            Some(sdk::HighImpact::Deletes {
                targets: vec!["synthetic-dir".to_string()]
            })
        );
        assert_eq!(
            card.reason,
            Some(sdk::AskReason::ReadOutsideContent {
                check_says: Some("You asked for an install, not a cleanup.".to_string())
            })
        );

        let other =
            refused_call_request("http_request", &json!({"url": "x"}), Vec::new(), None, None);
        assert!(other.summary.starts_with("Let me use http request?"));
        assert!(matches!(
            other.card.unwrap().action,
            sdk::CardAction::Use { ref what, .. } if what == "use http request"
        ));
    }

    /// The live card (2026-11-12): a read-only look inside two folders is
    /// no high-risk card, and names the folders; a sub-agent's card names it.
    #[test]
    fn a_refused_read_only_look_is_not_rated_high_and_names_its_folders() {
        let command = "cd /Users/alice/projects && for d in claude-drupal claude-wordpress; \
            do echo \"== $d\"; ls -la $d | head -30; ls $d/.ddev 2>&1 | head; \
            (cd $d && ddev describe 2>&1 | head -25); done";
        let request = refused_call_request(
            "terminal",
            &json!({"command": command}),
            Vec::new(),
            None,
            None,
        );
        assert_eq!(request.risk, sdk::ApprovalRisk::Medium);
        let shown = asked_by(Some("Drupal install"), &request);
        let card = shown.card.as_ref().expect("typed card");
        assert_eq!(card.asked_by.as_deref(), Some("Drupal install"));
        assert_eq!(card.impact, None);
        assert!(matches!(
            &card.action,
            sdk::CardAction::Command { looks_inside, .. }
                if looks_inside == &["claude-drupal", "claude-wordpress"]
        ));
    }

    /// Secrets in a command stay hidden on the card.
    #[test]
    fn a_refused_call_card_hides_secrets() {
        let command = "curl -H 'Authorization: Bearer sk-synthetic0123456789abcdef0123' x";
        let request = refused_call_request(
            "terminal",
            &json!({"command": command}),
            Vec::new(),
            None,
            None,
        );
        let card = request.card.unwrap();
        let sdk::CardAction::Command { line, .. } = card.action else {
            panic!("a command card");
        };
        assert!(!line.contains("sk-synthetic0123456789abcdef0123"), "{line}");
    }

    fn hook_ctx() -> sdk::HookContext<'static> {
        sdk::HookContext {
            run_id: sdk::RunId::new(),
            agent_id: "aidaemon",
            session_id: "telegram:synthetic-user-1",
            turn: 1,
            messages: &[],
            receipts: &[],
            usage: sdk::Usage::default(),
            run_usage: sdk::Usage::default(),
            untrusted_seen: false,
            declined: &[],
        }
    }

    /// An interruption of a kind the daemon does not know is refused, never
    /// handed to a resolver built for another kind. (`InterruptKind` is
    /// `non_exhaustive` with no third variant yet, so the refusal itself is
    /// pinned here.)
    #[test]
    fn unknown_interrupt_kind_fails_closed() {
        let interruption = sdk::Interruption {
            call: sdk::ToolCall::new("c1", "future_tool", json!({})),
            reason: "a future check".to_string(),
            kind: sdk::InterruptKind::Untrusted,
            digest: None,
        };
        match unknown_interrupt_kind(&interruption) {
            sdk::Resolution::Deny { reason } => {
                assert!(reason.contains("future_tool"), "{reason}");
                assert!(reason.contains("not run"), "{reason}");
            }
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    fn tool_info() -> sdk::ToolInfo {
        sdk::ToolInfo {
            annotations: sdk::ToolAnnotations::default(),
            access: sdk::AccessManifest::default(),
            effects: sdk::CallEffects::unknown(),
            outbound: Default::default(),
        }
    }

    /// A file tool that reads and writes the paths its arguments name.
    struct FileTool;

    #[async_trait]
    impl aidaemon_tools::semantics::ToolSemantics for FileTool {
        fn call_access_manifest(
            &self,
            arguments: &str,
        ) -> aidaemon_tools::semantics::ToolCallAccessManifest {
            use aidaemon_tools::semantics::{ToolTargetHint, ToolTargetHintKind};
            let args: serde_json::Value = serde_json::from_str(arguments).unwrap();
            let targets = |key: &str| {
                args[key]
                    .as_str()
                    .and_then(|path| ToolTargetHint::new(ToolTargetHintKind::Path, path))
                    .into_iter()
                    .collect::<Vec<_>>()
            };
            aidaemon_tools::semantics::ToolCallAccessManifest {
                read_targets: targets("read"),
                write_targets: targets("write"),
                ..Default::default()
            }
        }
    }

    #[async_trait]
    impl aidaemon_tools::OutcomeTool for FileTool {
        fn name(&self) -> &str {
            "file_tool"
        }
        fn description(&self) -> &str {
            "file tool"
        }
        fn schema(&self) -> serde_json::Value {
            json!({"name": "file_tool", "description": "", "parameters": {"type": "object"}})
        }
        async fn execute(
            &self,
            _arguments: &str,
            _facts: &aidaemon_tools::semantics::ToolCallContext,
        ) -> anyhow::Result<aidaemon_tools::semantics::ToolCallOutcome> {
            let output: anyhow::Result<String> =
                async move { anyhow::bail!("not run in these tests") }.await;
            output.map(aidaemon_tools::semantics::ToolCallOutcome::from_output)
        }
    }

    fn guessing_rules(scopes: &[&str]) -> AppApprovalRules {
        AppApprovalRules {
            tools: ApprovalTools::new([Arc::new(FileTool) as Arc<dyn aidaemon_tools::OutcomeTool>]),
            guessed_scopes: scopes.iter().map(|scope| scope.to_string()).collect(),
            ..AppApprovalRules::default()
        }
    }

    #[tokio::test]
    async fn a_write_outside_the_guess_asks_and_names_the_path() {
        let rules = guessing_rules(&["/tmp/synthetic-guess"]);
        let call = sdk::ToolCall::new(
            "c1",
            "file_tool",
            json!({"write": "/tmp/synthetic-real/app/settings.php"}),
        );
        match rules.judge(&hook_ctx(), &call, &tool_info()).await {
            RuleDecision::Ask(request) => {
                assert!(
                    request
                        .summary
                        .contains("/tmp/synthetic-real/app/settings.php")
                );
                assert!(request.summary.contains("/tmp/synthetic-guess"));
                assert_eq!(
                    request.subject,
                    "write outside guessed project: /tmp/synthetic-real/app"
                );
            }
            other => panic!("expected a card, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn only_writes_outside_the_guess_ask() {
        let rules = guessing_rules(&["/tmp/synthetic-guess"]);
        for args in [
            json!({"write": "/tmp/synthetic-guess/inside.txt"}),
            json!({"read": "/tmp/synthetic-real/settings.php"}),
        ] {
            let call = sdk::ToolCall::new("c1", "file_tool", args.clone());
            assert!(
                !matches!(
                    rules.judge(&hook_ctx(), &call, &tool_info()).await,
                    RuleDecision::Ask(_)
                ),
                "{args}"
            );
        }
    }

    #[tokio::test]
    async fn no_guess_or_a_sensitive_path_sends_no_card() {
        let write =
            sdk::ToolCall::new("c1", "file_tool", json!({"write": "/tmp/synthetic-real/a"}));
        assert!(!matches!(
            guessing_rules(&[])
                .judge(&hook_ctx(), &write, &tool_info())
                .await,
            RuleDecision::Ask(_)
        ));
        let home = dirs::home_dir().unwrap();
        let sensitive = home.join(".ssh/synthetic_key").display().to_string();
        let write = sdk::ToolCall::new("c1", "file_tool", json!({"write": sensitive}));
        assert!(!matches!(
            guessing_rules(&["/tmp/synthetic-guess"])
                .judge(&hook_ctx(), &write, &tool_info())
                .await,
            RuleDecision::Ask(_)
        ));
    }

    /// A sub-agent's card opens with a short plain name, never "Sub-agent"
    /// or its whole mission in quotes.
    #[test]
    fn a_sub_agent_card_opens_with_its_short_name() {
        assert_eq!(
            super::sub_agent_card_summary("Drupal install", "Run a command?"),
            "Drupal install asks:\nRun a command?"
        );
        let card = super::sub_agent_card_summary(
            "Install a fresh WordPress site with DDEV for a Claude company demo.",
            "s",
        );
        assert_eq!(card, "Install a fresh WordPress site with… asks:\ns");
        assert!(!card.contains("Sub-agent") && !card.contains('"'));
        let long = "x".repeat(200);
        let card = super::sub_agent_card_summary(&long, "s");
        assert!(card.starts_with(&format!("{}…", "x".repeat(39))));
    }

    #[test]
    fn risks_map_to_card_levels() {
        use aidaemon_tools::command_risk::RiskLevel;
        assert_eq!(card_risk(sdk::ApprovalRisk::Medium), RiskLevel::Medium);
        assert_eq!(card_risk(sdk::ApprovalRisk::High), RiskLevel::High);
        assert_eq!(card_risk(sdk::ApprovalRisk::Critical), RiskLevel::Critical);
        // Every tool risk level survives the trip through the kernel.
        for level in [
            RiskLevel::Safe,
            RiskLevel::Medium,
            RiskLevel::High,
            RiskLevel::Critical,
        ] {
            assert_eq!(card_risk(approval_risk(level)), level);
        }
    }

    #[test]
    fn timeouts_read_as_minutes() {
        assert_eq!(
            no_answer_reason(std::time::Duration::from_secs(300)),
            "no answer from the owner within 5 minutes"
        );
        assert_eq!(
            no_answer_reason(std::time::Duration::from_millis(100)),
            "no answer from the owner within 0.1 seconds"
        );
    }

    /// Live 2026-12-06: cards expired after five minutes and the step was
    /// skipped while the owner, on a phone, was still getting to it. A card
    /// carries no expiry and takes an answer however late it comes.
    #[tokio::test]
    async fn a_card_waits_for_the_owner_without_a_limit() {
        let (tx, mut cards) = tokio::sync::mpsc::channel(1);
        let approvals = OwnerApprovals::default();
        approvals.set_broker(ApprovalBroker::new(tx));
        let request = sdk::OwnerApprovalRequest::plain(
            "Trash 500 messages",
            "trash 500 messages",
            sdk::ApprovalRisk::High,
            Vec::new(),
        );
        let cancel = tokio_util::sync::CancellationToken::new();
        let asked = approvals.ask(
            "app:synthetic-chat",
            &request,
            PermissionMode::Default,
            ApprovalKind::Command,
            &cancel,
        );
        tokio::pin!(asked);
        let card = tokio::select! {
            card = cards.recv() => card.expect("the card is sent"),
            _ = &mut asked => panic!("the card was settled before it was answered"),
        };
        assert_eq!(card.expires_at_ms, None, "a card has no expiry");
        assert!(
            tokio::time::timeout(Duration::from_millis(100), asked.as_mut())
                .await
                .is_err(),
            "the card waits"
        );
        card.response_tx
            .send(ApprovalResponse::AllowOnce)
            .expect("the card still takes an answer");
        assert!(matches!(
            asked.await,
            Answer::Granted(ApprovalResponse::AllowOnce)
        ));
    }

    #[tokio::test]
    async fn grants_are_per_session_and_always_is_session() {
        use aidaemon_policies::ApprovalGrants;
        let approvals = OwnerApprovals::default();
        let request = sdk::OwnerApprovalRequest {
            card: None,
            effects: vec![sdk::EffectKey::egress("https", "h.example.invalid", None)],
            summary: "POST https://h.example.invalid/x".to_string(),
            subject: "POST https://h.example.invalid/x".to_string(),
            risk: sdk::ApprovalRisk::High,
            warnings: Vec::new(),
        };
        approvals.record_grant("telegram:synthetic-user-1", &request);
        assert!(
            approvals
                .grants_for("telegram:synthetic-user-1")
                .covers(&request)
                .await
        );
        assert!(
            !approvals
                .grants_for("telegram:synthetic-user-2")
                .covers(&request)
                .await
        );
    }

    #[tokio::test]
    async fn a_chat_and_its_children_share_grants() {
        use aidaemon_policies::ApprovalGrants;
        let approvals = OwnerApprovals::default();
        let request = sdk::OwnerApprovalRequest {
            card: None,
            effects: vec![sdk::EffectKey::egress("https", "h.example.invalid", None)],
            summary: "POST https://h.example.invalid/x".to_string(),
            subject: "POST https://h.example.invalid/x".to_string(),
            risk: sdk::ApprovalRisk::High,
            warnings: Vec::new(),
        };
        let chat = "telegram:synthetic-user-1";
        // The owner allows it for the session in the chat.
        approvals.record_grant(&grant_session(None, chat), &request);
        // A child spawned from the chat uses the chat's grants.
        let child = grant_session(Some(chat), "sub-agent:synthetic-child-1");
        assert_eq!(child, chat);
        assert!(approvals.grants_for(&child).covers(&request).await);
        // Another chat's child does not.
        let other = grant_session(
            Some("telegram:synthetic-user-2"),
            "sub-agent:synthetic-child-2",
        );
        assert!(!approvals.grants_for(&other).covers(&request).await);
    }

    /// Every call the rules judge refreshes what they know of the run's
    /// declines, so a child spawned later in the run starts with them.
    #[tokio::test]
    async fn rules_observe_the_runs_declines() {
        let rules = AppApprovalRules::default();
        let declined = [sdk::EffectKey::egress("https", "h.example.invalid", None)];
        let ctx = sdk::HookContext {
            declined: &declined,
            ..hook_ctx()
        };
        let spawn = sdk::ToolCall::new(
            "c1",
            "spawn_agent",
            json!({"mission": "m", "task": "Deliver the synthetic report."}),
        );
        assert_eq!(
            rules.judge(&ctx, &spawn, &tool_info()).await,
            RuleDecision::Defer
        );
        assert_eq!(rules.run_declines.snapshot(), declined.to_vec());
        // A later view keeps every earlier decline.
        rules.run_declines.observe(ctx.run_id, &[]);
        assert_eq!(rules.run_declines.snapshot(), declined.to_vec());
        // Bound to its turn's run, it ignores another run's declines (a
        // run settled after a restart, with nobody asked).
        let turn = RunDeclines::default();
        turn.bind(sdk::RunId::new());
        turn.observe(ctx.run_id, &declined);
        assert!(turn.snapshot().is_empty());
    }

    /// A tool that asks about every call and offers whatever its live
    /// state says, so a test can change that state after the call is judged.
    struct ScopedTool {
        live_offer: Mutex<Option<GrantOffer>>,
    }

    impl ScopedTool {
        fn offering(offer: GrantOffer) -> Arc<Self> {
            Arc::new(Self {
                live_offer: Mutex::new(Some(offer)),
            })
        }
    }

    #[async_trait]
    impl aidaemon_tools::semantics::ToolSemantics for ScopedTool {
        async fn owner_approval_request(
            &self,
            call: &ApprovalCall<'_>,
            _facts: &ToolCallContext,
        ) -> OwnerApprovalNeed {
            OwnerApprovalNeed::Ask(sdk::OwnerApprovalRequest::plain(
                format!("Create {}", call.arguments),
                format!("tracker create {}", call.arguments),
                sdk::ApprovalRisk::High,
                Vec::new(),
            ))
        }
    }

    #[async_trait]
    impl aidaemon_tools::OutcomeTool for ScopedTool {
        fn name(&self) -> &str {
            "tracker__create_issue"
        }
        fn description(&self) -> &str {
            "scoped tool"
        }
        fn schema(&self) -> serde_json::Value {
            json!({"name": "tracker__create_issue", "description": "", "parameters": {"type": "object"}})
        }
        async fn approval_grant(
            &self,
            _call: &ApprovalCall<'_>,
            _facts: &ToolCallContext,
        ) -> Option<GrantOffer> {
            self.live_offer.lock().unwrap().clone()
        }
        async fn execute(
            &self,
            _arguments: &str,
            _facts: &ToolCallContext,
        ) -> anyhow::Result<aidaemon_tools::semantics::ToolCallOutcome> {
            Ok(aidaemon_tools::semantics::ToolCallOutcome::from_output(
                String::new(),
            ))
        }
    }

    fn scoped_rules(tool: Arc<ScopedTool>, grant_session: &str) -> AppApprovalRules {
        AppApprovalRules {
            session_id: grant_session.to_string(),
            grant_session: grant_session.to_string(),
            tools: ApprovalTools::new([tool as Arc<dyn aidaemon_tools::OutcomeTool>]),
            ..AppApprovalRules::default()
        }
    }

    fn tracker_scope(tool: &str) -> aidaemon_tools::semantics::GrantScope {
        aidaemon_tools::semantics::GrantScope::ToolOnServer {
            server: "tracker".to_string(),
            tool: tool.to_string(),
        }
    }

    /// The offer is captured when the call is judged and picks the card's
    /// buttons: a once-only offer is a one-time card, a session offer never
    /// shows Always.
    #[tokio::test]
    async fn an_offer_captured_at_judgment_presents_the_card() {
        let session = "app:synthetic-scoped-rules-present";
        let tool = ScopedTool::offering(GrantOffer::session(tracker_scope("create_issue")));
        let rules = scoped_rules(tool.clone(), session);
        let ctx = hook_ctx();
        let call = sdk::ToolCall::new("c1", "tracker__create_issue", json!({"title": "A"}));
        let RuleDecision::Ask(request) = rules.judge(&ctx, &call, &tool_info()).await else {
            panic!("the tool asks");
        };
        let offer = rules.offers.get(ctx.run_id, "c1").expect("captured");
        assert_eq!(offer, GrantOffer::session(tracker_scope("create_issue")));
        let (kind, mode) = rules.card_presentation(Some(&offer), &call.name, &request);
        assert!(matches!(kind, ApprovalKind::Command));
        assert_eq!(mode, PermissionMode::Cautious);
        let once = GrantOffer::exact_call_once();
        let (kind, _) = rules.card_presentation(Some(&once), &call.name, &request);
        assert!(matches!(kind, ApprovalKind::CommandOnce));
        // No offer: the tool's own kind and mode.
        let (kind, mode) = rules.card_presentation(None, &call.name, &request);
        assert!(matches!(kind, ApprovalKind::Command));
        assert_eq!(mode, PermissionMode::Cautious);
    }

    /// Always on a session offer is kept for the session, for the scope
    /// captured when the card was asked (not the one the tool's live state
    /// says by the time the owner answers), and covers the next call in
    /// that scope with new arguments, in the chat and its sub-agents.
    #[tokio::test]
    async fn a_session_answer_covers_the_captured_scope_with_new_arguments() {
        let session = "app:synthetic-scoped-rules-answer";
        let tool = ScopedTool::offering(GrantOffer::session(tracker_scope("create_issue")));
        let rules = scoped_rules(tool.clone(), session);
        let approvals = OwnerApprovals::default();
        let ctx = hook_ctx();
        let first = sdk::ToolCall::new("c1", "tracker__create_issue", json!({"title": "A"}));
        let RuleDecision::Ask(request) = rules.judge(&ctx, &first, &tool_info()).await else {
            panic!("the first call asks");
        };
        let offer = rules.offers.take(ctx.run_id, "c1");
        // Live state changes while the card waits.
        *tool.live_offer.lock().unwrap() = Some(GrantOffer::session(tracker_scope("delete_issue")));
        let response = granted_answer(offer.as_ref(), ApprovalResponse::AllowAlways);
        assert!(matches!(response, ApprovalResponse::AllowSession));
        approvals.record_answer(session, &request, offer.as_ref(), &response);
        let grants = aidaemon_tools::semantics::ScopedGrants::for_session(session);
        assert!(grants.covers(&tracker_scope("create_issue")));
        assert!(!grants.covers(&tracker_scope("delete_issue")));

        // The tool offers its original scope again: a call with new
        // arguments runs without a card.
        *tool.live_offer.lock().unwrap() = Some(GrantOffer::session(tracker_scope("create_issue")));
        let second = sdk::ToolCall::new("c2", "tracker__create_issue", json!({"title": "B"}));
        assert_eq!(
            rules.judge(&ctx, &second, &tool_info()).await,
            RuleDecision::Allow
        );
        // A sub-agent of the chat (same grant session) is covered too.
        let child = AppApprovalRules {
            session_id: "sub-agent:synthetic-child-scoped".to_string(),
            ..scoped_rules(tool.clone(), session)
        };
        let third = sdk::ToolCall::new("c3", "tracker__create_issue", json!({"title": "C"}));
        assert_eq!(
            child.judge(&ctx, &third, &tool_info()).await,
            RuleDecision::Allow
        );
        // Another chat still asks.
        let other = scoped_rules(tool.clone(), "app:synthetic-scoped-rules-other");
        assert!(matches!(
            other.judge(&ctx, &third, &tool_info()).await,
            RuleDecision::Ask(_)
        ));
    }

    /// http_request: Allow this session on one message's trash card lets
    /// the next message's trash run without a card, while sending mail with
    /// the same profile still asks.
    #[tokio::test]
    async fn an_http_session_answer_covers_the_same_request_shape() {
        let session = "app:synthetic-http-shape";
        let tool: Arc<dyn aidaemon_tools::OutcomeTool> =
            Arc::new(aidaemon_tools::http_request::HttpRequestTool::new(
                Arc::new(tokio::sync::RwLock::new(HashMap::new())),
            ));
        let rules = AppApprovalRules {
            session_id: session.to_string(),
            grant_session: session.to_string(),
            tools: ApprovalTools::new([tool]),
            ..AppApprovalRules::default()
        };
        let approvals = OwnerApprovals::default();
        let ctx = hook_ctx();
        let call = |id: &str, url: String| {
            sdk::ToolCall::new(
                id,
                "http_request",
                json!({"method": "POST", "url": url, "auth_profile": "mail:personal"}),
            )
        };
        let trash = |id: &str| format!("https://mail.example.com/v1/users/me/messages/{id}/trash");
        let first = call("c1", trash("1a24bcd2d95596c8"));
        let RuleDecision::Ask(request) = rules.judge(&ctx, &first, &tool_info()).await else {
            panic!("the first write asks");
        };
        let offer = rules.offers.take(ctx.run_id, "c1");
        let response = granted_answer(offer.as_ref(), ApprovalResponse::AllowSession);
        approvals.record_answer(session, &request, offer.as_ref(), &response);

        let next = call("c2", trash("19b0c4e7aa01f3d2"));
        assert_eq!(
            rules.judge(&ctx, &next, &tool_info()).await,
            RuleDecision::Allow
        );
        let send = call(
            "c3",
            "https://mail.example.com/v1/users/me/messages/send".to_string(),
        );
        assert!(matches!(
            rules.judge(&ctx, &send, &tool_info()).await,
            RuleDecision::Ask(_)
        ));
    }

    /// A once-only offer keeps nothing lasting, whatever the owner pressed.
    #[tokio::test]
    async fn a_once_offer_keeps_no_grant() {
        use aidaemon_policies::ApprovalGrants;
        let session = "app:synthetic-scoped-rules-once";
        let offer = GrantOffer::once(tracker_scope("send"));
        let request = sdk::OwnerApprovalRequest::plain(
            "Send it",
            "tracker send 1",
            sdk::ApprovalRisk::High,
            Vec::new(),
        );
        let approvals = OwnerApprovals::default();
        let response = granted_answer(Some(&offer), ApprovalResponse::AllowAlways);
        assert!(matches!(response, ApprovalResponse::AllowOnce));
        approvals.record_answer(session, &request, Some(&offer), &response);
        assert!(!approvals.grants_for(session).covers(&request).await);
        assert!(
            !aidaemon_tools::semantics::ScopedGrants::for_session(session)
                .covers(&tracker_scope("send"))
        );
    }

    #[test]
    fn configured_secrets_never_print() {
        let secrets = ConfiguredSecrets::new(vec!["synthetic-token-123456".to_string()]);
        assert!(!format!("{secrets:?}").contains("synthetic-token"));
    }
}

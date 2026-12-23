//! Tool authority, resolved once per turn from explicit facts: who is asking
//! (role and workspace grant), the owner's configured level, the session mode
//! the owner chose, and a scheduled goal's bound workspace. The request
//! assessment never widens or narrows it.
//!
//! The result is the only authority the tool gate reads: the kernel's
//! `AuthorityHook` enforces its level and tool set per call, and the daemon's
//! scope check confines filesystem access to its `task_access`.

use aidaemon_channels::context::{WorkspaceAccessLevel, WorkspaceGrant};
use aidaemon_tools::semantics::{
    ToolCallAccessManifest, ToolCallContext, ToolTargetHint, ToolTargetHintKind, UserRole,
};
use aidaemon_tools::services::SettingsStore;

pub use crate::owner_level::OwnerLevel;

/// Plain sub-agents one request may run at the same time, by default. More
/// than that wait their turn ([`SpawnPermit::turn`]).
pub const DEFAULT_SUBAGENTS_MAX_CONCURRENT: usize = 8;
/// Plain sub-agents one request may start in total, by default.
pub const DEFAULT_SUBAGENTS_MAX_PER_REQUEST: usize = 300;
/// Questions one child may put to the top-level agent, by default.
pub const DEFAULT_SUBAGENTS_MAX_ESCALATIONS_PER_CHILD: usize = 3;
/// Escalations of any kind in one request's tree, by default.
pub const DEFAULT_SUBAGENTS_MAX_ESCALATIONS_PER_REQUEST: usize = 12;

/// A session mode the owner chose with an explicit command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionMode {
    ReadOnly,
    Full,
    Unrestricted,
}

/// How long a `/readonly` or `/mode unrestricted` lasts.
pub const SESSION_MODE_TTL_HOURS: i64 = 4;

fn session_mode_key(session_id: &str) -> String {
    format!("authority_mode:{session_id}")
}

/// Persist the owner's session mode and return when it expires. `Full` is the
/// default, so it clears the setting (stored as an empty value, which reads as
/// no mode) instead of recording an expiry.
pub async fn set_session_mode(
    state: &(impl SettingsStore + ?Sized),
    session_id: &str,
    mode: SessionMode,
    now: chrono::DateTime<chrono::Utc>,
) -> anyhow::Result<chrono::DateTime<chrono::Utc>> {
    let expires_at = now + chrono::Duration::hours(SESSION_MODE_TTL_HOURS);
    let key = session_mode_key(session_id);
    let value = match mode {
        SessionMode::Full => String::new(),
        SessionMode::ReadOnly | SessionMode::Unrestricted => serde_json::json!({
            "mode": if mode == SessionMode::ReadOnly { "read_only" } else { "unrestricted" },
            "expires_at": expires_at.to_rfc3339(),
        })
        .to_string(),
    };
    state.set_setting(&key, &value).await?;
    Ok(expires_at)
}

/// The session mode in force at `now`, with its expiry (`None` expiry for a
/// fail-closed read). A cleared (empty) or valid-but-expired entry is no mode.
/// A read error or an entry that cannot be understood reads as read-only: a
/// narrowing the owner chose must never be lost to a storage fault.
pub async fn session_mode_with_expiry(
    state: &(impl SettingsStore + ?Sized),
    session_id: &str,
    now: chrono::DateTime<chrono::Utc>,
) -> Option<(SessionMode, Option<chrono::DateTime<chrono::Utc>>)> {
    let fail_closed = || Some((SessionMode::ReadOnly, None));
    let raw = match state.get_setting(&session_mode_key(session_id)).await {
        Ok(Some(raw)) if raw.is_empty() => return None,
        Ok(Some(raw)) => raw,
        Ok(None) => return None,
        Err(error) => {
            tracing::warn!(session_id, %error, "Could not read the session mode; treating the chat as read-only");
            return fail_closed();
        }
    };
    let parsed = serde_json::from_str::<serde_json::Value>(&raw)
        .ok()
        .and_then(|value| {
            let expires_at = chrono::DateTime::parse_from_rfc3339(value["expires_at"].as_str()?)
                .ok()?
                .with_timezone(&chrono::Utc);
            let mode = match value["mode"].as_str()? {
                "read_only" => SessionMode::ReadOnly,
                "unrestricted" => SessionMode::Unrestricted,
                "full" => SessionMode::Full,
                _ => return None,
            };
            Some((mode, expires_at))
        });
    match parsed {
        Some((_, expires_at)) if expires_at <= now => None,
        Some((mode, expires_at)) => Some((mode, Some(expires_at))),
        None => {
            tracing::warn!(
                session_id,
                "Unreadable session mode value; treating the chat as read-only"
            );
            fail_closed()
        }
    }
}

pub async fn session_mode(
    state: &(impl SettingsStore + ?Sized),
    session_id: &str,
    now: chrono::DateTime<chrono::Utc>,
) -> Option<SessionMode> {
    session_mode_with_expiry(state, session_id, now)
        .await
        .map(|(mode, _)| mode)
}

/// The ceiling a running turn (or child) reads before every call: read-only
/// iff the chat it answers to is in `/readonly` right now. It reads the live
/// setting (fail-closed on a read error), so `/readonly` sent mid-run narrows
/// the work already running; leaving the mode never widens a turn, because the
/// turn's own authority was fixed at its start.
pub struct SessionModeCeiling {
    state: std::sync::Arc<dyn SettingsStore>,
    mode_session: String,
}

impl SessionModeCeiling {
    pub fn new(state: std::sync::Arc<dyn SettingsStore>, mode_session: impl Into<String>) -> Self {
        Self {
            state,
            mode_session: mode_session.into(),
        }
    }
}

#[async_trait::async_trait]
impl aidaemon_core::AuthorityCeiling for SessionModeCeiling {
    async fn ceiling(&self) -> Option<aidaemon_core::Authority> {
        match session_mode(self.state.as_ref(), &self.mode_session, chrono::Utc::now()).await {
            Some(SessionMode::ReadOnly) => Some(aidaemon_core::Authority::read_only()),
            _ => None,
        }
    }

    fn limit_note(&self) -> Option<&str> {
        Some(READ_ONLY_MODE_NOTE)
    }
}

/// What a refusal by the owner's read-only chat mode tells the model: the
/// owner set the limit and lifts it with a command, so the model says what
/// is blocked and how to allow it instead of handing the owner commands to
/// run by hand.
pub const READ_ONLY_MODE_NOTE: &str = "The owner put this chat in read-only mode. Do not ask \
     the owner to run commands or make the change by hand. Tell them in plain words what you \
     could not do and that sending /mode full lets you do it.";

/// The note for a refusal while AIDaemon's permission level is Read only.
pub const READ_ONLY_LEVEL_NOTE: &str = "AIDaemon's permission level is Read only, so it can \
     only read. Do not ask the owner to run commands or make the change by hand. Tell them in \
     plain words what you could not do and that they can raise the level in Settings (AIDaemon \
     permissions), or send /mode full to lift it for this chat.";

/// The note for a refusal by `resolved`'s own authority, when what limits it
/// is something the owner can lift: an owner's turn is read-only because of
/// the chat's mode or AIDaemon's level.
pub fn own_limit_note(resolved: &ResolvedAuthority) -> Option<&'static str> {
    if resolved.authority.level != aidaemon_core::AccessLevel::ReadOnly {
        return None;
    }
    match resolved.owner_level? {
        OwnerLevel::ReadOnly => Some(READ_ONLY_LEVEL_NOTE),
        _ => Some(READ_ONLY_MODE_NOTE),
    }
}

/// The explicit facts authority is resolved from.
pub struct AuthorityFacts<'a> {
    pub user_role: UserRole,
    pub owner_default: OwnerLevel,
    pub session_mode: Option<SessionMode>,
    pub workspace_grant: Option<&'a WorkspaceGrant>,
    pub bound_workspace: Option<&'a str>,
}

/// What this turn may do.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedAuthority {
    /// Level and tool set, enforced per call by the kernel hook.
    pub authority: aidaemon_core::Authority,
    /// The owner's level (`None` for guests and the public).
    pub owner_level: Option<OwnerLevel>,
    /// Filesystem confinement the scope check applies (`None`: none beyond
    /// the turn's ordinary scope lock and a guest's workspace grant).
    pub task_access: Option<ToolCallAccessManifest>,
}

/// How many plain sub-agents one request may run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpawnFamilyLimits {
    /// At the same time, across the whole tree.
    pub max_concurrent: usize,
    /// In total, across the whole tree.
    pub max_total: usize,
    /// The tree tracks files and collisions; off restores unfenced writes.
    pub coordination: bool,
    /// Questions one child may put to the top-level agent itself.
    pub max_escalations_per_child: usize,
    /// Escalations of any kind in the whole tree.
    pub max_escalations_per_request: usize,
}

impl Default for SpawnFamilyLimits {
    fn default() -> Self {
        Self {
            max_concurrent: DEFAULT_SUBAGENTS_MAX_CONCURRENT,
            max_total: DEFAULT_SUBAGENTS_MAX_PER_REQUEST,
            coordination: true,
            max_escalations_per_child: DEFAULT_SUBAGENTS_MAX_ESCALATIONS_PER_CHILD,
            max_escalations_per_request: DEFAULT_SUBAGENTS_MAX_ESCALATIONS_PER_REQUEST,
        }
    }
}

#[derive(Debug, Default)]
struct SpawnCounts {
    active: usize,
    started: usize,
}

#[derive(Debug)]
struct SpawnFamilyState {
    limits: SpawnFamilyLimits,
    counts: std::sync::Mutex<SpawnCounts>,
    /// A running place was given back.
    freed: tokio::sync::Notify,
    /// Delegated CLI agent runs registered in this family's coordination
    /// ledger (never counted against sub-agent spawn limits).
    cli_members: std::sync::atomic::AtomicUsize,
    budget: std::sync::Arc<crate::budget_policy::TreeBudget>,
    coordination: crate::coordination::Coordination,
    /// What this request's own work made, for every run of the tree: the
    /// folders the runtime made fresh for it (every spawn's claimed
    /// `new_folders`), its captures and the files its calls created.
    /// Remembered past a restart.
    made: crate::request_files::Made,
    /// The request's device ceiling, shared by every run of the tree.
    device_cap: crate::device_cap::DeviceCap,
    /// Who sent the request and in which chat, set by its root turn.
    origin: std::sync::Mutex<Option<crate::device_cap::TurnOrigin>>,
    desk: RequestDesk,
}

/// What the tools that use this computer's apps need to know of the whole
/// request. Clones share it; a tool finds it in its call's `extensions` when
/// the owner is asked about the call.
#[derive(Debug, Clone, Default)]
pub struct RequestDesk(std::sync::Arc<std::sync::Mutex<Desk>>);

#[derive(Debug, Default)]
struct Desk {
    planned_apps: Vec<String>,
    root_task: Option<String>,
}

/// The request's root task runs until this is dropped.
#[derive(Debug)]
pub struct RootTaskRuns(RequestDesk);

impl Drop for RootTaskRuns {
    fn drop(&mut self) {
        self.0.desk().root_task = None;
    }
}

impl RequestDesk {
    fn desk(&self) -> std::sync::MutexGuard<'_, Desk> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Record the apps a sub-agent is about to be started for, so that one
    /// question to the owner can name every app of the request.
    pub fn plan_apps<'a>(&self, apps: impl IntoIterator<Item = &'a str>) {
        let planned = &mut self.desk().planned_apps;
        for app in apps.into_iter().map(str::trim) {
            if !app.is_empty() && !planned.iter().any(|known| known.eq_ignore_ascii_case(app)) {
                planned.push(app.to_string());
            }
        }
    }

    /// The apps the request's sub-agents were started to use, as the
    /// starting agent named them: what is planned, never what is allowed.
    pub fn planned_apps(&self) -> Vec<String> {
        self.desk().planned_apps.clone()
    }

    /// `task_id` is the request's root task, and runs from now on.
    pub fn root_runs(&self, task_id: &str) -> RootTaskRuns {
        self.desk().root_task = Some(task_id.to_string());
        RootTaskRuns(self.clone())
    }

    /// The request's root task while it runs. It goes on after its
    /// foreground sub-agents end, and may start others.
    pub fn root_task(&self) -> Option<String> {
        self.desk().root_task.clone()
    }
}

/// One request's tree of plain sub-agents: its running count, how many it
/// has started, and its one task budget (the tokens the whole tree has
/// used, its limit and its extensions). Clones share all of
/// it. A runtime handle, never serialized.
#[derive(Debug, Clone)]
pub struct SpawnFamily(
    std::sync::Arc<SpawnFamilyState>,
    /// The running place of the child that holds this handle. `None` for the
    /// request's own turn, which takes none.
    Option<std::sync::Arc<Place>>,
);

/// One child's place among those that run at the same time. A child that
/// waits for children of its own gives it up meanwhile: else a tree whose
/// every place is held by a waiting parent would never go on.
#[derive(Debug, Default)]
struct Place(std::sync::Mutex<PlaceState>);

#[derive(Debug, Default)]
struct PlaceState {
    /// Its turn came, and its run has not ended.
    taken: bool,
    /// The spawn calls of its own it waits for.
    waits: usize,
}

/// The child that made a spawn call is waiting for it until this drops.
#[derive(Debug)]
pub struct WaitsForChildren(Option<(SpawnFamily, std::sync::Arc<Place>)>);

impl Drop for WaitsForChildren {
    fn drop(&mut self) {
        let Some((family, place)) = self.0.take() else {
            return;
        };
        let mut place = place.0.lock().unwrap_or_else(|e| e.into_inner());
        place.waits -= 1;
        // Back at once, not in line: it has the results in hand, and at
        // worst one more runs than the limit until the next one ends.
        if place.taken && place.waits == 0 {
            family.counts().active += 1;
        }
    }
}

impl crate::coordination::CoordinatedTree for SpawnFamily {
    fn active_coordination(&self) -> Option<&crate::coordination::Coordination> {
        SpawnFamily::active_coordination(self)
    }
}

impl PartialEq for SpawnFamily {
    fn eq(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.0, &other.0)
    }
}

tokio::task_local! {
    static SPAWN_BEGAN: std::sync::Arc<std::sync::atomic::AtomicBool>;
}

/// One child's part of a family's limits until dropped: a running place
/// once [`Self::turn`] came. Its place in the
/// family's total is kept only once the child began running: a spawn that
/// fails during setup gives it back.
#[derive(Debug)]
pub struct SpawnPermit {
    family: SpawnFamily,
    place: std::sync::Arc<Place>,
    began: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

impl SpawnPermit {
    /// Wait until one more may run, first come first served. Nothing of the
    /// child runs before.
    pub async fn turn(&self) {
        while !self.take_place() {
            self.family.0.freed.notified().await;
        }
    }

    fn take_place(&self) -> bool {
        let mut place = self.place.0.lock().unwrap_or_else(|e| e.into_inner());
        let mut counts = self.family.counts();
        if !place.taken && counts.active < self.family.0.limits.max_concurrent.max(1) {
            counts.active += 1;
            place.taken = true;
        }
        place.taken
    }

    /// The family as this permit's child has it.
    pub fn family(&self) -> SpawnFamily {
        SpawnFamily(self.family.0.clone(), Some(self.place.clone()))
    }

    /// Run `future` (the child's setup and run) so that a
    /// [`mark_child_began`] inside it marks this permit's child as begun.
    pub async fn scope<F: std::future::Future>(&self, future: F) -> F::Output {
        SPAWN_BEGAN.scope(self.began.clone(), future).await
    }
}

/// Run `future` inside `permit`'s scope when there is one.
pub async fn within_permit<F: std::future::Future>(
    permit: Option<&SpawnPermit>,
    future: F,
) -> F::Output {
    match permit {
        Some(permit) => permit.scope(future).await,
        None => future.await,
    }
}

/// [`within_permit`], once the permit's turn has come.
pub async fn in_turn<F: std::future::Future>(permit: Option<&SpawnPermit>, future: F) -> F::Output {
    if let Some(permit) = permit {
        permit.turn().await;
    }
    within_permit(permit, future).await
}

/// The child of the enclosing [`SpawnPermit::scope`] has finished setup and
/// begun running. Outside any scope it does nothing.
pub fn mark_child_began() {
    let _ = SPAWN_BEGAN.try_with(|began| began.store(true, std::sync::atomic::Ordering::SeqCst));
}

impl Drop for SpawnPermit {
    fn drop(&mut self) {
        let mut place = self.place.0.lock().unwrap_or_else(|e| e.into_inner());
        let mut counts = self.family.counts();
        if std::mem::take(&mut place.taken) && place.waits == 0 {
            counts.active = counts.active.saturating_sub(1);
            self.family.0.freed.notify_one();
        }
        if !self.began.load(std::sync::atomic::Ordering::SeqCst) {
            counts.started = counts.started.saturating_sub(1);
        }
    }
}

impl SpawnFamily {
    pub fn new(limits: SpawnFamilyLimits) -> Self {
        let state = std::sync::Arc::new(SpawnFamilyState {
            limits,
            counts: std::sync::Mutex::default(),
            freed: tokio::sync::Notify::new(),
            cli_members: std::sync::atomic::AtomicUsize::new(0),
            budget: std::sync::Arc::default(),
            coordination: crate::coordination::Coordination::new(
                limits.max_escalations_per_child,
                limits.max_escalations_per_request,
            ),
            made: Default::default(),
            device_cap: Default::default(),
            origin: Default::default(),
            desk: Default::default(),
        });
        Self(state, None)
    }

    fn counts(&self) -> std::sync::MutexGuard<'_, SpawnCounts> {
        self.0.counts.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The holder of this handle waits for children it starts, until the
    /// result drops: its own place goes to others meanwhile.
    pub fn wait_for_children(&self) -> WaitsForChildren {
        let Some(place) = &self.1 else {
            return WaitsForChildren(None);
        };
        let mut state = place.0.lock().unwrap_or_else(|e| e.into_inner());
        state.waits += 1;
        if state.taken && state.waits == 1 {
            let mut counts = self.counts();
            counts.active = counts.active.saturating_sub(1);
            self.0.freed.notify_one();
        }
        WaitsForChildren(Some((self.clone(), place.clone())))
    }

    /// How many children may run at the same time.
    pub fn max_concurrent(&self) -> usize {
        self.0.limits.max_concurrent.max(1)
    }

    /// How many more children this request may start.
    pub fn places_left(&self) -> usize {
        let started = self.counts().started;
        self.0.limits.max_total.saturating_sub(started)
    }

    /// The request's use of this computer's apps.
    pub fn desk(&self) -> &RequestDesk {
        &self.0.desk
    }

    /// Record the origin of the request this tree works for: the role and
    /// chat its root turn ran with ([`crate::device_cap::TurnOrigin`]). The
    /// first one set stays, so a sub-agent's own turn never replaces its
    /// root's.
    pub fn set_origin(&self, origin: crate::device_cap::TurnOrigin) {
        let mut slot = self.0.origin.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_none() {
            *slot = Some(origin);
        }
    }

    /// The origin of the request this tree works for, once its root turn
    /// set it: a continuation of the tree's work runs as that request did.
    pub fn origin(&self) -> Option<crate::device_cap::TurnOrigin> {
        self.0
            .origin
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// The request's device ceiling ([`crate::device_cap`]), shared by
    /// every run of the tree: a capped root caps its sub-agents, and a
    /// steer that caps the root caps the children already running.
    pub fn device_cap(&self) -> &crate::device_cap::DeviceCap {
        &self.0.device_cap
    }

    /// The folders the runtime made fresh for this request's work, shared
    /// by every run of the tree ([`crate::helper_run::folders::claim_new_folders`]
    /// records them here as it makes them).
    pub fn owned_folders(&self) -> &aidaemon_tools::semantics::OwnedFolders {
        &self.0.made.folders
    }

    /// The files this request's own work produced, shared by every run of
    /// the tree: a capture any run's tool saved, a file any run's call
    /// created. Kept whether or not the tree has a child.
    pub fn produced_files(&self) -> &aidaemon_tools::semantics::ProducedFiles {
        &self.0.made.files
    }

    /// What the request's work made and the record of it
    /// ([`crate::request_files`]).
    pub fn made(&self) -> &crate::request_files::Made {
        &self.0.made
    }

    /// Whether this tree coordinates its members at all.
    pub fn coordinates(&self) -> bool {
        self.0.limits.coordination
    }

    /// The tree's shared knowledge, whether or not it has a child yet.
    pub fn coordination(&self) -> crate::coordination::Coordination {
        self.0.coordination.clone()
    }

    /// Record that a delegated CLI agent joined this family's coordination
    /// ledger so file fences and combined verification activate even without
    /// a `spawn_agent` child.
    pub fn note_cli_member(&self) {
        self.0
            .cli_members
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    }

    /// The tree's shared knowledge, once it has a child or CLI agent member:
    /// a lone agent has nobody to coordinate with.
    pub fn active_coordination(&self) -> Option<&crate::coordination::Coordination> {
        let counts = self.0.counts.lock().unwrap_or_else(|e| e.into_inner());
        let has_cli = self
            .0
            .cli_members
            .load(std::sync::atomic::Ordering::Acquire)
            > 0;
        (self.0.limits.coordination && (counts.started > 0 || has_cli))
            .then_some(&self.0.coordination)
    }

    /// The tree's token counter, charged by every run in it.
    pub fn tokens(&self) -> std::sync::Arc<std::sync::atomic::AtomicU64> {
        self.0.budget.tokens()
    }

    /// The tree's one task budget: its tokens, limit, extensions and
    /// progress ([`crate::budget_policy::TreeBudget`]).
    pub fn budget(&self) -> &crate::budget_policy::TreeBudget {
        &self.0.budget
    }

    /// Admit one more child to the request, or say why not. It runs once its
    /// [`SpawnPermit::turn`] comes.
    pub fn admit(&self) -> Result<SpawnPermit, String> {
        let limits = self.0.limits;
        let mut counts = self.counts();
        if counts.started >= limits.max_total {
            return Err(format!(
                "This request has already started {} sub-agents, which is the limit. \
                 Finish with the results you have, or do the remaining work directly.",
                limits.max_total
            ));
        }
        counts.started += 1;
        Ok(SpawnPermit {
            family: self.clone(),
            place: std::sync::Arc::default(),
            began: std::sync::Arc::default(),
        })
    }
}

/// What one `spawn_agent` call said about the child it starts.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ChildDeclaration {
    pub parent_session: String,
    /// Files or directories the child will change, resolved.
    pub scope: Vec<String>,
    /// Folders made fresh for this child's work (absolute; the spawn
    /// created them empty, see `crate::helper_run::folders::claim_new_folders`).
    pub new_folders: Vec<String>,
    /// Who wins where that scope overlaps a running sibling's, if stated.
    pub precedence: Option<crate::coordination::Precedence>,
    /// The child's place in spawn order, held until it joins the roster.
    pub claim: Option<std::sync::Arc<crate::coordination::ScopeClaim>>,
}

/// What a spawned child inherits from the turn that spawned it: the turn's
/// actual authority (not a re-resolution at spawn time), the chat whose
/// `/readonly` narrows it, the turn's taint, and the root request egress is
/// judged against. The dispatcher hands it to `spawn_agent` in the call
/// context's extensions ([`parent_authority`]), never as an argument.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct InheritedAuthority {
    pub authority: aidaemon_core::Authority,
    pub owner_level: Option<OwnerLevel>,
    pub task_access: Option<ToolCallAccessManifest>,
    /// The chat whose live `/readonly` narrows the child while it runs.
    pub mode_session: Option<String>,
    /// The parent turn had read untrusted content (or started tainted).
    pub untrusted_context: bool,
    /// The root request the verifier judges the child's egress against.
    pub origin_request: Option<String>,
    /// The assistant's message that request replies to, for the verifier
    /// alone (`UntrustedVerifier::answers`).
    #[serde(default)]
    pub origin_answers: Option<String>,
    /// The root request was owner-authored; a child of an untrusted-origin
    /// turn is never trusted (it only ever stays or turns false).
    pub origin_trusted: bool,
    /// The parent turn's trusted file roots, computed by `turn_trust_roots`
    /// on every spawn path: the child receives them and trusts nothing
    /// outside them. Required: a missing value is no trust, never "no
    /// constraint".
    pub trusted_roots: Vec<String>,
    /// Effects the owner declined in the parent run so far (its
    /// `RunState::declined`, which already holds what the parent itself
    /// inherited): the child's run starts with them, so a decline binds the
    /// child for the same effect and target. Required: a child never starts
    /// with fewer declines than its parent had.
    pub declined: Vec<aidaemon_core::EffectKey>,
    /// The parent run's live decline set: the child's run shares it, so a
    /// decline in the child binds the parent (and its other children)
    /// before their next call, and one the parent records after the child
    /// started binds the child. `None` (a spawn outside any running turn,
    /// such as a root goal dispatch) gives the child a set of its own. A
    /// runtime handle, never serialized.
    #[serde(skip)]
    pub shared_declines: Option<aidaemon_core::SharedDeclines>,
    /// The parent turn's live learning consent: the child's turn shares it,
    /// so a sub-agent of a turn opted out of learning (`/private`,
    /// `skip_learning`) learns nothing and its events are marked too.
    /// `None` (a spawn outside any running turn) gives the child its own.
    /// A runtime handle, never serialized.
    #[serde(skip)]
    pub learning: Option<aidaemon_policies::TurnLearning>,
    /// The request's sub-agent tree, shared by every plain child in it.
    /// `None` starts a new tree. A runtime handle, never serialized.
    #[serde(skip)]
    pub spawn_family: Option<SpawnFamily>,
    /// What the `spawn_agent` call that starts this child declared. A
    /// runtime handle, never serialized.
    #[serde(skip)]
    pub child_declaration: Option<ChildDeclaration>,
    /// The kernel run that started this child, for tracing the family.
    #[serde(default)]
    pub parent_run: Option<aidaemon_core::RunId>,
    /// The exact resources the parent's work already reached (paths and
    /// URLs of its successful calls, and what it inherited), so the child
    /// starts from them instead of rebuilding them from the task's wording.
    /// A planning fact, never a grant.
    #[serde(default)]
    pub known_resources: crate::known_resources::KnownResources,
    /// The missions from the root delegation down to this child, outermost
    /// first: what each level was delegated to do, so a child knows the
    /// work its own task is part of.
    #[serde(default)]
    pub lineage: Vec<String>,
    /// A short name for this child the owner reads on its cards ("Drupal
    /// install"), as its parent's spawn call gave it. `None`: the cards
    /// shorten its mission instead.
    #[serde(default)]
    pub card_title: Option<String>,
    /// The parent's plan steps (zero-based) this child was started to do,
    /// as its spawn call named them (`checklist_items`): the typed link
    /// between a step and each run started for it, so a later run for the
    /// same step supersedes an earlier one that didn't finish.
    #[serde(default)]
    pub card_steps: Vec<usize>,
    /// The run that spawns this child, recorded on the child's task start so
    /// the parent can fold the child's results back into its own context.
    #[serde(default)]
    pub parent_task: Option<aidaemon_events::TaskRef>,
}

impl InheritedAuthority {
    /// What resources and handoff read of this inheritance.
    pub fn handoff(&self) -> crate::known_resources::Inherited<'_> {
        crate::known_resources::Inherited {
            declared_scope: self
                .child_declaration
                .as_ref()
                .map(|declaration| declaration.scope.as_slice())
                .unwrap_or_default(),
            known: self.known_resources.as_slice(),
            origin_request: self
                .origin_request
                .as_deref()
                .filter(|_| self.origin_trusted),
            lineage: &self.lineage,
        }
    }
}

impl ChildDeclaration {
    /// Where the child may write: its declared scope and the folders made
    /// for it, absolute paths only. Empty: the spawn declared none, and the
    /// child writes where its parent may.
    pub fn write_scope(&self) -> Vec<String> {
        let mut roots: Vec<String> = Vec::new();
        for path in self.scope.iter().chain(&self.new_folders) {
            let path = shellexpand::tilde(path.trim()).into_owned();
            if std::path::Path::new(&path).is_absolute() && !roots.contains(&path) {
                roots.push(path);
            }
        }
        roots
    }
}

/// The parent turn's authority the dispatcher handed `spawn_agent`: an
/// application fact (it carries the owner's configured level), so it rides
/// in the call context's extensions rather than as a typed SDK field.
pub fn parent_authority(facts: &ToolCallContext) -> Option<&InheritedAuthority> {
    facts.extensions.get::<InheritedAuthority>()
}

/// Whether the spawn said where its child writes. That word then confines
/// it (within the parent's own confinement), and a folder only inferred for
/// the child is where it starts, not a limit: the two together left it
/// nowhere to write whenever the guess was another folder.
pub fn spawn_declares_writes(parent: &InheritedAuthority) -> bool {
    parent
        .child_declaration
        .as_ref()
        .is_some_and(|declaration| !declaration.write_scope().is_empty())
}

/// The union of two decline lists, in order, without repeats.
pub fn union_declines(
    first: &[aidaemon_core::EffectKey],
    second: &[aidaemon_core::EffectKey],
) -> Vec<aidaemon_core::EffectKey> {
    let mut all = first.to_vec();
    for key in second {
        if !all.contains(key) {
            all.push(key.clone());
        }
    }
    all
}

/// The most of the root request a child inherits (and the verifier is
/// shown at most 4000 characters of arguments anyway).
pub const INHERITED_REQUEST_CHARS: usize = 4000;

/// A child's own resolution narrowed by what its parent turn had: the
/// narrower authority, the lower owner level (a guest parent's `None` stays
/// `None`), and the parent's workspace confinement when it had one, further
/// confined to what its spawn declared it will change
/// ([`ChildDeclaration::write_scope`]).
pub fn narrow_for_child(parent: &InheritedAuthority, own: ResolvedAuthority) -> ResolvedAuthority {
    let inherited = parent.task_access.clone().or(own.task_access);
    let declared = parent
        .child_declaration
        .as_ref()
        .map(ChildDeclaration::write_scope)
        .unwrap_or_default();
    ResolvedAuthority {
        authority: parent.authority.narrow(&own.authority),
        owner_level: match (parent.owner_level, own.owner_level) {
            (Some(parent), Some(own)) => Some(parent.min(own)),
            _ => None,
        },
        task_access: confine_writes(inherited, &declared),
    }
}

/// `access` with writes confined to `roots`, never wider: under an existing
/// confinement only the roots inside its write grants stay (none inside:
/// writes go nowhere), and without one reads stay free as for a bound
/// workspace. No roots: `access` unchanged.
fn confine_writes(
    access: Option<ToolCallAccessManifest>,
    roots: &[String],
) -> Option<ToolCallAccessManifest> {
    if roots.is_empty() {
        return access;
    }
    let grant = |root: &String| ToolTargetHint::new(ToolTargetHintKind::ProjectScope, root.clone());
    match access {
        Some(mut access) => {
            let within = |root: &String| {
                let root = std::path::Path::new(root);
                access.write_targets.iter().any(|target| {
                    matches!(
                        target.kind,
                        ToolTargetHintKind::ProjectScope | ToolTargetHintKind::Path
                    ) && root.starts_with(&target.value)
                })
            };
            let kept: Vec<ToolTargetHint> = roots
                .iter()
                .filter(|root| within(root))
                .filter_map(grant)
                .collect();
            access.write_targets = kept;
            Some(access)
        }
        None => {
            let read = ToolTargetHint::new(ToolTargetHintKind::ProjectScope, "/".to_string())?;
            Some(ToolCallAccessManifest {
                execution_cwd: None,
                read_targets: vec![read],
                write_targets: roots.iter().filter_map(grant).collect(),
                adapter_read_targets: Vec::new(),
            })
        }
    }
}

pub fn resolve_authority(facts: &AuthorityFacts<'_>) -> ResolvedAuthority {
    use aidaemon_core::Authority;
    match facts.user_role {
        UserRole::Owner => {
            let owner_level = Some(match facts.session_mode {
                Some(SessionMode::Full) => OwnerLevel::Full,
                Some(SessionMode::Unrestricted) => OwnerLevel::Unrestricted,
                Some(SessionMode::ReadOnly) | None => facts.owner_default,
            });
            if facts.session_mode == Some(SessionMode::ReadOnly)
                || owner_level == Some(OwnerLevel::ReadOnly)
            {
                return ResolvedAuthority {
                    authority: Authority::read_only(),
                    owner_level,
                    task_access: None,
                };
            }
            ResolvedAuthority {
                authority: Authority::full(),
                owner_level,
                task_access: facts.bound_workspace.and_then(bound_workspace_access),
            }
        }
        // A guest's grant keeps its own scoping in `tool_exec.rs`; without
        // one, every tool is refused there too.
        UserRole::Guest => ResolvedAuthority {
            authority: match facts.workspace_grant.map(|grant| grant.access) {
                Some(WorkspaceAccessLevel::Edit) => Authority::full(),
                Some(WorkspaceAccessLevel::Read) | None => Authority::read_only(),
            },
            owner_level: None,
            task_access: None,
        },
        UserRole::Public => ResolvedAuthority {
            authority: Authority::no_tools(),
            owner_level: None,
            task_access: None,
        },
    }
}

/// A scheduled goal bound to a workspace writes only inside it and runs
/// there; reads stay free (a grant on the filesystem root the workspace
/// lives under), as do network, commands and credentials.
fn bound_workspace_access(workspace: &str) -> Option<ToolCallAccessManifest> {
    let workspace = workspace.trim();
    if workspace.is_empty() {
        return None;
    }
    // A relative path has no anchor: it would resolve against whatever the
    // daemon's working directory is. Fail closed: a manifest that confines
    // writes to nothing, not an unanchored write root.
    if !std::path::Path::new(workspace).is_absolute() {
        tracing::warn!(
            workspace,
            "bound workspace is not an absolute path; confining writes to nothing"
        );
        return Some(ToolCallAccessManifest::default());
    }
    let write = ToolTargetHint::new(ToolTargetHintKind::ProjectScope, workspace.to_string())?;
    let root = std::path::Path::new(workspace)
        .ancestors()
        .last()
        .map(|root| root.to_string_lossy().into_owned())
        .filter(|root| !root.is_empty())?;
    let read = ToolTargetHint::new(ToolTargetHintKind::ProjectScope, root)?;
    Some(ToolCallAccessManifest {
        execution_cwd: Some(workspace.to_string()),
        read_targets: vec![read],
        write_targets: vec![write],
        adapter_read_targets: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use aidaemon_core::Authority;

    fn family(max_concurrent: usize, max_total: usize) -> SpawnFamily {
        SpawnFamily::new(SpawnFamilyLimits {
            max_concurrent,
            max_total,
            ..Default::default()
        })
    }

    /// Past the running limit a child waits, and a parent that waits for its
    /// own children holds nobody up.
    #[tokio::test]
    async fn children_past_the_running_limit_wait_their_turn() {
        use futures::FutureExt as _;
        let family = family(1, 10);
        let first = family.admit().unwrap();
        first.turn().await;
        let second = family.admit().unwrap();
        assert!(second.turn().now_or_never().is_none());

        let waits = first.family().wait_for_children();
        let also = first.family().wait_for_children();
        let child = first.family().admit().unwrap();
        child.turn().now_or_never().expect("its parent only waits");
        assert!(second.turn().now_or_never().is_none());
        drop(child);
        drop((waits, also));
        assert!(second.turn().now_or_never().is_none());

        drop(first);
        second.turn().now_or_never().expect("the first one ended");
        drop(second);
        assert_eq!(family.counts().active, 0);
    }

    #[tokio::test]
    async fn a_family_refuses_past_its_total_even_when_nothing_is_running() {
        let family = family(5, 2);
        for _ in 0..2 {
            let permit = family.admit().unwrap();
            permit.scope(async { mark_child_began() }).await;
        }
        assert!(family.admit().unwrap_err().contains("already started"));
    }

    /// A child that never began running gives its place in the total back;
    /// one that began keeps it.
    #[tokio::test]
    async fn only_a_child_that_began_counts_toward_the_total() {
        let family = family(5, 1);
        let failed_setup = family.admit().unwrap();
        failed_setup.scope(async {}).await;
        drop(failed_setup);
        let ran = family.admit().expect("a failed setup used no place");
        ran.scope(async { mark_child_began() }).await;
        drop(ran);
        assert!(family.admit().unwrap_err().contains("already started"));
    }

    /// Marking outside any permit's scope changes nothing.
    #[test]
    fn marking_outside_a_spawn_is_a_no_op() {
        mark_child_began();
    }

    #[test]
    fn clones_of_a_family_share_its_tokens() {
        let family = family(1, 1);
        family
            .clone()
            .tokens()
            .fetch_add(7, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(
            family.tokens().load(std::sync::atomic::Ordering::Relaxed),
            7
        );
    }

    #[derive(Default)]
    struct MemorySettings(std::sync::Mutex<std::collections::HashMap<String, String>>);

    #[async_trait::async_trait]
    impl SettingsStore for MemorySettings {
        async fn get_setting(&self, key: &str) -> anyhow::Result<Option<String>> {
            Ok(self.0.lock().unwrap().get(key).cloned())
        }

        async fn set_setting(&self, key: &str, value: &str) -> anyhow::Result<()> {
            self.0
                .lock()
                .unwrap()
                .insert(key.to_string(), value.to_string());
            Ok(())
        }
    }

    async fn temp_store(_path: &std::path::Path) -> MemorySettings {
        MemorySettings::default()
    }

    #[tokio::test]
    async fn session_mode_expires() {
        let dir = tempfile::tempdir().unwrap();
        let store = temp_store(&dir.path().join("a.db")).await;
        let t = chrono::Utc::now();
        let expires = set_session_mode(&store, "synthetic-session", SessionMode::ReadOnly, t)
            .await
            .unwrap();
        assert_eq!(expires, t + chrono::Duration::hours(4));
        let before = t + chrono::Duration::minutes(3 * 60 + 59);
        let after = t + chrono::Duration::minutes(4 * 60 + 1);
        assert_eq!(
            session_mode(&store, "synthetic-session", before).await,
            Some(SessionMode::ReadOnly)
        );
        assert_eq!(session_mode(&store, "synthetic-session", after).await, None);
        assert_eq!(session_mode(&store, "other-session", t).await, None);
    }

    #[tokio::test]
    async fn session_mode_full_clears_the_mode() {
        let dir = tempfile::tempdir().unwrap();
        let store = temp_store(&dir.path().join("a.db")).await;
        let t = chrono::Utc::now();
        set_session_mode(&store, "s", SessionMode::Unrestricted, t)
            .await
            .unwrap();
        assert_eq!(
            session_mode(&store, "s", t).await,
            Some(SessionMode::Unrestricted)
        );
        set_session_mode(&store, "s", SessionMode::Full, t)
            .await
            .unwrap();
        assert_eq!(session_mode(&store, "s", t).await, None);
    }

    #[tokio::test]
    async fn session_mode_corrupt_value_reads_read_only() {
        let dir = tempfile::tempdir().unwrap();
        let store = temp_store(&dir.path().join("a.db")).await;
        let t = chrono::Utc::now();
        for corrupt in [
            "not json",
            r#"{"mode":"read_only","expires_at":"yesterday"}"#,
            r#"{"mode":"god","expires_at":"2999-01-01T00:00:00Z"}"#,
            r#"{"mode":"read_only"}"#,
        ] {
            store
                .set_setting("authority_mode:corrupt", corrupt)
                .await
                .unwrap();
            assert_eq!(
                session_mode(&store, "corrupt", t).await,
                Some(SessionMode::ReadOnly),
                "{corrupt}"
            );
        }
        // Cleared (empty) and expired-but-valid entries are no mode.
        store
            .set_setting("authority_mode:corrupt", "")
            .await
            .unwrap();
        assert_eq!(session_mode(&store, "corrupt", t).await, None);
    }

    #[tokio::test]
    async fn session_mode_read_error_reads_read_only() {
        struct FailingSettings;
        #[async_trait::async_trait]
        impl SettingsStore for FailingSettings {
            async fn get_setting(&self, _key: &str) -> anyhow::Result<Option<String>> {
                anyhow::bail!("synthetic settings failure")
            }
        }
        assert_eq!(
            session_mode(&FailingSettings, "s", chrono::Utc::now()).await,
            Some(SessionMode::ReadOnly)
        );
    }

    fn facts(role: UserRole) -> AuthorityFacts<'static> {
        AuthorityFacts {
            user_role: role,
            owner_default: OwnerLevel::Full,
            session_mode: None,
            workspace_grant: None,
            bound_workspace: None,
        }
    }

    fn grant(access: WorkspaceAccessLevel) -> WorkspaceGrant {
        WorkspaceGrant {
            platform: "telegram".to_string(),
            workspace_id: "synthetic-workspace".to_string(),
            channel_id: "synthetic-channel".to_string(),
            user_id: "telegram:synthetic-user-1".to_string(),
            project_root: "/tmp/aidaemon-test/grant".to_string(),
            access,
            expires_at: chrono::Utc::now() + chrono::Duration::hours(1),
        }
    }

    #[test]
    fn only_an_owner_s_read_only_mode_says_how_to_lift_it() {
        let resolve = |user_role, session_mode| {
            resolve_authority(&AuthorityFacts {
                user_role,
                owner_default: OwnerLevel::Full,
                session_mode,
                workspace_grant: None,
                bound_workspace: None,
            })
        };
        let note = own_limit_note(&resolve(UserRole::Owner, Some(SessionMode::ReadOnly)));
        assert_eq!(note, Some(READ_ONLY_MODE_NOTE));
        assert!(READ_ONLY_MODE_NOTE.contains("/mode full"));
        assert_eq!(own_limit_note(&resolve(UserRole::Owner, None)), None);
        assert_eq!(own_limit_note(&resolve(UserRole::Guest, None)), None);
        assert_eq!(own_limit_note(&resolve(UserRole::Public, None)), None);
    }

    #[test]
    fn resolve_authority_owner_read_only_mode_is_read_only() {
        let resolved = resolve_authority(&AuthorityFacts {
            session_mode: Some(SessionMode::ReadOnly),
            owner_default: OwnerLevel::Unrestricted,
            bound_workspace: Some("/tmp/aidaemon-test/ws"),
            ..facts(UserRole::Owner)
        });
        assert_eq!(resolved.authority, Authority::read_only());
        assert_eq!(resolved.owner_level, Some(OwnerLevel::Unrestricted));
        assert!(resolved.task_access.is_none());
    }

    #[test]
    fn resolve_authority_owner_without_mode_is_full_at_the_configured_level() {
        let resolved = resolve_authority(&facts(UserRole::Owner));
        assert_eq!(resolved.authority, Authority::full());
        assert_eq!(resolved.owner_level, Some(OwnerLevel::Full));
        assert!(resolved.task_access.is_none());

        let resolved = resolve_authority(&AuthorityFacts {
            owner_default: OwnerLevel::Unrestricted,
            ..facts(UserRole::Owner)
        });
        assert_eq!(resolved.owner_level, Some(OwnerLevel::Unrestricted));
    }

    #[test]
    fn resolve_authority_owner_mode_sets_the_level() {
        for (mode, level) in [
            (SessionMode::Full, OwnerLevel::Full),
            (SessionMode::Unrestricted, OwnerLevel::Unrestricted),
        ] {
            let resolved = resolve_authority(&AuthorityFacts {
                session_mode: Some(mode),
                owner_default: if level == OwnerLevel::Full {
                    OwnerLevel::Unrestricted
                } else {
                    OwnerLevel::Full
                },
                ..facts(UserRole::Owner)
            });
            assert_eq!(resolved.authority, Authority::full());
            assert_eq!(resolved.owner_level, Some(level));
            assert!(resolved.task_access.is_none());
        }
    }

    #[test]
    fn resolve_authority_guest_read_grant_is_read_only() {
        let grant = grant(WorkspaceAccessLevel::Read);
        let resolved = resolve_authority(&AuthorityFacts {
            workspace_grant: Some(&grant),
            ..facts(UserRole::Guest)
        });
        assert_eq!(resolved.authority, Authority::read_only());
        assert_eq!(resolved.owner_level, None);
        assert!(resolved.task_access.is_none());
    }

    #[test]
    fn resolve_authority_guest_edit_grant_is_full() {
        let grant = grant(WorkspaceAccessLevel::Edit);
        let resolved = resolve_authority(&AuthorityFacts {
            workspace_grant: Some(&grant),
            ..facts(UserRole::Guest)
        });
        assert_eq!(resolved.authority, Authority::full());
        assert_eq!(resolved.owner_level, None);
        assert!(resolved.task_access.is_none());
    }

    #[test]
    fn resolve_authority_guest_without_grant_is_read_only() {
        let resolved = resolve_authority(&AuthorityFacts {
            session_mode: Some(SessionMode::Unrestricted),
            bound_workspace: Some("/tmp/aidaemon-test/ws"),
            ..facts(UserRole::Guest)
        });
        assert_eq!(resolved.authority, Authority::read_only());
        assert_eq!(resolved.owner_level, None);
        assert!(resolved.task_access.is_none());
    }

    fn inherited(
        authority: Authority,
        owner_level: Option<OwnerLevel>,
        task_access: Option<ToolCallAccessManifest>,
    ) -> InheritedAuthority {
        InheritedAuthority {
            authority,
            owner_level,
            task_access,
            mode_session: Some("tg_synthetic_parent".to_string()),
            untrusted_context: false,
            origin_request: Some("Summarize the synthetic notes.".to_string()),
            origin_answers: None,
            origin_trusted: true,
            trusted_roots: Vec::new(),
            declined: Vec::new(),
            shared_declines: None,
            learning: None,
            spawn_family: None,
            child_declaration: None,
            parent_run: None,
            known_resources: Default::default(),
            card_title: None,
            card_steps: Vec::new(),
            lineage: Vec::new(),
            parent_task: None,
        }
    }

    #[test]
    fn relative_bound_workspace_confines_writes_to_nothing() {
        for workspace in ["relative/ws", "ws", "./ws", "../ws"] {
            let manifest = bound_workspace_access(workspace)
                .unwrap_or_else(|| panic!("{workspace}: still a manifest, so it fails closed"));
            assert!(manifest.write_targets.is_empty(), "{workspace}");
            assert!(manifest.execution_cwd.is_none(), "{workspace}");
        }
        let absolute = bound_workspace_access("/tmp/aidaemon-test/ws").unwrap();
        assert_eq!(absolute.write_targets.len(), 1);
    }

    #[test]
    fn narrow_for_child_never_widens() {
        let bound = bound_workspace_access("/tmp/aidaemon-test/parent-ws");
        assert!(bound.is_some());
        let parent = inherited(
            Authority::read_only(),
            Some(OwnerLevel::Unrestricted),
            bound.clone(),
        );
        let own = ResolvedAuthority {
            authority: Authority::full(),
            owner_level: Some(OwnerLevel::Full),
            task_access: None,
        };
        let child = narrow_for_child(&parent, own);
        assert_eq!(child.authority, Authority::read_only());
        assert_eq!(child.owner_level, Some(OwnerLevel::Full));
        assert_eq!(child.task_access, bound);

        // The lower owner level wins from either side.
        let child = narrow_for_child(
            &inherited(Authority::full(), Some(OwnerLevel::Full), None),
            ResolvedAuthority {
                authority: Authority::full(),
                owner_level: Some(OwnerLevel::Unrestricted),
                task_access: None,
            },
        );
        assert_eq!(child.owner_level, Some(OwnerLevel::Full));

        // A parent without a workspace keeps the child's own.
        let own_bound = bound_workspace_access("/tmp/aidaemon-test/child-ws");
        let child = narrow_for_child(
            &inherited(Authority::full(), Some(OwnerLevel::Full), None),
            ResolvedAuthority {
                authority: Authority::full(),
                owner_level: Some(OwnerLevel::Full),
                task_access: own_bound.clone(),
            },
        );
        assert_eq!(child.task_access, own_bound);

        // A guest parent (no owner level) gives a child none.
        let child = narrow_for_child(
            &inherited(Authority::full(), None, None),
            ResolvedAuthority {
                authority: Authority::full(),
                owner_level: Some(OwnerLevel::Unrestricted),
                task_access: None,
            },
        );
        assert_eq!(child.owner_level, None);
    }

    /// A child's write scope is what its spawn declared (its scope and the
    /// folders made for it), and never wider than its parent's own
    /// confinement: a declared root outside it is dropped.
    #[test]
    fn a_childs_writes_are_its_declared_scope_and_new_folders() {
        let declared = |scope: &[&str], new_folders: &[&str]| ChildDeclaration {
            scope: scope.iter().map(|path| path.to_string()).collect(),
            new_folders: new_folders.iter().map(|path| path.to_string()).collect(),
            ..Default::default()
        };
        let own = || ResolvedAuthority {
            authority: Authority::full(),
            owner_level: Some(OwnerLevel::Full),
            task_access: None,
        };
        let writes = |access: &Option<ToolCallAccessManifest>| -> Vec<String> {
            access
                .as_ref()
                .map(|access| {
                    access
                        .write_targets
                        .iter()
                        .map(|target| target.value.clone())
                        .collect()
                })
                .unwrap_or_default()
        };

        // Unconfined parent: writes go to the scope and the new folder only.
        let mut parent = inherited(Authority::full(), Some(OwnerLevel::Full), None);
        parent.child_declaration = Some(declared(
            &["/tmp/aidaemon-test/shared/notes.md"],
            &["/tmp/aidaemon-test/site-2"],
        ));
        let child = narrow_for_child(&parent, own());
        assert_eq!(
            writes(&child.task_access),
            [
                "/tmp/aidaemon-test/shared/notes.md",
                "/tmp/aidaemon-test/site-2"
            ]
        );

        // Nothing declared: the child writes where its parent may.
        parent.child_declaration = Some(declared(&[], &[]));
        assert_eq!(narrow_for_child(&parent, own()).task_access, None);

        // A parent bound to a workspace keeps only the roots inside it.
        let mut bound = inherited(
            Authority::full(),
            Some(OwnerLevel::Full),
            bound_workspace_access("/tmp/aidaemon-test/ws"),
        );
        bound.child_declaration = Some(declared(&[], &["/tmp/aidaemon-test/ws/new", "/etc/x"]));
        let child = narrow_for_child(&bound, own());
        assert_eq!(writes(&child.task_access), ["/tmp/aidaemon-test/ws/new"]);
    }

    /// `/mode unrestricted` on a shared chat never relaxes a
    /// guest turn there, or a child spawned from it.
    #[tokio::test]
    async fn unrestricted_never_reaches_a_guest_or_its_child() {
        use crate::untrusted::untrusted_mode;
        let dir = tempfile::tempdir().unwrap();
        let store = temp_store(&dir.path().join("a.db")).await;
        let t = chrono::Utc::now();
        let shared = "tg_synthetic_shared";
        set_session_mode(&store, shared, SessionMode::Unrestricted, t)
            .await
            .unwrap();
        let mode = session_mode(&store, shared, t).await;
        assert_eq!(mode, Some(SessionMode::Unrestricted));

        let guest = resolve_authority(&AuthorityFacts {
            session_mode: mode,
            owner_default: OwnerLevel::Unrestricted,
            ..facts(UserRole::Guest)
        });
        assert_eq!(guest.owner_level, None);
        assert_eq!(
            untrusted_mode(guest.owner_level),
            aidaemon_core::UntrustedMode::Enforce
        );

        // The guest turn's child, even resolving as the owner under the same
        // mode, stays enforced.
        let parent = InheritedAuthority {
            authority: guest.authority.clone(),
            owner_level: guest.owner_level,
            task_access: guest.task_access.clone(),
            mode_session: Some(shared.to_string()),
            untrusted_context: true,
            origin_request: Some("Post this for me.".to_string()),
            origin_answers: None,
            origin_trusted: false,
            trusted_roots: Vec::new(),
            declined: Vec::new(),
            shared_declines: None,
            learning: None,
            spawn_family: None,
            child_declaration: None,
            parent_run: None,
            known_resources: Default::default(),
            card_title: None,
            card_steps: Vec::new(),
            lineage: Vec::new(),
            parent_task: None,
        };
        let own = resolve_authority(&AuthorityFacts {
            session_mode: mode,
            owner_default: OwnerLevel::Unrestricted,
            ..facts(UserRole::Owner)
        });
        assert_eq!(own.owner_level, Some(OwnerLevel::Unrestricted));
        let child = narrow_for_child(&parent, own);
        assert_eq!(child.owner_level, None);
        assert_eq!(
            untrusted_mode(child.owner_level),
            aidaemon_core::UntrustedMode::Enforce
        );
    }

    #[test]
    fn resolve_authority_public_has_no_tools() {
        let resolved = resolve_authority(&AuthorityFacts {
            session_mode: Some(SessionMode::Full),
            ..facts(UserRole::Public)
        });
        assert_eq!(resolved.authority, Authority::no_tools());
        assert_eq!(resolved.owner_level, None);
        assert!(resolved.task_access.is_none());
    }
}

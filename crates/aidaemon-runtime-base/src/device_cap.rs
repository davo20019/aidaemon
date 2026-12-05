//! The device ceiling of one request's runs: a message from a device the
//! daemon does not trust like the owner's own app (an e-ink reader paired
//! over a public bridge, typed by the client gateway as
//! `ChannelContext::sender_ceiling`) caps the run it starts or steers at
//! Medium for the rest of that run's life, and every sub-agent of its tree
//! with it.
//!
//! The cap is a live, shared flag read before every call (as the chat's
//! `/readonly` ceiling is): a steer from such a device into a run already
//! going caps the calls that run makes from then on. It only ever rises.
//! The kernel hook that enforces it and the resolver that asks the owner
//! live in `aidaemon-runtime-core` (`approvals::device_ceiling`).

use std::collections::HashMap;
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use aidaemon_core::{ApprovalRisk, RunId};

/// One call of one run, as the cap's records key it: the run and the
/// call's own key (its id, tool and arguments, so a provider that reuses
/// call ids never carries one call's record over to another).
type CallKey = (RunId, String);

#[derive(Debug, Default)]
struct DeviceCapState {
    capped: AtomicBool,
    /// Calls the owner allowed on a High (or Critical) card while the run
    /// was capped: such a card is never answered by the capped device, so
    /// the cap needs no second card for the same call. Each is good once.
    passes: Mutex<HashSet<CallKey>>,
    /// The risk a call's own tool rated it when its approval rule asked
    /// (whether or not a grant then covered the ask): the tool's typed
    /// judgment, read by the cap for the same call.
    rated: Mutex<HashMap<CallKey, ApprovalRisk>>,
}

/// The device ceiling of a request's runs. Clones share it; the default is
/// uncapped. A runtime handle, never serialized.
#[derive(Debug, Clone, Default)]
pub struct DeviceCap(Arc<DeviceCapState>);

impl DeviceCap {
    pub fn new() -> Self {
        Self::default()
    }

    /// Cap the runs at Medium from now on. Never lowered.
    pub fn raise(&self) {
        self.0.capped.store(true, Ordering::SeqCst);
    }

    /// Whether the runs are capped now.
    pub fn is_capped(&self) -> bool {
        self.0.capped.load(Ordering::SeqCst)
    }

    /// The owner allowed the call `call_id` (its key) of `run` on a card
    /// the capped device cannot answer.
    pub fn allow_call(&self, run: RunId, call_id: &str) {
        self.0
            .passes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert((run, call_id.to_string()));
    }

    /// Whether the owner allowed this call on such a card; consumes it.
    pub fn take_pass(&self, run: RunId, call_id: &str) -> bool {
        self.0
            .passes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&(run, call_id.to_string()))
    }

    /// The call's own tool rated it `risk` when its approval rule asked.
    /// The highest rating of a call is kept.
    pub fn rate(&self, run: RunId, call_id: &str, risk: ApprovalRisk) {
        let mut rated = self.0.rated.lock().unwrap_or_else(|e| e.into_inner());
        let entry = rated.entry((run, call_id.to_string())).or_insert(risk);
        if risk_rank(risk) > risk_rank(*entry) {
            *entry = risk;
        }
    }

    /// The risk the call's own tool gave it, if its rule asked.
    pub fn rating(&self, run: RunId, call_id: &str) -> Option<ApprovalRisk> {
        self.0
            .rated
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&(run, call_id.to_string()))
            .copied()
    }
}

/// An approval risk's order: Low < Medium < High < Critical (a risk this
/// crate does not know ranks as High).
pub fn risk_rank(risk: ApprovalRisk) -> u8 {
    match risk {
        ApprovalRisk::Low => 0,
        ApprovalRisk::Medium => 1,
        ApprovalRisk::Critical => 3,
        _ => 2,
    }
}

/// Whether `risk` is above the Medium ceiling.
pub fn above_medium(risk: ApprovalRisk) -> bool {
    risk_rank(risk) > risk_rank(ApprovalRisk::Medium)
}

/// The channel context of an internal continuation that answers a request
/// once its runs end (or after a restart): a capped request's answer runs
/// capped too, as if the capped device had sent it.
pub fn continuation_context(capped: bool) -> aidaemon_channels::context::ChannelContext {
    let mut ctx = aidaemon_channels::context::ChannelContext::internal();
    if capped {
        ctx.sender_ceiling = Some(aidaemon_channels::context::SenderCeiling::Medium);
    }
    ctx
}

/// The settings key of the chats whose latest request a device capped.
const CAPPED_SESSIONS_KEY: &str = "runtime.device_capped_sessions";
/// Chats remembered at once; the oldest are forgotten first.
const CAPPED_SESSIONS_MAX: usize = 500;
static CAPPED_SESSIONS: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

async fn read_capped(settings: &dyn aidaemon_tools::services::SettingsStore) -> Vec<String> {
    settings
        .get_setting(CAPPED_SESSIONS_KEY)
        .await
        .ok()
        .flatten()
        .and_then(|raw| serde_json::from_str(&raw).ok())
        .unwrap_or_default()
}

/// Record whether chat `session_id`'s latest request came capped from its
/// device, so a turn a restart cut off, or a job it started again, is
/// continued capped too (the cap itself lives in memory only).
pub async fn mark_session(
    settings: &dyn aidaemon_tools::services::SettingsStore,
    session_id: &str,
    capped: bool,
) {
    let _held = CAPPED_SESSIONS.lock().await;
    let mut sessions = read_capped(settings).await;
    let known = sessions.iter().any(|s| s == session_id);
    if known == capped {
        return;
    }
    sessions.retain(|s| s != session_id);
    if capped {
        sessions.push(session_id.to_string());
        let over = sessions.len().saturating_sub(CAPPED_SESSIONS_MAX);
        sessions.drain(..over);
    }
    if let Ok(raw) = serde_json::to_string(&sessions)
        && let Err(error) = settings.set_setting(CAPPED_SESSIONS_KEY, &raw).await
    {
        tracing::warn!(%error, "Could not record a chat's device ceiling");
    }
}

/// Whether chat `session_id`'s latest request came capped from its device.
pub async fn capped_session(
    settings: &dyn aidaemon_tools::services::SettingsStore,
    session_id: &str,
) -> bool {
    read_capped(settings).await.iter().any(|s| s == session_id)
}

/// Who a request came from and in which chat: the role and channel
/// context its turn ran with, kept so the turns the runtime starts later to
/// continue it (a background command's result, a coding agent's end, the
/// answer once its runs end, a restart's resume) run as that request did,
/// never as the daemon's own internal owner channel.
///
/// Built from the turn's typed role and context only ([`TurnOrigin::of_turn`]),
/// never from what a message or its output says.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TurnOrigin {
    /// The role the request's sender had.
    #[serde(with = "role_serde")]
    pub user_role: aidaemon_tools::semantics::UserRole,
    /// The request's channel context, without its per-message fields.
    pub channel_ctx: aidaemon_channels::context::ChannelContext,
}

mod role_serde {
    use aidaemon_tools::semantics::UserRole;
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(role: &UserRole, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(match role {
            UserRole::Owner => "owner",
            UserRole::Guest => "guest",
            UserRole::Public => "public",
        })
    }

    /// An unknown label reads as the least trusted role.
    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<UserRole, D::Error> {
        Ok(match String::deserialize(deserializer)?.as_str() {
            "owner" => UserRole::Owner,
            "guest" => UserRole::Guest,
            _ => UserRole::Public,
        })
    }
}

impl TurnOrigin {
    /// The origin of a turn that ran as `user_role` in `channel_ctx`. The
    /// fields that belong to one message only (the run thread it was posted
    /// in, a fresh coding-agent session it asked for, the agents its client
    /// listed) are dropped: a continuation is not that message again.
    pub fn of_turn(
        user_role: aidaemon_tools::semantics::UserRole,
        channel_ctx: &aidaemon_channels::context::ChannelContext,
    ) -> Self {
        let mut channel_ctx = channel_ctx.clone();
        channel_ctx.in_run = None;
        channel_ctx.fresh_agent_session = false;
        channel_ctx.agents = Vec::new();
        Self {
            user_role,
            channel_ctx,
        }
    }

    /// The role and context a continuation of this request runs with. The
    /// device ceiling only rises: a request that came capped stays capped,
    /// and `capped_now` (the request's live cap) caps an uncapped one.
    pub fn for_continuation(
        &self,
        capped_now: bool,
    ) -> (
        aidaemon_tools::semantics::UserRole,
        aidaemon_channels::context::ChannelContext,
    ) {
        let mut ctx = Self::of_turn(self.user_role, &self.channel_ctx).channel_ctx;
        if capped_now || ctx.sender_ceiling.is_some() {
            ctx.sender_ceiling = Some(aidaemon_channels::context::SenderCeiling::Medium);
        }
        (self.user_role, ctx)
    }

    /// Whether more than one person may write into the chat.
    fn shared_chat(&self) -> bool {
        !matches!(
            self.channel_ctx.visibility,
            aidaemon_core::ChannelVisibility::Private | aidaemon_core::ChannelVisibility::Internal
        )
    }
}

/// A chat's recorded request origins: each turn's by its task, and the
/// latest request a person sent.
#[derive(Debug, Default, serde::Serialize, serde::Deserialize)]
struct SessionOrigins {
    #[serde(default)]
    latest: Option<TurnOrigin>,
    #[serde(default)]
    turns: Vec<(String, TurnOrigin)>,
}

/// The settings key prefix of a chat's recorded request origins.
const TURN_ORIGINS_KEY: &str = "runtime.turn_origins";
/// Turns' origins a chat remembers; the oldest are forgotten first.
const TURN_ORIGINS_KEPT: usize = 64;
static TURN_ORIGINS: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn turn_origins_key(session_id: &str) -> String {
    format!("{TURN_ORIGINS_KEY}:{session_id}")
}

async fn read_origins(
    settings: &dyn aidaemon_tools::services::SettingsStore,
    session_id: &str,
) -> Option<SessionOrigins> {
    let raw = settings
        .get_setting(&turn_origins_key(session_id))
        .await
        .ok()
        .flatten()?;
    serde_json::from_str(&raw).ok()
}

async fn write_origins(
    settings: &dyn aidaemon_tools::services::SettingsStore,
    session_id: &str,
    task_id: &str,
    origin: &TurnOrigin,
    latest: bool,
) {
    let _held = TURN_ORIGINS.lock().await;
    let existing = read_origins(settings, session_id).await;
    // A chat no person has written into yet (a trigger's, a worker's, a
    // sub-agent's own session) gets no record: nothing continues it as a
    // person's request.
    if !latest && existing.is_none() {
        return;
    }
    let mut origins = existing.unwrap_or_default();
    origins.turns.retain(|(task, _)| task != task_id);
    origins.turns.push((task_id.to_string(), origin.clone()));
    let over = origins.turns.len().saturating_sub(TURN_ORIGINS_KEPT);
    origins.turns.drain(..over);
    if latest {
        origins.latest = Some(origin.clone());
    }
    if let Ok(raw) = serde_json::to_string(&origins)
        && let Err(error) = settings
            .set_setting(&turn_origins_key(session_id), &raw)
            .await
    {
        tracing::warn!(%error, "Could not record a request's origin");
    }
}

/// Record the origin of a person's request in chat `session_id` (task
/// `task_id`): continuations of that task run as it did, and it becomes the
/// chat's latest origin.
pub async fn record_turn_origin(
    settings: &dyn aidaemon_tools::services::SettingsStore,
    session_id: &str,
    task_id: &str,
    origin: &TurnOrigin,
) {
    write_origins(settings, session_id, task_id, origin, true).await;
}

/// Record the origin a turn the runtime started (a continuation, an
/// internal turn) ran with, by its task only: a continuation of it runs the
/// same, and the chat's latest person's origin stays as it was. Only for a
/// chat a person's request was already recorded in.
pub async fn record_task_origin(
    settings: &dyn aidaemon_tools::services::SettingsStore,
    session_id: &str,
    task_id: &str,
    origin: &TurnOrigin,
) {
    write_origins(settings, session_id, task_id, origin, false).await;
}

/// The recorded origin a continuation of chat `session_id` runs as. The
/// task it continues (`parent_task_id`) is matched exactly, so in a chat
/// several people write into one person's work is never continued as
/// another's. When a chat has recorded origins but `parent_task_id` is absent
/// or no longer in the ring (evicted past [`TURN_ORIGINS_KEPT`], or started
/// before origins were kept), a one-person chat falls back to its latest
/// request's origin, and a shared chat falls back to its channel with no
/// sender and the least trusted role (`Public`), so it never falls through
/// to `Owner + Internal`. Only a chat with no recorded origin returns `None`.
pub async fn lookup_turn_origin(
    settings: &dyn aidaemon_tools::services::SettingsStore,
    session_id: &str,
    parent_task_id: Option<&str>,
) -> Option<TurnOrigin> {
    let origins = read_origins(settings, session_id).await?;
    if let Some(parent) = parent_task_id
        && let Some((_, origin)) = origins
            .turns
            .into_iter()
            .rev()
            .find(|(task, _)| task == parent)
    {
        return Some(origin);
    }
    let mut latest = origins.latest?;
    if latest.shared_chat() {
        latest.user_role = aidaemon_tools::semantics::UserRole::Public;
        latest.channel_ctx.sender_id = None;
        latest.channel_ctx.sender_name = None;
        latest.channel_ctx.workspace_grant = None;
    }
    Some(latest)
}

/// The role and context a continuation of chat `session_id` (of task
/// `parent_task_id`) runs with, from its recorded origin
/// ([`lookup_turn_origin`]), capped when `capped_now`; `None` when no
/// origin is recorded (the caller keeps its own, internal context).
pub async fn resolve_continuation_origin(
    settings: &dyn aidaemon_tools::services::SettingsStore,
    session_id: &str,
    parent_task_id: Option<&str>,
    capped_now: bool,
) -> Option<(
    aidaemon_tools::semantics::UserRole,
    aidaemon_channels::context::ChannelContext,
)> {
    lookup_turn_origin(settings, session_id, parent_task_id)
        .await
        .map(|origin| origin.for_continuation(capped_now))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cap_only_rises_and_clones_share_it() {
        let cap = DeviceCap::new();
        let shared = cap.clone();
        assert!(!cap.is_capped());
        shared.raise();
        assert!(cap.is_capped());
    }

    #[test]
    fn a_pass_is_for_one_call_once() {
        let cap = DeviceCap::new();
        let run = RunId::new();
        cap.allow_call(run, "call-1");
        assert!(!cap.take_pass(run, "call-2"));
        assert!(!cap.take_pass(RunId::new(), "call-1"));
        assert!(cap.take_pass(run, "call-1"));
        assert!(!cap.take_pass(run, "call-1"));
    }

    #[test]
    fn a_call_keeps_its_highest_rating() {
        let cap = DeviceCap::new();
        let run = RunId::new();
        cap.rate(run, "c", ApprovalRisk::High);
        cap.rate(run, "c", ApprovalRisk::Medium);
        assert_eq!(cap.rating(run, "c"), Some(ApprovalRisk::High));
        assert!(above_medium(ApprovalRisk::High));
        assert!(!above_medium(ApprovalRisk::Medium));
        assert!(!above_medium(ApprovalRisk::Low));
    }

    #[derive(Default)]
    struct Settings(Mutex<HashMap<String, String>>);

    #[async_trait::async_trait]
    impl aidaemon_tools::services::SettingsStore for Settings {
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

    #[tokio::test]
    async fn a_capped_chat_is_remembered_until_an_uncapped_message() {
        let settings = Settings::default();
        assert!(!capped_session(&settings, "app:synthetic-1").await);
        mark_session(&settings, "app:synthetic-1", true).await;
        mark_session(&settings, "app:synthetic-2", true).await;
        assert!(capped_session(&settings, "app:synthetic-1").await);
        mark_session(&settings, "app:synthetic-1", false).await;
        assert!(!capped_session(&settings, "app:synthetic-1").await);
        assert!(capped_session(&settings, "app:synthetic-2").await);
    }

    use aidaemon_channels::context::{ChannelContext, RunThread, SenderCeiling};
    use aidaemon_core::ChannelVisibility;
    use aidaemon_tools::semantics::UserRole;

    fn owner_app() -> ChannelContext {
        let mut ctx = ChannelContext::private("app");
        ctx.channel_id = Some("app:synthetic-owner".to_string());
        ctx.sender_id = Some("app:owner".to_string());
        ctx
    }

    fn group(sender: &str) -> ChannelContext {
        let mut ctx = ChannelContext::private("telegram");
        ctx.visibility = ChannelVisibility::PrivateGroup;
        ctx.channel_id = Some("telegram:-100synthetic".to_string());
        ctx.sender_id = Some(sender.to_string());
        ctx.sender_name = Some("Jordan Lee".to_string());
        ctx.channel_member_names = vec!["Alice Rivera".to_string(), "Jordan Lee".to_string()];
        ctx
    }

    #[test]
    fn a_turns_origin_keeps_its_chat_and_drops_the_message_only_fields() {
        let mut ctx = group("telegram:synthetic-guest");
        ctx.in_run = Some(RunThread {
            run: "run-1".to_string(),
            working_dir: None,
            queue_only: false,
        });
        ctx.fresh_agent_session = true;
        let origin = TurnOrigin::of_turn(UserRole::Guest, &ctx);
        assert_eq!(origin.user_role, UserRole::Guest);
        assert!(origin.channel_ctx.in_run.is_none());
        assert!(!origin.channel_ctx.fresh_agent_session);
        assert!(origin.channel_ctx.agents.is_empty());
        let mut kept = ctx.clone();
        kept.in_run = None;
        kept.fresh_agent_session = false;
        assert_eq!(origin.channel_ctx, kept);
    }

    #[test]
    fn a_continuations_cap_only_rises() {
        let origin = TurnOrigin::of_turn(UserRole::Owner, &owner_app());
        let (role, ctx) = origin.for_continuation(false);
        assert_eq!(role, UserRole::Owner);
        assert_eq!(ctx.visibility, ChannelVisibility::Private);
        assert!(ctx.sender_ceiling.is_none());
        let (_, ctx) = origin.for_continuation(true);
        assert_eq!(ctx.sender_ceiling, Some(SenderCeiling::Medium));

        let mut capped = owner_app();
        capped.sender_ceiling = Some(SenderCeiling::Medium);
        let origin = TurnOrigin::of_turn(UserRole::Owner, &capped);
        let (_, ctx) = origin.for_continuation(false);
        assert_eq!(ctx.sender_ceiling, Some(SenderCeiling::Medium));
    }

    #[test]
    fn an_origin_survives_a_round_trip() {
        let origin = TurnOrigin::of_turn(UserRole::Guest, &group("telegram:synthetic-guest"));
        let raw = serde_json::to_string(&origin).unwrap();
        assert_eq!(serde_json::from_str::<TurnOrigin>(&raw).unwrap(), origin);
    }

    /// In a group chat, a continuation of one person's request runs as that
    /// person's, even after someone else (the owner) wrote later.
    #[tokio::test]
    async fn a_continuation_gets_its_own_tasks_origin_not_the_latest() {
        let settings = Settings::default();
        let chat = "telegram:-100synthetic";
        let guest = TurnOrigin::of_turn(UserRole::Guest, &group("telegram:synthetic-guest"));
        let owner = TurnOrigin::of_turn(UserRole::Owner, &group("telegram:synthetic-owner"));
        record_turn_origin(&settings, chat, "task-guest", &guest).await;
        record_turn_origin(&settings, chat, "task-owner", &owner).await;

        let found = lookup_turn_origin(&settings, chat, Some("task-guest")).await;
        assert_eq!(found, Some(guest.clone()));
        let (role, ctx) = resolve_continuation_origin(&settings, chat, Some("task-guest"), false)
            .await
            .unwrap();
        assert_eq!(role, UserRole::Guest);
        assert_eq!(ctx.visibility, ChannelVisibility::PrivateGroup);
        assert_eq!(ctx.sender_id.as_deref(), Some("telegram:synthetic-guest"));
        assert_eq!(
            lookup_turn_origin(&settings, chat, Some("task-owner")).await,
            Some(owner)
        );
        // An unknown task in a shared chat fails closed to Public with no
        // sender (never another person's role and never Owner + Internal).
        let unknown = lookup_turn_origin(&settings, chat, Some("task-unknown"))
            .await
            .unwrap();
        assert_eq!(unknown.user_role, UserRole::Public);
        assert_eq!(
            unknown.channel_ctx.visibility,
            ChannelVisibility::PrivateGroup
        );
        assert!(unknown.channel_ctx.sender_id.is_none());
        assert!(unknown.channel_ctx.workspace_grant.is_none());
        // No task named: the latest request's chat, as nobody's own.
        let latest = lookup_turn_origin(&settings, chat, None).await.unwrap();
        assert_eq!(latest.user_role, UserRole::Public);
        assert_eq!(
            latest.channel_ctx.visibility,
            ChannelVisibility::PrivateGroup
        );
        assert!(latest.channel_ctx.sender_id.is_none());
        // Another chat has nothing recorded.
        assert_eq!(lookup_turn_origin(&settings, "app:other", None).await, None);
    }

    #[tokio::test]
    async fn a_one_person_chats_latest_origin_is_its_owners() {
        let settings = Settings::default();
        let chat = "app:synthetic-owner";
        let origin = TurnOrigin::of_turn(UserRole::Owner, &owner_app());
        record_turn_origin(&settings, chat, "task-1", &origin).await;
        assert_eq!(
            lookup_turn_origin(&settings, chat, None).await,
            Some(origin.clone())
        );
        // Even an older/unknown task id in the owner's one-person chat keeps
        // Owner + Private instead of degrading to Internal.
        assert_eq!(
            lookup_turn_origin(&settings, chat, Some("task-before-upgrade")).await,
            Some(origin.clone())
        );
        let (role, ctx) = resolve_continuation_origin(&settings, chat, None, true)
            .await
            .unwrap();
        assert_eq!(role, UserRole::Owner);
        assert_eq!(ctx.visibility, ChannelVisibility::Private);
        assert_eq!(ctx.sender_ceiling, Some(SenderCeiling::Medium));
    }

    /// The runtime's own turns are recorded by task in a person's chat, and
    /// never become its latest request; a chat no person wrote into gets no
    /// record at all.
    #[tokio::test]
    async fn the_runtimes_own_turns_are_kept_by_task_only() {
        let settings = Settings::default();
        let internal = TurnOrigin::of_turn(UserRole::Owner, &ChannelContext::internal());
        record_task_origin(&settings, "trigger:synthetic", "task-trigger", &internal).await;
        assert_eq!(
            lookup_turn_origin(&settings, "trigger:synthetic", Some("task-trigger")).await,
            None
        );

        let chat = "app:synthetic-owner";
        let origin = TurnOrigin::of_turn(UserRole::Owner, &owner_app());
        record_turn_origin(&settings, chat, "task-1", &origin).await;
        record_task_origin(&settings, chat, "task-internal", &internal).await;
        assert_eq!(
            lookup_turn_origin(&settings, chat, Some("task-internal")).await,
            Some(internal)
        );
        assert_eq!(
            lookup_turn_origin(&settings, chat, None).await,
            Some(origin)
        );
    }

    #[tokio::test]
    async fn a_chat_remembers_its_latest_turns_origins_only() {
        let settings = Settings::default();
        let chat = "telegram:-100synthetic-evict";
        let guest = TurnOrigin::of_turn(UserRole::Guest, &group("telegram:synthetic-guest"));
        let owner = TurnOrigin::of_turn(UserRole::Owner, &group("telegram:synthetic-owner"));
        record_turn_origin(&settings, chat, "task-0", &guest).await;
        for turn in 1..=TURN_ORIGINS_KEPT {
            record_turn_origin(&settings, chat, &format!("task-{turn}"), &owner).await;
        }
        // Once task-0 is evicted from the ring, looking it up in a shared chat
        // fails closed to Public (no sender) rather than returning Guest or Owner.
        let evicted = lookup_turn_origin(&settings, chat, Some("task-0"))
            .await
            .unwrap();
        assert_eq!(evicted.user_role, UserRole::Public);
        assert!(evicted.channel_ctx.sender_id.is_none());
        assert_eq!(
            lookup_turn_origin(&settings, chat, Some(&format!("task-{TURN_ORIGINS_KEPT}"))).await,
            Some(owner)
        );
    }

    #[test]
    fn a_capped_continuation_carries_the_ceiling() {
        assert!(continuation_context(false).sender_ceiling.is_none());
        assert_eq!(
            continuation_context(true).sender_ceiling,
            Some(aidaemon_channels::context::SenderCeiling::Medium)
        );
    }
}

use std::collections::HashMap;
use std::sync::Arc;

use tokio::sync::{RwLock, mpsc};
use tracing::{info, warn};

use aidaemon_tools::command_risk::{PermissionMode, RiskLevel};
use aidaemon_tools::semantics::{ApprovalKind, ApprovalResponse};

use super::{
    ApprovalRequest, ApprovalTap, ElicitationRequest, HubChannel, MediaKind, MediaMessage,
    TapClosed, TappedApproval,
};
#[cfg(test)]
use crate::ports::SessionRouteLease;
use crate::ports::{AssistantNoteSink, OutboundRouter};
use crate::queue::QueuePolicyConfig;
use crate::queue::policy::{SessionFairnessBudget, should_shed_due_to_overload};
use crate::queue::telemetry::{QueuePressure, QueueTelemetry};

/// Shared map of session_id → channel name.
/// Written by channels when they receive incoming messages,
/// read by the hub to route outbound messages (approvals, media, notifications).
pub type SessionMap = Arc<RwLock<HashMap<String, String>>>;

/// Central router for outbound messages across all channels.
///
/// The hub routes approval requests, media, and notifications to the
/// correct channel based on which channel originated the session.
/// Unknown sessions are refused (returns None) to prevent cross-channel
/// privacy leaks.
pub struct ChannelHub {
    /// Registered channels. Uses RwLock to support dynamic registration.
    channels: RwLock<Vec<Arc<dyn HubChannel>>>,
    session_map: SessionMap,
    /// Ephemeral runtime-owned routes from a specialist session to the human
    /// conversation that spawned it. This lets approvals use the real parent
    /// chat without making internal worker IDs externally addressable.
    session_routes: RwLock<HashMap<String, String>>,
    queue_telemetry: Option<Arc<QueueTelemetry>>,
    queue_policy: Option<QueuePolicyConfig>,
    delivery_note_sink: Option<Arc<dyn AssistantNoteSink>>,
    /// Best-effort duplicate suppression for rapid-fire identical messages.
    /// Keyed by session_id.
    last_sent_text: RwLock<HashMap<String, (String, tokio::time::Instant)>>,
    /// Short-window de-duplication of identical document deliveries to the same
    /// session. Without it, a file the background notifier delivers
    /// deterministically (Task 4) is sent a SECOND time when the model also calls
    /// `send_file` for it (e.g. the user's request ends with "…then send me the
    /// file"). Keyed by `(session_id, content)`, photos included, so a copy of
    /// an image already in the chat is not sent again; genuinely different
    /// content is never suppressed.
    recent_media_deliveries: RwLock<HashMap<String, tokio::time::Instant>>,
    /// Per-session message id of the plan card a turn left in the chat. A
    /// background job settling checklist steps edits it, so the card moves
    /// from "running in the background" to what happened.
    checklist_surfaces: RwLock<HashMap<String, String>>,
    /// Per-session cards kept, oldest first (the last [`CARD_HISTORY`]), so a
    /// background run edits the card its own turn kept, not a later one.
    checklist_history: RwLock<HashMap<String, CardHistory>>,
    /// Sees every approval card and may answer it from elsewhere; set late,
    /// once the Client Gateway starts.
    approval_tap: std::sync::RwLock<Option<Arc<dyn ApprovalTap>>>,
    /// Sees the media delivered to bots; set once the Client Gateway starts.
    media_tap: std::sync::RwLock<Option<Arc<dyn super::MediaTap>>>,
    /// How long an approval card waits unanswered before it is also shown
    /// in the owner's private chats on the other bots
    /// ([`HubChannel::owner_chats`]); `None`: only where it was asked.
    owner_reach_after: Option<std::time::Duration>,
}

/// How many kept cards per session the hub remembers.
const CARD_HISTORY: usize = 32;

/// One session's kept cards, oldest first.
#[derive(Default)]
struct CardHistory {
    cards: std::collections::VecDeque<String>,
    /// Older cards were dropped, so "the first card" is no longer known.
    trimmed: bool,
}

impl CardHistory {
    fn push(&mut self, message_id: &str) {
        if self.cards.back().map(String::as_str) == Some(message_id) {
            return;
        }
        self.cards.push_back(message_id.to_string());
        if self.cards.len() > CARD_HISTORY {
            self.cards.pop_front();
            self.trimmed = true;
        }
    }

    fn after(&self, after: Option<&str>) -> Option<String> {
        let next = match after {
            None if self.trimmed => return None,
            None => 0,
            Some(after) => self.cards.iter().position(|card| card == after)? + 1,
        };
        self.cards.get(next).cloned()
    }
}

/// The platform part of a channel name (`telegram:coding_bot` →
/// `telegram`). Machine format: channel names are ones the daemon writes.
fn platform_of(channel_name: &str) -> &str {
    channel_name.split(':').next().unwrap_or(channel_name)
}

/// Where a card was asked, as the owner reads it.
fn origin_label(channel_name: &str) -> String {
    match platform_of(channel_name) {
        "app" => "the app".to_string(),
        "telegram" => "Telegram".to_string(),
        "slack" => "Slack".to_string(),
        "discord" => "Discord".to_string(),
        other => other.to_string(),
    }
}

/// The closing line the card's other copies show once `response` was given
/// in `place`.
fn set_answered_note(
    note: &std::sync::Mutex<Option<String>>,
    response: &ApprovalResponse,
    place: &str,
) {
    let (icon, label) = crate::approval_render::response_status(response);
    if let Ok(mut note) = note.lock()
        && note.is_none()
    {
        *note = Some(format!("{icon} {label}, in {place}."));
    }
}

impl ChannelHub {
    pub fn new(channels: Vec<Arc<dyn HubChannel>>, session_map: SessionMap) -> Self {
        Self {
            channels: RwLock::new(channels),
            session_map,
            session_routes: RwLock::new(HashMap::new()),
            queue_telemetry: None,
            queue_policy: None,
            delivery_note_sink: None,
            last_sent_text: RwLock::new(HashMap::new()),
            recent_media_deliveries: RwLock::new(HashMap::new()),
            checklist_surfaces: RwLock::new(HashMap::new()),
            checklist_history: RwLock::new(HashMap::new()),
            approval_tap: std::sync::RwLock::new(None),
            media_tap: std::sync::RwLock::new(None),
            owner_reach_after: None,
        }
    }

    /// Show an approval card still unanswered after `after` in the owner's
    /// private chats on every bot too; the first answer anywhere wins.
    pub fn with_owner_reach(mut self, after: std::time::Duration) -> Self {
        self.owner_reach_after = Some(after);
        self
    }

    /// Tell `tap` about every picture and document delivered to a bot.
    pub fn set_media_tap(&self, tap: Arc<dyn super::MediaTap>) {
        *self
            .media_tap
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(tap);
    }

    fn media_delivered(
        &self,
        channel: &str,
        session_id: &str,
        media: &MediaMessage,
    ) -> Option<aidaemon_tools::semantics::MessageAttachment> {
        let tap = self
            .media_tap
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        tap.and_then(|tap| tap.delivered(channel, session_id, media))
    }

    /// Show every approval card to `tap` too, which may answer it.
    pub fn set_approval_tap(&self, tap: Arc<dyn ApprovalTap>) {
        *self
            .approval_tap
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(tap);
    }

    fn approval_tap(&self) -> Option<Arc<dyn ApprovalTap>> {
        self.approval_tap
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Register the plan card a finished turn left in this session's chat.
    pub async fn register_checklist_surface(&self, session_id: &str, message_id: &str) {
        self.checklist_surfaces
            .write()
            .await
            .insert(session_id.to_string(), message_id.to_string());
        self.checklist_history
            .write()
            .await
            .entry(session_id.to_string())
            .or_default()
            .push(message_id);
    }

    /// The first card this session's chat kept after card `after` (`None`:
    /// after none). `None` when no card followed it, or the history no
    /// longer reaches back to it.
    pub async fn checklist_surface_after(
        &self,
        session_id: &str,
        after: Option<&str>,
    ) -> Option<String> {
        self.checklist_history
            .read()
            .await
            .get(session_id)?
            .after(after)
    }

    /// The plan card a turn left in this session's chat, if any.
    pub async fn checklist_surface(&self, session_id: &str) -> Option<String> {
        self.checklist_surfaces
            .read()
            .await
            .get(session_id)
            .cloned()
    }

    /// How long a delivered document suppresses an identical re-delivery.
    const MEDIA_DEDUPE_WINDOW: std::time::Duration = std::time::Duration::from_secs(120);

    /// The largest file whose content keys its de-duplication; a larger one
    /// is keyed by its path.
    const MEDIA_DEDUPE_MAX_BYTES: u64 = 32 * 1024 * 1024;

    /// De-dup key for a media message: its content, so the same image sent
    /// again (a screenshot the browser already put in the chat, then copied
    /// and sent with `send_file`) is suppressed whatever its path or kind.
    /// A file that cannot be read (or is very large) is keyed by its path;
    /// `None` only for nothing to key on.
    async fn media_dedupe_key(session_id: &str, media: &MediaMessage) -> Option<String> {
        use std::hash::{Hash, Hasher};
        fn digest(bytes: &[u8]) -> String {
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            bytes.hash(&mut hasher);
            format!("{}:{:016x}", bytes.len(), hasher.finish())
        }
        let content = match &media.kind {
            MediaKind::Photo { data } => Some(digest(data)),
            MediaKind::Document { file_path, .. } => {
                let path = file_path.clone();
                tokio::task::spawn_blocking(move || {
                    let size = std::fs::metadata(&path).ok()?.len();
                    (size <= Self::MEDIA_DEDUPE_MAX_BYTES)
                        .then(|| std::fs::read(&path).ok())
                        .flatten()
                })
                .await
                .ok()
                .flatten()
                .map(|bytes| digest(&bytes))
            }
        };
        match (content, &media.kind) {
            (Some(content), _) => Some(format!("{session_id}\u{1}content\u{1}{content}")),
            (None, MediaKind::Document { file_path, .. }) => {
                Some(format!("{session_id}\u{1}{file_path}"))
            }
            (None, MediaKind::Photo { .. }) => None,
        }
    }

    /// Claim a document delivery within the dedupe window. Returns `true` if this
    /// is the first delivery (caller should proceed) or the media is unkeyable;
    /// `false` if an identical document was already delivered to this session
    /// recently (caller should skip). On a failed send, call
    /// [`release_media_delivery`](Self::release_media_delivery) so a retry isn't
    /// wrongly suppressed.
    async fn claim_media_delivery(&self, session_id: &str, media: &MediaMessage) -> bool {
        let Some(key) = Self::media_dedupe_key(session_id, media).await else {
            return true;
        };
        let now = tokio::time::Instant::now();
        let mut log = self.recent_media_deliveries.write().await;
        log.retain(|_, t| now.duration_since(*t) < Self::MEDIA_DEDUPE_WINDOW);
        if log.contains_key(&key) {
            return false;
        }
        log.insert(key, now);
        true
    }

    /// Release a previously-claimed document delivery (used when the actual send
    /// failed, so a later retry of the same file is not suppressed).
    async fn release_media_delivery(&self, session_id: &str, media: &MediaMessage) {
        if let Some(key) = Self::media_dedupe_key(session_id, media).await {
            self.recent_media_deliveries.write().await.remove(&key);
        }
    }

    pub fn with_queue_telemetry(mut self, queue_telemetry: Arc<QueueTelemetry>) -> Self {
        self.queue_telemetry = Some(queue_telemetry);
        self
    }

    pub fn with_queue_policy(mut self, queue_policy: QueuePolicyConfig) -> Self {
        self.queue_policy = Some(queue_policy);
        self
    }

    pub fn with_delivery_note_sink(mut self, sink: Arc<dyn AssistantNoteSink>) -> Self {
        self.delivery_note_sink = Some(sink);
        self
    }

    /// Record a delivered file in the conversation: a note for the model,
    /// carrying the file (the copy the owner's apps keep, else the document
    /// itself) so the transcript shows it again.
    async fn record_media_delivery_note(
        &self,
        session_id: &str,
        media: &MediaMessage,
        kept: Option<aidaemon_tools::semantics::MessageAttachment>,
    ) {
        let Some(sink) = self.delivery_note_sink.as_ref() else {
            return;
        };
        let (summary, file) = match &media.kind {
            MediaKind::Document {
                file_path,
                filename,
            } => {
                let file = kept.or_else(|| {
                    let size_bytes = std::fs::metadata(file_path).ok()?.len();
                    Some(aidaemon_tools::semantics::MessageAttachment {
                        local_path: file_path.clone(),
                        filename: filename.clone(),
                        mime_type: "application/octet-stream".to_string(),
                        size_bytes,
                        provenance: aidaemon_tools::semantics::AttachmentProvenance::ToolArtifact,
                        ..Default::default()
                    })
                });
                (
                    format!(
                        "Delivery note: I sent the attachment {} in chat. Local copy: {}",
                        filename, file_path
                    ),
                    file,
                )
            }
            MediaKind::Photo { .. } => {
                // Only a kept copy has a path to point at.
                let Some(file) = kept else {
                    return;
                };
                (
                    format!(
                        "Delivery note: I sent a picture in chat. Local copy: {}",
                        file.local_path
                    ),
                    Some(file),
                )
            }
        };
        let files: Vec<_> = file.into_iter().collect();
        if let Err(err) = sink
            .record_delivered_files(session_id, &summary, &media.caption, files)
            .await
        {
            warn!(
                session_id,
                error = %err,
                "Failed to persist outbound media delivery summary"
            );
        }
    }

    /// Register a new channel dynamically.
    /// Returns the channel name after registration.
    pub async fn register_channel(&self, channel: Arc<dyn HubChannel>) -> String {
        let name = channel.name();
        let mut channels = match tokio::time::timeout(
            std::time::Duration::from_secs(2),
            self.channels.write(),
        )
        .await
        {
            Ok(guard) => guard,
            Err(_) => {
                warn!(channel = %name, "Timed out acquiring channels write lock while registering channel");
                return name;
            }
        };
        channels.push(channel);
        info!(channel = %name, total = channels.len(), "Registered new channel");
        name
    }

    /// Get a reference to the shared session map.
    pub fn session_map(&self) -> &SessionMap {
        &self.session_map
    }

    #[cfg(test)]
    async fn register_session_route(
        self: &Arc<Self>,
        child_session: &str,
        parent_session: &str,
    ) -> Option<SessionRouteLease> {
        let router: Arc<dyn OutboundRouter> = self.clone();
        SessionRouteLease::register(&router, child_session, parent_session).await
    }

    async fn unregister_session_route(&self, child_session: &str, parent_session: &str) {
        let mut routes = self.session_routes.write().await;
        if routes.get(child_session).map(String::as_str) == Some(parent_session) {
            routes.remove(child_session);
        }
    }

    async fn routed_session_id(&self, session_id: &str) -> String {
        let routes = self.session_routes.read().await;
        let mut current = session_id.to_string();
        for _ in 0..8 {
            let Some(parent) = routes.get(&current) else {
                return current;
            };
            if parent == &current {
                break;
            }
            current = parent.clone();
        }
        warn!(session_id, "Session route chain was cyclic or too deep");
        session_id.to_string()
    }

    /// Resolve both the channel and the externally addressable session. Every
    /// outbound operation must use the returned session, not the internal child
    /// identifier that was supplied by the caller.
    async fn routed_channel(&self, session_id: &str) -> Option<(Arc<dyn HubChannel>, String)> {
        let routed_session = self.routed_session_id(session_id).await;
        let map =
            match tokio::time::timeout(std::time::Duration::from_secs(2), self.session_map.read())
                .await
            {
                Ok(guard) => guard,
                Err(_) => {
                    warn!(
                        session_id,
                        "Timed out acquiring session_map read lock while routing session"
                    );
                    return None;
                }
            };
        let channels =
            match tokio::time::timeout(std::time::Duration::from_secs(2), self.channels.read())
                .await
            {
                Ok(guard) => guard,
                Err(_) => {
                    warn!(
                        session_id,
                        "Timed out acquiring channels read lock while routing session"
                    );
                    return None;
                }
            };
        if let Some(channel_name) = map.get(&routed_session)
            && let Some(ch) = channels.iter().find(|c| &c.name() == channel_name)
        {
            return Some((ch.clone(), routed_session));
        }
        None
    }

    /// Find the channel that owns a session.
    /// Returns None for unknown sessions to prevent cross-channel privacy leaks.
    #[cfg(test)]
    async fn channel_for_session(&self, session_id: &str) -> Option<Arc<dyn HubChannel>> {
        self.routed_channel(session_id)
            .await
            .map(|(channel, _)| channel)
    }

    /// Request approval through a channel that supports inline buttons.
    ///
    /// Used for UX flows that require button consistency (for example scheduled
    /// goal confirmation) while preserving text fallback in non-inline channels.
    pub async fn request_inline_approval(
        &self,
        session_id: &str,
        command: &str,
        risk_level: RiskLevel,
        warnings: &[String],
        permission_mode: PermissionMode,
    ) -> anyhow::Result<ApprovalResponse> {
        let (channel, routed_session) = self
            .routed_channel(session_id)
            .await
            .ok_or_else(|| anyhow::anyhow!("No channel found for session {}", session_id))?;
        if !channel.capabilities().inline_buttons {
            anyhow::bail!(
                "Channel {} does not support inline approval buttons",
                channel.name()
            );
        }
        drop(channel);
        // Settled like any card, so the owner's apps see it and may answer.
        let (response_tx, response_rx) = tokio::sync::oneshot::channel();
        self.settle_approval(ApprovalRequest {
            command: command.to_string(),
            session_id: routed_session,
            risk_level,
            warnings: warnings.to_vec(),
            permission_mode,
            response_tx,
            kind: ApprovalKind::Command,
            card: None,
            expires_at_ms: None,
        })
        .await;
        response_rx
            .await
            .map_err(|_| anyhow::anyhow!("Approval for session {session_id} was not answered"))
    }

    /// Route a dynamic multi-choice elicitation request to the channel owning
    /// `req.session_id` (following any registered child -> parent session
    /// route). Returns an error if no channel owns the session, preventing
    /// cross-channel leaks.
    pub async fn request_elicitation(&self, req: ElicitationRequest) -> anyhow::Result<()> {
        let (channel, routed_session) = self
            .routed_channel(&req.session_id)
            .await
            .ok_or_else(|| anyhow::anyhow!("No channel found for session {}", req.session_id))?;
        let _open = crate::owner_wait::ApprovalOpen::begin(&routed_session);
        let ElicitationRequest {
            request_id,
            server_name,
            tool_name,
            title,
            body_markdown,
            choices,
            expires_at_ms,
            response_tx: mut answer_tx,
            ..
        } = req;
        // One copy of the question for `session` on a channel; its answer
        // arrives on the receiver. Copies take ids of their own: a copy may
        // be on the same bot as the question, whose open prompts are keyed
        // by id.
        let copy = |id: String, session: &str| {
            let (tx, rx) = tokio::sync::oneshot::channel();
            let request = ElicitationRequest {
                request_id: id,
                session_id: session.to_string(),
                server_name: server_name.clone(),
                tool_name: tool_name.clone(),
                title: title.clone(),
                body_markdown: body_markdown.clone(),
                choices: choices.clone(),
                expires_at_ms,
                response_tx: tx,
            };
            (request, rx)
        };
        let ask = |channel: Arc<dyn HubChannel>,
                   (request, rx): (
            ElicitationRequest,
            tokio::sync::oneshot::Receiver<Option<String>>,
        )| async move {
            let name = channel.name();
            if let Err(error) = channel.request_elicitation(request).await {
                warn!(channel = %name, %error, "Could not show a question");
            }
            (rx.await.ok().flatten(), name)
        };
        let note = Arc::new(std::sync::Mutex::new(None::<String>));
        let chosen = Arc::new(std::sync::Mutex::new(None::<(String, String)>));
        // Every copy closed by an answer given elsewhere learns it: as a line
        // (a bot's card) and as the choice and who gave it (the apps).
        let closing = |future| {
            crate::prompts::CHOSEN_ELSEWHERE.scope(
                chosen.clone(),
                crate::prompts::ANSWERED_ELSEWHERE.scope(note.clone(), future),
            )
        };
        let origin = origin_label(&channel.name());
        let label_of = |choice: &str| {
            choices
                .iter()
                .find(|item| item.id == choice)
                .map_or_else(|| choice.to_string(), |item| item.label.clone())
        };
        let answered_note =
            |choice: &str, by: &str| format!("✅ {}, in {}.", label_of(choice), origin_label(by));

        // Where it was asked, and the apps beside it when it was asked in a
        // bot's chat: from the start, as approval cards are.
        let mut asks = tokio::task::JoinSet::new();
        asks.spawn(closing(ask(
            channel.clone(),
            copy(request_id.clone(), &routed_session),
        )));
        if !channel.sees_every_card() {
            let apps: Vec<_> = self
                .channels
                .read()
                .await
                .iter()
                .filter(|c| c.sees_every_card())
                .cloned()
                .collect();
            for app in apps {
                asks.spawn(closing(ask(app, copy(request_id.clone(), &routed_session))));
            }
        }
        let apps_only = channel.sees_every_card();
        let mut reach = std::pin::pin!(async {
            match self.owner_reach_after {
                Some(after) => self.reach_wait(after, apps_only).await,
                None => std::future::pending().await,
            }
        });
        let mut reached = false;
        let answer = loop {
            tokio::select! {
                joined = asks.join_next() => match joined {
                    Some(Ok((Some(choice), by))) => break Some((choice, by)),
                    Some(_) => {}
                    // Every copy ended unanswered, and none is still to come.
                    None if reached || self.owner_reach_after.is_none() => break None,
                    None => {}
                },
                () = &mut reach, if !reached => {
                    reached = true;
                    let targets = self
                        .owner_reach_targets(Some((&channel, &routed_session)))
                        .await;
                    if !targets.is_empty() {
                        info!(
                            session_id = %routed_session,
                            chats = targets.len(),
                            "Question still unanswered; showing it in the owner's other chats"
                        );
                    }
                    for (n, (target, session)) in targets.into_iter().enumerate() {
                        asks.spawn(crate::prompts::ASKED_IN.scope(
                            origin.clone(),
                            closing(ask(target, copy(format!("{request_id}~{n}"), &session))),
                        ));
                    }
                    if asks.is_empty() {
                        break None;
                    }
                }
                () = answer_tx.closed() => break None,
            }
        };
        if let Some((choice, by)) = &answer {
            if let Ok(mut note) = note.lock() {
                *note = Some(answered_note(choice, by));
            }
            if let Ok(mut chosen) = chosen.lock() {
                *chosen = Some((choice.clone(), by.clone()));
            }
        }
        // Dropping the set closes every other copy, saying where it was
        // answered.
        drop(asks);
        let _ = answer_tx.send(answer.map(|(choice, _)| choice));
        Ok(())
    }

    /// Route incoming elicitation requests from an `mpsc::Receiver` to their
    /// owning channels. Each request runs in its own task so one slow answer
    /// does not block other sessions.
    pub async fn elicitation_listener(self: Arc<Self>, mut rx: mpsc::Receiver<ElicitationRequest>) {
        while let Some(request) = rx.recv().await {
            let hub = self.clone();
            tokio::spawn(async move {
                let session_id = request.session_id.clone();
                let request_id = request.request_id.clone();
                if let Err(err) = hub.request_elicitation(request).await {
                    warn!(
                        session_id = %session_id,
                        request_id = %request_id,
                        error = %err,
                        "Elicitation request routing failed"
                    );
                }
            });
        }
    }

    /// Route approval requests from tools to the appropriate channel.
    ///
    /// Each approval is handled in its own task so the listener doesn't
    /// block while waiting for the user to respond.
    pub async fn approval_listener(self: Arc<Self>, mut rx: mpsc::Receiver<ApprovalRequest>) {
        let mut fair_session_budget: SessionFairnessBudget = HashMap::new();
        loop {
            let request = match rx.recv().await {
                Some(r) => r,
                None => break, // channel closed
            };
            let approval_depth = rx.len().saturating_add(1);
            let mut pressure = QueuePressure::Normal;
            if let Some(queue_telemetry) = &self.queue_telemetry {
                queue_telemetry.mark_approval_received();
                let observation = queue_telemetry.observe_approval_depth(approval_depth);
                pressure = observation.pressure;
                if observation.entered_warning {
                    warn!(
                        queue = "approval",
                        depth = approval_depth,
                        "Approval queue entered warning state"
                    );
                }
                if observation.entered_overload {
                    warn!(
                        queue = "approval",
                        depth = approval_depth,
                        "Approval queue entered overload state"
                    );
                }
            }

            let should_shed = if let Some(queue_policy) = &self.queue_policy {
                should_shed_due_to_overload(
                    &queue_policy.lanes.approval,
                    pressure,
                    &mut fair_session_budget,
                    &request.session_id,
                )
            } else {
                false
            };

            if should_shed {
                if let Some(queue_telemetry) = &self.queue_telemetry {
                    queue_telemetry.mark_approval_dropped(1);
                    queue_telemetry.mark_approval_failed();
                    queue_telemetry.mark_approval_completed();
                }
                warn!(
                    session_id = %request.session_id,
                    "Dropping approval request due to configured overload shedding policy"
                );
                // Drop response_tx without manufacturing a user denial. Tools
                // still fail closed, but can distinguish infrastructure
                // unavailability from an explicit Deny response.
                continue;
            }

            let hub = self.clone();
            tokio::spawn(async move {
                let queue_telemetry = hub.queue_telemetry.clone();
                let had_error = hub.settle_approval(request).await;
                if let Some(queue_telemetry) = queue_telemetry {
                    if had_error {
                        queue_telemetry.mark_approval_failed();
                    }
                    queue_telemetry.mark_approval_completed();
                }
            });
        }
    }

    /// The owner's private chats to show a waiting card in, beside the chat
    /// `origin_session` on `origin`: one bot per platform (the first
    /// registered, as owner notices use), none on the origin's platform when
    /// the card is already in one of the owner's private chats there, and
    /// never the origin chat itself. Registered bots include the ones
    /// connected at runtime.
    async fn owner_reach_targets(
        &self,
        origin: Option<(&Arc<dyn HubChannel>, &str)>,
    ) -> Vec<(Arc<dyn HubChannel>, String)> {
        let channels = self.channels.read().await.clone();
        let (origin_name, origin_session, skip_platform) = match origin {
            Some((origin, session)) => {
                let name = origin.name();
                // Asked in the owner's own chat there: that platform has it.
                let in_owner_chat = origin.owner_chats().await.iter().any(|s| s == session);
                let skip = in_owner_chat.then(|| platform_of(&name).to_string());
                (name, session, skip)
            }
            None => (String::new(), "", None),
        };
        let mut platforms = std::collections::HashSet::new();
        let mut targets = Vec::new();
        for channel in channels {
            let name = channel.name();
            let platform = platform_of(&name).to_string();
            if skip_platform.as_deref() == Some(platform.as_str()) {
                continue;
            }
            let chats = channel.owner_chats().await;
            if chats.is_empty() || !platforms.insert(platform) {
                continue;
            }
            for session in chats {
                if name == origin_name && session == origin_session {
                    continue;
                }
                targets.push((channel.clone(), session));
            }
        }
        targets
    }

    /// Wait until a card should reach the owner's other chats: `after`, or
    /// sooner when it was asked in the apps alone (`apps_only`) and no app
    /// is connected, so nobody can see it where it is.
    async fn reach_wait(&self, after: std::time::Duration, apps_only: bool) {
        let deadline = tokio::time::Instant::now() + after;
        loop {
            let now = tokio::time::Instant::now();
            if now >= deadline {
                return;
            }
            if apps_only && self.approval_tap().is_some_and(|tap| !tap.watched()) {
                return;
            }
            let step = if apps_only {
                std::time::Duration::from_secs(1)
            } else {
                deadline - now
            };
            tokio::time::sleep((deadline - now).min(step)).await;
        }
    }

    /// How long a card waits before it reaches the owner's other chats;
    /// `None`: it never does.
    pub fn owner_reach_after(&self) -> Option<std::time::Duration> {
        self.owner_reach_after
    }

    /// Send `text` to the owner's private chats on the bots (one bot per
    /// platform, as cards reach them). A notice only: for what a chat may
    /// not answer, such as a settings change only a paired device approves.
    /// Returns how many chats it reached.
    pub async fn tell_owner_chats(&self, text: &str) -> usize {
        let mut told = 0;
        for (channel, session) in self.owner_reach_targets(None).await {
            match channel.send_text(&session, text).await {
                Ok(()) => told += 1,
                Err(error) => {
                    warn!(channel = %channel.name(), %error, "Could not tell the owner's chat")
                }
            }
        }
        told
    }

    /// Ask `request` on the bot its session belongs to (and through the
    /// approval tap, when one is set) and send the first answer back.
    /// Returns whether something failed.
    async fn settle_approval(&self, request: ApprovalRequest) -> bool {
        let mut response_tx = request.response_tx;
        let Some((ch, routed_session)) = self.routed_channel(&request.session_id).await else {
            warn!(
                "No channel found for session {}; approval unavailable",
                request.session_id
            );
            return true;
        };
        // The chat the card shows in (a helper's is its parent's): a
        // message sent there while it is open waits for its answer.
        let _open = crate::owner_wait::ApprovalOpen::begin(&routed_session);
        let one_time_only = matches!(
            request.kind,
            ApprovalKind::CommandOnce | ApprovalKind::Handoff
        );
        let ask = crate::approval_render::ApprovalAsk {
            command: &request.command,
            card: request.card.as_deref(),
            risk_level: request.risk_level,
            warnings: &request.warnings,
            permission_mode: request.permission_mode,
            one_time_only,
        };
        let channel_name = ch.name();
        // The tap sees the card and may answer it; its answer names who
        // gave it, which the bot's card then shows instead of "expired".
        let tap = self.approval_tap();
        let tapped = tap.as_ref().map(|tap| {
            tap.opened(&TappedApproval {
                // The chat the bot shows it in, so the apps place it in the
                // same conversation (a helper's session is not one).
                session_id: &routed_session,
                channel: channel_name.clone(),
                ask,
                kind: request.kind,
                expires_at_ms: request.expires_at_ms,
            })
        });
        let (tap_id, tap_answer) = match tapped {
            Some((id, answer)) => (Some(id), Some(answer)),
            None => (None, None),
        };
        let note = Arc::new(std::sync::Mutex::new(None::<String>));
        // Where else the card may be shown when it waits: the owner's
        // private chats on the bots. Only command and hand-off cards: a
        // goal confirmation has its own surface, which a bot without one
        // would answer by itself.
        let reaches = self.owner_reach_after.is_some()
            && matches!(
                request.kind,
                ApprovalKind::Command | ApprovalKind::CommandOnce | ApprovalKind::Handoff
            );
        let origin = origin_label(&channel_name);
        let reach = {
            let note = note.clone();
            let ch = ch.clone();
            let routed_session = routed_session.clone();
            let (command, card, base_warnings) =
                (&request.command, &request.card, &request.warnings);
            let (risk_level, permission_mode) = (request.risk_level, request.permission_mode);
            let origin = origin.clone();
            async move {
                let after = match self.owner_reach_after {
                    Some(after) if reaches => after,
                    _ => return std::future::pending().await,
                };
                self.reach_wait(after, ch.sees_every_card()).await;
                let targets = self.owner_reach_targets(Some((&ch, &routed_session))).await;
                if targets.is_empty() {
                    return std::future::pending().await;
                }
                info!(
                    session_id = %routed_session,
                    chats = targets.len(),
                    "Approval still unanswered; showing it in the owner's other chats"
                );
                let warnings = base_warnings.clone();
                let mut asks = tokio::task::JoinSet::new();
                for (target, session) in targets {
                    let command = command.clone();
                    let card = card.clone();
                    let warnings = warnings.clone();
                    // The copy opens naming where the card was asked, and,
                    // dropped inside the scope, a copy closed by an answer
                    // given elsewhere says where.
                    asks.spawn(crate::prompts::ASKED_IN.scope(
                        origin.clone(),
                        crate::prompts::ANSWERED_ELSEWHERE.scope(note.clone(), async move {
                            let ask = crate::approval_render::ApprovalAsk {
                                command: &command,
                                card: card.as_deref(),
                                risk_level,
                                warnings: &warnings,
                                permission_mode,
                                one_time_only,
                            };
                            let answer = target.request_approval_ask(&session, &ask).await;
                            if let Err(e) = &answer {
                                warn!("Approval request failed on {}: {}", target.name(), e);
                            }
                            (answer, target.name())
                        }),
                    ));
                }
                while let Some(joined) = asks.join_next().await {
                    if let Ok((Ok(response), by)) = joined {
                        set_answered_note(&note, &response, &origin_label(&by));
                        // Dropping the set closes the other chats' cards.
                        return (response, by);
                    }
                }
                std::future::pending().await
            }
        };
        let elsewhere = {
            let note = note.clone();
            async move {
                let Some(answer) = tap_answer else {
                    return std::future::pending().await;
                };
                match answer.await {
                    Ok((response, by)) => {
                        let (icon, label) = crate::approval_render::response_status(&response);
                        if let Ok(mut note) = note.lock() {
                            *note = Some(format!("{icon} {label}, {by}."));
                        }
                        (response, by)
                    }
                    // The tap went away: only the bot can answer now.
                    Err(_) => std::future::pending().await,
                }
            }
        };

        let asked = async {
            let response = match request.kind {
                ApprovalKind::GoalConfirmation | ApprovalKind::AutopilotConfirmation => {
                    let style = if matches!(request.kind, ApprovalKind::AutopilotConfirmation) {
                        aidaemon_tools::semantics::GoalConfirmationStyle::Autopilot
                    } else {
                        aidaemon_tools::semantics::GoalConfirmationStyle::Standard
                    };
                    match ch
                        .request_goal_confirmation(
                            &routed_session,
                            &request.command,
                            &request.warnings,
                            style,
                        )
                        .await
                    {
                        Ok(true) => Ok(ApprovalResponse::AllowOnce),
                        Ok(false) => Ok(ApprovalResponse::Deny),
                        Err(e) => {
                            warn!("Goal confirmation failed on {}: {}", ch.name(), e);
                            Err(())
                        }
                    }
                }
                ApprovalKind::Command | ApprovalKind::CommandOnce | ApprovalKind::Handoff => {
                    match ch.request_approval_ask(&routed_session, &ask).await {
                        Ok(resp) => Ok(resp),
                        Err(e) => {
                            warn!("Approval request failed on {}: {}", ch.name(), e);
                            Err(())
                        }
                    }
                }
            };
            // A bot that could not ask leaves the card to the tap, or to
            // the owner's other chats, when there are any.
            if response.is_err() && (tap_id.is_some() || reaches) {
                return std::future::pending().await;
            }
            // The answer closes the card wherever else it is shown.
            if let Ok(response) = &response {
                set_answered_note(&note, response, &origin);
            }
            response
        };
        // Dropped inside the scope, so a bot card closed by an answer from
        // the tap reads that answer.
        let asked = crate::prompts::ANSWERED_ELSEWHERE.scope(note.clone(), asked);

        // Only the tap carries what a phone's key made. An Allow from a chat
        // (a bot without buttons, a forged callback) ends the card unanswered.
        let phone_only = request
            .card
            .as_ref()
            .is_some_and(|card| card.action.only_a_phone_allows());
        let from_chat = |response: ApprovalResponse, by: String| {
            (!phone_only || matches!(response, ApprovalResponse::Deny)).then_some((response, by))
        };
        let mut had_error = false;
        let outcome = tokio::select! {
            response = asked => match response {
                Ok(response) => from_chat(response, channel_name.clone()),
                Err(()) => {
                    had_error = true;
                    None
                }
            },
            (response, by) = elsewhere => Some((response, by)),
            (response, by) = reach => from_chat(response, by),
            _ = response_tx.closed() => {
                info!(
                    session_id = %request.session_id,
                    "Approval requester stopped waiting; the card expires"
                );
                None
            }
        };
        // Enforce the one-shot boundary even if an older or forged callback
        // returns a broader choice that is no longer offered.
        let outcome = outcome.map(|(response, by)| {
            let response = match response {
                ApprovalResponse::AllowSession | ApprovalResponse::AllowAlways if one_time_only => {
                    ApprovalResponse::AllowOnce
                }
                other => other,
            };
            (response, by)
        });
        if let (Some(tap), Some(id)) = (tap.as_ref(), tap_id.as_deref()) {
            tap.closed(
                id,
                match &outcome {
                    Some((response, by)) => TapClosed::Answered {
                        response: response.clone(),
                        by: by.clone(),
                    },
                    None => TapClosed::Unanswered,
                },
            );
        }
        if let Some((response, _)) = outcome
            && response_tx.send(response).is_err()
        {
            had_error = true;
            warn!(
                session_id = %request.session_id,
                "Approval response receiver dropped before response could be sent"
            );
        }
        had_error
    }

    /// Route media messages from tools to the appropriate channel.
    pub async fn media_listener(self: Arc<Self>, mut rx: mpsc::Receiver<MediaMessage>) {
        let mut fair_session_budget: SessionFairnessBudget = HashMap::new();
        loop {
            let mut msg = match rx.recv().await {
                Some(m) => m,
                None => break, // channel closed
            };
            let media_depth = rx.len().saturating_add(1);
            let mut pressure = QueuePressure::Normal;
            if let Some(queue_telemetry) = &self.queue_telemetry {
                queue_telemetry.mark_media_received();
                let observation = queue_telemetry.observe_media_depth(media_depth);
                pressure = observation.pressure;
                if observation.entered_warning {
                    warn!(
                        queue = "media",
                        depth = media_depth,
                        "Media queue entered warning state"
                    );
                }
                if observation.entered_overload {
                    warn!(
                        queue = "media",
                        depth = media_depth,
                        "Media queue entered overload state; shedding non-critical media work"
                    );
                }
            }

            let should_shed = if let Some(queue_policy) = &self.queue_policy {
                should_shed_due_to_overload(
                    &queue_policy.lanes.media,
                    pressure,
                    &mut fair_session_budget,
                    &msg.session_id,
                )
            } else {
                false
            };

            if should_shed {
                let mut had_error = false;
                if let Some((channel, routed_session)) = self.routed_channel(&msg.session_id).await
                {
                    if let Err(e) = channel
                        .send_text(
                            &routed_session,
                            "[Media skipped due high system load. Please retry shortly.]",
                        )
                        .await
                    {
                        had_error = true;
                        warn!(
                            "Failed to send overload media fallback via {}: {}",
                            channel.name(),
                            e
                        );
                    }
                } else {
                    had_error = true;
                    warn!(
                        "No channel found for overloaded media session {}",
                        msg.session_id
                    );
                }
                if let Some(queue_telemetry) = &self.queue_telemetry {
                    queue_telemetry.mark_media_dropped();
                    if had_error {
                        queue_telemetry.mark_media_failed();
                    }
                    queue_telemetry.mark_media_completed();
                }
                // The sender (if it asked) deserves to know the media was NOT
                // delivered — it was shed under system overload.
                if let Some(result_tx) = msg.result_tx.take() {
                    let _ = result_tx.send(Err("system overload".to_string()));
                }
                continue;
            }

            let mut had_error = false;
            // The honest delivery outcome reported back to the enqueuing tool via
            // `result_tx` (if present). `Ok(())` ONLY when the media (or its text
            // fallback) was actually handed to the channel successfully. Reasons
            // are concise and free of secrets/URLs.
            let mut delivery_result: Result<(), String> = Ok(());
            if let Some((channel, routed_session)) = self.routed_channel(&msg.session_id).await {
                if channel.capabilities().media {
                    // Skip a document already delivered to this session recently
                    // (e.g. the notifier's deterministic delivery beat this
                    // `send_file` to the same file). The file is already in the
                    // chat, so report success to the enqueuing tool.
                    if !self.claim_media_delivery(&routed_session, &msg).await {
                        info!(
                            session_id = %routed_session,
                            "Suppressed duplicate document delivery from media queue (already delivered recently)"
                        );
                    } else if let Err(e) = channel.send_media(&routed_session, &msg).await {
                        self.release_media_delivery(&routed_session, &msg).await;
                        had_error = true;
                        delivery_result = Err(e.to_string());
                        warn!("Failed to send media via {}: {}", channel.name(), e);
                    } else {
                        let kept = self.media_delivered(&channel.name(), &routed_session, &msg);
                        self.record_media_delivery_note(&routed_session, &msg, kept)
                            .await;
                    }
                } else {
                    // Channel doesn't support media — send caption as text
                    if let Err(e) = channel
                        .send_text(&routed_session, &format!("[Media] {}", msg.caption))
                        .await
                    {
                        had_error = true;
                        delivery_result = Err(e.to_string());
                        warn!("Failed to send media caption via {}: {}", channel.name(), e);
                    }
                }
            } else {
                had_error = true;
                delivery_result = Err("no channel found for session".to_string());
                warn!("No channel found for media session {}", msg.session_id);
            }
            if let Some(result_tx) = msg.result_tx.take() {
                let _ = result_tx.send(delivery_result);
            }
            if let Some(queue_telemetry) = &self.queue_telemetry {
                if had_error {
                    queue_telemetry.mark_media_failed();
                }
                queue_telemetry.mark_media_completed();
            }
        }
    }

    /// Send text to the channel that owns a specific session.
    pub async fn send_text(&self, session_id: &str, text: &str) -> anyhow::Result<()> {
        let (channel, routed_session) = self
            .routed_channel(session_id)
            .await
            .ok_or_else(|| anyhow::anyhow!("No channel found for session {}", session_id))?;
        let presented = crate::presentation::prepare_chat_message(text);

        // Deduplicate identical spam (e.g. multiple heartbeats) within a short window.
        // This intentionally remains best-effort: it favors reducing noise over
        // perfect delivery guarantees.
        let mut delivery_claim = None;
        {
            let now = tokio::time::Instant::now();
            let text_norm = presented.trim();
            match tokio::time::timeout(
                std::time::Duration::from_secs(2),
                self.last_sent_text.write(),
            )
            .await
            {
                Ok(mut last) => {
                    if let Some((prev, prev_at)) = last.get(&routed_session)
                        && prev.trim() == text_norm
                        && now.duration_since(*prev_at) < std::time::Duration::from_secs(10)
                    {
                        return Ok(());
                    }
                    last.insert(routed_session.clone(), (text_norm.to_string(), now));
                    delivery_claim = Some((text_norm.to_string(), now));
                }
                Err(_) => {
                    warn!(
                        session_id = %routed_session,
                        "Timed out acquiring dedupe lock in send_text; continuing without dedupe"
                    );
                }
            }
        }

        let result = channel.send_text(&routed_session, &presented).await;
        if result.is_err()
            && let Some((claimed_text, claimed_at)) = delivery_claim
            && let Ok(mut last) = tokio::time::timeout(
                std::time::Duration::from_secs(2),
                self.last_sent_text.write(),
            )
            .await
        {
            let owns_claim = last
                .get(&routed_session)
                .is_some_and(|(text, at)| text == &claimed_text && *at == claimed_at);
            if owns_claim {
                last.remove(&routed_session);
            }
        }
        result
    }

    /// Send text and return an editable message id when the owning channel
    /// supports it (`None` otherwise). Bypasses the send_text dedup window so the
    /// tracked message is always delivered and its id captured.
    pub async fn send_text_tracked(
        &self,
        session_id: &str,
        text: &str,
    ) -> anyhow::Result<Option<String>> {
        if let Some((channel, routed_session)) = self.routed_channel(session_id).await {
            let presented = crate::presentation::prepare_chat_message(text);
            channel.send_text_tracked(&routed_session, &presented).await
        } else {
            anyhow::bail!("No channel found for session {}", session_id)
        }
    }

    /// Edit a previously-sent message in place. Returns `Ok(false)` when no
    /// channel owns the session or the channel can't edit.
    pub async fn edit_text(
        &self,
        session_id: &str,
        message_id: &str,
        text: &str,
    ) -> anyhow::Result<bool> {
        if let Some((channel, routed_session)) = self.routed_channel(session_id).await {
            let presented = crate::presentation::prepare_chat_message(text);
            channel
                .edit_text(&routed_session, message_id, &presented)
                .await
        } else {
            Ok(false)
        }
    }

    /// Delete a previously-sent message. Returns `Ok(false)` when no channel
    /// owns the session or the channel does not support deletion.
    pub async fn delete_message(&self, session_id: &str, message_id: &str) -> anyhow::Result<bool> {
        if let Some((channel, routed_session)) = self.routed_channel(session_id).await {
            channel.delete_message(&routed_session, message_id).await
        } else {
            Ok(false)
        }
    }

    /// Send media to the channel that owns a specific session.
    /// Falls back to text caption for channels without media support.
    pub async fn send_media(&self, session_id: &str, media: &MediaMessage) -> anyhow::Result<()> {
        if let Some((channel, routed_session)) = self.routed_channel(session_id).await {
            if channel.capabilities().media {
                if !self.claim_media_delivery(&routed_session, media).await {
                    info!(
                        session_id = %routed_session,
                        "Suppressed duplicate document delivery (already delivered recently)"
                    );
                    return Ok(());
                }
                if let Err(e) = channel.send_media(&routed_session, media).await {
                    self.release_media_delivery(&routed_session, media).await;
                    return Err(e);
                }
                let kept = self.media_delivered(&channel.name(), &routed_session, media);
                self.record_media_delivery_note(&routed_session, media, kept)
                    .await;
                Ok(())
            } else {
                channel
                    .send_text(&routed_session, &format!("[File] {}", media.caption))
                    .await
            }
        } else {
            anyhow::bail!("No channel found for session {}", session_id)
        }
    }

    /// Send media to the channel that owns a session, requiring REAL media
    /// support. Unlike `send_media`, this never silently falls back to a text
    /// caption: if the owning channel cannot deliver documents/photos it returns
    /// an error so callers (e.g. the terminal deliverable notifier) can report an
    /// honest delivery failure instead of mistaking a text fallback for success.
    pub async fn send_media_strict(
        &self,
        session_id: &str,
        media: &MediaMessage,
    ) -> anyhow::Result<()> {
        let Some((channel, routed_session)) = self.routed_channel(session_id).await else {
            anyhow::bail!("No channel found for session {}", session_id);
        };
        if !channel.capabilities().media {
            anyhow::bail!(
                "Channel '{}' for session {} cannot deliver media documents",
                channel.name(),
                routed_session
            );
        }
        // Suppress a duplicate of a document already delivered to this session
        // within the dedupe window (e.g. the model's `send_file` racing the
        // notifier's deterministic delivery of the same file). Treat as success —
        // the file IS in the chat.
        if !self.claim_media_delivery(&routed_session, media).await {
            info!(
                session_id = %routed_session,
                "Suppressed duplicate document delivery (already delivered recently)"
            );
            return Ok(());
        }
        if let Err(e) = channel.send_media(&routed_session, media).await {
            self.release_media_delivery(&routed_session, media).await;
            return Err(e);
        }
        let kept = self.media_delivered(&channel.name(), &routed_session, media);
        self.record_media_delivery_note(&routed_session, media, kept)
            .await;
        Ok(())
    }

    /// Broadcast text to a list of session IDs (e.g., trigger notifications).
    /// Errors are logged but don't stop the broadcast.
    pub async fn broadcast_text(&self, session_ids: &[String], text: &str) {
        for session_id in session_ids {
            if let Some((channel, routed_session)) = self.routed_channel(session_id).await
                && let Err(e) = channel.send_text(&routed_session, text).await
            {
                warn!(
                    channel = channel.name(),
                    session_id, "Broadcast send failed: {}", e
                );
            }
        }
    }
}

#[async_trait::async_trait]
impl OutboundRouter for ChannelHub {
    async fn send_text(&self, session_id: &str, text: &str) -> anyhow::Result<()> {
        ChannelHub::send_text(self, session_id, text).await
    }

    async fn shows_runs(&self, session_id: &str) -> bool {
        self.routed_channel(session_id)
            .await
            .is_some_and(|(channel, _)| channel.shows_runs())
    }

    async fn send_text_tracked(
        &self,
        session_id: &str,
        text: &str,
    ) -> anyhow::Result<Option<String>> {
        ChannelHub::send_text_tracked(self, session_id, text).await
    }

    async fn edit_text(
        &self,
        session_id: &str,
        message_id: &str,
        text: &str,
    ) -> anyhow::Result<bool> {
        ChannelHub::edit_text(self, session_id, message_id, text).await
    }

    async fn send_media(&self, session_id: &str, media: &MediaMessage) -> anyhow::Result<()> {
        ChannelHub::send_media(self, session_id, media).await
    }

    async fn send_media_strict(
        &self,
        session_id: &str,
        media: &MediaMessage,
    ) -> anyhow::Result<()> {
        ChannelHub::send_media_strict(self, session_id, media).await
    }

    async fn delete_message(&self, session_id: &str, message_id: &str) -> anyhow::Result<bool> {
        ChannelHub::delete_message(self, session_id, message_id).await
    }

    async fn checklist_surface(&self, session_id: &str) -> Option<String> {
        ChannelHub::checklist_surface(self, session_id).await
    }

    async fn register_checklist_surface(&self, session_id: &str, message_id: &str) {
        ChannelHub::register_checklist_surface(self, session_id, message_id).await
    }

    async fn checklist_surface_after(
        &self,
        session_id: &str,
        after: Option<&str>,
    ) -> Option<String> {
        ChannelHub::checklist_surface_after(self, session_id, after).await
    }

    async fn request_inline_approval(
        &self,
        session_id: &str,
        description: &str,
        risk_level: RiskLevel,
        warnings: &[String],
        permission_mode: PermissionMode,
    ) -> anyhow::Result<ApprovalResponse> {
        ChannelHub::request_inline_approval(
            self,
            session_id,
            description,
            risk_level,
            warnings,
            permission_mode,
        )
        .await
    }

    async fn register_session_route(&self, child_session: &str, parent_session: &str) -> bool {
        if child_session.is_empty() || parent_session.is_empty() || child_session == parent_session
        {
            return false;
        }
        self.session_routes
            .write()
            .await
            .insert(child_session.to_string(), parent_session.to_string());
        true
    }

    async fn unregister_session_route(&self, child_session: &str, parent_session: &str) {
        ChannelHub::unregister_session_route(self, child_session, parent_session).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::sync::RwLock;

    use async_trait::async_trait;
    use tokio::sync::Mutex;

    use crate::hub::{ChannelCapabilities, HubChannel};
    use aidaemon_tools::command_risk::{PermissionMode, RiskLevel};
    use aidaemon_tools::semantics::{ApprovalResponse, MessageAttachment};

    /// A test channel with a configurable name, used to verify routing.
    struct NamedTestChannel {
        channel_name: String,
        messages: Mutex<Vec<(String, String)>>, // (session_id, text)
        approvals: Mutex<Vec<String>>,
    }

    impl NamedTestChannel {
        fn new(name: &str) -> Self {
            Self {
                channel_name: name.to_string(),
                messages: Mutex::new(Vec::new()),
                approvals: Mutex::new(Vec::new()),
            }
        }

        async fn captured_messages(&self) -> Vec<(String, String)> {
            self.messages.lock().await.clone()
        }

        async fn captured_approvals(&self) -> Vec<String> {
            self.approvals.lock().await.clone()
        }
    }

    #[async_trait]
    impl HubChannel for NamedTestChannel {
        fn name(&self) -> String {
            self.channel_name.clone()
        }

        fn capabilities(&self) -> ChannelCapabilities {
            ChannelCapabilities {
                markdown: true,
                inline_buttons: true,
                media: false,
                max_message_len: 4096,
            }
        }

        async fn send_text(&self, session_id: &str, text: &str) -> anyhow::Result<()> {
            self.messages
                .lock()
                .await
                .push((session_id.to_string(), text.to_string()));
            Ok(())
        }

        async fn send_media(&self, _session_id: &str, _media: &MediaMessage) -> anyhow::Result<()> {
            Ok(())
        }

        async fn request_approval(
            &self,
            session_id: &str,
            _command: &str,
            _risk_level: RiskLevel,
            _warnings: &[String],
            _permission_mode: PermissionMode,
            _one_time_only: bool,
        ) -> anyhow::Result<ApprovalResponse> {
            self.approvals.lock().await.push(session_id.to_string());
            Ok(ApprovalResponse::AllowOnce)
        }
    }

    fn empty_session_map() -> SessionMap {
        Arc::new(RwLock::new(HashMap::new()))
    }

    /// A media-capable channel that counts how many documents it actually sent,
    /// so tests can prove de-duplication suppressed a redundant delivery.
    struct CountingMediaChannel {
        sent_docs: Mutex<Vec<String>>, // file paths
    }

    struct FlakyTextChannel {
        calls: AtomicUsize,
    }

    #[async_trait]
    impl HubChannel for FlakyTextChannel {
        fn name(&self) -> String {
            "flaky".to_string()
        }

        fn capabilities(&self) -> ChannelCapabilities {
            ChannelCapabilities {
                markdown: true,
                inline_buttons: false,
                media: false,
                max_message_len: 4096,
            }
        }

        async fn send_text(&self, _session_id: &str, _text: &str) -> anyhow::Result<()> {
            if self.calls.fetch_add(1, Ordering::SeqCst) == 0 {
                anyhow::bail!("synthetic first-send failure");
            }
            Ok(())
        }

        async fn send_media(&self, _session_id: &str, _media: &MediaMessage) -> anyhow::Result<()> {
            Ok(())
        }

        async fn request_approval(
            &self,
            _session_id: &str,
            _command: &str,
            _risk_level: RiskLevel,
            _warnings: &[String],
            _permission_mode: PermissionMode,
            _one_time_only: bool,
        ) -> anyhow::Result<ApprovalResponse> {
            Ok(ApprovalResponse::AllowOnce)
        }
    }

    impl CountingMediaChannel {
        fn new() -> Self {
            Self {
                sent_docs: Mutex::new(Vec::new()),
            }
        }
        async fn doc_count(&self) -> usize {
            self.sent_docs.lock().await.len()
        }
    }

    #[async_trait]
    impl HubChannel for CountingMediaChannel {
        fn name(&self) -> String {
            "counting_media".to_string()
        }
        fn capabilities(&self) -> ChannelCapabilities {
            ChannelCapabilities {
                markdown: true,
                inline_buttons: false,
                media: true,
                max_message_len: 4096,
            }
        }
        async fn send_text(&self, _session_id: &str, _text: &str) -> anyhow::Result<()> {
            Ok(())
        }
        async fn send_media(&self, _session_id: &str, media: &MediaMessage) -> anyhow::Result<()> {
            if let crate::hub::MediaKind::Document { file_path, .. } = &media.kind {
                self.sent_docs.lock().await.push(file_path.clone());
            }
            Ok(())
        }
        async fn request_approval(
            &self,
            _session_id: &str,
            _command: &str,
            _risk_level: RiskLevel,
            _warnings: &[String],
            _permission_mode: PermissionMode,
            _one_time_only: bool,
        ) -> anyhow::Result<ApprovalResponse> {
            Ok(ApprovalResponse::AllowOnce)
        }
    }

    fn doc_msg(session_id: &str, file_path: &str, filename: &str) -> MediaMessage {
        MediaMessage {
            session_id: session_id.to_string(),
            caption: filename.to_string(),
            kind: crate::hub::MediaKind::Document {
                file_path: file_path.to_string(),
                filename: filename.to_string(),
            },
            result_tx: None,
        }
    }

    #[tokio::test]
    async fn send_media_strict_dedupes_identical_document_within_window() {
        let channel = Arc::new(CountingMediaChannel::new());
        let session_map = empty_session_map();
        session_map
            .write()
            .await
            .insert("s1".to_string(), "counting_media".to_string());
        let hub = ChannelHub::new(vec![channel.clone() as Arc<dyn HubChannel>], session_map);

        // Same file delivered twice (e.g. notifier then model send_file) → one send.
        hub.send_media_strict("s1", &doc_msg("s1", "/inbox/r.txt", "r.txt"))
            .await
            .unwrap();
        hub.send_media_strict("s1", &doc_msg("s1", "/inbox/r.txt", "r.txt"))
            .await
            .unwrap();
        assert_eq!(
            channel.doc_count().await,
            1,
            "identical document must be delivered only once within the dedupe window"
        );

        // A genuinely different file is NOT suppressed.
        hub.send_media_strict("s1", &doc_msg("s1", "/inbox/other.txt", "other.txt"))
            .await
            .unwrap();
        assert_eq!(
            channel.doc_count().await,
            2,
            "a different document must still be delivered"
        );
    }

    /// What the transcript was given.
    #[derive(Default)]
    struct RecordedNotes(Mutex<Vec<(String, String, Vec<MessageAttachment>)>>);

    #[async_trait]
    impl AssistantNoteSink for RecordedNotes {
        async fn record_assistant_note(&self, _: &str, note: &str) -> anyhow::Result<()> {
            self.0
                .lock()
                .await
                .push((note.to_string(), String::new(), Vec::new()));
            Ok(())
        }
        async fn record_delivered_files(
            &self,
            _: &str,
            note: &str,
            caption: &str,
            files: Vec<MessageAttachment>,
        ) -> anyhow::Result<()> {
            self.0
                .lock()
                .await
                .push((note.to_string(), caption.to_string(), files));
            Ok(())
        }
    }

    /// Keeps every picture at one synthetic path.
    struct KeepingTap;

    impl crate::hub::MediaTap for KeepingTap {
        fn delivered(&self, _: &str, _: &str, _: &MediaMessage) -> Option<MessageAttachment> {
            Some(MessageAttachment {
                local_path: "/synthetic/kept/picture.png".to_string(),
                filename: "picture.png".to_string(),
                mime_type: "image/png".to_string(),
                size_bytes: 3,
                ..Default::default()
            })
        }
    }

    /// A picture the agent sends stays in the transcript (the copy the apps
    /// keep, with its caption), so a reload shows it again.
    #[tokio::test]
    async fn a_sent_picture_is_recorded_with_its_kept_copy() {
        let channel = Arc::new(CountingMediaChannel::new());
        let session_map = empty_session_map();
        session_map
            .write()
            .await
            .insert("s1".to_string(), "counting_media".to_string());
        let notes = Arc::new(RecordedNotes::default());
        let hub = ChannelHub::new(vec![channel as Arc<dyn HubChannel>], session_map)
            .with_delivery_note_sink(notes.clone());
        hub.set_media_tap(Arc::new(KeepingTap));
        hub.send_media_strict(
            "s1",
            &MediaMessage {
                session_id: "s1".to_string(),
                caption: "The flower site".to_string(),
                kind: crate::hub::MediaKind::Photo {
                    data: b"png".to_vec(),
                },
                result_tx: None,
            },
        )
        .await
        .unwrap();
        let recorded = notes.0.lock().await;
        assert_eq!(recorded.len(), 1);
        let (note, caption, files) = &recorded[0];
        assert!(note.contains("/synthetic/kept/picture.png"));
        assert_eq!(caption, "The flower site");
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].filename, "picture.png");
    }

    /// A screenshot the browser already put in the chat is not sent again
    /// when a copy of it goes out with `send_file`; another image is.
    #[tokio::test]
    async fn a_copy_of_an_image_already_in_the_chat_is_not_sent_again() {
        let dir = tempfile::tempdir().unwrap();
        let png = b"synthetic-png-bytes".to_vec();
        let copy = dir.path().join("homepage.png");
        std::fs::write(&copy, &png).unwrap();
        let other = dir.path().join("other.png");
        std::fs::write(&other, b"another image").unwrap();

        let channel = Arc::new(CountingMediaChannel::new());
        let session_map = empty_session_map();
        session_map
            .write()
            .await
            .insert("s1".to_string(), "counting_media".to_string());
        let hub = ChannelHub::new(vec![channel.clone() as Arc<dyn HubChannel>], session_map);
        let photo = MediaMessage {
            session_id: "s1".to_string(),
            caption: "Screenshot of demo.test".to_string(),
            kind: crate::hub::MediaKind::Photo { data: png },
            result_tx: None,
        };
        assert!(hub.claim_media_delivery("s1", &photo).await);
        hub.send_media_strict(
            "s1",
            &doc_msg("s1", &copy.display().to_string(), "homepage.png"),
        )
        .await
        .unwrap();
        assert_eq!(
            channel.doc_count().await,
            0,
            "the copy is already in the chat"
        );
        hub.send_media_strict(
            "s1",
            &doc_msg("s1", &other.display().to_string(), "other.png"),
        )
        .await
        .unwrap();
        assert_eq!(channel.doc_count().await, 1, "another image is sent");
    }

    fn session_map_with(entries: Vec<(&str, &str)>) -> SessionMap {
        let mut map = HashMap::new();
        for (session, channel) in entries {
            map.insert(session.to_string(), channel.to_string());
        }
        Arc::new(RwLock::new(map))
    }

    #[tokio::test]
    async fn test_channel_for_session_known() {
        let ch_telegram: Arc<dyn HubChannel> = Arc::new(NamedTestChannel::new("telegram"));
        let ch_slack: Arc<dyn HubChannel> = Arc::new(NamedTestChannel::new("slack"));

        let session_map = session_map_with(vec![("sess_1", "slack")]);
        let hub = ChannelHub::new(vec![ch_telegram, ch_slack], session_map);

        let found = hub.channel_for_session("sess_1").await;
        assert!(found.is_some());
        assert_eq!(found.unwrap().name(), "slack");
    }

    #[tokio::test]
    async fn test_channel_for_session_unknown_returns_none() {
        let ch_telegram: Arc<dyn HubChannel> = Arc::new(NamedTestChannel::new("telegram"));
        let ch_slack: Arc<dyn HubChannel> = Arc::new(NamedTestChannel::new("slack"));

        let session_map = empty_session_map();
        let hub = ChannelHub::new(vec![ch_telegram, ch_slack], session_map);

        // Unknown session should return None to prevent cross-channel leaks
        let found = hub.channel_for_session("unknown_session").await;
        assert!(found.is_none());
    }

    /// Records the session each tapped card is shown for.
    #[derive(Default)]
    struct RecordingTap {
        opened: std::sync::Mutex<Vec<String>>,
    }

    impl ApprovalTap for RecordingTap {
        fn opened(&self, approval: &TappedApproval<'_>) -> (String, super::super::TapAnswer) {
            let mut opened = self.opened.lock().unwrap();
            opened.push(approval.session_id.to_string());
            // Never answered from the app: the bot's answer settles it.
            let (_, answered) = tokio::sync::oneshot::channel();
            (format!("tap-{}", opened.len()), answered)
        }
        fn closed(&self, _id: &str, _how: TapClosed) {}
    }

    /// A card a test bot was asked: its chat and its notes.
    type AskedCard = (String, Vec<String>);

    /// A bot with private chats for its owner: it answers a card at once
    /// (`answer`), or never, and records each card it was asked and the
    /// closing line of each card closed unanswered.
    struct ReachChannel {
        channel_name: String,
        chats: Vec<String>,
        sees_all: bool,
        answer: Option<ApprovalResponse>,
        asked: Arc<std::sync::Mutex<Vec<AskedCard>>>,
        closed: Arc<std::sync::Mutex<Vec<Option<String>>>>,
    }

    impl ReachChannel {
        fn new(name: &str, chats: &[&str], answer: Option<ApprovalResponse>) -> Arc<Self> {
            Arc::new(Self {
                channel_name: name.to_string(),
                chats: chats.iter().map(ToString::to_string).collect(),
                sees_all: false,
                answer,
                asked: Arc::default(),
                closed: Arc::default(),
            })
        }

        /// The apps: they see every card, and never answer in these tests.
        fn apps() -> Arc<Self> {
            Arc::new(Self {
                channel_name: "app".to_string(),
                chats: Vec::new(),
                sees_all: true,
                answer: None,
                asked: Arc::default(),
                closed: Arc::default(),
            })
        }

        fn asked_sessions(&self) -> Vec<String> {
            let asked = self.asked.lock().unwrap();
            asked.iter().map(|(session, _)| session.clone()).collect()
        }
    }

    /// Records a card's closing line when it is dropped unanswered.
    struct CloseWatch(Arc<std::sync::Mutex<Vec<Option<String>>>>);

    impl Drop for CloseWatch {
        fn drop(&mut self) {
            let note = crate::prompts::ANSWERED_ELSEWHERE
                .try_with(|note| note.lock().unwrap().clone())
                .ok()
                .flatten();
            self.0.lock().unwrap().push(note);
        }
    }

    #[async_trait]
    impl HubChannel for ReachChannel {
        fn name(&self) -> String {
            self.channel_name.clone()
        }

        fn capabilities(&self) -> ChannelCapabilities {
            ChannelCapabilities {
                markdown: true,
                inline_buttons: true,
                media: false,
                max_message_len: 4096,
            }
        }

        async fn owner_chats(&self) -> Vec<String> {
            self.chats.clone()
        }

        fn sees_every_card(&self) -> bool {
            self.sees_all
        }

        async fn send_text(&self, _session_id: &str, _text: &str) -> anyhow::Result<()> {
            Ok(())
        }

        async fn send_media(&self, _session_id: &str, _media: &MediaMessage) -> anyhow::Result<()> {
            Ok(())
        }

        async fn request_approval(
            &self,
            _session_id: &str,
            _command: &str,
            _risk_level: RiskLevel,
            _warnings: &[String],
            _permission_mode: PermissionMode,
            _one_time_only: bool,
        ) -> anyhow::Result<ApprovalResponse> {
            unreachable!("cards are asked with request_approval_ask")
        }

        async fn request_approval_ask(
            &self,
            session_id: &str,
            ask: &crate::approval_render::ApprovalAsk<'_>,
        ) -> anyhow::Result<ApprovalResponse> {
            let mut notes = ask.warnings.to_vec();
            notes.extend(crate::prompts::asked_in_line());
            self.asked
                .lock()
                .unwrap()
                .push((session_id.to_string(), notes));
            match self.answer.clone() {
                Some(answer) => Ok(answer),
                None => {
                    let _watch = CloseWatch(self.closed.clone());
                    std::future::pending().await
                }
            }
        }

        async fn request_goal_confirmation(
            &self,
            _session_id: &str,
            _goal_description: &str,
            _details: &[String],
            _style: aidaemon_tools::semantics::GoalConfirmationStyle,
        ) -> anyhow::Result<bool> {
            std::future::pending().await
        }
    }

    const REACH_AFTER: std::time::Duration = std::time::Duration::from_millis(30);

    fn reach_hub(channels: Vec<Arc<ReachChannel>>, origin: (&str, &str)) -> Arc<ChannelHub> {
        let channels = channels
            .into_iter()
            .map(|channel| channel as Arc<dyn HubChannel>)
            .collect();
        Arc::new(
            ChannelHub::new(channels, session_map_with(vec![origin])).with_owner_reach(REACH_AFTER),
        )
    }

    async fn ask_card(
        hub: &Arc<ChannelHub>,
        session_id: &str,
        kind: ApprovalKind,
    ) -> tokio::sync::oneshot::Receiver<ApprovalResponse> {
        let (response_tx, response_rx) = tokio::sync::oneshot::channel();
        let hub = hub.clone();
        let request = ApprovalRequest {
            expires_at_ms: None,
            card: None,
            command: "rm -rf build/".to_string(),
            session_id: session_id.to_string(),
            risk_level: RiskLevel::High,
            warnings: vec!["Deletes files".to_string()],
            permission_mode: PermissionMode::Default,
            response_tx,
            kind,
        };
        tokio::spawn(async move { hub.settle_approval(request).await });
        response_rx
    }

    /// Waits (briefly) until `ready` holds.
    async fn eventually(ready: impl Fn() -> bool) -> bool {
        for _ in 0..200 {
            if ready() {
                return true;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        ready()
    }

    #[tokio::test]
    async fn an_unanswered_card_reaches_the_owners_chats_and_the_first_answer_closes_the_rest() {
        let app = ReachChannel::new("app", &[], None);
        let telegram = ReachChannel::new(
            "telegram",
            &["telegram-owner"],
            Some(ApprovalResponse::AllowOnce),
        );
        let slack = ReachChannel::new("slack", &["slack:U-owner"], None);
        let hub = reach_hub(
            vec![app.clone(), telegram.clone(), slack.clone()],
            ("app-conversation", "app"),
        );

        let answer = ask_card(&hub, "app-conversation", ApprovalKind::Command).await;
        assert!(matches!(answer.await.unwrap(), ApprovalResponse::AllowOnce));

        assert_eq!(telegram.asked_sessions(), vec!["telegram-owner"]);
        assert_eq!(slack.asked_sessions(), vec!["slack:U-owner"]);
        let notes = telegram.asked.lock().unwrap()[0].1.clone();
        assert_eq!(
            notes,
            vec![
                "Deletes files".to_string(),
                "↪ Asked in the app. Answering here answers it there too.".to_string()
            ],
            "the copy keeps the card's notes and opens naming where it was asked"
        );
        assert!(
            eventually(|| !slack.closed.lock().unwrap().is_empty()).await,
            "the card still open in Slack is closed"
        );
        let slack_note = slack.closed.lock().unwrap()[0].clone().unwrap_or_default();
        assert!(
            slack_note.ends_with(", in Telegram."),
            "Slack's copy says where it was answered: {slack_note}"
        );
        assert!(
            eventually(|| !app.closed.lock().unwrap().is_empty()).await,
            "the card where it was asked is closed too"
        );
    }

    /// Only a phone's key allows an unlock: a chat may say no, and its Allow
    /// counts for nothing.
    #[tokio::test]
    async fn a_chat_can_only_deny_an_unlock() {
        for (says, denied) in [
            (ApprovalResponse::Deny, true),
            (ApprovalResponse::AllowOnce, false),
        ] {
            let telegram = ReachChannel::new("telegram", &["telegram-owner"], Some(says));
            let hub = reach_hub(vec![telegram.clone()], ("telegram-owner", "telegram"));
            let (response_tx, answer) = tokio::sync::oneshot::channel();
            let action = aidaemon_core::CardAction::Unlock {
                message: "synthetic".into(),
                expires_at_ms: u64::MAX,
            };
            hub.settle_approval(ApprovalRequest {
                expires_at_ms: None,
                card: Some(Box::new(aidaemon_core::ApprovalCard::new(action))),
                command: "unlock".to_string(),
                session_id: "telegram-owner".to_string(),
                risk_level: RiskLevel::High,
                warnings: Vec::new(),
                permission_mode: PermissionMode::Default,
                response_tx,
                kind: ApprovalKind::Command,
            })
            .await;
            assert_eq!(telegram.asked_sessions(), vec!["telegram-owner"]);
            assert_eq!(matches!(answer.await, Ok(ApprovalResponse::Deny)), denied);
        }
    }

    #[tokio::test]
    async fn a_card_answered_where_it_was_asked_goes_nowhere_else() {
        let telegram = ReachChannel::new(
            "telegram",
            &["telegram-owner"],
            Some(ApprovalResponse::Deny),
        );
        let slack = ReachChannel::new("slack", &["slack:U-owner"], None);
        let hub = reach_hub(
            vec![telegram.clone(), slack.clone()],
            ("telegram-group", "telegram"),
        );

        let answer = ask_card(&hub, "telegram-group", ApprovalKind::Command).await;
        assert!(matches!(answer.await.unwrap(), ApprovalResponse::Deny));
        assert_eq!(
            telegram.asked.lock().unwrap()[0].1,
            vec!["Deletes files".to_string()],
            "the card where it was asked names no other place"
        );
        tokio::time::sleep(REACH_AFTER * 3).await;
        assert_eq!(telegram.asked_sessions(), vec!["telegram-group"]);
        assert!(slack.asked_sessions().is_empty());
    }

    #[tokio::test]
    async fn one_bot_per_platform_reaches_and_never_back_into_the_owners_chat_it_came_from() {
        // Asked in the owner's own chat on one Telegram bot: no other
        // Telegram bot repeats it; Slack's first bot does, its second not.
        let telegram_a = ReachChannel::new("telegram:a", &["a:owner"], None);
        let telegram_b = ReachChannel::new("telegram:b", &["b:owner"], None);
        let slack_a = ReachChannel::new(
            "slack",
            &["slack:U-owner"],
            Some(ApprovalResponse::AllowOnce),
        );
        let slack_b = ReachChannel::new("slack:b", &["b:slack:U-owner"], None);
        let hub = reach_hub(
            vec![
                telegram_a.clone(),
                telegram_b.clone(),
                slack_a.clone(),
                slack_b.clone(),
            ],
            ("a:owner", "telegram:a"),
        );

        let answer = ask_card(&hub, "a:owner", ApprovalKind::CommandOnce).await;
        assert!(matches!(answer.await.unwrap(), ApprovalResponse::AllowOnce));
        assert_eq!(telegram_a.asked_sessions(), vec!["a:owner"]);
        assert!(telegram_b.asked_sessions().is_empty());
        assert_eq!(slack_a.asked_sessions(), vec!["slack:U-owner"]);
        assert!(slack_b.asked_sessions().is_empty());
    }

    /// What each closed copy of a question learned: its closing line, and
    /// the choice given elsewhere with who gave it.
    type ClosedCopies = Arc<std::sync::Mutex<Vec<(Option<String>, Option<(String, String)>)>>>;

    /// A channel showing questions (elicitations): it answers `answer` at
    /// once, or holds the question; it records each question asked (chat,
    /// id, its "asked in" line) and what each held one learned when closed.
    struct QuestionChannel {
        channel_name: String,
        chats: Vec<String>,
        sees_all: bool,
        answer: Option<String>,
        asked: std::sync::Mutex<Vec<(String, String, Option<String>)>>,
        closed: ClosedCopies,
    }

    impl QuestionChannel {
        fn new(name: &str, chats: &[&str], sees_all: bool, answer: Option<&str>) -> Arc<Self> {
            Arc::new(Self {
                channel_name: name.to_string(),
                chats: chats.iter().map(ToString::to_string).collect(),
                sees_all,
                answer: answer.map(ToString::to_string),
                asked: Default::default(),
                closed: Arc::default(),
            })
        }
    }

    struct QuestionWatch(ClosedCopies);

    impl Drop for QuestionWatch {
        fn drop(&mut self) {
            let note = crate::prompts::ANSWERED_ELSEWHERE
                .try_with(|note| note.lock().unwrap().clone())
                .ok()
                .flatten();
            let chosen = crate::prompts::question_answered_elsewhere();
            self.0.lock().unwrap().push((note, chosen));
        }
    }

    #[async_trait]
    impl HubChannel for QuestionChannel {
        fn name(&self) -> String {
            self.channel_name.clone()
        }
        fn capabilities(&self) -> ChannelCapabilities {
            ChannelCapabilities {
                markdown: true,
                inline_buttons: true,
                media: false,
                max_message_len: 4096,
            }
        }
        fn sees_every_card(&self) -> bool {
            self.sees_all
        }
        async fn owner_chats(&self) -> Vec<String> {
            self.chats.clone()
        }
        async fn send_text(&self, _: &str, _: &str) -> anyhow::Result<()> {
            Ok(())
        }
        async fn send_media(&self, _: &str, _: &MediaMessage) -> anyhow::Result<()> {
            Ok(())
        }
        async fn request_approval(
            &self,
            _: &str,
            _: &str,
            _: RiskLevel,
            _: &[String],
            _: PermissionMode,
            _: bool,
        ) -> anyhow::Result<ApprovalResponse> {
            std::future::pending().await
        }
        async fn request_elicitation(&self, req: ElicitationRequest) -> anyhow::Result<()> {
            self.asked.lock().unwrap().push((
                req.session_id.clone(),
                req.request_id.clone(),
                crate::prompts::asked_in_line(),
            ));
            match self.answer.clone() {
                Some(choice) => {
                    let _ = req.response_tx.send(Some(choice));
                    Ok(())
                }
                None => {
                    let _watch = QuestionWatch(self.closed.clone());
                    let _held = req.response_tx;
                    std::future::pending().await
                }
            }
        }
    }

    fn question(
        session: &str,
    ) -> (
        ElicitationRequest,
        tokio::sync::oneshot::Receiver<Option<String>>,
    ) {
        let (tx, rx) = tokio::sync::oneshot::channel();
        let req = ElicitationRequest::new(
            "q-1",
            session,
            "synthetic-mail",
            "trash_message",
            "Trash this message?",
            "From Alice Rivera",
            vec![
                crate::hub::ElicitationChoiceItem::new("ALLOW_ONCE", "Allow once"),
                crate::hub::ElicitationChoiceItem::new("DENY_ONCE", "Deny"),
            ],
            None,
            tx,
        );
        (req, rx)
    }

    #[tokio::test]
    async fn a_question_reaches_the_apps_at_once_and_the_owners_chats_when_it_waits() {
        let telegram = QuestionChannel::new("telegram", &["telegram-owner"], false, None);
        let app = QuestionChannel::new("app", &[], true, None);
        let slack = QuestionChannel::new("slack", &["slack:U-owner"], false, Some("ALLOW_ONCE"));
        let channels = vec![
            telegram.clone() as Arc<dyn HubChannel>,
            app.clone() as Arc<dyn HubChannel>,
            slack.clone() as Arc<dyn HubChannel>,
        ];
        let hub = Arc::new(
            ChannelHub::new(
                channels,
                session_map_with(vec![("telegram-group", "telegram")]),
            )
            .with_owner_reach(REACH_AFTER),
        );
        let (req, answer) = question("telegram-group");
        let asking = tokio::spawn({
            let hub = hub.clone();
            async move { hub.request_elicitation(req).await }
        });
        assert_eq!(answer.await.unwrap().as_deref(), Some("ALLOW_ONCE"));
        asking.await.unwrap().unwrap();

        let in_the_app_too = Some("↪ Asked in Telegram. Answering here answers it there too.");
        // Asked in a group: the owner's own chat on that bot gets a copy.
        assert_eq!(
            *telegram.asked.lock().unwrap(),
            vec![
                ("telegram-group".to_string(), "q-1".to_string(), None),
                (
                    "telegram-owner".to_string(),
                    "q-1~0".to_string(),
                    in_the_app_too.map(ToString::to_string)
                ),
            ],
            "a copy on the same bot has an id of its own"
        );
        assert_eq!(
            *app.asked.lock().unwrap(),
            vec![("telegram-group".to_string(), "q-1".to_string(), None)],
            "the apps show it in the chat's conversation from the start"
        );
        let slack_asked = slack.asked.lock().unwrap().clone();
        assert_eq!(slack_asked[0].0, "slack:U-owner");
        assert_eq!(slack_asked[0].2.as_deref(), in_the_app_too);
        for (who, closed, copies) in [("telegram", &telegram.closed, 2), ("app", &app.closed, 1)] {
            assert!(
                eventually(|| closed.lock().unwrap().len() == copies).await,
                "{who}'s copies are closed"
            );
            for (note, chosen) in closed.lock().unwrap().iter() {
                assert_eq!(note.as_deref(), Some("✅ Allow once, in Slack."), "{who}");
                assert_eq!(
                    chosen.clone(),
                    Some(("ALLOW_ONCE".to_string(), "slack".to_string())),
                    "{who}"
                );
            }
        }
    }

    #[tokio::test]
    async fn a_question_answered_where_it_was_asked_goes_nowhere_else() {
        let telegram =
            QuestionChannel::new("telegram", &["telegram-owner"], false, Some("DENY_ONCE"));
        let slack = QuestionChannel::new("slack", &["slack:U-owner"], false, None);
        let hub = Arc::new(
            ChannelHub::new(
                vec![
                    telegram.clone() as Arc<dyn HubChannel>,
                    slack.clone() as Arc<dyn HubChannel>,
                ],
                session_map_with(vec![("telegram-group", "telegram")]),
            )
            .with_owner_reach(REACH_AFTER),
        );
        let (req, answer) = question("telegram-group");
        hub.request_elicitation(req).await.unwrap();
        assert_eq!(answer.await.unwrap().as_deref(), Some("DENY_ONCE"));
        tokio::time::sleep(REACH_AFTER * 3).await;
        assert!(slack.asked.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn a_question_nobody_can_show_ends_unanswered() {
        // The default `request_elicitation` answers `None` at once.
        let telegram = Arc::new(NamedTestChannel::new("telegram"));
        let hub = Arc::new(ChannelHub::new(
            vec![telegram as Arc<dyn HubChannel>],
            session_map_with(vec![("telegram-group", "telegram")]),
        ));
        let (req, answer) = question("telegram-group");
        hub.request_elicitation(req).await.unwrap();
        assert_eq!(answer.await.unwrap(), None);
    }

    /// An approval tap reporting whether an app is connected.
    struct PresenceTap(std::sync::atomic::AtomicBool);

    impl ApprovalTap for PresenceTap {
        fn opened(&self, _: &TappedApproval<'_>) -> (String, super::super::TapAnswer) {
            let (_, answered) = tokio::sync::oneshot::channel();
            ("tap-1".to_string(), answered)
        }
        fn closed(&self, _: &str, _: TapClosed) {}
        fn watched(&self) -> bool {
            self.0.load(std::sync::atomic::Ordering::Relaxed)
        }
    }

    #[tokio::test]
    async fn a_card_asked_in_the_apps_with_no_app_connected_reaches_the_chats_at_once() {
        let apps = ReachChannel::apps();
        let telegram = ReachChannel::new(
            "telegram",
            &["telegram-owner"],
            Some(ApprovalResponse::AllowOnce),
        );
        let hub = Arc::new(
            ChannelHub::new(
                vec![
                    apps as Arc<dyn HubChannel>,
                    telegram.clone() as Arc<dyn HubChannel>,
                ],
                session_map_with(vec![("app-conversation", "app")]),
            )
            // Long enough that only skipping it passes in time.
            .with_owner_reach(std::time::Duration::from_secs(600)),
        );
        let tap = Arc::new(PresenceTap(false.into()));
        hub.set_approval_tap(tap.clone());
        let answer = ask_card(&hub, "app-conversation", ApprovalKind::Command).await;
        let answer = tokio::time::timeout(std::time::Duration::from_secs(5), answer)
            .await
            .expect("nobody watching: the chats are asked at once");
        assert!(matches!(answer.unwrap(), ApprovalResponse::AllowOnce));
        assert_eq!(telegram.asked_sessions(), vec!["telegram-owner"]);
    }

    #[tokio::test]
    async fn a_card_asked_in_the_apps_waits_while_an_app_is_connected() {
        let apps = ReachChannel::apps();
        let telegram = ReachChannel::new(
            "telegram",
            &["telegram-owner"],
            Some(ApprovalResponse::AllowOnce),
        );
        let hub = Arc::new(
            ChannelHub::new(
                vec![
                    apps as Arc<dyn HubChannel>,
                    telegram.clone() as Arc<dyn HubChannel>,
                ],
                session_map_with(vec![("app-conversation", "app")]),
            )
            .with_owner_reach(std::time::Duration::from_secs(600)),
        );
        let tap = Arc::new(PresenceTap(true.into()));
        hub.set_approval_tap(tap.clone());
        let answer = ask_card(&hub, "app-conversation", ApprovalKind::Command).await;
        tokio::time::sleep(std::time::Duration::from_millis(1_500)).await;
        assert!(telegram.asked_sessions().is_empty(), "an app is connected");
        // The app goes away: the wait ends within a second.
        tap.0.store(false, std::sync::atomic::Ordering::Relaxed);
        let answer = tokio::time::timeout(std::time::Duration::from_secs(5), answer)
            .await
            .expect("the chats are asked once no app is connected");
        assert!(matches!(answer.unwrap(), ApprovalResponse::AllowOnce));
    }

    #[tokio::test]
    async fn a_goal_confirmation_stays_where_it_was_asked() {
        let telegram = ReachChannel::new("telegram", &["telegram-owner"], None);
        let slack = ReachChannel::new(
            "slack",
            &["slack:U-owner"],
            Some(ApprovalResponse::AllowOnce),
        );
        let hub = reach_hub(
            vec![telegram.clone(), slack.clone()],
            ("telegram-owner", "telegram"),
        );

        let answer = ask_card(&hub, "telegram-owner", ApprovalKind::GoalConfirmation).await;
        tokio::time::sleep(REACH_AFTER * 3).await;
        assert!(slack.asked_sessions().is_empty());
        drop(answer);
    }

    #[tokio::test]
    async fn the_apps_see_a_helpers_card_in_its_parent_chat_and_budget_asks_too() {
        let channel = Arc::new(NamedTestChannel::new("telegram"));
        let session_map = session_map_with(vec![("parent-session", "telegram")]);
        let hub = Arc::new(ChannelHub::new(
            vec![channel.clone() as Arc<dyn HubChannel>],
            session_map,
        ));
        let tap = Arc::new(RecordingTap::default());
        hub.set_approval_tap(tap.clone());
        let _route = hub
            .register_session_route("specialist:code:child", "parent-session")
            .await
            .expect("route guard");

        let (approval_tx, approval_rx) = mpsc::channel(1);
        let listener = tokio::spawn(hub.clone().approval_listener(approval_rx));
        let (response_tx, response_rx) = tokio::sync::oneshot::channel();
        approval_tx
            .send(ApprovalRequest {
                expires_at_ms: None,
                card: None,
                command: "git status".to_string(),
                session_id: "specialist:code:child".to_string(),
                risk_level: RiskLevel::Medium,
                warnings: Vec::new(),
                permission_mode: PermissionMode::Default,
                response_tx,
                kind: Default::default(),
            })
            .await
            .unwrap();
        response_rx.await.unwrap();

        hub.request_inline_approval(
            "specialist:code:child",
            "Extend the budget",
            RiskLevel::High,
            &[],
            PermissionMode::Cautious,
        )
        .await
        .unwrap();

        drop(approval_tx);
        listener.await.unwrap();
        assert_eq!(
            *tap.opened.lock().unwrap(),
            vec!["parent-session".to_string(), "parent-session".to_string()],
            "the apps place both cards in the chat the bot shows them in"
        );
    }

    #[tokio::test]
    async fn child_approval_is_delivered_through_parent_session() {
        let channel = Arc::new(NamedTestChannel::new("telegram"));
        let session_map = session_map_with(vec![("parent-session", "telegram")]);
        let hub = Arc::new(ChannelHub::new(
            vec![channel.clone() as Arc<dyn HubChannel>],
            session_map,
        ));
        let route_guard = hub
            .register_session_route("specialist:browser:child", "parent-session")
            .await
            .expect("route guard");

        hub.send_text("specialist:browser:child", "child result")
            .await
            .unwrap();
        assert_eq!(
            channel.captured_messages().await,
            vec![("parent-session".to_string(), "child result".to_string())],
            "all child output must use the externally addressable parent session"
        );

        let (approval_tx, approval_rx) = mpsc::channel(1);
        let listener = tokio::spawn(hub.clone().approval_listener(approval_rx));
        let (response_tx, response_rx) = tokio::sync::oneshot::channel();
        approval_tx
            .send(ApprovalRequest {
                expires_at_ms: None,
                card: None,
                command: "Navigate to public site".to_string(),
                session_id: "specialist:browser:child".to_string(),
                risk_level: RiskLevel::Medium,
                warnings: Vec::new(),
                permission_mode: PermissionMode::Default,
                response_tx,
                kind: Default::default(),
            })
            .await
            .unwrap();

        assert!(matches!(
            response_rx.await.unwrap(),
            ApprovalResponse::AllowOnce
        ));
        drop(route_guard);
        tokio::task::yield_now().await;
        let (unrouted_tx, unrouted_rx) = tokio::sync::oneshot::channel();
        approval_tx
            .send(ApprovalRequest {
                expires_at_ms: None,
                card: None,
                command: "Navigate to public site".to_string(),
                session_id: "specialist:browser:child".to_string(),
                risk_level: RiskLevel::Medium,
                warnings: Vec::new(),
                permission_mode: PermissionMode::Default,
                response_tx: unrouted_tx,
                kind: Default::default(),
            })
            .await
            .unwrap();
        assert!(
            unrouted_rx.await.is_err(),
            "missing runtime route must close the request as unavailable, not fabricate Deny"
        );
        drop(approval_tx);
        listener.await.unwrap();
        assert_eq!(channel.captured_approvals().await, vec!["parent-session"]);
    }

    #[tokio::test]
    async fn failed_text_send_releases_dedupe_claim_for_retry() {
        let channel = Arc::new(FlakyTextChannel {
            calls: AtomicUsize::new(0),
        });
        let session_map = session_map_with(vec![("session", "flaky")]);
        let hub = ChannelHub::new(vec![channel.clone() as Arc<dyn HubChannel>], session_map);

        assert!(hub.send_text("session", "important result").await.is_err());
        hub.send_text("session", "important result")
            .await
            .expect("retry must reach the channel");
        assert_eq!(channel.calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn stale_route_guard_cannot_remove_newer_route() {
        let channel = Arc::new(NamedTestChannel::new("telegram"));
        let session_map =
            session_map_with(vec![("parent-one", "telegram"), ("parent-two", "telegram")]);
        let hub = Arc::new(ChannelHub::new(
            vec![channel.clone() as Arc<dyn HubChannel>],
            session_map,
        ));
        let old_guard = hub
            .register_session_route("child", "parent-one")
            .await
            .unwrap();
        let new_guard = hub
            .register_session_route("child", "parent-two")
            .await
            .unwrap();

        drop(old_guard);
        hub.send_text("child", "still routed")
            .await
            .expect("new route must survive old cleanup");
        assert_eq!(
            channel.captured_messages().await,
            vec![("parent-two".to_string(), "still routed".to_string())]
        );
        drop(new_guard);
    }

    #[tokio::test]
    async fn aborting_child_future_removes_session_route() {
        let channel = Arc::new(NamedTestChannel::new("telegram"));
        let session_map = session_map_with(vec![("parent", "telegram")]);
        let hub = Arc::new(ChannelHub::new(
            vec![channel as Arc<dyn HubChannel>],
            session_map,
        ));
        let child_hub = hub.clone();
        let (ready_tx, ready_rx) = tokio::sync::oneshot::channel();
        let child = tokio::spawn(async move {
            let _route = child_hub
                .register_session_route("child", "parent")
                .await
                .unwrap();
            let _ = ready_tx.send(());
            std::future::pending::<()>().await;
        });
        ready_rx.await.unwrap();
        child.abort();
        let _ = child.await;
        tokio::task::yield_now().await;

        assert!(
            hub.send_text("child", "must not leak").await.is_err(),
            "aborted child route must not remain externally addressable"
        );
    }

    #[tokio::test]
    async fn test_channel_for_session_empty() {
        let session_map = empty_session_map();
        let hub = ChannelHub::new(vec![], session_map);

        let found = hub.channel_for_session("any_session").await;
        assert!(found.is_none());
    }

    #[tokio::test]
    async fn test_send_text_routes_correctly() {
        let ch_telegram = Arc::new(NamedTestChannel::new("telegram"));
        let ch_slack = Arc::new(NamedTestChannel::new("slack"));

        let ch_telegram_dyn: Arc<dyn HubChannel> = ch_telegram.clone();
        let ch_slack_dyn: Arc<dyn HubChannel> = ch_slack.clone();

        let session_map = session_map_with(vec![("sess_1", "slack")]);
        let hub = ChannelHub::new(vec![ch_telegram_dyn, ch_slack_dyn], session_map);

        hub.send_text("sess_1", "Hello Slack!").await.unwrap();

        // Slack channel should have the message
        let slack_msgs = ch_slack.captured_messages().await;
        assert_eq!(slack_msgs.len(), 1);
        assert_eq!(slack_msgs[0].0, "sess_1");
        assert_eq!(slack_msgs[0].1, "Hello Slack!");

        // Telegram channel should have no messages
        let telegram_msgs = ch_telegram.captured_messages().await;
        assert_eq!(telegram_msgs.len(), 0);
    }

    #[tokio::test]
    async fn test_tracked_send_and_edit_fall_back_on_non_editing_channel() {
        // A channel that implements only send_text uses the trait defaults:
        // send_text_tracked delivers the message but returns None (no id), and
        // edit_text reports unsupported. This is the cross-channel fallback that
        // keeps the checklist's start-post + recap behavior intact off Telegram.
        let ch = Arc::new(NamedTestChannel::new("slack"));
        let ch_dyn: Arc<dyn HubChannel> = ch.clone();
        let session_map = session_map_with(vec![("sess_1", "slack")]);
        let hub = ChannelHub::new(vec![ch_dyn], session_map);

        let id = hub
            .send_text_tracked("sess_1", "📋 Plan")
            .await
            .expect("tracked send ok");
        assert!(
            id.is_none(),
            "non-editing channel must report no message id"
        );
        // The message was still delivered via the default send_text path.
        let msgs = ch.captured_messages().await;
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].1, "📋 Plan");

        let edited = hub
            .edit_text("sess_1", "123", "📋 Plan ✅")
            .await
            .expect("edit ok");
        assert!(!edited, "non-editing channel must report edit unsupported");
    }

    #[tokio::test]
    async fn test_edit_text_no_channel_is_noop() {
        let session_map = empty_session_map();
        let hub = ChannelHub::new(vec![], session_map);
        let edited = hub.edit_text("sess_1", "1", "x").await.expect("ok");
        assert!(!edited);
    }

    #[tokio::test]
    async fn test_send_text_no_channels_errors() {
        let session_map = empty_session_map();
        let hub = ChannelHub::new(vec![], session_map);

        let result = hub.send_text("sess_1", "Hello?").await;
        assert!(result.is_err());
        let err_msg = result.unwrap_err().to_string();
        assert!(
            err_msg.contains("No channel found"),
            "Expected 'No channel found' error, got: {}",
            err_msg
        );
    }

    #[tokio::test]
    async fn test_broadcast_sends_to_all() {
        let ch_telegram = Arc::new(NamedTestChannel::new("telegram"));
        let ch_slack = Arc::new(NamedTestChannel::new("slack"));

        let ch_telegram_dyn: Arc<dyn HubChannel> = ch_telegram.clone();
        let ch_slack_dyn: Arc<dyn HubChannel> = ch_slack.clone();

        let session_map =
            session_map_with(vec![("sess_telegram", "telegram"), ("sess_slack", "slack")]);
        let hub = ChannelHub::new(vec![ch_telegram_dyn, ch_slack_dyn], session_map);

        let ids = vec!["sess_telegram".to_string(), "sess_slack".to_string()];
        hub.broadcast_text(&ids, "Broadcast!").await;

        let telegram_msgs = ch_telegram.captured_messages().await;
        assert_eq!(telegram_msgs.len(), 1);
        assert_eq!(telegram_msgs[0].1, "Broadcast!");

        let slack_msgs = ch_slack.captured_messages().await;
        assert_eq!(slack_msgs.len(), 1);
        assert_eq!(slack_msgs[0].1, "Broadcast!");
    }

    #[tokio::test]
    async fn test_register_channel_dynamically() {
        let session_map = session_map_with(vec![("sess_1", "discord")]);
        let hub = ChannelHub::new(vec![], session_map);

        // Initially no channels, so send_text should fail
        assert!(hub.send_text("sess_1", "test").await.is_err());

        // Register a channel dynamically
        let ch_discord: Arc<dyn HubChannel> = Arc::new(NamedTestChannel::new("discord"));
        let name = hub.register_channel(ch_discord).await;
        assert_eq!(name, "discord");

        // Now send_text should succeed
        let result = hub.send_text("sess_1", "Hello Discord!").await;
        assert!(result.is_ok());
    }

    /// A card is found by the card kept before it: the first one after,
    /// not the newest; nothing once the history no longer reaches back.
    #[test]
    fn card_history_finds_the_first_card_after_another() {
        let mut history = super::CardHistory::default();
        assert_eq!(history.after(None), None);
        history.push("a");
        history.push("b");
        history.push("b");
        history.push("c");
        assert_eq!(history.after(None).as_deref(), Some("a"));
        assert_eq!(history.after(Some("a")).as_deref(), Some("b"));
        assert_eq!(history.after(Some("b")).as_deref(), Some("c"));
        assert_eq!(history.after(Some("c")), None);
        assert_eq!(history.after(Some("unknown")), None);
        for card in 0..super::CARD_HISTORY {
            history.push(&format!("later-{card}"));
        }
        assert_eq!(history.after(None), None, "the first card was dropped");
        assert_eq!(history.after(Some("a")), None);
    }

    struct ElicitationTestChannel {
        channel_name: String,
        reply: Option<String>,
        received: Mutex<Vec<(String, String, Vec<String>)>>,
    }

    impl ElicitationTestChannel {
        fn new(name: &str, reply: Option<&str>) -> Self {
            Self {
                channel_name: name.to_string(),
                reply: reply.map(str::to_string),
                received: Mutex::new(Vec::new()),
            }
        }
    }

    #[async_trait]
    impl HubChannel for ElicitationTestChannel {
        fn name(&self) -> String {
            self.channel_name.clone()
        }

        fn capabilities(&self) -> ChannelCapabilities {
            ChannelCapabilities {
                markdown: true,
                inline_buttons: true,
                media: false,
                max_message_len: 4096,
            }
        }

        async fn send_text(&self, _session_id: &str, _text: &str) -> anyhow::Result<()> {
            Ok(())
        }

        async fn send_media(&self, _session_id: &str, _media: &MediaMessage) -> anyhow::Result<()> {
            Ok(())
        }

        async fn request_approval(
            &self,
            _session_id: &str,
            _command: &str,
            _risk_level: RiskLevel,
            _warnings: &[String],
            _permission_mode: PermissionMode,
            _one_time_only: bool,
        ) -> anyhow::Result<ApprovalResponse> {
            Ok(ApprovalResponse::AllowOnce)
        }

        async fn request_elicitation(&self, req: ElicitationRequest) -> anyhow::Result<()> {
            let choice_ids = req.choices.iter().map(|c| c.id.clone()).collect();
            self.received
                .lock()
                .await
                .push((req.session_id, req.request_id, choice_ids));
            let _ = req.response_tx.send(self.reply.clone());
            Ok(())
        }
    }

    #[tokio::test]
    async fn request_elicitation_routes_by_session_and_parent_route() {
        use crate::hub::ElicitationChoiceItem;
        let telegram = Arc::new(ElicitationTestChannel::new(
            "telegram",
            Some("ALLOW_RESOURCE_ALWAYS"),
        ));
        let slack = Arc::new(ElicitationTestChannel::new("slack", Some("DENY_ONCE")));
        let session_map =
            session_map_with(vec![("parent-tg", "telegram"), ("sess-slack", "slack")]);
        let hub = Arc::new(ChannelHub::new(
            vec![
                telegram.clone() as Arc<dyn HubChannel>,
                slack.clone() as Arc<dyn HubChannel>,
            ],
            session_map,
        ));
        let _route = hub
            .register_session_route("specialist:mcp:child", "parent-tg")
            .await
            .expect("route guard");

        let (tx, rx) = tokio::sync::oneshot::channel();
        hub.request_elicitation(ElicitationRequest::new(
            "elic-1",
            "specialist:mcp:child",
            "acme-workspace",
            "send_email",
            "Confirm send",
            "Send draft to Alice Rivera?",
            vec![
                ElicitationChoiceItem::new("ALLOW_ONCE", "Allow once"),
                ElicitationChoiceItem::new("ALLOW_RESOURCE_ALWAYS", "Always allow resource"),
                ElicitationChoiceItem::new("DENY_ONCE", "Deny"),
            ],
            None,
            tx,
        ))
        .await
        .unwrap();

        assert_eq!(rx.await.unwrap().as_deref(), Some("ALLOW_RESOURCE_ALWAYS"));
        let tg_seen = telegram.received.lock().await;
        assert_eq!(tg_seen.len(), 1);
        assert_eq!(tg_seen[0].0, "parent-tg");
        assert_eq!(tg_seen[0].1, "elic-1");
        assert_eq!(
            tg_seen[0].2,
            vec!["ALLOW_ONCE", "ALLOW_RESOURCE_ALWAYS", "DENY_ONCE"]
        );
        assert!(slack.received.lock().await.is_empty());
    }

    #[tokio::test]
    async fn request_elicitation_unknown_session_errors_and_default_channel_returns_none() {
        use crate::hub::ElicitationChoiceItem;
        // NamedTestChannel does not override request_elicitation -> uses trait default (None).
        let channel = Arc::new(NamedTestChannel::new("telegram"));
        let session_map = session_map_with(vec![("sess-known", "telegram")]);
        let hub = ChannelHub::new(vec![channel as Arc<dyn HubChannel>], session_map);

        let (tx, rx) = tokio::sync::oneshot::channel();
        let err = hub
            .request_elicitation(ElicitationRequest::new(
                "elic-unknown",
                "sess-missing",
                "acme-mcp",
                "delete_doc",
                "Confirm",
                "Delete Acme doc?",
                vec![ElicitationChoiceItem::new("ALLOW_ONCE", "Allow")],
                None,
                tx,
            ))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("No channel found"));
        assert!(rx.await.is_err());

        let (tx2, rx2) = tokio::sync::oneshot::channel();
        hub.request_elicitation(ElicitationRequest::new(
            "elic-default",
            "sess-known",
            "acme-mcp",
            "delete_doc",
            "Confirm",
            "Delete Acme doc?",
            vec![ElicitationChoiceItem::new("ALLOW_ONCE", "Allow")],
            None,
            tx2,
        ))
        .await
        .unwrap();
        assert_eq!(rx2.await.unwrap(), None);
    }

    #[tokio::test]
    async fn elicitation_listener_dispatches_to_owning_channel() {
        use crate::hub::ElicitationChoiceItem;
        let slack = Arc::new(ElicitationTestChannel::new("slack", Some("ALLOW_ONCE")));
        let session_map = session_map_with(vec![("sess-slack", "slack")]);
        let hub = Arc::new(ChannelHub::new(
            vec![slack.clone() as Arc<dyn HubChannel>],
            session_map,
        ));
        let (elic_tx, elic_rx) = mpsc::channel(2);
        let listener = tokio::spawn(hub.clone().elicitation_listener(elic_rx));

        let (resp_tx, resp_rx) = tokio::sync::oneshot::channel();
        elic_tx
            .send(ElicitationRequest::new(
                "elic-listener-1",
                "sess-slack",
                "acme-drive",
                "share_file",
                "Confirm share",
                "Share Q4 deck with Jordan Lee?",
                vec![ElicitationChoiceItem::new("ALLOW_ONCE", "Allow once")],
                None,
                resp_tx,
            ))
            .await
            .unwrap();

        assert_eq!(resp_rx.await.unwrap().as_deref(), Some("ALLOW_ONCE"));
        drop(elic_tx);
        listener.await.unwrap();
    }
}

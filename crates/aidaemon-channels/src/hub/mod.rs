//! The daemon's outbound surface to a bot: where a session's messages,
//! media, approvals and goal confirmations go, the [`ChannelHub`] that routes
//! them to the bot a session came from, plus the runtime-managed bot and
//! session-routing stores. Internal to aidaemon, no stability promise; the
//! public contract is [`crate::channel`].

pub mod bots;
mod router;

pub use router::{ChannelHub, SessionMap};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use aidaemon_tools::semantics::{
    ApprovalKind, ApprovalResponse, GoalConfirmationStyle, PermissionMode, RiskLevel,
};

/// The kind of media being sent.
pub enum MediaKind {
    /// An in-memory photo (e.g. screenshot).
    Photo { data: Vec<u8> },
    /// A file on disk to send as a document.
    Document { file_path: String, filename: String },
}

/// A media message to be sent through a channel.
pub struct MediaMessage {
    pub session_id: String,
    pub caption: String,
    pub kind: MediaKind,
    /// Optional one-shot used to report the ACTUAL delivery outcome back to the
    /// enqueuing tool. `Some(tx)` means the sender wants honest confirmation:
    /// `media_listener` replies `Ok(())` only when the channel's `send_media`
    /// succeeded, and `Err(reason)` when delivery failed / no channel was found /
    /// the message was shed under overload. `None` keeps the legacy
    /// fire-and-forget behavior (the sender does not care about the outcome).
    ///
    /// `oneshot::Sender` is neither `Clone` nor `Default`; `MediaMessage` is moved
    /// (never cloned) through the media channel, so no derive is affected.
    pub result_tx: Option<tokio::sync::oneshot::Sender<Result<(), String>>>,
}

/// A request sent to the ChannelHub for command approval.
pub struct ApprovalRequest {
    pub command: String,
    pub session_id: String,
    pub risk_level: RiskLevel,
    pub warnings: Vec<String>,
    pub permission_mode: PermissionMode,
    pub response_tx: tokio::sync::oneshot::Sender<ApprovalResponse>,
    /// What kind of approval this is (command vs goal confirmation).
    pub kind: ApprovalKind,
    /// The card's typed facts, when the asker gave them.
    pub card: Option<Box<aidaemon_core::ApprovalCard>>,
    /// When the asker stops waiting, in milliseconds since the Unix epoch;
    /// `None` when it set no deadline. Shown to approval taps.
    pub expires_at_ms: Option<u64>,
}

/// One selectable choice on a dynamic multi-choice elicitation prompt (for
/// example, server-defined MCP confirmation actions such as `ALLOW_ONCE`,
/// `ALLOW_RESOURCE_ALWAYS`, or `DENY_ONCE`).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ElicitationChoiceItem {
    pub id: String,
    pub label: String,
}

impl ElicitationChoiceItem {
    /// Construct a selectable elicitation choice item.
    pub fn new(id: impl Into<String>, label: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            label: label.into(),
        }
    }
}

impl From<ElicitationChoiceItem> for crate::ApprovalChoice {
    fn from(item: ElicitationChoiceItem) -> Self {
        Self {
            id: item.id,
            label: item.label,
        }
    }
}

impl From<crate::ApprovalChoice> for ElicitationChoiceItem {
    fn from(choice: crate::ApprovalChoice) -> Self {
        Self {
            id: choice.id,
            label: choice.label,
        }
    }
}

/// A dynamic multi-choice elicitation request routed through [`ChannelHub`]
/// to the channel owning `session_id`.
#[non_exhaustive]
pub struct ElicitationRequest {
    pub request_id: String,
    pub session_id: String,
    pub server_name: String,
    pub tool_name: String,
    pub title: String,
    pub body_markdown: String,
    pub choices: Vec<ElicitationChoiceItem>,
    pub expires_at_ms: Option<u64>,
    pub response_tx: tokio::sync::oneshot::Sender<Option<String>>,
}

impl ElicitationRequest {
    /// Construct a new dynamic elicitation request.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        request_id: impl Into<String>,
        session_id: impl Into<String>,
        server_name: impl Into<String>,
        tool_name: impl Into<String>,
        title: impl Into<String>,
        body_markdown: impl Into<String>,
        choices: Vec<ElicitationChoiceItem>,
        expires_at_ms: Option<u64>,
        response_tx: tokio::sync::oneshot::Sender<Option<String>>,
    ) -> Self {
        Self {
            request_id: request_id.into(),
            session_id: session_id.into(),
            server_name: server_name.into(),
            tool_name: tool_name.into(),
            title: title.into(),
            body_markdown: body_markdown.into(),
            choices,
            expires_at_ms,
            response_tx,
        }
    }
}

/// One approval card as an [`ApprovalTap`] sees it when it opens.
pub struct TappedApproval<'a> {
    /// The chat the card is shown in: the asker's session, or for a helper
    /// (a sub-agent) the parent conversation it reports to.
    pub session_id: &'a str,
    /// The bot the card is shown on.
    pub channel: String,
    pub ask: crate::approval_render::ApprovalAsk<'a>,
    pub kind: ApprovalKind,
    pub expires_at_ms: Option<u64>,
}

/// How a tapped card ended.
#[derive(Debug, Clone)]
pub enum TapClosed {
    /// Answered, on the bot (`by` is its name) or through the tap.
    Answered {
        response: ApprovalResponse,
        by: String,
    },
    /// Whoever asked stopped waiting: the card expired, its turn stopped,
    /// or the daemon is going away.
    Unanswered,
}

/// Where an answer given through a tap arrives: the answer and who gave it
/// (shown on the bot's card, "from the app").
pub type TapAnswer = tokio::sync::oneshot::Receiver<(ApprovalResponse, String)>;

/// Sees the media the hub delivers to a bot (a picture, a document), so the
/// owner's apps show it too.
pub trait MediaTap: Send + Sync {
    /// `media` reached `session_id` on channel `channel`. Returns the copy
    /// kept for the owner's apps, if one was, so the transcript records it.
    fn delivered(
        &self,
        channel: &str,
        session_id: &str,
        media: &MediaMessage,
    ) -> Option<aidaemon_tools::semantics::MessageAttachment>;
}

/// Sees every approval card the hub routes and may answer it from
/// elsewhere (the Client Gateway). The first answer wins: the bot's card is
/// closed when the tap answers, and the tap is told when the bot does.
pub trait ApprovalTap: Send + Sync {
    /// A card opened; returns its id and where an answer from the tap
    /// arrives.
    fn opened(&self, approval: &TappedApproval<'_>) -> (String, TapAnswer);
    /// The card with `id` ended.
    fn closed(&self, id: &str, how: TapClosed);
    /// Whether anyone may be looking: an app is connected now or was a
    /// moment ago. With nobody, a card asked in the apps alone reaches the
    /// owner's chats at once instead of after the reach wait.
    fn watched(&self) -> bool {
        true
    }
}

/// Capabilities that vary by channel (Telegram, WhatsApp, SMS, Web, etc.).
///
/// Used by the agent and hub to adapt output format for each channel.
#[derive(Debug, Clone)]
pub struct ChannelCapabilities {
    /// Whether the channel supports markdown/rich text formatting.
    pub markdown: bool,
    /// Whether the channel supports inline buttons (e.g., Telegram inline keyboards).
    pub inline_buttons: bool,
    /// Whether the channel supports sending media (photos, files).
    pub media: bool,
    /// Maximum message length in characters. Messages longer than this will be split.
    pub max_message_len: usize,
}

/// A bot as the channel hub sees it: where
/// a session's messages, media, approvals and goal confirmations go.
///
/// Chat platforms implement it on top of an SDK transport
/// (`aidaemon_channels::Channel`), which carries the traffic; this trait is
/// the daemon's outbound surface, not a transport.
#[async_trait]
pub trait HubChannel: Send + Sync {
    /// Unique name for this channel (e.g., "telegram", "telegram:my_bot", "discord").
    /// For multi-bot setups, includes the bot username (e.g., "telegram:coding_bot").
    fn name(&self) -> String;

    /// Channel capabilities — used to adapt output format.
    fn capabilities(&self) -> ChannelCapabilities;

    /// It shows every card the owner is asked, wherever it was asked (the
    /// owner's apps): a question asked in a bot's chat is shown here too,
    /// in that chat's conversation, from the start.
    fn sees_every_card(&self) -> bool {
        false
    }

    /// Its chats show each background run as its own row, kept with how it
    /// ended and its time (the app's run rows, from the run records): a
    /// run's result there need not say how it ended.
    fn shows_runs(&self) -> bool {
        false
    }

    /// The owner's private chats on this bot (direct messages with each
    /// owner), as session ids. An approval card asked in another chat, or in
    /// the apps, is shown here too when it waits unanswered, so the owner can
    /// answer from wherever they are. Never a group: anyone there could see
    /// the card. Empty for a channel with no such chat (the apps, nodes).
    async fn owner_chats(&self) -> Vec<String> {
        Vec::new()
    }

    /// Send a text message to a session.
    async fn send_text(&self, session_id: &str, text: &str) -> anyhow::Result<()>;

    /// Send a text message and return a channel-specific message id that can be
    /// passed to [`HubChannel::edit_text`] later. Channels that support in-place
    /// editing (e.g. Telegram) override this; the default sends via
    /// [`HubChannel::send_text`] and returns `None` (no tracking), so callers fall
    /// back to non-editing UX.
    async fn send_text_tracked(
        &self,
        session_id: &str,
        text: &str,
    ) -> anyhow::Result<Option<String>> {
        self.send_text(session_id, text).await?;
        Ok(None)
    }

    /// Edit a previously-sent message in place. Returns `Ok(true)` if the edit
    /// was applied (or the content was already current), `Ok(false)` if the
    /// channel does not support editing. Default: unsupported.
    async fn edit_text(
        &self,
        _session_id: &str,
        _message_id: &str,
        _text: &str,
    ) -> anyhow::Result<bool> {
        Ok(false)
    }

    /// Delete a previously-sent message. Channels that support deletion
    /// override this; the default is unsupported.
    async fn delete_message(&self, _session_id: &str, _message_id: &str) -> anyhow::Result<bool> {
        Ok(false)
    }

    /// Send media (photo/file) to a session.
    async fn send_media(&self, session_id: &str, media: &MediaMessage) -> anyhow::Result<()>;

    /// Request user approval for a command. Blocks until the user responds.
    /// Channels without inline buttons should fall back to text-based approval
    /// (e.g., "Reply YES, ALWAYS, or NO").
    ///
    /// The `risk_level`, `warnings`, and `permission_mode` parameters provide
    /// context about why approval is being requested and which buttons to show.
    /// `one_time_only` suppresses session/persistent choices for point-of-action
    /// approvals whose grant is deliberately not reusable.
    async fn request_approval(
        &self,
        session_id: &str,
        command: &str,
        risk_level: RiskLevel,
        warnings: &[String],
        permission_mode: PermissionMode,
        one_time_only: bool,
    ) -> anyhow::Result<ApprovalResponse>;

    /// Request approval for `ask`, rendered from its typed card. Channels
    /// that render cards override this; the default asks with the request's
    /// summary and warnings through [`HubChannel::request_approval`].
    async fn request_approval_ask(
        &self,
        session_id: &str,
        ask: &crate::approval_render::ApprovalAsk<'_>,
    ) -> anyhow::Result<ApprovalResponse> {
        let warnings = crate::approval_render::card_as_warnings(ask);
        self.request_approval(
            session_id,
            ask.command,
            ask.risk_level,
            &warnings,
            ask.permission_mode,
            ask.one_time_only,
        )
        .await
    }

    /// Request user confirmation for a scheduled goal. Blocks until the user
    /// responds. Returns `true` for confirm, `false` for cancel.
    ///
    /// Channels with inline buttons should show [Confirm ✅ | Cancel ❌].
    /// Default implementation auto-confirms (for channels without button support).
    async fn request_goal_confirmation(
        &self,
        _session_id: &str,
        _goal_description: &str,
        _details: &[String],
        style: GoalConfirmationStyle,
    ) -> anyhow::Result<bool> {
        // Preserve the historical fallback for ordinary scheduled goals, but
        // never auto-confirm an Autopilot posture on a channel that has not
        // implemented an explicit confirmation surface.
        Ok(matches!(style, GoalConfirmationStyle::Standard))
    }

    /// Present a dynamic multi-choice elicitation prompt (for example, an
    /// upstream MCP server's confirmation challenge) and send the chosen
    /// `choice.id` (or `None` on timeout, cancellation, or unsupported
    /// channels) on `req.response_tx`.
    async fn request_elicitation(&self, req: ElicitationRequest) -> anyhow::Result<()> {
        let _ = req.response_tx.send(None);
        Ok(())
    }
}

/// A dynamically added bot configuration (stored in database).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DynamicBot {
    pub id: i64,
    pub channel_type: String, // "telegram", "discord", "slack"
    pub bot_token: String,
    pub app_token: Option<String>,     // Only for Slack
    pub allowed_user_ids: Vec<String>, // Stored as JSON
    pub extra_config: String,          // JSON for channel-specific settings
    pub created_at: String,
}

/// Dynamic bots (runtime-managed) persistence.
#[async_trait]
pub trait DynamicBotStore: Send + Sync {
    /// Store a dynamically added bot configuration.
    async fn add_dynamic_bot(&self, _bot: &DynamicBot) -> anyhow::Result<i64> {
        Ok(0)
    }

    /// Get all dynamically added bots.
    async fn get_dynamic_bots(&self) -> anyhow::Result<Vec<DynamicBot>> {
        Ok(vec![])
    }

    /// Update the allowed_user_ids for a dynamic bot identified by its token.
    async fn update_dynamic_bot_allowed_users(
        &self,
        _bot_token: &str,
        _allowed_user_ids: &[String],
    ) -> anyhow::Result<()> {
        Ok(())
    }

    /// Delete a dynamic bot by ID.
    async fn delete_dynamic_bot(&self, _id: i64) -> anyhow::Result<()> {
        Ok(())
    }
}

/// Session → channel mapping persistence.
#[async_trait]
pub trait SessionChannelStore: Send + Sync {
    /// Persist a session_id → channel_name mapping so it survives restarts.
    async fn save_session_channel(
        &self,
        _session_id: &str,
        _channel_name: &str,
    ) -> anyhow::Result<()> {
        Ok(())
    }

    /// A message arrived in chat `session_id` of bot `channel_name`;
    /// `shared`: other people are in the chat. Records that, and places a
    /// direct-message chat in the bot's project when it has none yet.
    async fn chat_seen(
        &self,
        _session_id: &str,
        _channel_name: &str,
        _shared: bool,
    ) -> anyhow::Result<()> {
        Ok(())
    }

    /// Load all persisted session → channel mappings (for populating session_map on startup).
    async fn load_session_channels(&self) -> anyhow::Result<Vec<(String, String)>> {
        Ok(vec![])
    }
}

//! Approval and goal-confirmation prompts on any SDK channel.
//!
//! A prompt is sent with [`Channel::ask`] (buttons) and waits for an
//! `ApprovalAnswer`; the answer replaces the prompt with its outcome.
//! Who may answer is the caller's decision, made before [`Prompts::answer`].

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use crate::{ApprovalChoice, ApprovalPrompt, Channel, Conversation, MessageRef, OutboundMessage};
use tokio::sync::{Mutex, oneshot};
use tracing::{info, warn};

use crate::approval_render;
use aidaemon_tools::command_risk::{PermissionMode, RiskLevel};
use aidaemon_tools::semantics::{ApprovalResponse, GoalConfirmationStyle};

/// How long an approval or goal card waits for the owner: until they answer,
/// or whoever asked stops waiting (the turn was stopped, the daemon
/// restarted). Never a fixed time: live 2026-12-06 cards that expired after
/// five minutes skipped steps the owner, on a phone, approved minutes later.
const NO_LIMIT: Duration = Duration::MAX;
/// How long an approval card waits before the owner is reminded of it once:
/// a helper working in the background may have asked while they looked
/// elsewhere.
const APPROVAL_REMINDER_AFTER: Duration = Duration::from_secs(300);
/// With a limit (an elicitation's expiry), the reminder comes this long
/// before the card would expire (at most a fifth of its wait).
const APPROVAL_REMINDER_BEFORE: Duration = Duration::from_secs(60);
/// The reminder sent while an approval card still waits.
const APPROVAL_REMINDER: &str = "⏳ Still waiting for your answer on the card above. \
That step waits until you answer it, or until you stop the work.";

tokio::task_local! {
    /// Set by the hub around a card it may close because the card was
    /// answered elsewhere (the Client Gateway): the closing line to show
    /// on the card instead of "expired".
    pub(crate) static ANSWERED_ELSEWHERE: Arc<std::sync::Mutex<Option<String>>>;
}

tokio::task_local! {
    /// Set by the hub around a copy of a card shown in one of the owner's
    /// other chats: where the card was asked ("the app", "Slack"), which the
    /// copy names first.
    pub(crate) static ASKED_IN: String;
}

tokio::task_local! {
    /// Set by the hub around each copy of a question (an elicitation): the
    /// choice that answered it elsewhere and the channel it was given on,
    /// once one did.
    pub(crate) static CHOSEN_ELSEWHERE: Arc<std::sync::Mutex<Option<(String, String)>>>;
}

/// For a copy of a question being closed: the choice that answered it
/// elsewhere and the channel that gave it (`telegram`, `app`), if it was
/// answered. A channel closing its copy shows that answer instead of a
/// withdrawn question.
pub fn question_answered_elsewhere() -> Option<(String, String)> {
    CHOSEN_ELSEWHERE
        .try_with(|chosen| chosen.lock().ok().and_then(|chosen| chosen.clone()))
        .ok()
        .flatten()
}

/// The line a card's copy in another chat opens with, naming where it was
/// asked; `None` for the card where it was asked.
pub(crate) fn asked_in_line() -> Option<String> {
    ASKED_IN
        .try_with(|place| format!("↪ Asked in {place}. Answering here answers it there too."))
        .ok()
}

/// The closing line set for the card being dropped, if it was answered
/// elsewhere.
fn answered_elsewhere() -> Option<String> {
    ANSWERED_ELSEWHERE
        .try_with(|note| note.lock().ok().and_then(|note| note.clone()))
        .ok()
        .flatten()
}

#[derive(Clone, Copy)]
enum Kind {
    Approval,
    Goal(GoalConfirmationStyle),
    Dynamic,
}

enum OpenAnswer {
    Approval(oneshot::Sender<ApprovalResponse>),
    Dynamic {
        choices: Vec<ApprovalChoice>,
        tx: oneshot::Sender<Option<String>>,
    },
}

struct Open {
    kind: Kind,
    answer: OpenAnswer,
    /// The message carrying the buttons and its text, once sent.
    shown: Option<(MessageRef, String)>,
}

/// The prompts a channel has open, by id.
#[derive(Default)]
pub struct Prompts {
    open: Arc<Mutex<HashMap<String, Open>>>,
    /// Prompts closed without an answer here, newest last (the last
    /// [`ENDED_KEPT`]): each with the line saying where it was answered
    /// instead, when it was. Marked the moment the prompt ends, so a press
    /// that arrives while its card is still being closed answers nothing.
    ended: Ended,
}

/// How many ended prompts a channel remembers.
const ENDED_KEPT: usize = 64;

/// Prompts that ended unanswered here: each id, with where it was answered
/// instead, when it was.
type Ended = Arc<std::sync::Mutex<std::collections::VecDeque<(String, Option<String>)>>>;

/// Closes a prompt that ends without an answer (it timed out, or whoever
/// asked stopped waiting and dropped the request): the prompt leaves the
/// open book and its message loses its buttons, so a stale card can never
/// be pressed as if it still decided something.
struct Unanswered {
    id: String,
    open: Arc<Mutex<HashMap<String, Open>>>,
    ended: Ended,
    channel: Arc<dyn Channel>,
    done: bool,
}

impl Drop for Unanswered {
    fn drop(&mut self) {
        if self.done {
            return;
        }
        let (id, open, channel) = (self.id.clone(), self.open.clone(), self.channel.clone());
        let elsewhere = answered_elsewhere();
        if let Ok(mut ended) = self.ended.lock() {
            ended.push_back((id.clone(), elsewhere.clone()));
            while ended.len() > ENDED_KEPT {
                ended.pop_front();
            }
        }
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            return;
        };
        runtime.spawn(async move {
            let Some(prompt) = open.lock().await.remove(&id) else {
                return; // answered meanwhile
            };
            if let Some((message, text)) = prompt.shown {
                let closed = match elsewhere {
                    Some(line) => format!(
                        "{}\n\n{line}",
                        approval_render::strip_approval_footer(&text).trim_end()
                    ),
                    None => expired_text(prompt.kind, &text),
                };
                if let Err(error) = channel.edit(&message, &closed).await {
                    warn!(%error, prompt = %id, "Failed to mark an unanswered prompt expired");
                }
            }
        });
    }
}

/// A prompt's text once it ended without an answer.
fn expired_text(kind: Kind, text: &str) -> String {
    match kind {
        Kind::Approval => format!(
            "{}\n\n⌛ Expired: no answer in time, so it was declined. Nothing was done.",
            approval_render::strip_approval_footer(text).trim_end()
        ),
        Kind::Goal(_) => format!(
            "{}\n\n⌛ Expired: no answer in time. Nothing was activated.",
            text.trim_end()
        ),
        Kind::Dynamic => format!(
            "{}\n\n⌛ Expired: no answer in time, so this request was not approved.",
            text.trim_end()
        ),
    }
}

fn cancelled_text(text: &str) -> String {
    format!("{}\n\n❌ Cancelled.", text.trim_end())
}

fn format_dynamic_prompt_markdown(title: &str, body_markdown: &str) -> String {
    let title = title.trim();
    let body = body_markdown.trim();
    match (title.is_empty(), body.is_empty()) {
        (true, true) => String::new(),
        (true, false) => body.to_string(),
        (false, true) => format!("**{title}**"),
        (false, false) => format!("**{title}**\n\n{body}"),
    }
}

/// What answering a prompt changed.
pub struct Answered {
    /// The message to replace, and its new text (without buttons).
    pub update: Option<(MessageRef, String)>,
    /// A short confirmation of the answer ("✅ Allowed this once").
    pub label: String,
    /// It was an approval (not a goal confirmation).
    pub approval: bool,
}

impl Prompts {
    /// Ask to approve `command`; waits up to five minutes. A timeout, a
    /// failed send or a closed prompt is an error (and declines).
    #[allow(clippy::too_many_arguments)]
    pub async fn approval(
        &self,
        channel: Arc<dyn Channel>,
        conversation: &Conversation,
        command: &str,
        risk_level: RiskLevel,
        warnings: &[String],
        permission_mode: PermissionMode,
        one_time_only: bool,
    ) -> anyhow::Result<ApprovalResponse> {
        self.approval_ask(
            channel,
            conversation,
            &approval_render::ApprovalAsk {
                command,
                card: None,
                risk_level,
                warnings,
                permission_mode,
                one_time_only,
            },
        )
        .await
    }

    /// Ask for `ask`, rendered from its typed card when it has one; waits up
    /// to five minutes. A timeout, a failed send or a closed prompt is an
    /// error (and declines).
    pub async fn approval_ask(
        &self,
        channel: Arc<dyn Channel>,
        conversation: &Conversation,
        ask: &approval_render::ApprovalAsk<'_>,
    ) -> anyhow::Result<ApprovalResponse> {
        let session_button =
            approval_render::approval_use_session_button(ask.permission_mode, ask.risk_level);
        let action = ask.card.map(|card| &card.action);
        let choices = if action.is_some_and(|action| action.only_a_phone_allows()) {
            vec![choice("deny", "Deny")]
        } else if matches!(action, Some(aidaemon_core::CardAction::TakeOver { .. })) {
            handoff_choices()
        } else {
            approval_choices(session_button, ask.one_time_only)
        };
        let mut text = approval_render::build_approval_ask_markdown(ask);
        if let Some(line) = asked_in_line() {
            text = format!("{line}\n\n{text}");
        }
        info!(
            risk = %ask.risk_level,
            mode = %ask.permission_mode,
            card = ask.card.is_some(),
            "Asking for an approval"
        );
        self.ask(
            channel,
            conversation,
            Kind::Approval,
            &[text],
            choices,
            NO_LIMIT,
        )
        .await
    }

    /// Ask to confirm a goal; waits until the owner answers. True to confirm.
    pub async fn goal(
        &self,
        channel: Arc<dyn Channel>,
        conversation: &Conversation,
        description: &str,
        details: &[String],
        style: GoalConfirmationStyle,
    ) -> anyhow::Result<bool> {
        let pages = approval_render::build_goal_confirmation_pages(description, details, style);
        let choices = goal_choices(style);
        let response = self
            .ask(
                channel,
                conversation,
                Kind::Goal(style),
                &pages,
                choices,
                NO_LIMIT,
            )
            .await?;
        Ok(!matches!(response, ApprovalResponse::Deny))
    }

    /// Ask a dynamic multi-choice prompt on `channel` in `conversation`,
    /// supporting arbitrary server-provided choices (such as `ALLOW_ONCE`,
    /// `DENY_ONCE`, `ALLOW_TOOL_ALWAYS`, `ALLOW_RESOURCE_ALWAYS`,
    /// `ALLOW_AUDIENCE_ALWAYS`, or `ALLOW_OWNER_ALWAYS`).
    ///
    /// Returns `Ok(Some(choice_id))` with the exact `choice.id` selected by
    /// the user, or `Ok(None)` on timeout or cancellation. Returns `Err` if
    /// `choices` is empty or the prompt could not be delivered.
    pub async fn ask_choices(
        &self,
        channel: Arc<dyn Channel>,
        conversation: &Conversation,
        title: &str,
        body_markdown: &str,
        choices: Vec<ApprovalChoice>,
        timeout: Duration,
    ) -> anyhow::Result<Option<String>> {
        let id = uuid::Uuid::new_v4().to_string();
        self.ask_choices_with_id(
            id,
            channel,
            conversation,
            title,
            body_markdown,
            choices,
            timeout,
        )
        .await
    }

    /// Ask a dynamic multi-choice prompt using a caller-supplied `prompt_id`
    /// (for correlating with a persisted elicitation id).
    #[allow(clippy::too_many_arguments)]
    pub async fn ask_choices_with_id(
        &self,
        prompt_id: impl Into<String>,
        channel: Arc<dyn Channel>,
        conversation: &Conversation,
        title: &str,
        body_markdown: &str,
        choices: Vec<ApprovalChoice>,
        timeout: Duration,
    ) -> anyhow::Result<Option<String>> {
        if choices.is_empty() {
            anyhow::bail!("empty choices");
        }
        let id = prompt_id.into();
        let mut text = format_dynamic_prompt_markdown(title, body_markdown);
        if let Some(line) = asked_in_line() {
            text = format!("{line}\n\n{text}");
        }
        let (tx, answered) = oneshot::channel::<Option<String>>();
        // An id asked again (a server may reuse one) is open, not ended.
        self.forget_ended(&id);
        self.open.lock().await.insert(
            id.clone(),
            Open {
                kind: Kind::Dynamic,
                answer: OpenAnswer::Dynamic {
                    choices: choices.clone(),
                    tx,
                },
                shown: None,
            },
        );
        let mut unanswered = Unanswered {
            id: id.clone(),
            open: self.open.clone(),
            ended: self.ended.clone(),
            channel: channel.clone(),
            done: false,
        };
        let sent = channel
            .ask(&ApprovalPrompt::new(
                id.clone(),
                conversation.clone(),
                text.clone(),
                choices,
            ))
            .await;
        let message = match sent {
            Ok(message) => {
                if let Some(open) = self.open.lock().await.get_mut(&id) {
                    open.shown = Some((message.clone(), text.clone()));
                }
                message
            }
            Err(error) => {
                unanswered.done = true;
                self.open.lock().await.remove(&id);
                warn!(%error, prompt = %id, "Failed to send a dynamic choice prompt");
                anyhow::bail!("the prompt could not be delivered: {error}");
            }
        };
        let outcome = tokio::time::timeout(timeout, answered).await;
        match outcome {
            Ok(Ok(Some(choice_id))) => {
                unanswered.done = true;
                drop(unanswered);
                Ok(Some(choice_id))
            }
            Ok(Ok(None)) => {
                // Explicitly cancelled via `Prompts::cancel`: close the card
                // as cancelled rather than expired.
                unanswered.done = true;
                drop(unanswered);
                let closed = cancelled_text(&text);
                if let Err(error) = channel.edit(&message, &closed).await {
                    warn!(%error, prompt = %id, "Failed to mark a cancelled prompt closed");
                }
                Ok(None)
            }
            Ok(Err(_)) => {
                drop(unanswered);
                Ok(None)
            }
            Err(_) => {
                drop(unanswered);
                warn!(prompt = %id, "Dynamic choice prompt timed out");
                Ok(None)
            }
        }
    }

    async fn ask(
        &self,
        channel: Arc<dyn Channel>,
        conversation: &Conversation,
        kind: Kind,
        pages: &[String],
        choices: Vec<ApprovalChoice>,
        timeout: Duration,
    ) -> anyhow::Result<ApprovalResponse> {
        let Some((last, leading)) = pages.split_last() else {
            anyhow::bail!("empty prompt");
        };
        let id = uuid::Uuid::new_v4().to_string();
        let (answer, answered) = oneshot::channel();
        // An id asked again (a server may reuse one) is open, not ended.
        self.forget_ended(&id);
        self.open.lock().await.insert(
            id.clone(),
            Open {
                kind,
                answer: OpenAnswer::Approval(answer),
                shown: None,
            },
        );
        let mut unanswered = Unanswered {
            id: id.clone(),
            open: self.open.clone(),
            ended: self.ended.clone(),
            channel: channel.clone(),
            done: false,
        };
        let sent = async {
            for page in leading {
                channel
                    .send(conversation, &OutboundMessage::text(page.clone()))
                    .await?;
            }
            channel
                .ask(&ApprovalPrompt::new(
                    id.clone(),
                    conversation.clone(),
                    last.clone(),
                    choices,
                ))
                .await
        }
        .await;
        match sent {
            Ok(message) => {
                if let Some(open) = self.open.lock().await.get_mut(&id) {
                    open.shown = Some((message, last.clone()));
                }
            }
            Err(error) => {
                unanswered.done = true;
                self.open.lock().await.remove(&id);
                warn!(%error, "Failed to send a prompt");
                anyhow::bail!("the prompt could not be delivered: {error}");
            }
        }
        let mut answered = answered;
        // An approval card nobody has answered gets one reminder: a helper
        // working in the background may have asked while the owner looked
        // elsewhere. A card with a limit is reminded of before it ends.
        let remind_at = matches!(kind, Kind::Approval)
            .then(|| timeout.checked_sub(APPROVAL_REMINDER_BEFORE.min(timeout / 5)))
            .flatten()
            .map(|before_end| before_end.min(APPROVAL_REMINDER_AFTER))
            .filter(|at| !at.is_zero());
        let outcome = match remind_at {
            Some(at) => match tokio::time::timeout(at, &mut answered).await {
                Ok(answer) => Ok(answer),
                Err(_) => {
                    if let Err(error) = channel
                        .send(conversation, &OutboundMessage::text(APPROVAL_REMINDER))
                        .await
                    {
                        warn!(%error, prompt = %id, "Failed to remind about a waiting card");
                    }
                    tokio::time::timeout(timeout - at, &mut answered).await
                }
            },
            None => tokio::time::timeout(timeout, &mut answered).await,
        };
        // An answer already took the prompt out of the book and replaced its
        // message; anything else leaves it to `unanswered`, which expires it.
        unanswered.done = matches!(outcome, Ok(Ok(_)));
        drop(unanswered);
        match outcome {
            Ok(Ok(response)) => Ok(response),
            Ok(Err(_)) => anyhow::bail!("the prompt was closed without an answer"),
            Err(_) => {
                warn!(prompt = %id, "Prompt timed out");
                anyhow::bail!("the prompt timed out")
            }
        }
    }

    /// Whether `prompt_id` is open (an answer to anything else is stale).
    pub async fn is_open(&self, prompt_id: &str) -> bool {
        !self.has_ended(prompt_id) && self.open.lock().await.contains_key(prompt_id)
    }

    fn forget_ended(&self, prompt_id: &str) {
        if let Ok(mut ended) = self.ended.lock() {
            ended.retain(|(id, _)| id != prompt_id);
        }
    }

    /// Whether `prompt_id` ended without an answer here (it expired, or was
    /// answered elsewhere), though its card may not be closed yet.
    fn has_ended(&self, prompt_id: &str) -> bool {
        self.ended
            .lock()
            .is_ok_and(|ended| ended.iter().any(|(id, _)| id == prompt_id))
    }

    /// The line saying where `prompt_id` was answered, when it was answered
    /// elsewhere (another chat, the app): what a late press on its card is
    /// told, instead of that it expired.
    pub fn answered_elsewhere(&self, prompt_id: &str) -> Option<String> {
        self.ended.lock().ok().and_then(|ended| {
            ended
                .iter()
                .rev()
                .find(|(id, _)| id == prompt_id)
                .and_then(|(_, line)| line.clone())
        })
    }

    /// Cancel an open prompt by id. Returns `true` if the prompt was open and
    /// cancelled, `false` if it was already answered or unknown.
    pub async fn cancel(&self, prompt_id: &str) -> bool {
        let Some(prompt) = self.open.lock().await.remove(prompt_id) else {
            return false;
        };
        match prompt.answer {
            OpenAnswer::Dynamic { tx, .. } => {
                let _ = tx.send(None);
            }
            OpenAnswer::Approval(tx) => {
                drop(tx);
            }
        }
        true
    }

    /// Answer prompt `prompt_id` with `choice_id`. `None` if the prompt is
    /// not open or the choice is not one of its own.
    pub async fn answer(&self, prompt_id: &str, choice_id: &str) -> Option<Answered> {
        if self.has_ended(prompt_id) {
            return None;
        }
        let mut open = self.open.lock().await;
        match open.get(prompt_id)? {
            Open {
                kind,
                answer: OpenAnswer::Approval(_),
                ..
            } => {
                let kind = *kind;
                let response = response_for(kind, choice_id)?;
                let prompt = open.remove(prompt_id)?;
                if let OpenAnswer::Approval(tx) = prompt.answer {
                    let _ = tx.send(response.clone());
                }
                let update = prompt.shown.map(|(message, text)| {
                    let outcome = match kind {
                        Kind::Approval => {
                            approval_render::finalize_approval_message(&text, &response)
                        }
                        Kind::Goal(style) => goal_outcome(&text, style, choice_id, &response),
                        Kind::Dynamic => text,
                    };
                    (message, outcome)
                });
                let label = match kind {
                    Kind::Approval => {
                        let (icon, status) = approval_render::response_status(&response);
                        format!("{icon} {status}")
                    }
                    Kind::Goal(style) => goal_label(style, choice_id, &response).to_string(),
                    Kind::Dynamic => String::new(),
                };
                Some(Answered {
                    update,
                    label,
                    approval: matches!(kind, Kind::Approval),
                })
            }
            Open {
                answer: OpenAnswer::Dynamic { choices, .. },
                ..
            } => {
                let matched = choices.iter().find(|c| c.id == choice_id)?.clone();
                let prompt = open.remove(prompt_id)?;
                if let OpenAnswer::Dynamic { tx, .. } = prompt.answer {
                    let _ = tx.send(Some(matched.id.clone()));
                }
                let update = prompt.shown.map(|(message, text)| {
                    let outcome = format!("{}\n\n✓ {}", text.trim_end(), matched.label);
                    (message, outcome)
                });
                Some(Answered {
                    update,
                    label: format!("✓ {}", matched.label),
                    approval: true,
                })
            }
        }
    }
}

/// Allow (this once), then (unless the grant is one-time only) until a
/// restart or always, then deny. The labels say what each grant lasts, so
/// the card needs no footer explaining them.
fn approval_choices(session_button: bool, one_time_only: bool) -> Vec<ApprovalChoice> {
    let mut choices = vec![choice("once", "Allow")];
    if !one_time_only {
        choices.push(if session_button {
            choice("session", "Allow until restart")
        } else {
            choice("always", "Always allow")
        });
    }
    choices.push(choice("deny", "Deny"));
    choices
}

/// Confirm, (for Autopilot) edit, cancel.
fn goal_choices(style: GoalConfirmationStyle) -> Vec<ApprovalChoice> {
    let mut choices = vec![choice(
        "confirm",
        match style {
            GoalConfirmationStyle::Standard => "Approve & activate",
            GoalConfirmationStyle::Autopilot => "Enable Autopilot",
        },
    )];
    if matches!(style, GoalConfirmationStyle::Autopilot) {
        choices.push(choice("edit", "Edit permissions"));
    }
    choices.push(choice("cancel", "Cancel"));
    choices
}

/// A handoff: the owner did it (Done) or will not now. Their ids are the
/// once and deny answers, so every channel reads them the same way.
fn handoff_choices() -> Vec<ApprovalChoice> {
    vec![choice("once", "Done"), choice("deny", "Not now")]
}

fn choice(id: &str, label: &str) -> ApprovalChoice {
    ApprovalChoice {
        id: id.to_string(),
        label: label.to_string(),
    }
}

fn response_for(kind: Kind, choice_id: &str) -> Option<ApprovalResponse> {
    Some(match (kind, choice_id) {
        (Kind::Approval, "once") => ApprovalResponse::AllowOnce,
        (Kind::Approval, "session") => ApprovalResponse::AllowSession,
        (Kind::Approval, "always") => ApprovalResponse::AllowAlways,
        (Kind::Approval, "deny") => ApprovalResponse::Deny,
        (Kind::Goal(_), "confirm") => ApprovalResponse::AllowOnce,
        (Kind::Goal(_), "cancel" | "edit") => ApprovalResponse::Deny,
        _ => return None,
    })
}

fn goal_label(
    style: GoalConfirmationStyle,
    choice_id: &str,
    response: &ApprovalResponse,
) -> &'static str {
    let autopilot = matches!(style, GoalConfirmationStyle::Autopilot);
    match (autopilot, choice_id, response) {
        (true, "edit", _) => "Edit Autopilot permissions",
        (true, _, ApprovalResponse::Deny) => "Autopilot cancelled",
        (true, _, _) => "Autopilot enabled ✅",
        (false, _, ApprovalResponse::Deny) => "Goal cancelled",
        (false, _, _) => "Goal approved ✅",
    }
}

fn goal_outcome(
    text: &str,
    style: GoalConfirmationStyle,
    choice_id: &str,
    response: &ApprovalResponse,
) -> String {
    let autopilot = matches!(style, GoalConfirmationStyle::Autopilot);
    let status = match (autopilot, choice_id, response) {
        (true, "edit", _) => {
            "✏️ Autopilot not activated\nSend the accounts, actions, limits, or guardrails you want changed."
        }
        (true, _, ApprovalResponse::Deny) => {
            "❌ Autopilot cancelled\nNo new autonomy was activated."
        }
        (true, _, _) => "✅ Autopilot enabled\nActivation is continuing now.",
        (false, _, ApprovalResponse::Deny) => "❌ Goal cancelled\nNothing was activated.",
        (false, _, _) => "✅ Goal approved\nActivation is continuing now.",
    };
    format!("{}\n\n{status}", text.trim_end())
}

/// A bot that asks its prompts over its SDK transport. The three prompt
/// methods of [`crate::hub::HubChannel`] are [`PromptSurface::ask_approval`]
/// and [`PromptSurface::confirm_goal`] for it, so every bot logs, asks and
/// names its failures the same way.
#[async_trait::async_trait]
pub trait PromptSurface: Send + Sync {
    /// The bot's open prompts.
    fn prompts(&self) -> &Prompts;
    /// The platform's name in errors ("Slack").
    fn platform(&self) -> &'static str;
    /// The transport and conversation a session's prompts go to.
    async fn prompt_target(
        &self,
        session_id: &str,
    ) -> anyhow::Result<(Arc<dyn Channel>, Conversation)>;

    /// Ask the owner to approve `ask` in the session's chat.
    async fn ask_approval(
        &self,
        session_id: &str,
        ask: &approval_render::ApprovalAsk<'_>,
    ) -> anyhow::Result<ApprovalResponse> {
        info!(
            session_id,
            platform = self.platform(),
            card = ask.card.is_some(),
            risk = %ask.risk_level,
            "Approval requested"
        );
        let (channel, conversation) = self.prompt_target(session_id).await?;
        self.prompts()
            .approval_ask(channel, &conversation, ask)
            .await
            .map_err(|e| anyhow::anyhow!("{} approval request failed: {e}", self.platform()))
    }

    /// Ask the owner to confirm a goal in the session's chat.
    async fn confirm_goal(
        &self,
        session_id: &str,
        description: &str,
        details: &[String],
        style: GoalConfirmationStyle,
    ) -> anyhow::Result<bool> {
        let (channel, conversation) = self.prompt_target(session_id).await?;
        self.prompts()
            .goal(channel, &conversation, description, details, style)
            .await
            .map_err(|e| anyhow::anyhow!("{} goal confirmation failed: {e}", self.platform()))
    }

    /// Ask the owner a dynamic multi-choice question in the session's chat.
    async fn ask_choices(
        &self,
        session_id: &str,
        title: &str,
        body_markdown: &str,
        choices: Vec<ApprovalChoice>,
        timeout: Duration,
    ) -> anyhow::Result<Option<String>> {
        let (channel, conversation) = self.prompt_target(session_id).await?;
        self.prompts()
            .ask_choices(
                channel,
                &conversation,
                title,
                body_markdown,
                choices,
                timeout,
            )
            .await
            .map_err(|e| anyhow::anyhow!("{} elicitation prompt failed: {e}", self.platform()))
    }

    /// Ask the owner to settle a [`crate::hub::ElicitationRequest`] in the
    /// session's chat, sending the chosen `choice.id` (or `None`) back on
    /// `req.response_tx`.
    async fn ask_elicitation(&self, req: crate::hub::ElicitationRequest) -> anyhow::Result<()> {
        let timeout = match req.expires_at_ms {
            Some(expires_ms) => {
                let now_ms = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .ok()
                    .and_then(|d| u64::try_from(d.as_millis()).ok())
                    .unwrap_or(0);
                if expires_ms <= now_ms {
                    let _ = req.response_tx.send(None);
                    return Ok(());
                }
                Duration::from_millis(expires_ms - now_ms)
            }
            None => NO_LIMIT,
        };
        let (channel, conversation) = self.prompt_target(&req.session_id).await?;
        let choices: Vec<ApprovalChoice> = req.choices.into_iter().map(Into::into).collect();
        let selected = self
            .prompts()
            .ask_choices_with_id(
                req.request_id,
                channel,
                &conversation,
                &req.title,
                &req.body_markdown,
                choices,
                timeout,
            )
            .await
            .map_err(|e| anyhow::anyhow!("{} elicitation request failed: {e}", self.platform()))?;
        let _ = req.response_tx.send(selected);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A card nobody answers loses its buttons: when it times out, and when
    /// whoever asked stops waiting and drops the request.
    #[tokio::test]
    async fn an_unanswered_card_expires() {
        use crate::testing::{TestChannel, direct};
        for dropped in [false, true] {
            let channel = Arc::new(
                TestChannel::new("synthetic")
                    .with_buttons(true)
                    .with_edits(true),
            );
            let prompts = Prompts::default();
            let conversation = direct("synthetic-user-1");
            let pages = ["Summarize the Acme forecast every Monday".to_string()];
            let ask = prompts.ask(
                channel.clone(),
                &conversation,
                Kind::Goal(GoalConfirmationStyle::Standard),
                &pages,
                goal_choices(GoalConfirmationStyle::Standard),
                Duration::from_millis(if dropped { 60_000 } else { 50 }),
            );
            if dropped {
                let _ = tokio::time::timeout(Duration::from_millis(50), ask).await;
            } else {
                assert!(ask.await.is_err(), "a timeout declines");
            }
            assert!(
                channel
                    .wait_for(Duration::from_secs(2), |c| !c.edits().is_empty())
                    .await,
                "dropped={dropped}: the card was not expired"
            );
            let edit = &channel.edits()[0];
            assert!(edit.text.contains("Expired"), "{}", edit.text);
            assert!(!prompts.is_open(&channel.prompts()[0].id).await);
        }
    }

    /// A card closed because it was answered elsewhere (the hub sets the
    /// line around the ask) says that answer, not "expired".
    /// A press on a card the moment after it was answered elsewhere answers
    /// nothing, and is told where it was answered; the id asked again is
    /// open again.
    #[tokio::test]
    async fn a_late_press_on_a_card_answered_elsewhere_is_told_so_and_changes_nothing() {
        use crate::testing::{TestChannel, direct};
        let channel = Arc::new(TestChannel::new("synthetic").with_buttons(true));
        let prompts = Prompts::default();
        let conversation = direct("synthetic-user-1");
        let choices = || {
            vec![
                ApprovalChoice {
                    id: "ALLOW_ONCE".into(),
                    label: "Allow once".into(),
                },
                ApprovalChoice {
                    id: "DENY_ONCE".into(),
                    label: "Deny".into(),
                },
            ]
        };
        let note = Arc::new(std::sync::Mutex::new(None));
        let mut ask = Box::pin(ANSWERED_ELSEWHERE.scope(
            note.clone(),
            prompts.ask_choices_with_id(
                "q-7",
                channel.clone(),
                &conversation,
                "Trash this message?",
                "",
                choices(),
                Duration::from_secs(60),
            ),
        ));
        assert!(
            tokio::time::timeout(Duration::from_millis(50), &mut ask)
                .await
                .is_err()
        );
        *note.lock().unwrap() = Some("✅ Allow once, in Slack.".to_string());
        drop(ask);
        // At once, before its card is edited.
        assert!(!prompts.is_open("q-7").await);
        assert!(prompts.answer("q-7", "DENY_ONCE").await.is_none());
        assert_eq!(
            prompts.answered_elsewhere("q-7").as_deref(),
            Some("✅ Allow once, in Slack.")
        );

        let again = prompts.ask_choices_with_id(
            "q-7",
            channel.clone(),
            &conversation,
            "Trash this message?",
            "",
            choices(),
            Duration::from_secs(60),
        );
        let _ = tokio::time::timeout(Duration::from_millis(50), again).await;
        assert_eq!(
            prompts.answered_elsewhere("q-7"),
            None,
            "asked again, it is new"
        );
    }

    /// A copy of a card shown in another of the owner's chats opens naming
    /// where it was asked; the card where it was asked does not.
    #[tokio::test]
    async fn a_card_copy_names_where_it_was_asked() {
        use crate::testing::{TestChannel, direct};
        let channel = Arc::new(TestChannel::new("synthetic").with_buttons(true));
        let prompts = Prompts::default();
        let conversation = direct("synthetic-user-1");
        let ask = approval_render::ApprovalAsk {
            command: "rm -rf build/",
            card: None,
            risk_level: RiskLevel::High,
            warnings: &[],
            permission_mode: PermissionMode::Default,
            one_time_only: true,
        };
        for asked_in in [Some("the app"), None] {
            let shown = prompts.approval_ask(channel.clone(), &conversation, &ask);
            let shown = async {
                match asked_in {
                    Some(place) => ASKED_IN.scope(place.to_string(), shown).await,
                    None => shown.await,
                }
            };
            let _ = tokio::time::timeout(Duration::from_millis(50), shown).await;
        }
        let prompts = channel.prompts();
        assert!(
            prompts[0]
                .text
                .starts_with("↪ Asked in the app. Answering here answers it there too.\n\n"),
            "{}",
            prompts[0].text
        );
        assert!(!prompts[1].text.contains("Asked in"), "{}", prompts[1].text);
    }

    #[tokio::test]
    async fn a_card_answered_elsewhere_says_so() {
        use crate::testing::{TestChannel, direct};
        let channel = Arc::new(
            TestChannel::new("synthetic")
                .with_buttons(true)
                .with_edits(true),
        );
        let prompts = Prompts::default();
        let conversation = direct("synthetic-user-1");
        let pages = ["Your assistant wants to run a command on your computer.".to_string()];
        let note = Arc::new(std::sync::Mutex::new(None));
        let mut ask = Box::pin(ANSWERED_ELSEWHERE.scope(
            note.clone(),
            prompts.ask(
                channel.clone(),
                &conversation,
                Kind::Approval,
                &pages,
                approval_choices(false, true),
                Duration::from_secs(60),
            ),
        ));
        assert!(
            tokio::time::timeout(Duration::from_millis(50), &mut ask)
                .await
                .is_err()
        );
        *note.lock().unwrap() = Some("✅ Allowed this once, from the app.".to_string());
        drop(ask);
        assert!(
            channel
                .wait_for(Duration::from_secs(2), |c| !c.edits().is_empty())
                .await
        );
        let edit = &channel.edits()[0];
        assert!(edit.text.contains("from the app"), "{}", edit.text);
        assert!(!edit.text.contains("Expired"), "{}", edit.text);
    }

    /// A waiting approval card gets one reminder before it expires.
    #[tokio::test]
    async fn a_waiting_approval_card_is_reminded_once_before_it_expires() {
        use crate::testing::{TestChannel, direct};
        let channel = Arc::new(
            TestChannel::new("synthetic")
                .with_buttons(true)
                .with_edits(true),
        );
        let prompts = Prompts::default();
        let conversation = direct("synthetic-user-1");
        let pages = ["Your assistant wants to run a command on your computer.".to_string()];
        let ask = prompts.ask(
            channel.clone(),
            &conversation,
            Kind::Approval,
            &pages,
            approval_choices(false, true),
            Duration::from_millis(300),
        );
        assert!(ask.await.is_err(), "nobody answered");
        let reminders: Vec<String> = channel
            .sent()
            .into_iter()
            .map(|sent| sent.message.text)
            .filter(|text| text.contains("Still waiting"))
            .collect();
        assert_eq!(reminders.len(), 1, "{reminders:?}");
    }

    fn labels(choices: Vec<ApprovalChoice>) -> Vec<String> {
        choices.into_iter().map(|c| c.label).collect()
    }

    #[test]
    fn approval_buttons_follow_the_grant_offered() {
        assert_eq!(
            labels(approval_choices(false, false)),
            ["Allow", "Always allow", "Deny"]
        );
        assert_eq!(
            labels(approval_choices(true, false)),
            ["Allow", "Allow until restart", "Deny"]
        );
        // A one-time grant offers nothing that persists.
        assert_eq!(labels(approval_choices(true, true)), ["Allow", "Deny"]);
    }

    #[test]
    fn autopilot_confirmation_can_be_sent_back_for_edits() {
        assert_eq!(
            labels(goal_choices(GoalConfirmationStyle::Standard)),
            ["Approve & activate", "Cancel"]
        );
        assert_eq!(
            labels(goal_choices(GoalConfirmationStyle::Autopilot)),
            ["Enable Autopilot", "Edit permissions", "Cancel"]
        );
    }

    #[test]
    fn choices_belong_to_their_kind() {
        assert!(response_for(Kind::Approval, "confirm").is_none());
        assert!(response_for(Kind::Goal(GoalConfirmationStyle::Standard), "always").is_none());
        assert!(matches!(
            response_for(Kind::Goal(GoalConfirmationStyle::Autopilot), "edit"),
            Some(ApprovalResponse::Deny)
        ));
    }

    #[test]
    fn a_goal_outcome_keeps_the_proposal() {
        let text = goal_outcome(
            "Post daily",
            GoalConfirmationStyle::Standard,
            "confirm",
            &ApprovalResponse::AllowOnce,
        );
        assert!(text.starts_with("Post daily\n\n✅ Goal approved"));
    }

    fn mcp_choices() -> Vec<ApprovalChoice> {
        vec![
            choice("ALLOW_ONCE", "Allow once"),
            choice("ALLOW_TOOL_ALWAYS", "Always allow this tool"),
            choice("ALLOW_RESOURCE_ALWAYS", "Always allow for this resource"),
            choice("ALLOW_AUDIENCE_ALWAYS", "Always allow for this audience"),
            choice("ALLOW_OWNER_ALWAYS", "Always allow for this owner"),
            choice("DENY_ONCE", "Deny once"),
        ]
    }

    #[tokio::test]
    async fn ask_choices_resolves_dynamic_server_choice_ids_and_rejects_unknown_ones() {
        use crate::testing::{TestChannel, direct};
        let channel = Arc::new(
            TestChannel::new("synthetic")
                .with_buttons(true)
                .with_edits(true),
        );
        let prompts = Arc::new(Prompts::default());
        let conversation = direct("synthetic-user-1");

        let prompts_task = prompts.clone();
        let channel_task = channel.clone();
        let conv_task = conversation.clone();
        let waiter = tokio::spawn(async move {
            prompts_task
                .ask_choices(
                    channel_task,
                    &conv_task,
                    "Confirm email to Alice Rivera",
                    "Send Q4 summary from Acme Corp to Alice Rivera?",
                    mcp_choices(),
                    Duration::from_secs(5),
                )
                .await
        });

        assert!(
            channel
                .wait_for(Duration::from_secs(2), |c| !c.prompts().is_empty())
                .await
        );
        let prompt = channel.prompts()[0].clone();
        assert_eq!(prompt.choices.len(), 6);
        assert!(prompt.text.contains("**Confirm email to Alice Rivera**"));
        assert!(prompt.text.contains("Acme Corp"));
        assert!(prompts.is_open(&prompt.id).await);

        // Legacy approval choice ids are NOT accepted on a dynamic prompt.
        assert!(prompts.answer(&prompt.id, "once").await.is_none());
        assert!(prompts.answer(&prompt.id, "FORGED_ACTION").await.is_none());
        assert!(prompts.is_open(&prompt.id).await);

        let answered = prompts
            .answer(&prompt.id, "ALLOW_RESOURCE_ALWAYS")
            .await
            .expect("valid dynamic choice must resolve");
        assert!(answered.approval);
        assert!(answered.label.contains("Always allow for this resource"));
        let (_, updated_text) = answered.update.expect("shown message updated");
        assert!(updated_text.contains("Always allow for this resource"));
        assert!(!prompts.is_open(&prompt.id).await);

        let selected = waiter.await.unwrap().unwrap();
        assert_eq!(selected.as_deref(), Some("ALLOW_RESOURCE_ALWAYS"));
    }

    #[tokio::test]
    async fn ask_choices_returns_exact_deny_once_id_when_selected() {
        use crate::testing::{TestChannel, direct};
        let channel = Arc::new(
            TestChannel::new("synthetic")
                .with_buttons(true)
                .with_edits(true),
        );
        let prompts = Arc::new(Prompts::default());
        let conversation = direct("synthetic-user-1");

        let prompts_task = prompts.clone();
        let channel_task = channel.clone();
        let conv_task = conversation.clone();
        let waiter = tokio::spawn(async move {
            prompts_task
                .ask_choices(
                    channel_task,
                    &conv_task,
                    "Confirm calendar edit",
                    "Update Acme Corp sync with Jordan Lee?",
                    mcp_choices(),
                    Duration::from_secs(5),
                )
                .await
        });

        assert!(
            channel
                .wait_for(Duration::from_secs(2), |c| !c.prompts().is_empty())
                .await
        );
        let prompt_id = channel.prompts()[0].id.clone();
        prompts
            .answer(&prompt_id, "DENY_ONCE")
            .await
            .expect("DENY_ONCE must resolve");

        let selected = waiter.await.unwrap().unwrap();
        assert_eq!(selected.as_deref(), Some("DENY_ONCE"));
    }

    #[tokio::test]
    async fn ask_choices_returns_none_and_expires_card_on_timeout() {
        use crate::testing::{TestChannel, direct};
        let channel = Arc::new(
            TestChannel::new("synthetic")
                .with_buttons(true)
                .with_edits(true),
        );
        let prompts = Prompts::default();
        let conversation = direct("synthetic-user-1");

        let selected = prompts
            .ask_choices(
                channel.clone(),
                &conversation,
                "Confirm drive share",
                "Share Acme Corp roadmap with Jordan Lee?",
                vec![
                    choice("ALLOW_ONCE", "Allow once"),
                    choice("DENY_ONCE", "Deny"),
                ],
                Duration::from_millis(50),
            )
            .await
            .expect("timeout returns Ok(None), not Err");
        assert_eq!(selected, None);

        assert!(
            channel
                .wait_for(Duration::from_secs(2), |c| !c.edits().is_empty())
                .await
        );
        assert!(channel.edits()[0].text.contains("Expired"));
        assert!(!prompts.is_open(&channel.prompts()[0].id).await);
    }

    #[tokio::test]
    async fn ask_choices_returns_none_and_marks_cancelled_when_cancelled() {
        use crate::testing::{TestChannel, direct};
        let channel = Arc::new(
            TestChannel::new("synthetic")
                .with_buttons(true)
                .with_edits(true),
        );
        let prompts = Arc::new(Prompts::default());
        let conversation = direct("synthetic-user-1");

        let prompts_task = prompts.clone();
        let channel_task = channel.clone();
        let conv_task = conversation.clone();
        let waiter = tokio::spawn(async move {
            prompts_task
                .ask_choices_with_id(
                    "elic-cancel-1",
                    channel_task,
                    &conv_task,
                    "Confirm action",
                    "Proceed for Alice Rivera?",
                    vec![choice("ALLOW_ONCE", "Allow once")],
                    Duration::from_secs(30),
                )
                .await
        });

        assert!(
            channel
                .wait_for(Duration::from_secs(2), |c| !c.prompts().is_empty())
                .await
        );
        assert!(prompts.cancel("elic-cancel-1").await);
        assert!(!prompts.cancel("elic-cancel-1").await);

        let selected = waiter.await.unwrap().unwrap();
        assert_eq!(selected, None);
        assert!(
            channel
                .wait_for(Duration::from_secs(2), |c| !c.edits().is_empty())
                .await
        );
        assert!(channel.edits()[0].text.contains("Cancelled"));
        assert!(!prompts.is_open("elic-cancel-1").await);
    }

    #[tokio::test]
    async fn legacy_approval_and_dynamic_choices_coexist_in_same_prompts_book() {
        use crate::testing::{TestChannel, direct};
        let channel = Arc::new(
            TestChannel::new("synthetic")
                .with_buttons(true)
                .with_edits(true),
        );
        let prompts = Arc::new(Prompts::default());
        let conversation = direct("synthetic-user-1");

        let p1 = prompts.clone();
        let c1 = channel.clone();
        let conv1 = conversation.clone();
        let legacy_waiter = tokio::spawn(async move {
            p1.ask(
                c1,
                &conv1,
                Kind::Approval,
                &["Run synthetic command".to_string()],
                approval_choices(false, false),
                Duration::from_secs(5),
            )
            .await
        });

        let p2 = prompts.clone();
        let c2 = channel.clone();
        let conv2 = conversation.clone();
        let dynamic_waiter = tokio::spawn(async move {
            p2.ask_choices_with_id(
                "dyn-1",
                c2,
                &conv2,
                "MCP Confirmation",
                "Allow Acme Corp call?",
                vec![
                    choice("ALLOW_ONCE", "Allow once"),
                    choice("ALLOW_TOOL_ALWAYS", "Allow tool always"),
                ],
                Duration::from_secs(5),
            )
            .await
        });

        assert!(
            channel
                .wait_for(Duration::from_secs(2), |c| c.prompts().len() == 2)
                .await
        );
        let legacy_id = channel
            .prompts()
            .into_iter()
            .find(|p| p.id != "dyn-1")
            .unwrap()
            .id;

        // Dynamic choice id does not work on legacy approval.
        assert!(prompts.answer(&legacy_id, "ALLOW_ONCE").await.is_none());
        // Legacy choice id works on legacy approval.
        prompts
            .answer(&legacy_id, "always")
            .await
            .expect("legacy always must resolve");
        // Dynamic choice id works on dynamic prompt.
        prompts
            .answer("dyn-1", "ALLOW_TOOL_ALWAYS")
            .await
            .expect("dynamic choice must resolve");

        assert!(matches!(
            legacy_waiter.await.unwrap().unwrap(),
            ApprovalResponse::AllowAlways
        ));
        assert_eq!(
            dynamic_waiter.await.unwrap().unwrap().as_deref(),
            Some("ALLOW_TOOL_ALWAYS")
        );
    }

    #[tokio::test]
    async fn ask_choices_rejects_empty_choices() {
        use crate::testing::{TestChannel, direct};
        let channel = Arc::new(TestChannel::new("synthetic").with_buttons(true));
        let prompts = Prompts::default();
        let conversation = direct("synthetic-user-1");
        let err = prompts
            .ask_choices(
                channel,
                &conversation,
                "Empty",
                "No options",
                vec![],
                Duration::from_secs(1),
            )
            .await
            .unwrap_err();
        assert!(err.to_string().contains("empty choices"));
    }
}

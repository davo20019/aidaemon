//! Approvals as clients see them: the hub shows the gateway every card it
//! routes ([`ApprovalTap`]), the gateway publishes it, and the first answer
//! wins, from a client or from the chat the card is also shown in. A later
//! answer gets `conflict` naming the winner. The answer goes back through
//! the hub to whoever asked (the kernel's owner-approval resolver), so the
//! run resumes exactly as it would from the chat.

use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use aidaemon_channels::approval_render::{ApprovalAsk, approval_use_session_button, card_headline};
use aidaemon_channels::hub::{
    ApprovalTap, ElicitationRequest, TapAnswer, TapClosed, TappedApproval,
};
use aidaemon_client_protocol as wire;
use aidaemon_client_protocol::{
    Approval, ApprovalChoice, ApprovalDecision, ApprovalOutcome, ErrorCode, Event, ProtocolError,
    ResolvedBy, Risk, is_deny_choice_id,
};
use aidaemon_tools::command_risk::RiskLevel;
use aidaemon_tools::semantics::{ApprovalKind, ApprovalResponse};
use tokio::sync::oneshot;

use crate::bus::now_ms;
use crate::{APP_CHANNEL, Publisher};

/// An approval the gateway asks for itself.
pub(crate) struct OwnAsk {
    pub session_id: String,
    pub summary: String,
    pub warnings: Vec<String>,
    pub risk: Risk,
    pub expires_at_ms: u64,
    pub not_from: Option<String>,
}

/// How many settled approvals are remembered for `conflict` replies.
const SETTLED_KEPT: usize = 512;

/// Where a client's answer to an open card goes: legacy 4-button cards answer
/// with an [`ApprovalResponse`], while dynamic multi-choice elicitation cards
/// answer with a selected choice id.
enum PendingAnswer {
    Legacy(oneshot::Sender<(ApprovalResponse, String)>),
    Elicitation(oneshot::Sender<ElicitationAnswer>),
}

/// Answer forwarded from [`Approvals::resolve_elicitation`] (or legacy deny)
/// back to the awaiting [`AppChannel::request_elicitation`] task.
pub(crate) struct ElicitationAnswer {
    pub choice_id: Option<String>,
    pub outcome: ApprovalOutcome,
    pub resolved_by: Option<ResolvedBy>,
}

struct Open {
    approval: Approval,
    /// Taken by the first client answer.
    answer: Option<PendingAnswer>,
    /// The client answer that won, and the device that gave it.
    answered: Option<(ApprovalOutcome, Option<String>)>,
    /// The paired device that asked, when only another one (or the owner
    /// at the computer) may approve.
    not_from: Option<String>,
    /// What raised the card: an e-ink device may answer only an agent's
    /// command cards.
    class: CardClass,
}

/// What raised a card, for who may answer it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CardClass {
    /// The agent asks to run a call (a command, a request, a tool use).
    AgentCommand,
    /// The agent asks something else (a goal, autopilot, a hand-off).
    AgentOther,
    /// The gateway asks for itself (a settings change from a client).
    Gateway,
}

#[derive(Default)]
struct Book {
    open: HashMap<String, Open>,
    settled: HashMap<String, ApprovalOutcome>,
    settled_order: VecDeque<String>,
}

/// The approvals open now, and those recently settled.
pub struct Approvals {
    book: Mutex<Book>,
    publisher: Publisher,
    boot: String,
    next: AtomicU64,
    presence: Presence,
}

/// How long after an app's last long-poll it still counts as connected (a
/// poll waits up to 25 s, then the next one starts).
const POLLED_WITHIN_MS: u64 = 45_000;

/// Whether an app is connected: its open sockets, and when one last
/// long-polled for events.
#[derive(Default)]
pub(crate) struct Presence {
    sockets: AtomicUsize,
    last_poll_ms: AtomicU64,
}

/// One open client socket, counted until dropped.
pub(crate) struct SocketOpen<'a>(&'a Presence);

impl Drop for SocketOpen<'_> {
    fn drop(&mut self) {
        self.0.sockets.fetch_sub(1, Ordering::Relaxed);
    }
}

impl Presence {
    /// A client socket opened; it counts until the guard drops.
    pub(crate) fn socket_open(&self) -> SocketOpen<'_> {
        self.sockets.fetch_add(1, Ordering::Relaxed);
        SocketOpen(self)
    }

    /// A client long-polled for events.
    pub(crate) fn polled(&self) {
        self.last_poll_ms.store(now_ms(), Ordering::Relaxed);
    }

    /// An app is connected now, or polled a moment ago.
    pub(crate) fn watched(&self) -> bool {
        self.sockets.load(Ordering::Relaxed) > 0
            || now_ms().saturating_sub(self.last_poll_ms.load(Ordering::Relaxed)) < POLLED_WITHIN_MS
    }
}

/// Who a client answer was given by, as the chat's card says it.
fn from_label(device: Option<&str>) -> String {
    match device {
        Some(device) => format!("from {device} (app)"),
        None => "from the app".to_string(),
    }
}

impl Approvals {
    pub(crate) fn new(publisher: Publisher, boot: String) -> Self {
        Self {
            book: Mutex::default(),
            publisher,
            boot,
            next: AtomicU64::new(1),
            presence: Presence::default(),
        }
    }

    /// Whether an app is connected (see [`Presence`]).
    pub(crate) fn presence(&self) -> &Presence {
        &self.presence
    }

    fn book(&self) -> std::sync::MutexGuard<'_, Book> {
        self.book.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Every approval waiting for an answer, oldest first.
    pub fn pending(&self) -> Vec<Approval> {
        let mut pending: Vec<Approval> = self
            .book()
            .open
            .values()
            .filter(|open| open.answered.is_none())
            .map(|open| open.approval.clone())
            .collect();
        pending.sort_by_key(|approval| approval.requested_at_ms);
        pending
    }

    /// Answer approval `id` from a client (`device_id`: the paired device,
    /// `None` for the owner's local token). The first answer wins; a `watch`
    /// may only deny above `ceiling`, and an approval only another device may
    /// give is denied, not approved, from the device that asked.
    pub fn resolve(
        &self,
        id: &str,
        decision: ApprovalDecision,
        device: Option<String>,
        device_id: Option<&str>,
        ceiling: Option<Risk>,
        eink: bool,
    ) -> Result<ApprovalOutcome, ProtocolError> {
        let mut book = self.book();
        if let Some(outcome) = book.settled.get(id) {
            return Err(already(*outcome));
        }
        let open = book.open.get_mut(id).ok_or_else(|| not_open(id))?;
        if let Some((outcome, _)) = open.answered {
            return Err(already(outcome));
        }
        if !open.approval.options.contains(&decision) {
            return Err(ProtocolError::new(
                ErrorCode::Invalid,
                format!("{decision:?} is not offered for this approval"),
            ));
        }
        if decision != ApprovalDecision::Deny
            && open.not_from.is_some()
            && open.not_from.as_deref() == device_id
        {
            return Err(ProtocolError::new(
                ErrorCode::Forbidden,
                "Approve this from another device, or on the computer the daemon runs on \
                     (denying it from here is fine)",
            ));
        }
        // An e-ink device (its page and browser are not trusted like an
        // app) may allow one call the agent asked for, once: never a
        // lasting grant, a settings change or another kind of card. A
        // device pairing card is High risk, above its ceiling below.
        if eink
            && decision != ApprovalDecision::Deny
            && (decision != ApprovalDecision::ApproveOnce || open.class != CardClass::AgentCommand)
        {
            return Err(ProtocolError::new(
                ErrorCode::Forbidden,
                "Answer this on your phone or computer: this e-ink device may only allow a \
                     single call once (denying it from here is fine)",
            ));
        }
        if let Some(ceiling) = ceiling
            && decision != ApprovalDecision::Deny
            && open.approval.risk > ceiling
        {
            return Err(ProtocolError::new(
                ErrorCode::Forbidden,
                "This approval is above what this device may allow: open it on your phone \
                     or computer (denying it from here is fine)",
            ));
        }
        let Some(answer) = open.answer.take() else {
            return Err(ProtocolError::new(
                ErrorCode::Conflict,
                "This approval is already being settled",
            ));
        };
        match answer {
            PendingAnswer::Legacy(tx) => {
                let outcome = ApprovalOutcome::from_decision(decision);
                if tx
                    .send((response_of(decision), from_label(device.as_deref())))
                    .is_err()
                {
                    // The card closed meanwhile; its close names the outcome.
                    return Err(ProtocolError::new(
                        ErrorCode::Conflict,
                        "This approval was settled before the answer arrived",
                    ));
                }
                open.answered = Some((outcome, device));
                Ok(outcome)
            }
            PendingAnswer::Elicitation(tx) => {
                if decision != ApprovalDecision::Deny {
                    open.answer = Some(PendingAnswer::Elicitation(tx));
                    return Err(ProtocolError::new(
                        ErrorCode::Invalid,
                        "Use resolve_elicitation to pick one of this card's choices",
                    ));
                }
                let deny_choice = open
                    .approval
                    .choices
                    .iter()
                    .find(|c| is_deny_choice_id(&c.id))
                    .map(|c| c.id.clone());
                let resolved_by = Some(ResolvedBy {
                    channel: APP_CHANNEL.to_string(),
                    device: device.clone(),
                });
                if tx
                    .send(ElicitationAnswer {
                        choice_id: deny_choice,
                        outcome: ApprovalOutcome::Denied,
                        resolved_by,
                    })
                    .is_err()
                {
                    return Err(ProtocolError::new(
                        ErrorCode::Conflict,
                        "This approval was settled before the answer arrived",
                    ));
                }
                open.answered = Some((ApprovalOutcome::Denied, device));
                Ok(ApprovalOutcome::Denied)
            }
        }
    }

    /// Answer a dynamic multi-choice elicitation card with one of its offered
    /// `choice_id` values. Enforces the same device, e-ink, and risk-ceiling
    /// checks as [`Self::resolve`]: denying is always permitted while allowing
    /// is gated by device trust.
    pub fn resolve_elicitation(
        &self,
        id: &str,
        choice_id: &str,
        device: Option<String>,
        device_id: Option<&str>,
        ceiling: Option<Risk>,
        eink: bool,
    ) -> Result<ApprovalOutcome, ProtocolError> {
        let mut book = self.book();
        if let Some(outcome) = book.settled.get(id) {
            return Err(already(*outcome));
        }
        let open = book.open.get_mut(id).ok_or_else(|| not_open(id))?;
        if let Some((outcome, _)) = open.answered {
            return Err(already(outcome));
        }
        if !open.approval.choices.iter().any(|c| c.id == choice_id) {
            return Err(ProtocolError::new(
                ErrorCode::Invalid,
                format!("Choice {choice_id:?} is not offered for this approval"),
            ));
        }
        let is_deny = is_deny_choice_id(choice_id);
        if !is_deny && open.not_from.is_some() && open.not_from.as_deref() == device_id {
            return Err(ProtocolError::new(
                ErrorCode::Forbidden,
                "Approve this from another device, or on the computer the daemon runs on \
                     (denying it from here is fine)",
            ));
        }
        if eink && !is_deny {
            return Err(ProtocolError::new(
                ErrorCode::Forbidden,
                "Answer this on your phone or computer: this e-ink device may only deny \
                     multi-choice prompts",
            ));
        }
        if let Some(ceiling) = ceiling
            && !is_deny
            && open.approval.risk > ceiling
        {
            return Err(ProtocolError::new(
                ErrorCode::Forbidden,
                "This approval is above what this device may allow: open it on your phone \
                     or computer (denying it from here is fine)",
            ));
        }
        let Some(answer) = open.answer.take() else {
            return Err(ProtocolError::new(
                ErrorCode::Conflict,
                "This approval is already being settled",
            ));
        };
        let PendingAnswer::Elicitation(tx) = answer else {
            open.answer = Some(answer);
            return Err(ProtocolError::new(
                ErrorCode::Invalid,
                "This approval is not a multi-choice elicitation",
            ));
        };
        let outcome = outcome_of_choice(choice_id);
        let resolved_by = Some(ResolvedBy {
            channel: APP_CHANNEL.to_string(),
            device: device.clone(),
        });
        if tx
            .send(ElicitationAnswer {
                choice_id: Some(choice_id.to_string()),
                outcome,
                resolved_by,
            })
            .is_err()
        {
            return Err(ProtocolError::new(
                ErrorCode::Conflict,
                "This approval was settled before the answer arrived",
            ));
        }
        open.answered = Some((outcome, device));
        Ok(outcome)
    }

    /// What open card `id` asks a phone's key for, when a phone of this
    /// caller may allow it at all.
    pub(crate) fn unlock_asked(
        &self,
        id: &str,
        ceiling: Option<Risk>,
        eink: bool,
    ) -> Result<wire::CardAction, ProtocolError> {
        let book = self.book();
        if let Some(outcome) = book.settled.get(id) {
            return Err(already(*outcome));
        }
        let open = book.open.get(id).ok_or_else(|| not_open(id))?;
        if let Some((outcome, _)) = open.answered {
            return Err(already(outcome));
        }
        if eink || ceiling.is_some_and(|ceiling| open.approval.risk > ceiling) {
            return Err(ProtocolError::new(
                ErrorCode::Forbidden,
                "This device may not approve unlocking the Mac (denying it from here is fine)",
            ));
        }
        match open.approval.card.as_ref().map(|card| &card.action) {
            Some(action @ (wire::CardAction::SetUpUnlock | wire::CardAction::Unlock { .. })) => {
                Ok(action.clone())
            }
            _ => Err(ProtocolError::new(
                ErrorCode::Invalid,
                "This approval is not about unlocking the Mac",
            )),
        }
    }

    /// The Mac's guard took what a phone's key made for card `id`: allow it.
    /// The one way such a card is allowed.
    pub(crate) fn unlock_allowed(
        &self,
        id: &str,
        device: Option<String>,
    ) -> Result<ApprovalOutcome, ProtocolError> {
        let mut book = self.book();
        if let Some(outcome) = book.settled.get(id) {
            return Err(already(*outcome));
        }
        let open = book.open.get_mut(id).ok_or_else(|| not_open(id))?;
        let sent = match open.answer.take() {
            Some(PendingAnswer::Legacy(tx)) => tx
                .send((ApprovalResponse::AllowOnce, from_label(device.as_deref())))
                .is_ok(),
            _ => false,
        };
        if !sent {
            return Err(ProtocolError::new(
                ErrorCode::Conflict,
                "This approval was settled before the answer arrived",
            ));
        }
        open.answered = Some((ApprovalOutcome::ApprovedOnce, device));
        Ok(ApprovalOutcome::ApprovedOnce)
    }

    /// Show card `id` again with a new message to sign: the guard takes one
    /// answer per message, and the last one was refused.
    pub(crate) fn unlock_asked_again(&self, id: &str, message: String) {
        let mut book = self.book();
        let Some(open) = book.open.get_mut(id).filter(|open| open.answer.is_some()) else {
            return;
        };
        if let Some(card) = &mut open.approval.card {
            card.action = wire::CardAction::Unlock { message };
        }
        let approval = open.approval.clone();
        drop(book);
        self.publisher.publish(
            Some(approval.session_id.clone()),
            Event::ApprovalRequested { approval },
        );
    }

    /// Whether card `id` still waits for an answer.
    pub(crate) fn waits(&self, id: &str) -> bool {
        self.book()
            .open
            .get(id)
            .is_some_and(|open| open.answer.is_some())
    }

    /// Open a dynamic multi-choice elicitation card (e.g. an MCP confirmation
    /// challenge with server-rendered Markdown and arbitrary choices) for
    /// clients on `req.session_id`.
    pub(crate) fn open_elicitation(
        &self,
        req: &ElicitationRequest,
    ) -> (String, oneshot::Receiver<ElicitationAnswer>) {
        let id = format!(
            "{}-e{}",
            self.boot,
            self.next.fetch_add(1, Ordering::Relaxed)
        );
        let summary = if req.title.trim().is_empty() {
            format!("Confirm {} on {}", req.tool_name, req.server_name)
        } else {
            req.title.trim().to_string()
        };
        let body_markdown =
            (!req.body_markdown.trim().is_empty()).then(|| req.body_markdown.clone());
        let choices = req
            .choices
            .iter()
            .map(|c| ApprovalChoice {
                id: c.id.clone(),
                label: c.label.clone(),
            })
            .collect();
        let approval = Approval {
            id: id.clone(),
            session_id: req.session_id.clone(),
            kind: wire::ApprovalKind::Elicitation,
            risk: Risk::Medium,
            summary,
            detail: None,
            card: None,
            warnings: Vec::new(),
            // Older clients that predate protocol 1.85 still see a safe Deny action.
            options: vec![ApprovalDecision::Deny],
            choices,
            body_markdown,
            requested_at_ms: now_ms(),
            expires_at_ms: req.expires_at_ms,
            channel: None,
        };
        let (answer, answered) = oneshot::channel();
        self.book().open.insert(
            id.clone(),
            Open {
                approval: approval.clone(),
                answer: Some(PendingAnswer::Elicitation(answer)),
                answered: None,
                not_from: None,
                class: CardClass::AgentOther,
            },
        );
        self.publisher.publish(
            Some(approval.session_id.clone()),
            Event::ApprovalRequested { approval },
        );
        (id, answered)
    }

    /// Settle an open elicitation card with a final outcome.
    pub(crate) fn settle_elicitation(
        &self,
        id: &str,
        outcome: ApprovalOutcome,
        resolved_by: Option<ResolvedBy>,
    ) {
        let mut book = self.book();
        let Some(open) = book.open.remove(id) else {
            return;
        };
        book.settled.insert(id.to_string(), outcome);
        book.settled_order.push_back(id.to_string());
        while book.settled_order.len() > SETTLED_KEPT {
            if let Some(old) = book.settled_order.pop_front() {
                book.settled.remove(&old);
            }
        }
        drop(book);
        self.publisher.publish(
            Some(open.approval.session_id.clone()),
            Event::ApprovalResolved {
                approval_id: id.to_string(),
                outcome,
                resolved_by,
            },
        );
    }

    /// Settle an open elicitation card whose caller stopped waiting (timeout
    /// or cancellation).
    pub(crate) fn settle_elicitation_unanswered(&self, id: &str) {
        let outcome = {
            let book = self.book();
            let Some(open) = book.open.get(id) else {
                return;
            };
            let expired = open
                .approval
                .expires_at_ms
                .is_some_and(|at| now_ms().saturating_add(1_000) >= at);
            if expired {
                ApprovalOutcome::Expired
            } else {
                ApprovalOutcome::Withdrawn
            }
        };
        self.settle_elicitation(id, outcome, None);
    }

    /// Ask the owner from the gateway itself (a settings change from a
    /// client): shown and answered like any card. `not_from`: the paired
    /// device that asked, which may then only deny. The answer arrives on
    /// the receiver; the caller settles the card with [`Self::settle`].
    pub(crate) fn ask(
        &self,
        ask: OwnAsk,
    ) -> (String, oneshot::Receiver<(ApprovalResponse, String)>) {
        let id = format!(
            "{}-a{}",
            self.boot,
            self.next.fetch_add(1, Ordering::Relaxed)
        );
        let approval = Approval {
            id: id.clone(),
            session_id: ask.session_id,
            kind: wire::ApprovalKind::Command,
            risk: ask.risk,
            summary: ask.summary,
            detail: None,
            card: None,
            warnings: ask.warnings,
            options: vec![ApprovalDecision::ApproveOnce, ApprovalDecision::Deny],
            choices: Vec::new(),
            body_markdown: None,
            requested_at_ms: now_ms(),
            expires_at_ms: Some(ask.expires_at_ms),
            channel: None,
        };
        let (answer, answered) = oneshot::channel();
        self.book().open.insert(
            id.clone(),
            Open {
                approval: approval.clone(),
                answer: Some(PendingAnswer::Legacy(answer)),
                answered: None,
                not_from: ask.not_from,
                class: CardClass::Gateway,
            },
        );
        self.publisher.publish(
            Some(approval.session_id.clone()),
            Event::ApprovalRequested { approval },
        );
        (id, answered)
    }

    /// Settle a card [`Self::ask`] opened: answered, or out of time.
    pub(crate) fn settle(&self, id: &str, answer: Option<(ApprovalResponse, String)>) {
        let how = match answer {
            Some((response, by)) => TapClosed::Answered { response, by },
            None => TapClosed::Unanswered,
        };
        self.closed(id, how);
    }

    /// Settle approvals a previous daemon process left open in the log:
    /// cards do not survive a restart, so they were withdrawn unanswered.
    pub(crate) fn withdraw_stale(&self, ids: Vec<(String, Option<String>)>) {
        for (id, session_id) in ids {
            self.publisher.publish(
                session_id,
                Event::ApprovalResolved {
                    approval_id: id,
                    outcome: ApprovalOutcome::Withdrawn,
                    resolved_by: None,
                },
            );
        }
    }
}

fn not_open(id: &str) -> ProtocolError {
    ProtocolError::new(ErrorCode::NotFound, format!("No approval {id} is open"))
}

fn already(outcome: ApprovalOutcome) -> ProtocolError {
    let name = serde_json::to_value(outcome)
        .ok()
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_default();
    ProtocolError::new(
        ErrorCode::Conflict,
        format!("This approval was already settled: {name}"),
    )
}

fn response_of(decision: ApprovalDecision) -> ApprovalResponse {
    match decision {
        ApprovalDecision::ApproveOnce => ApprovalResponse::AllowOnce,
        ApprovalDecision::ApproveSession => ApprovalResponse::AllowSession,
        ApprovalDecision::ApproveAlways => ApprovalResponse::AllowAlways,
        ApprovalDecision::Deny => ApprovalResponse::Deny,
    }
}

fn outcome_of(response: &ApprovalResponse) -> ApprovalOutcome {
    match response {
        ApprovalResponse::AllowOnce => ApprovalOutcome::ApprovedOnce,
        ApprovalResponse::AllowSession => ApprovalOutcome::ApprovedSession,
        ApprovalResponse::AllowAlways => ApprovalOutcome::ApprovedAlways,
        ApprovalResponse::Deny => ApprovalOutcome::Denied,
    }
}

pub(crate) fn outcome_of_choice(choice_id: &str) -> ApprovalOutcome {
    if is_deny_choice_id(choice_id) {
        ApprovalOutcome::Denied
    } else if choice_id.to_ascii_uppercase().contains("ALWAYS") {
        // Machine protocol token (e.g. ALLOW_TOOL_ALWAYS, ALLOW_RESOURCE_ALWAYS).
        ApprovalOutcome::ApprovedAlways
    } else {
        ApprovalOutcome::ApprovedOnce
    }
}

pub(crate) fn risk_of(level: RiskLevel) -> Risk {
    match level {
        RiskLevel::Safe => Risk::Low,
        RiskLevel::Medium => Risk::Medium,
        RiskLevel::High => Risk::High,
        RiskLevel::Critical => Risk::Critical,
    }
}

/// The answers a card offers: the same buttons the chat shows.
fn options(kind: ApprovalKind, ask: &ApprovalAsk<'_>) -> Vec<ApprovalDecision> {
    use ApprovalDecision::*;
    if ask
        .card
        .is_some_and(|card| card.action.only_a_phone_allows())
    {
        return vec![Deny];
    }
    match kind {
        ApprovalKind::GoalConfirmation | ApprovalKind::AutopilotConfirmation => {
            vec![ApproveOnce, Deny]
        }
        ApprovalKind::CommandOnce | ApprovalKind::Handoff => vec![ApproveOnce, Deny],
        ApprovalKind::Command if ask.one_time_only => vec![ApproveOnce, Deny],
        ApprovalKind::Command => {
            if approval_use_session_button(ask.permission_mode, ask.risk_level) {
                vec![ApproveOnce, ApproveSession, Deny]
            } else {
                vec![ApproveOnce, ApproveAlways, Deny]
            }
        }
    }
}

fn card_of(card: &aidaemon_core::ApprovalCard) -> wire::ApprovalCard {
    use aidaemon_core::{AskReason, CardAction, HighImpact};
    wire::ApprovalCard {
        asked_by: card.asked_by.clone(),
        run: card.run.clone(),
        action: match &card.action {
            CardAction::Command {
                line,
                title,
                looks_inside,
            } => wire::CardAction::Command {
                line: line.clone(),
                title: title.clone(),
                looks_inside: looks_inside.clone(),
            },
            CardAction::OpenLocalSite { site, once_minutes } => wire::CardAction::OpenLocalSite {
                site: site.clone(),
                once_minutes: *once_minutes,
            },
            CardAction::Use { what, detail } => wire::CardAction::Use {
                what: what.clone(),
                detail: detail.clone(),
            },
            CardAction::TakeOver {
                surface_id,
                what,
                site,
                keeps_sign_in,
                ..
            } => wire::CardAction::TakeOver {
                surface_id: surface_id.clone(),
                what: what.clone(),
                site: site.clone(),
                keeps_sign_in: *keeps_sign_in,
            },
            CardAction::ClickOnSite { site, target } => wire::CardAction::ClickOnSite {
                site: site.clone(),
                target: target.clone(),
            },
            CardAction::SetUpUnlock => wire::CardAction::SetUpUnlock,
            CardAction::Unlock { message, .. } => wire::CardAction::Unlock {
                message: message.clone(),
            },
            _ => wire::CardAction::Unknown,
        },
        reason: card.reason.as_ref().map(|reason| match reason {
            AskReason::ReadOutsideContent { check_says } => wire::AskReason::ReadOutsideContent {
                check_says: check_says.clone(),
            },
            AskReason::AfterADecline { .. } => wire::AskReason::AfterADecline,
            _ => wire::AskReason::Unknown,
        }),
        impact: card.impact.as_ref().map(|impact| match impact {
            HighImpact::Deletes { targets } => wire::Impact::Deletes {
                targets: targets.clone(),
            },
            HighImpact::Sends => wire::Impact::Sends,
            HighImpact::Spends => wire::Impact::Spends,
            HighImpact::WritesOutsideWorkArea => wire::Impact::WritesOutsideWorkArea,
            _ => wire::Impact::Unknown,
        }),
    }
}

/// The exact thing a card's action would run, for `detail`.
fn detail_of(card: &aidaemon_core::ApprovalCard) -> Option<String> {
    match &card.action {
        aidaemon_core::CardAction::Command { line, .. } => Some(line.clone()),
        aidaemon_core::CardAction::OpenLocalSite { site, .. } => Some(site.clone()),
        aidaemon_core::CardAction::Use { detail, .. } => detail.clone(),
        // Clients older than protocol 1.34 read the card's action as
        // unknown and show this detail under the headline: the target and
        // what the longer answer covers.
        aidaemon_core::CardAction::ClickOnSite { site, target } => {
            let scope = aidaemon_channels::approval_render::click_on_site_scope(site);
            Some(match target {
                Some(target) => format!("{target}\n{scope}"),
                None => scope,
            })
        }
        _ => None,
    }
}

/// Legacy display text is not an authority subject. Keep the entire prompt in
/// the detail whenever it cannot safely fit a short, single-line heading.
fn legacy_display(display: &str) -> (String, Option<String>) {
    let first = display
        .split(['\n', '\r'])
        .next()
        .unwrap_or_default()
        .trim();
    let short = first.chars().count() <= 100 && !first.is_empty();
    if !display.contains(['\n', '\r']) && short && display.chars().count() <= 100 {
        return (display.to_owned(), None);
    }
    let heading = if short { first } else { "Review this request" };
    (heading.to_owned(), Some(display.to_owned()))
}

fn approval_of(id: String, tapped: &TappedApproval<'_>) -> Approval {
    let ask = &tapped.ask;
    let (summary, detail, card) = match ask.card {
        Some(card) => (card_headline(card), detail_of(card), Some(card_of(card))),
        None => {
            let (summary, detail) = legacy_display(ask.command);
            (summary, detail, None)
        }
    };
    Approval {
        id,
        session_id: tapped.session_id.to_string(),
        kind: match tapped.kind {
            ApprovalKind::Command | ApprovalKind::CommandOnce => wire::ApprovalKind::Command,
            ApprovalKind::Handoff => wire::ApprovalKind::Handoff,
            ApprovalKind::GoalConfirmation => wire::ApprovalKind::GoalConfirmation,
            ApprovalKind::AutopilotConfirmation => wire::ApprovalKind::AutopilotConfirmation,
        },
        risk: risk_of(ask.risk_level),
        summary,
        detail,
        card,
        warnings: ask.warnings.to_vec(),
        options: options(tapped.kind, ask),
        choices: Vec::new(),
        body_markdown: None,
        requested_at_ms: now_ms(),
        expires_at_ms: tapped.expires_at_ms,
        channel: (tapped.channel != APP_CHANNEL).then(|| tapped.channel.clone()),
    }
}

impl ApprovalTap for Approvals {
    fn opened(&self, tapped: &TappedApproval<'_>) -> (String, TapAnswer) {
        let id = format!(
            "{}-a{}",
            self.boot,
            self.next.fetch_add(1, Ordering::Relaxed)
        );
        let approval = approval_of(id.clone(), tapped);
        let (answer, answered) = oneshot::channel();
        self.book().open.insert(
            id.clone(),
            Open {
                approval: approval.clone(),
                answer: Some(PendingAnswer::Legacy(answer)),
                answered: None,
                not_from: None,
                class: match tapped.kind {
                    ApprovalKind::Command | ApprovalKind::CommandOnce => CardClass::AgentCommand,
                    ApprovalKind::Handoff
                    | ApprovalKind::GoalConfirmation
                    | ApprovalKind::AutopilotConfirmation => CardClass::AgentOther,
                },
            },
        );
        self.publisher.publish(
            Some(approval.session_id.clone()),
            Event::ApprovalRequested { approval },
        );
        (id, answered)
    }

    fn closed(&self, id: &str, how: TapClosed) {
        let mut book = self.book();
        let Some(open) = book.open.remove(id) else {
            return;
        };
        let (outcome, resolved_by) = match how {
            TapClosed::Answered { response, by } => {
                let outcome = outcome_of(&response);
                let resolved_by = match &open.answered {
                    Some((_, device)) => ResolvedBy {
                        channel: APP_CHANNEL.to_string(),
                        device: device.clone(),
                    },
                    None => ResolvedBy {
                        channel: by,
                        device: None,
                    },
                };
                (outcome, Some(resolved_by))
            }
            TapClosed::Unanswered => {
                // Out of time, or the asker stopped waiting first.
                let expired = open
                    .approval
                    .expires_at_ms
                    .is_some_and(|at| now_ms().saturating_add(1_000) >= at);
                let outcome = if expired {
                    ApprovalOutcome::Expired
                } else {
                    ApprovalOutcome::Withdrawn
                };
                (outcome, None)
            }
        };
        book.settled.insert(id.to_string(), outcome);
        book.settled_order.push_back(id.to_string());
        while book.settled_order.len() > SETTLED_KEPT {
            if let Some(old) = book.settled_order.pop_front() {
                book.settled.remove(&old);
            }
        }
        drop(book);
        self.publisher.publish(
            Some(open.approval.session_id.clone()),
            Event::ApprovalResolved {
                approval_id: id.to_string(),
                outcome,
                resolved_by,
            },
        );
    }

    fn watched(&self) -> bool {
        self.presence.watched()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approvals() -> Approvals {
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        Approvals::new(Publisher(tx), "t".into())
    }

    fn own(not_from: Option<&str>) -> OwnAsk {
        OwnAsk {
            session_id: "app:settings".into(),
            summary: "Raise the owner's default authority".into(),
            warnings: Vec::new(),
            risk: Risk::High,
            expires_at_ms: now_ms() + 60_000,
            not_from: not_from.map(str::to_string),
        }
    }

    #[test]
    fn legacy_prompts_preserve_every_byte_without_long_headings() {
        for display in [
            "x".repeat(5000),
            "Review the call\rcomplete tail".into(),
            format!("{}short action", " ".repeat(200)),
            "Review the call\n```js\nexecute();\n```\ncomplete tail".into(),
            format!("{}\ncomplete tail", "é".repeat(200)),
        ] {
            let tapped = TappedApproval {
                session_id: "app:synthetic-session",
                channel: APP_CHANNEL.into(),
                ask: ApprovalAsk {
                    command: &display,
                    card: None,
                    risk_level: RiskLevel::Medium,
                    warnings: &[],
                    permission_mode: Default::default(),
                    one_time_only: true,
                },
                kind: ApprovalKind::CommandOnce,
                expires_at_ms: None,
            };
            let approval = approval_of("test".into(), &tapped);
            assert_eq!(approval.detail.as_deref(), Some(display.as_str()));
            assert!(approval.summary.chars().count() <= 100);
            assert!(!approval.summary.contains(['\n', '\r']));
        }
        assert_eq!(legacy_display("Open a page"), ("Open a page".into(), None));
    }

    #[test]
    fn unsupported_decisions_do_not_consume_the_pending_answer() {
        let book = approvals();
        let (id, mut answer) = book.ask(own(None));
        for decision in [
            ApprovalDecision::ApproveSession,
            ApprovalDecision::ApproveAlways,
        ] {
            let error = book
                .resolve(&id, decision, None, None, None, false)
                .unwrap_err();
            assert_eq!(error.code, ErrorCode::Invalid);
            assert!(answer.try_recv().is_err());
            assert_eq!(book.pending().len(), 1);
        }
        book.resolve(&id, ApprovalDecision::ApproveOnce, None, None, None, false)
            .unwrap();
        assert!(matches!(
            answer.try_recv(),
            Ok((ApprovalResponse::AllowOnce, _))
        ));
    }

    #[test]
    fn the_device_that_asked_may_only_deny_when_another_must_approve() {
        let book = approvals();
        let (id, mut answer) = book.ask(own(Some("dv-1")));
        let refused = book
            .resolve(
                &id,
                ApprovalDecision::ApproveOnce,
                None,
                Some("dv-1"),
                None,
                false,
            )
            .unwrap_err();
        assert_eq!(refused.code, ErrorCode::Forbidden);
        assert!(answer.try_recv().is_err(), "nothing was answered");
        book.resolve(
            &id,
            ApprovalDecision::ApproveOnce,
            None,
            Some("dv-2"),
            None,
            false,
        )
        .unwrap();
        assert!(matches!(
            answer.try_recv(),
            Ok((ApprovalResponse::AllowOnce, _))
        ));
        book.settle(&id, Some((ApprovalResponse::AllowOnce, "app".into())));
        assert!(book.pending().is_empty());
    }

    #[test]
    fn a_click_on_site_card_goes_out_typed_with_a_detail_for_older_clients() {
        let card = aidaemon_core::ApprovalCard::new(aidaemon_core::CardAction::ClickOnSite {
            site: "https://shop.acme.example".into(),
            target: Some("button#checkout".into()),
        });
        assert_eq!(
            card_of(&card).action,
            wire::CardAction::ClickOnSite {
                site: "https://shop.acme.example".into(),
                target: Some("button#checkout".into()),
            }
        );
        let detail = detail_of(&card).unwrap();
        assert!(detail.starts_with("button#checkout\n"), "{detail}");
        assert!(detail.contains("https://shop.acme.example"), "{detail}");
    }

    #[test]
    fn the_owners_local_token_approves_and_the_asker_may_deny() {
        let book = approvals();
        let (id, _answer) = book.ask(own(Some("dv-1")));
        book.resolve(&id, ApprovalDecision::ApproveOnce, None, None, None, false)
            .unwrap();
        let (id, mut answer) = book.ask(own(Some("dv-1")));
        book.resolve(&id, ApprovalDecision::Deny, None, Some("dv-1"), None, false)
            .unwrap();
        assert!(matches!(answer.try_recv(), Ok((ApprovalResponse::Deny, _))));
    }

    /// An agent's command card, as the hub tap would open it.
    fn agent_command(
        book: &Approvals,
        risk: Risk,
    ) -> (String, oneshot::Receiver<(ApprovalResponse, String)>) {
        let (id, answered) = book.ask(OwnAsk { risk, ..own(None) });
        let mut open = book.book();
        let card = open.open.get_mut(&id).unwrap();
        card.class = CardClass::AgentCommand;
        card.approval.options = vec![
            ApprovalDecision::ApproveOnce,
            ApprovalDecision::ApproveSession,
            ApprovalDecision::ApproveAlways,
            ApprovalDecision::Deny,
        ];
        drop(open);
        (id, answered)
    }

    #[test]
    fn an_eink_device_allows_one_agent_call_once_and_nothing_else() {
        let book = approvals();
        let medium = Some(Risk::Medium);
        // A settings card the gateway asks for: deny only.
        let (id, _answer) = book.ask(OwnAsk {
            risk: Risk::Low,
            ..own(None)
        });
        let refused = book
            .resolve(
                &id,
                ApprovalDecision::ApproveOnce,
                None,
                Some("dv-k"),
                medium,
                true,
            )
            .unwrap_err();
        assert_eq!(refused.code, ErrorCode::Forbidden);
        book.resolve(
            &id,
            ApprovalDecision::Deny,
            None,
            Some("dv-k"),
            medium,
            true,
        )
        .unwrap();
        // An agent's command card: once, never a lasting grant.
        let (id, mut answer) = agent_command(&book, Risk::Medium);
        for lasting in [
            ApprovalDecision::ApproveSession,
            ApprovalDecision::ApproveAlways,
        ] {
            let refused = book
                .resolve(&id, lasting, None, Some("dv-k"), medium, true)
                .unwrap_err();
            assert_eq!(refused.code, ErrorCode::Forbidden);
        }
        book.resolve(
            &id,
            ApprovalDecision::ApproveOnce,
            None,
            Some("dv-k"),
            medium,
            true,
        )
        .unwrap();
        assert!(matches!(
            answer.try_recv(),
            Ok((ApprovalResponse::AllowOnce, _))
        ));
        // Above its ceiling (a device pairing card is High): deny only.
        let (id, _answer) = agent_command(&book, Risk::High);
        let refused = book
            .resolve(
                &id,
                ApprovalDecision::ApproveOnce,
                None,
                Some("dv-k"),
                medium,
                true,
            )
            .unwrap_err();
        assert_eq!(refused.code, ErrorCode::Forbidden);
    }

    /// A Full reader (a High ceiling) may allow a High agent call once, but
    /// never a Critical one, a lasting grant, or a card of another kind (a
    /// settings or pairing card, which the gateway asks itself).
    #[test]
    fn a_full_eink_device_allows_a_high_agent_call_once_and_nothing_more() {
        let book = approvals();
        let high = Some(Risk::High);
        let (id, mut answer) = agent_command(&book, Risk::High);
        let refused = book
            .resolve(
                &id,
                ApprovalDecision::ApproveAlways,
                None,
                Some("dv-k"),
                high,
                true,
            )
            .unwrap_err();
        assert_eq!(refused.code, ErrorCode::Forbidden);
        book.resolve(
            &id,
            ApprovalDecision::ApproveOnce,
            None,
            Some("dv-k"),
            high,
            true,
        )
        .unwrap();
        assert!(matches!(
            answer.try_recv(),
            Ok((ApprovalResponse::AllowOnce, _))
        ));
        let (id, _answer) = agent_command(&book, Risk::Critical);
        let refused = book
            .resolve(
                &id,
                ApprovalDecision::ApproveOnce,
                None,
                Some("dv-k"),
                high,
                true,
            )
            .unwrap_err();
        assert_eq!(refused.code, ErrorCode::Forbidden);
        // A High settings or pairing card the gateway asks for: deny only.
        let (id, _answer) = book.ask(own(None));
        let refused = book
            .resolve(
                &id,
                ApprovalDecision::ApproveOnce,
                None,
                Some("dv-k"),
                high,
                true,
            )
            .unwrap_err();
        assert_eq!(refused.code, ErrorCode::Forbidden);
    }

    #[test]
    fn dynamic_elicitation_card_renders_arbitrary_choices_and_resolves_selected_id() {
        use aidaemon_channels::hub::ElicitationChoiceItem;
        let book = approvals();
        let (resp_tx, _resp_rx) = oneshot::channel();
        let req = ElicitationRequest::new(
            "req-1",
            "app:synthetic-session",
            "google-gmail",
            "send_message",
            "Send email via Gmail",
            "**To:** alice@example.com\n\nSubject: Synthetic status",
            vec![
                ElicitationChoiceItem::new("ALLOW_ONCE", "Allow once"),
                ElicitationChoiceItem::new("ALLOW_TOOL_ALWAYS", "Always allow tool"),
                ElicitationChoiceItem::new("ALLOW_RESOURCE_ALWAYS", "Always allow resource"),
                ElicitationChoiceItem::new("ALLOW_AUDIENCE_ALWAYS", "Always allow audience"),
                ElicitationChoiceItem::new("ALLOW_OWNER_ALWAYS", "Always allow owner"),
                ElicitationChoiceItem::new("DENY_ONCE", "Deny"),
            ],
            Some(now_ms() + 60_000),
            resp_tx,
        );
        let (id, mut answer_rx) = book.open_elicitation(&req);
        let pending = book.pending();
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].kind, wire::ApprovalKind::Elicitation);
        assert_eq!(pending[0].choices.len(), 6);
        assert!(
            pending[0]
                .body_markdown
                .as_deref()
                .unwrap()
                .contains("alice@example.com")
        );

        // Reject unknown choice id without consuming the open card.
        let bad = book
            .resolve_elicitation(&id, "BOGUS", None, None, None, false)
            .unwrap_err();
        assert_eq!(bad.code, ErrorCode::Invalid);
        assert!(answer_rx.try_recv().is_err());

        // E-ink device cannot allow a multi-choice prompt.
        let eink_refused = book
            .resolve_elicitation(
                &id,
                "ALLOW_ONCE",
                None,
                Some("dv-k"),
                Some(Risk::Medium),
                true,
            )
            .unwrap_err();
        assert_eq!(eink_refused.code, ErrorCode::Forbidden);

        // Selecting ALLOW_RESOURCE_ALWAYS succeeds and returns the exact choice id.
        let outcome = book
            .resolve_elicitation(
                &id,
                "ALLOW_RESOURCE_ALWAYS",
                Some("Laptop".into()),
                None,
                None,
                false,
            )
            .unwrap();
        assert_eq!(outcome, ApprovalOutcome::ApprovedAlways);
        let answer = answer_rx.try_recv().unwrap();
        assert_eq!(answer.choice_id.as_deref(), Some("ALLOW_RESOURCE_ALWAYS"));
        assert_eq!(answer.outcome, ApprovalOutcome::ApprovedAlways);
        book.settle_elicitation(&id, answer.outcome, answer.resolved_by);
        assert!(book.pending().is_empty());
    }

    #[test]
    fn an_app_is_watching_while_its_socket_is_open_or_it_polled_a_moment_ago() {
        let book = approvals();
        assert!(!book.presence().watched(), "no app yet");
        let open = book.presence().socket_open();
        assert!(book.presence().watched());
        drop(open);
        assert!(!book.presence().watched(), "its socket closed");
        book.presence().polled();
        assert!(book.presence().watched(), "it long-polled just now");
        book.presence()
            .last_poll_ms
            .store(now_ms() - POLLED_WITHIN_MS - 1, Ordering::Relaxed);
        assert!(!book.presence().watched(), "its last poll was long ago");
    }

    #[test]
    fn legacy_client_can_still_deny_an_elicitation_card() {
        use aidaemon_channels::hub::ElicitationChoiceItem;
        let book = approvals();
        let (resp_tx, _resp_rx) = oneshot::channel();
        let req = ElicitationRequest::new(
            "req-2",
            "app:synthetic-session",
            "google-drive",
            "share_file",
            "Share Drive file",
            "Share **Q4 Plan** with Jordan Lee",
            vec![
                ElicitationChoiceItem::new("ALLOW_ONCE", "Allow once"),
                ElicitationChoiceItem::new("DENY_ONCE", "Deny"),
            ],
            None,
            resp_tx,
        );
        let (id, mut answer_rx) = book.open_elicitation(&req);
        let outcome = book
            .resolve(&id, ApprovalDecision::Deny, None, None, None, false)
            .unwrap();
        assert_eq!(outcome, ApprovalOutcome::Denied);
        let answer = answer_rx.try_recv().unwrap();
        assert_eq!(answer.choice_id.as_deref(), Some("DENY_ONCE"));
        book.settle_elicitation(&id, answer.outcome, answer.resolved_by);
        assert!(book.pending().is_empty());
    }
}

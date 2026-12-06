//! The owner's standing answers to a server's own confirmations.
//!
//! Some remote servers ask the owner before every call of a tool through
//! form elicitation and offer no lasting answer (Google's Workspace servers
//! ask before each item moved to the trash, with only "Allow once" and
//! "Don't allow"). One request then raises one card per item.
//!
//! When the host enables it, the card gains one more choice, "Allow for
//! this conversation": the server is sent its own allow-once answer and the
//! owner's grant of the tool's scope is kept for the conversation
//! ([`ScopedGrants`], the same grant "Allow this session" on the daemon's
//! own card records). Each later confirmation the server asks for that tool
//! in that conversation is answered allow-once without a card. The owner
//! always decides once: nothing is answered before a grant exists, and a
//! choice other than allow-once (a narrower scope, a deny) is never sent on
//! the owner's behalf.

use aidaemon_tools::semantics::{GrantLifetime, GrantOffer, ScopedGrants};

use super::proxied::ElicitationCall;
use crate::elicitation::{ElicitationChoice, ElicitationFormPrompt};

/// The answer id the form-elicitation spec gives "allow this one call"
/// (a protocol token, matched exactly).
pub const ALLOW_ONCE: &str = "ALLOW_ONCE";

/// The choice the host adds to a server's card: allow once now, and the
/// same for this tool for the rest of the conversation. Never sent to the
/// server ([`StandingConfirmations::settle`] maps it to [`ALLOW_ONCE`]).
pub const ALLOW_FOR_CONVERSATION: &str = "AIDAEMON_ALLOW_FOR_CONVERSATION";

/// Whether the owner's grants answer a server's confirmations for them.
#[derive(Debug, Clone, Copy)]
pub struct StandingConfirmations {
    enabled: bool,
}

impl StandingConfirmations {
    pub fn new(enabled: bool) -> Self {
        Self { enabled }
    }

    /// The answer to send without asking: the server's allow-once, when the
    /// owner allowed this tool for the conversation.
    pub fn answer(&self, call: &ElicitationCall, prompt: &ElicitationFormPrompt) -> Option<String> {
        (self.enabled
            && offers_allow_once(&prompt.choices)
            && ScopedGrants::for_session(&call.grants_session).covers(&call.scope))
        .then(|| ALLOW_ONCE.to_string())
    }

    /// The choices the card shows: the server's, with "Allow for this
    /// conversation" after its allow-once when that can be kept.
    pub fn choices(&self, prompt: &ElicitationFormPrompt) -> Vec<ElicitationChoice> {
        let mut choices = prompt.choices.clone();
        if self.enabled
            && let Some(at) = choices.iter().position(|c| c.id == ALLOW_ONCE)
            && !choices.iter().any(|c| c.id == ALLOW_FOR_CONVERSATION)
        {
            choices.insert(
                at + 1,
                ElicitationChoice::new(ALLOW_FOR_CONVERSATION, "Allow for this conversation"),
            );
        }
        choices
    }

    /// The answer to send the server for the owner's `choice_id`; choosing
    /// "Allow for this conversation" also keeps the grant.
    pub fn settle(&self, call: &ElicitationCall, choice_id: String) -> String {
        if choice_id != ALLOW_FOR_CONVERSATION {
            return choice_id;
        }
        ScopedGrants::for_session(&call.grants_session).grant(
            &GrantOffer::session(call.scope.clone()),
            GrantLifetime::Session,
        );
        ALLOW_ONCE.to_string()
    }
}

fn offers_allow_once(choices: &[ElicitationChoice]) -> bool {
    choices.iter().any(|c| c.id == ALLOW_ONCE)
}

#[cfg(test)]
mod tests {
    use super::*;
    use aidaemon_tools::semantics::GrantScope;
    use serde_json::json;

    fn call(grants_session: &str, tool: &str) -> ElicitationCall {
        ElicitationCall {
            session_id: grants_session.to_string(),
            grants_session: grants_session.to_string(),
            scope: GrantScope::ToolOnServer {
                server: "mail".into(),
                tool: tool.into(),
            },
        }
    }

    fn prompt(choices: &[(&str, &str)]) -> ElicitationFormPrompt {
        ElicitationFormPrompt {
            server_name: "mail".into(),
            tool_name: "trash_thread".into(),
            message: "Move this thread to the trash?".into(),
            question_title: "Allow?".into(),
            choices: choices
                .iter()
                .map(|(id, label)| ElicitationChoice::new(*id, *label))
                .collect(),
            request_state: "state".into(),
            exact_arguments: json!({ "threadId": "t-1" }),
        }
    }

    const ONCE_OR_DENY: &[(&str, &str)] =
        &[("ALLOW_ONCE", "Allow once"), ("DENY_ONCE", "Don't allow")];

    #[test]
    fn the_first_confirmation_is_asked_and_offers_the_conversation() {
        let standing = StandingConfirmations::new(true);
        let call = call("synthetic-conversation-1", "trash_thread");
        let prompt = prompt(ONCE_OR_DENY);
        assert_eq!(standing.answer(&call, &prompt), None);
        let ids: Vec<_> = standing
            .choices(&prompt)
            .into_iter()
            .map(|c| c.id)
            .collect();
        assert_eq!(ids, ["ALLOW_ONCE", ALLOW_FOR_CONVERSATION, "DENY_ONCE"]);
    }

    #[test]
    fn allowing_for_the_conversation_answers_that_tool_later() {
        let standing = StandingConfirmations::new(true);
        let trash = call("synthetic-conversation-2", "trash_thread");
        let prompt = prompt(ONCE_OR_DENY);
        assert_eq!(
            standing.settle(&trash, ALLOW_FOR_CONVERSATION.to_string()),
            ALLOW_ONCE
        );
        assert_eq!(
            standing.answer(&trash, &prompt).as_deref(),
            Some(ALLOW_ONCE)
        );

        // Another tool, or another conversation, still asks.
        assert_eq!(
            standing.answer(&call("synthetic-conversation-2", "send_message"), &prompt),
            None
        );
        assert_eq!(
            standing.answer(&call("synthetic-conversation-3", "trash_thread"), &prompt),
            None
        );
    }

    #[test]
    fn allow_once_and_deny_keep_nothing() {
        let standing = StandingConfirmations::new(true);
        let trash = call("synthetic-conversation-4", "trash_thread");
        assert_eq!(standing.settle(&trash, "ALLOW_ONCE".into()), "ALLOW_ONCE");
        assert_eq!(standing.settle(&trash, "DENY_ONCE".into()), "DENY_ONCE");
        assert_eq!(standing.answer(&trash, &prompt(ONCE_OR_DENY)), None);
    }

    #[test]
    fn a_server_without_allow_once_is_always_asked() {
        let standing = StandingConfirmations::new(true);
        let trash = call("synthetic-conversation-5", "trash_thread");
        standing.settle(&trash, ALLOW_FOR_CONVERSATION.to_string());
        let other = prompt(&[("approve", "Approve"), ("reject", "Reject")]);
        assert_eq!(standing.answer(&trash, &other), None);
        assert_eq!(standing.choices(&other).len(), 2);
    }

    #[test]
    fn turned_off_it_neither_offers_nor_answers() {
        let off = StandingConfirmations::new(false);
        let trash = call("synthetic-conversation-6", "trash_thread");
        StandingConfirmations::new(true).settle(&trash, ALLOW_FOR_CONVERSATION.to_string());
        let prompt = prompt(ONCE_OR_DENY);
        assert_eq!(off.answer(&trash, &prompt), None);
        assert_eq!(off.choices(&prompt).len(), 2);
    }
}

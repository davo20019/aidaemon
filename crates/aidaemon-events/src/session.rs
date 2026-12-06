//! Session ID parsing utilities.
//!
//! The codebase historically used stringly-typed session IDs with different
//! per-channel formats (and optional bot-name prefixes). Centralizing parsing
//! here reduces duplicated heuristics and keeps behavior consistent.

/// Returns the first well-known platform marker found inside `session_id`.
///
/// For multi-bot formats like "{bot}:slack:C123", this finds "slack:".
fn find_platform_substring(session_id: &str) -> Option<(&'static str, &str)> {
    // Keep this list small and explicit: only markers that are actually used
    // in session IDs today.
    for marker in ["slack:", "discord:", "telegram:"].into_iter() {
        if let Some(idx) = session_id.rfind(marker) {
            return Some((marker, &session_id[idx..]));
        }
    }
    None
}

/// What follows a Telegram chat's session id when the session is one topic
/// of a forum supergroup: `{chat session}#topic-{thread}`.
///
/// Each topic of a forum is its own conversation, so it gets its own
/// session. The part before the marker is exactly the chat's session id, so
/// every reader that wants the chat (its id, memory scope, group detection)
/// still finds it, and a direct message or a group without topics keeps the
/// session id it always had. `#` appears in no bot namespace (Telegram
/// usernames and the token fallback are letters, digits, `_` and `-`) and in
/// no chat id, and it is not the `:` that separates a namespace from the
/// chat, so the suffix never changes how the chat part splits.
pub const TELEGRAM_TOPIC_MARKER: &str = "#topic-";

/// The chat session part of a session id and its forum topic, if it names
/// one. A marker not followed by a whole number is not a topic.
fn split_telegram_topic(session_id: &str) -> (&str, Option<i64>) {
    match session_id.rsplit_once(TELEGRAM_TOPIC_MARKER) {
        Some((chat_session, topic)) => match topic.parse::<i64>() {
            Ok(topic) => (chat_session, Some(topic)),
            Err(_) => (session_id, None),
        },
        None => (session_id, None),
    }
}

/// The session id of a conversation in a Telegram chat: the chat's own
/// session id, plus the topic when the message came from a forum topic.
/// Without a topic (a direct message, a group without topics, a forum's
/// General topic) it is the chat's session id unchanged.
pub fn telegram_topic_session_id(chat_session_id: &str, topic: Option<i64>) -> String {
    match topic {
        Some(topic) => format!("{chat_session_id}{TELEGRAM_TOPIC_MARKER}{topic}"),
        None => chat_session_id.to_string(),
    }
}

/// The forum topic a Telegram session id names, if any: what a send for this
/// session sets as `message_thread_id` so it lands in that topic.
pub fn telegram_topic_from_session(session_id: &str) -> Option<i64> {
    let (chat_session, topic) = split_telegram_topic(session_id);
    // Only a Telegram chat session has topics.
    telegram_session_namespace_and_chat_id(chat_session)?;
    topic
}

/// Extract a Telegram chat ID from a session ID.
///
/// Supports, each optionally followed by a forum topic
/// ([`TELEGRAM_TOPIC_MARKER`]), which is not part of the chat:
/// - "12345" (single-bot legacy/default)
/// - "-10012345" (Telegram groups/supergroups are negative)
/// - "telegram:12345"
/// - "{bot}:12345" (multi-bot Telegram sessions)
/// - "bot:telegram:12345" (legacy pattern)
fn telegram_session_namespace_and_chat_id(session_id: &str) -> Option<(Option<&str>, i64)> {
    let (session_id, _topic) = split_telegram_topic(session_id);
    if let Some((marker, rest)) = find_platform_substring(session_id) {
        if marker != "telegram:" {
            return None;
        }
        let marker_idx = session_id.rfind(marker)?;
        let prefix = session_id[..marker_idx].trim_end_matches(':').trim();
        let chat_id = rest
            .strip_prefix("telegram:")
            .and_then(|s| s.trim().parse::<i64>().ok())?;
        let namespace = if prefix.is_empty() {
            None
        } else {
            Some(prefix)
        };
        return Some((namespace, chat_id));
    }

    // Legacy: "bot:telegram:12345" or "bot:12345"
    let stripped = session_id.strip_prefix("bot:").unwrap_or(session_id);

    // Plain numeric (legacy/default bot)
    if let Ok(chat_id) = stripped.trim().parse::<i64>() {
        return Some((None, chat_id));
    }

    // Heuristic: multi-bot sessions commonly look like "{username}:{chat_id}".
    // Only apply when no other platform marker exists.
    if stripped.contains("slack:") || stripped.contains("discord:") {
        return None;
    }

    let (prefix, suffix) = stripped.rsplit_once(':')?;
    let prefix = prefix.trim();
    if prefix.is_empty() {
        return None;
    }
    let chat_id = suffix.trim().parse::<i64>().ok()?;
    Some((Some(prefix), chat_id))
}

pub fn telegram_chat_id_from_session(session_id: &str) -> Option<i64> {
    telegram_session_namespace_and_chat_id(session_id).map(|(_, chat_id)| chat_id)
}

/// Stable authorization principal for a verified one-to-one channel identity.
/// Bot namespaces are delivery routes and deliberately do not participate in
/// the principal. Group/channel identities are not people and are never
/// inferred as owner principals.
pub fn stable_private_owner_principal_id(session_id: &str) -> Option<String> {
    let chat_id = telegram_chat_id_from_session(session_id)?;
    (chat_id > 0).then(|| format!("principal:telegram:{chat_id}"))
}

fn telegram_channel_namespace_and_chat_id(channel_id: &str) -> Option<(Option<&str>, i64)> {
    let stripped = channel_id.strip_prefix("telegram:")?;
    if let Ok(chat_id) = stripped.trim().parse::<i64>() {
        return Some((None, chat_id));
    }

    let (namespace, suffix) = stripped.rsplit_once(':')?;
    let namespace = namespace.trim();
    if namespace.is_empty() {
        return None;
    }
    let chat_id = suffix.trim().parse::<i64>().ok()?;
    Some((Some(namespace), chat_id))
}

/// Returns true when a stored channel id should be considered the same channel
/// as the current one. This preserves reads for legacy Telegram facts/episodes
/// (`telegram:{chat_id}`) after introducing namespaced multi-bot ids.
pub fn stored_channel_matches_current(stored_channel_id: &str, current_channel_id: &str) -> bool {
    if stored_channel_id == current_channel_id {
        return true;
    }

    let Some((stored_namespace, stored_chat_id)) =
        telegram_channel_namespace_and_chat_id(stored_channel_id)
    else {
        return false;
    };
    let Some((current_namespace, current_chat_id)) =
        telegram_channel_namespace_and_chat_id(current_channel_id)
    else {
        return false;
    };

    stored_chat_id == current_chat_id && stored_namespace.is_none() && current_namespace.is_some()
}

/// Derive a Telegram channel_id that preserves multi-bot namespaces.
///
/// A forum topic's session maps to its chat's channel: topics share the
/// chat's memory scope, as Slack threads share their channel's.
///
/// Returns:
/// - "telegram:{CHAT_ID}" for legacy/single-bot sessions
/// - "telegram:{BOT_NAMESPACE}:{CHAT_ID}" for multi-bot sessions
pub fn telegram_channel_id_from_session(session_id: &str) -> Option<String> {
    let (namespace, chat_id) = telegram_session_namespace_and_chat_id(session_id)?;
    match namespace {
        Some(prefix) => Some(format!("telegram:{}:{}", prefix, chat_id)),
        None => Some(format!("telegram:{}", chat_id)),
    }
}

/// Derive a canonical `channel_id` (used for memory scoping) from a session ID.
///
/// Returns platform-scoped IDs:
/// - Slack:    "slack:{CHANNEL_ID}"
/// - Discord:  "discord:dm:{ID}" / "discord:ch:{ID}"
/// - Telegram: "telegram:{CHAT_ID}" or "telegram:{BOT_NAMESPACE}:{CHAT_ID}"
/// - App:      "app:{ID}"
pub fn derive_channel_id_from_session(session_id: &str) -> Option<String> {
    if let Some(suffix) = session_id.strip_prefix("app:") {
        if suffix.trim().is_empty() {
            return None;
        }
        // A hypothetical Telegram bot literally named "app" with a numeric
        // chat id ("app:12345") must keep its Telegram channel mapping, so
        // fall through to the Telegram fallback instead of colliding.
        if suffix.trim().parse::<i64>().is_err() {
            return Some(session_id.to_string());
        }
    }

    if let Some((marker, rest)) = find_platform_substring(session_id) {
        match marker {
            "slack:" => {
                // "slack:C123" or "slack:C123:ts" -> "slack:C123"
                let mut it = rest.splitn(3, ':');
                let _slack = it.next()?;
                let channel = it.next()?;
                if channel.is_empty() {
                    return None;
                }
                return Some(format!("slack:{}", channel));
            }
            "discord:" => {
                // Keep "discord:dm:..." / "discord:ch:..." as-is (strip bot prefix).
                return Some(rest.to_string());
            }
            "telegram:" => {
                return telegram_channel_id_from_session(session_id);
            }
            _ => {}
        }
    }

    // Telegram fallback (numeric or "{bot}:{chat_id}")
    telegram_channel_id_from_session(session_id)
}

/// True if a session corresponds to a shared/group channel (vs a 1:1 DM).
///
/// Used to suppress noisy progress updates in shared channels.
pub fn is_group_session(session_id: &str) -> bool {
    if let Some((marker, rest)) = find_platform_substring(session_id) {
        match marker {
            "discord:" => {
                // "discord:ch:{id}" indicates a guild channel
                return rest.contains("discord:ch:");
            }
            "slack:" => {
                // Slack public/private channels start with C or G. DMs start with D.
                // Format: "slack:{channel_id}" or "slack:{channel_id}:{thread_ts}"
                if let Some(after) = rest.strip_prefix("slack:") {
                    return after.starts_with('C') || after.starts_with('G');
                }
            }
            "telegram:" => {
                if let Some(chat_id) = telegram_chat_id_from_session(rest) {
                    return chat_id < 0;
                }
            }
            _ => {}
        }
    }

    // Telegram fallback: negative chat IDs are groups/supergroups.
    if let Some(chat_id) = telegram_chat_id_from_session(session_id) {
        return chat_id < 0;
    }

    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn telegram_chat_id_parses_default_numeric() {
        assert_eq!(telegram_chat_id_from_session("12345"), Some(12345));
        assert_eq!(telegram_chat_id_from_session("-10012345"), Some(-10012345));
    }

    #[test]
    fn telegram_chat_id_parses_multi_bot() {
        assert_eq!(telegram_chat_id_from_session("mybot:12345"), Some(12345));
        assert_eq!(
            telegram_chat_id_from_session("mybot:-10012345"),
            Some(-10012345)
        );
    }

    #[test]
    fn telegram_chat_id_parses_explicit_marker() {
        assert_eq!(telegram_chat_id_from_session("telegram:12345"), Some(12345));
        assert_eq!(
            telegram_chat_id_from_session("bot:telegram:12345"),
            Some(12345)
        );
    }

    #[test]
    fn telegram_topic_sessions_keep_their_chat() {
        // Every chat form, with a topic: the chat id is the chat's, the
        // topic comes back, and the channel is the chat's.
        for (chat_session, chat_id, channel) in [
            ("-10012345", -10012345, "telegram:-10012345"),
            ("mybot:-10012345", -10012345, "telegram:mybot:-10012345"),
            ("telegram:-10012345", -10012345, "telegram:-10012345"),
            (
                "mybot:telegram:-10012345",
                -10012345,
                "telegram:mybot:-10012345",
            ),
            (
                "bot:telegram:-10012345",
                -10012345,
                "telegram:bot:-10012345",
            ),
            (
                "tg000000:-10012345",
                -10012345,
                "telegram:tg000000:-10012345",
            ),
        ] {
            let topic_session = telegram_topic_session_id(chat_session, Some(42));
            assert_eq!(topic_session, format!("{chat_session}#topic-42"));
            assert_eq!(
                telegram_chat_id_from_session(&topic_session),
                Some(chat_id),
                "{topic_session}"
            );
            assert_eq!(telegram_topic_from_session(&topic_session), Some(42));
            assert_eq!(
                derive_channel_id_from_session(&topic_session).as_deref(),
                Some(channel),
                "{topic_session}"
            );
            assert!(is_group_session(&topic_session), "{topic_session}");
            // Without a topic nothing changes and no topic is read.
            assert_eq!(telegram_topic_session_id(chat_session, None), chat_session);
            assert_eq!(telegram_topic_from_session(chat_session), None);
            assert_eq!(telegram_chat_id_from_session(chat_session), Some(chat_id));
        }
    }

    #[test]
    fn telegram_session_ids_without_topics_are_unchanged() {
        for session in ["12345", "mybot:12345", "telegram:12345", "bot:12345"] {
            assert_eq!(telegram_topic_session_id(session, None), session);
            assert_eq!(telegram_topic_from_session(session), None);
            assert_eq!(telegram_chat_id_from_session(session), Some(12345));
        }
    }

    #[test]
    fn a_topic_marker_needs_a_number_and_a_telegram_chat() {
        assert_eq!(telegram_topic_from_session("mybot:-100#topic-x"), None);
        assert_eq!(telegram_chat_id_from_session("mybot:-100#topic-x"), None);
        assert_eq!(
            telegram_topic_from_session("mybot:slack:C123#topic-4"),
            None
        );
        assert_eq!(telegram_topic_from_session("app:synthetic-1#topic-4"), None);
        assert_eq!(telegram_topic_from_session("#topic-4"), None);
    }

    #[test]
    fn a_topic_session_is_never_an_owner_principal() {
        // Topics live in supergroups, which are not people.
        assert_eq!(
            stable_private_owner_principal_id("mybot:-10012345#topic-42"),
            None
        );
    }

    #[test]
    fn stable_private_principal_ignores_bot_route_and_rejects_groups() {
        assert_eq!(
            stable_private_owner_principal_id("alpha_bot:12345"),
            Some("principal:telegram:12345".to_string())
        );
        assert_eq!(
            stable_private_owner_principal_id("beta_bot:telegram:12345"),
            Some("principal:telegram:12345".to_string())
        );
        assert_eq!(
            stable_private_owner_principal_id("alpha_bot:-10012345"),
            None
        );
        assert_eq!(stable_private_owner_principal_id("alpha:slack:D123"), None);
    }

    #[test]
    fn derive_channel_id_handles_slack_and_discord_prefixes() {
        assert_eq!(
            derive_channel_id_from_session("mybot:slack:C123:123.45").as_deref(),
            Some("slack:C123")
        );
        assert_eq!(
            derive_channel_id_from_session("mybot:discord:dm:42").as_deref(),
            Some("discord:dm:42")
        );
    }

    #[test]
    fn derive_channel_id_handles_telegram_forms() {
        assert_eq!(
            derive_channel_id_from_session("12345").as_deref(),
            Some("telegram:12345")
        );
        assert_eq!(
            derive_channel_id_from_session("mybot:12345").as_deref(),
            Some("telegram:mybot:12345")
        );
        assert_eq!(
            derive_channel_id_from_session("mybot:telegram:12345").as_deref(),
            Some("telegram:mybot:12345")
        );
    }

    #[test]
    fn derive_channel_id_handles_app_sessions() {
        assert_eq!(
            derive_channel_id_from_session("app:2e5beb4aecb846daac7e63ccf9937cf5").as_deref(),
            Some("app:2e5beb4aecb846daac7e63ccf9937cf5")
        );
        assert_eq!(
            derive_channel_id_from_session("app:synthetic-1").as_deref(),
            Some("app:synthetic-1")
        );
        assert_eq!(
            derive_channel_id_from_session("app:settings").as_deref(),
            Some("app:settings")
        );
    }

    #[test]
    fn derive_channel_id_app_empty_suffix_is_none() {
        assert_eq!(derive_channel_id_from_session("app:"), None);
        assert_eq!(derive_channel_id_from_session("app:   "), None);
    }

    #[test]
    fn derive_channel_id_app_numeric_stays_telegram() {
        // A Telegram bot literally named "app" with a numeric chat id keeps
        // its backwards-compatible Telegram channel mapping.
        assert_eq!(
            derive_channel_id_from_session("app:12345").as_deref(),
            Some("telegram:app:12345")
        );
    }

    #[test]
    fn app_sessions_are_not_group_sessions() {
        assert!(!is_group_session("app:synthetic-1"));
        assert!(!is_group_session("app:2e5beb4aecb846daac7e63ccf9937cf5"));
    }

    #[test]
    fn stored_channel_match_restores_legacy_telegram_reads() {
        assert!(stored_channel_matches_current(
            "telegram:12345",
            "telegram:mybot:12345"
        ));
        assert!(!stored_channel_matches_current(
            "telegram:otherbot:12345",
            "telegram:mybot:12345"
        ));
        assert!(!stored_channel_matches_current(
            "telegram:mybot:12345",
            "telegram:12345"
        ));
    }

    #[test]
    fn group_session_detects_telegram_groups() {
        assert!(is_group_session("-10012345"));
        assert!(is_group_session("mybot:-10012345"));
        assert!(!is_group_session("12345"));
        assert!(!is_group_session("mybot:12345"));
    }
}

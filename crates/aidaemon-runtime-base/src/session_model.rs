//! The model and effort a conversation is set to answer with, chosen in a
//! client's picker and kept per session in the settings table.
//!
//! Absent (or unreadable): the daemon picks as it does for every chat. A
//! pin names a provider of the live runtime (`main`, `failover-N`) and one
//! of its configured or offered models (the ones it lists, the catalog's
//! until it has listed them); a pin the runtime no longer has reads as
//! automatic, so a config change never strands a conversation.

use aidaemon_providers::routing::ProviderKind;
use aidaemon_tools::services::SettingsStore;
use serde::{Deserialize, Serialize};

use crate::llm::LlmRuntimeSnapshot;

/// The provider id of the runtime's main provider.
pub use crate::llm::MAIN_PROVIDER;

/// The efforts the daemon sends, lowest first.
pub const EFFORTS: [&str; 3] = ["low", "medium", "high"];

/// What a conversation's setting is stored under, before its id (a key
/// the daemon writes).
pub const KEY_PREFIX: &str = "session_model:";

fn key(session_id: &str) -> String {
    format!("{KEY_PREFIX}{session_id}")
}

/// What a reply a coding agent wrote is recorded under, in place of a model
/// (a marker the daemon writes): this, then the agent's registry name.
pub const CODING_AGENT_AUTHOR: &str = "coding-agent:";

/// A model pinned for a conversation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PinnedModel {
    pub provider: String,
    pub model: String,
}

/// What a conversation is set to. `None` fields: automatic.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionModelSetting {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pinned: Option<PinnedModel>,
    /// One of [`EFFORTS`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
    /// A coding agent (a registry name, "claude", "codex") that takes each
    /// message directly, with no model call; set, `pinned` and `effort`
    /// are not.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent: Option<String>,
    /// The branch the conversation's own worktree starts from, when it was
    /// started to build on another conversation's work; `None`: the
    /// checkout's `HEAD`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_from: Option<String>,
    /// Whether the conversation works in a git worktree of its own (chosen
    /// when it started); `None`: the daemon's default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worktree: Option<bool>,
    /// The coding agent the conversation was set to before `agent`, when
    /// the owner switched from one to the other: kept until the new
    /// agent's next run is told whose work it takes over, then cleared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub took_over_from: Option<String>,
    /// When the owner last cleared the conversation's context (`/clear`),
    /// as the run store writes a run's start (`YYYY-MM-DD HH:MM:SS`, UTC): a
    /// coding agent's session from before it holds what was cleared, so the
    /// conversation's next message starts a new one ([`started_before_clear`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cleared_at: Option<String>,
}

/// `cleared_at` as the conversation's setting keeps it: now.
pub fn clear_mark_now() -> String {
    chrono::Utc::now().format("%Y-%m-%d %H:%M:%S").to_string()
}

/// Whether a run that started at `started_at` (the run store's format)
/// started before the conversation's last clear (`cleared_at`): its
/// session holds the cleared conversation. A run with no start on record is
/// read as before it.
pub fn started_before_clear(cleared_at: Option<&str>, started_at: Option<&str>) -> bool {
    // Machine formats: the run store's `datetime('now')`, or RFC 3339.
    let parse = |at: &str| {
        chrono::DateTime::parse_from_rfc3339(at)
            .map(|at| at.naive_utc())
            .or_else(|_| chrono::NaiveDateTime::parse_from_str(at, "%Y-%m-%d %H:%M:%S"))
            .ok()
    };
    let Some(cleared) = cleared_at else {
        return false;
    };
    match (parse(cleared), started_at.and_then(parse)) {
        (Some(cleared), Some(started)) => started < cleared,
        // A start not on record (or unreadable): its session may hold what
        // was cleared.
        _ => true,
    }
}

impl SessionModelSetting {
    pub fn is_auto(&self) -> bool {
        self.pinned.is_none()
            && self.effort.is_none()
            && self.agent.is_none()
            && self.start_from.is_none()
            && self.worktree.is_none()
            && self.took_over_from.is_none()
            && self.cleared_at.is_none()
    }
}

/// The one line a chat channel (Telegram and the like) answers with when its
/// conversation needs AIDaemon's model and none is connected.
pub const NO_MODEL_CHAT_LINE: &str = aidaemon_channels::ports::NO_MODEL_LINE;

/// Whether `session_id` answers with AIDaemon's own model: true unless the
/// conversation is set to a coding agent, which makes no model call.
pub async fn needs_model(settings: &(impl SettingsStore + ?Sized), session_id: &str) -> bool {
    get(settings, session_id).await.agent.is_none()
}

/// The setting of `session_id`; automatic when none is stored or it cannot
/// be read (the conversation then answers as every chat does).
pub async fn get(
    settings: &(impl SettingsStore + ?Sized),
    session_id: &str,
) -> SessionModelSetting {
    match settings.get_setting(&key(session_id)).await {
        Ok(Some(raw)) if !raw.is_empty() => serde_json::from_str(&raw).unwrap_or_else(|error| {
            tracing::warn!(session_id, %error, "Unreadable session model setting; using automatic");
            SessionModelSetting::default()
        }),
        Ok(_) => SessionModelSetting::default(),
        Err(error) => {
            tracing::warn!(session_id, %error, "Could not read the session model setting; using automatic");
            SessionModelSetting::default()
        }
    }
}

/// Store `setting` for `session_id` (an automatic one clears the entry).
pub async fn set(
    settings: &(impl SettingsStore + ?Sized),
    session_id: &str,
    setting: &SessionModelSetting,
) -> anyhow::Result<()> {
    let value = if setting.is_auto() {
        String::new()
    } else {
        serde_json::to_string(setting)?
    };
    settings.set_setting(&key(session_id), &value).await
}

/// The efforts a provider kind's adapter sends; empty when it sends none.
pub fn efforts_for(kind: ProviderKind) -> &'static [&'static str] {
    match kind {
        ProviderKind::OpenaiCompatible | ProviderKind::Anthropic | ProviderKind::OpenaiChatgpt => {
            &EFFORTS
        }
        ProviderKind::GoogleGenai | ProviderKind::XaiNative | ProviderKind::None => &[],
    }
}

/// A provider kind in plain words, as a picker shows it.
pub fn provider_name(kind: ProviderKind) -> &'static str {
    match kind {
        ProviderKind::OpenaiCompatible => "OpenAI-compatible",
        ProviderKind::XaiNative => "xAI",
        ProviderKind::GoogleGenai => "Google Gemini",
        ProviderKind::Anthropic => "Anthropic",
        ProviderKind::OpenaiChatgpt => "ChatGPT",
        ProviderKind::None => "No model",
    }
}

/// A provider a conversation can pin, as the runtime has it now.
#[derive(Clone)]
pub struct PickableProvider {
    pub id: String,
    pub kind: ProviderKind,
    /// Its configured models followed by its offers, each listed under the
    /// first provider that has it (the one a request for it goes to).
    pub models: Vec<String>,
    /// Of `models`, the configured ones (the turns already use them).
    pub configured: Vec<String>,
}

/// The providers of `snapshot`, the main one first, then each failover.
pub fn pickable(snapshot: &LlmRuntimeSnapshot) -> Vec<PickableProvider> {
    let main_models = snapshot
        .router()
        .map(|router| router.all_models_ordered())
        .filter(|models| !models.is_empty())
        .unwrap_or_else(|| vec![snapshot.primary_model()]);
    let configured = main_models.clone();
    let mut main_models = main_models;
    main_models.extend(snapshot.offered_models().iter().cloned());
    let mut out = vec![PickableProvider {
        id: MAIN_PROVIDER.to_string(),
        kind: snapshot.provider_kind(),
        models: main_models,
        configured,
    }];
    for (index, target) in snapshot.failover_targets().into_iter().enumerate() {
        let configured = target.all_models_ordered();
        out.push(PickableProvider {
            id: crate::llm::failover_id(index),
            kind: target.provider_kind(),
            models: configured
                .iter()
                .cloned()
                .chain(target.offered_models().iter().cloned())
                .collect(),
            configured,
        });
    }
    let mut seen: Vec<String> = Vec::new();
    for provider in &mut out {
        provider.models.retain(|model| {
            let model = model.trim();
            if model.is_empty() || seen.iter().any(|known| known == model) {
                return false;
            }
            seen.push(model.to_string());
            true
        });
    }
    out
}

/// The provider `pin` resolves to in `snapshot`, if it still has the model.
pub fn resolve(snapshot: &LlmRuntimeSnapshot, pin: &PinnedModel) -> Option<PickableProvider> {
    pickable(snapshot)
        .into_iter()
        .find(|provider| provider.id == pin.provider && provider.models.contains(&pin.model))
}

/// Whether `effort` is one the pinned (or main) provider takes.
pub fn effort_valid(kind: ProviderKind, effort: &str) -> bool {
    efforts_for(kind).contains(&effort)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A run's session holds what `/clear` cleared when the run started
    /// before it, in either format the stores write; a conversation never
    /// cleared keeps every session.
    #[test]
    fn a_session_from_before_the_clear_holds_what_was_cleared() {
        let cleared = Some("2026-12-06 15:48:00");
        assert!(started_before_clear(cleared, Some("2026-12-06 15:47:59")));
        assert!(started_before_clear(
            cleared,
            Some("2026-12-06T15:30:00+00:00")
        ));
        assert!(!started_before_clear(cleared, Some("2026-12-06 15:48:00")));
        assert!(!started_before_clear(cleared, Some("2026-12-06T16:00:00Z")));
        assert!(started_before_clear(cleared, None));
        assert!(!started_before_clear(None, Some("2026-12-06 15:00:00")));
        assert!(
            SessionModelSetting {
                cleared_at: cleared.map(str::to_owned),
                ..Default::default()
            }
            .is_auto()
                == false
        );
    }
    use std::collections::HashMap;
    use std::sync::Mutex;

    #[derive(Default)]
    struct MemorySettings(Mutex<HashMap<String, String>>);

    #[async_trait::async_trait]
    impl SettingsStore for MemorySettings {
        async fn get_setting(&self, key: &str) -> anyhow::Result<Option<String>> {
            Ok(self.0.lock().unwrap().get(key).cloned())
        }
        async fn set_setting(&self, key: &str, value: &str) -> anyhow::Result<()> {
            self.0.lock().unwrap().insert(key.into(), value.into());
            Ok(())
        }
    }

    #[tokio::test]
    async fn a_setting_round_trips_and_automatic_clears_it() {
        let settings = MemorySettings::default();
        assert!(get(&settings, "app:s1").await.is_auto());
        let pinned = SessionModelSetting {
            pinned: Some(PinnedModel {
                provider: MAIN_PROVIDER.into(),
                model: "synthetic-model-large".into(),
            }),
            effort: Some("high".into()),
            agent: None,
            start_from: None,
            worktree: None,
            took_over_from: None,
            cleared_at: None,
        };
        set(&settings, "app:s1", &pinned).await.unwrap();
        assert_eq!(get(&settings, "app:s1").await, pinned);
        assert!(get(&settings, "app:s2").await.is_auto());
        set(&settings, "app:s1", &SessionModelSetting::default())
            .await
            .unwrap();
        assert!(get(&settings, "app:s1").await.is_auto());
    }

    #[tokio::test]
    async fn an_unreadable_setting_reads_as_automatic() {
        let settings = MemorySettings::default();
        settings
            .set_setting(&key("app:s1"), "{not json")
            .await
            .unwrap();
        assert!(get(&settings, "app:s1").await.is_auto());
    }

    #[test]
    fn only_adapters_that_send_effort_offer_it() {
        assert_eq!(efforts_for(ProviderKind::Anthropic), &EFFORTS);
        assert_eq!(efforts_for(ProviderKind::OpenaiChatgpt), &EFFORTS);
        assert!(efforts_for(ProviderKind::GoogleGenai).is_empty());
        assert!(efforts_for(ProviderKind::XaiNative).is_empty());
    }
}

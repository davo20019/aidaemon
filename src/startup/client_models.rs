//! The model and effort an app conversation answers with (protocol 1.16):
//! what the runtime can pin, and the per-session setting the turn reads.

use aidaemon_client_protocol::{
    Billing, Effort, ModelChoice, ModelOption, ModelOptions, ModelProvider, ServedBy, SessionModel,
};
use aidaemon_providers::routing::ProviderKind;
use aidaemon_runtime::llm::SharedLlmRuntime;
use aidaemon_runtime::session_model::{
    self, PickableProvider, PinnedModel, SessionModelSetting, efforts_for, pickable,
};
use aidaemon_tools::services::SettingsStore;

fn effort_of(effort: &str) -> Effort {
    match effort {
        "low" => Effort::Low,
        "medium" => Effort::Medium,
        "high" => Effort::High,
        _ => Effort::Auto,
    }
}

fn billing_of(kind: ProviderKind) -> Billing {
    match kind {
        ProviderKind::OpenaiChatgpt => Billing::Plan,
        _ => Billing::PerToken,
    }
}

fn option_of(provider: PickableProvider) -> ModelProvider {
    let efforts: Vec<Effort> = efforts_for(provider.kind)
        .iter()
        .map(|effort| effort_of(effort))
        .collect();
    ModelProvider {
        name: session_model::provider_name(provider.kind).to_string(),
        billing: billing_of(provider.kind),
        models: provider
            .models
            .into_iter()
            .map(|id| ModelOption {
                id,
                efforts: efforts.clone(),
            })
            .collect(),
        id: provider.id,
    }
}

/// How long a provider's listing (and its trial call) is trusted before
/// the picker asks it again.
const LISTING_MAX_AGE: std::time::Duration = std::time::Duration::from_secs(15 * 60);

/// Every provider of the live runtime with a model to pin, main first: its
/// configured models and the ones it lists now (asked once, then again in
/// the background when older than [`LISTING_MAX_AGE`]), without the ones
/// that will not answer for now (an account that cannot pay, a rejected
/// key, a used-up quota).
pub(crate) async fn options(llm: &SharedLlmRuntime) -> ModelOptions {
    let refresh = {
        let llm = llm.clone();
        async move { llm.refresh_offered_models(LISTING_MAX_AGE).await }
    };
    if llm.offered_never_listed() {
        refresh.await;
    } else {
        tokio::spawn(refresh);
    }
    let snapshot = llm.snapshot();
    ModelOptions {
        providers: pickable(&snapshot)
            .into_iter()
            .map(|mut provider| {
                provider
                    .models
                    .retain(|model| !llm.unavailable(&provider.id, model));
                provider
            })
            .filter(|provider| !provider.models.is_empty())
            .map(option_of)
            .collect(),
        agents: Vec::new(),
    }
}

/// Whether `model` of `provider` can run a turn: a configured one is in use
/// already; any other makes one trial call the first time it is picked.
async fn usable(
    llm: &SharedLlmRuntime,
    provider: &PickableProvider,
    model: &str,
) -> Result<(), String> {
    if llm.unavailable(&provider.id, model) {
        return Err(format!(
            "{model} can't answer right now: its provider refused the last call"
        ));
    }
    if provider.configured.iter().any(|known| known == model) {
        return Ok(());
    }
    llm.trial_once(&provider.id, model)
        .await
        .map_err(|why| format!("{model} can't be used here: {why}"))
}

/// The connected provider that offers `model`, named as Settings names it
/// (from `config`, else by its kind), for a reply written by it. `None`
/// when no provider lists the model.
pub(crate) fn served_by(
    llm: &SharedLlmRuntime,
    config: Option<&toml::Table>,
    model: &str,
) -> Option<ServedBy> {
    // A reply a coding agent wrote (the daemon's own marker): named by the
    // agent.
    if let Some(agent) = model.strip_prefix(session_model::CODING_AGENT_AUTHOR) {
        let name = aidaemon_runtime::tools::agent_mode::agent_named(agent)
            .map_or_else(|| agent.to_string(), |coding| coding.name().to_string());
        return Some(ServedBy {
            preset: String::new(),
            provider: name.clone(),
            model: name,
        });
    }
    let provider = pickable(&llm.snapshot())
        .into_iter()
        .find(|provider| provider.models.iter().any(|listed| listed == model))?;
    let listed = config
        .map(super::client_providers::listed)
        .unwrap_or_default();
    let named = listed.into_iter().find(|connected| {
        let id = match connected.failover {
            None => session_model::MAIN_PROVIDER.to_string(),
            Some(index) => format!("failover-{index}"),
        };
        id == provider.id
    });
    let (preset, name) = match named {
        Some(connected) => (connected.preset, connected.name),
        None => (
            String::new(),
            session_model::provider_name(provider.kind).to_string(),
        ),
    };
    Some(ServedBy {
        preset,
        provider: name,
        model: model.to_string(),
    })
}

/// `options` with each provider named as Settings names it ("OpenRouter",
/// not its kind's "OpenAI-compatible"), from the config the providers came
/// from. Without a config, or for a provider it does not list, the kind's
/// name stays.
pub(crate) fn named(mut options: ModelOptions, config: Option<&toml::Table>) -> ModelOptions {
    let Some(config) = config else {
        return options;
    };
    for provider in super::client_providers::connected(config) {
        let id = match provider.failover {
            None => session_model::MAIN_PROVIDER.to_string(),
            Some(index) => format!("failover-{index}"),
        };
        if let Some(option) = options.providers.iter_mut().find(|option| option.id == id) {
            option.name = provider.name;
        }
    }
    options
}

/// The name the picker shows for provider `id` (the id when unknown).
fn provider_name<'a>(options: &'a ModelOptions, id: &'a str) -> &'a str {
    options
        .providers
        .iter()
        .find(|provider| provider.id == id)
        .map_or(id, |provider| provider.name.as_str())
}

fn available_models(options: &ModelOptions) -> String {
    let providers: Vec<String> = options
        .providers
        .iter()
        .filter(|provider| !provider.models.is_empty())
        .map(|provider| {
            format!(
                "{}: {}",
                provider.name,
                provider
                    .models
                    .iter()
                    .map(|model| model.id.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })
        .collect();
    if providers.is_empty() {
        "No models are available.".to_string()
    } else {
        format!("Available models:\n{}", providers.join("\n"))
    }
}

/// Small edit distance for command input, so a typo does not require a catalog dependency.
fn model_distance(left: &str, right: &str) -> usize {
    let right: Vec<char> = right.chars().collect();
    let mut previous: Vec<usize> = (0..=right.len()).collect();
    for (row, character) in left.chars().enumerate() {
        let mut current = vec![row + 1; right.len() + 1];
        for (column, other) in right.iter().enumerate() {
            current[column + 1] = (previous[column + 1] + 1)
                .min(current[column] + 1)
                .min(previous[column] + usize::from(character != *other));
        }
        previous = current;
    }
    previous[right.len()]
}

fn suggested_model<'a>(requested: &str, options: &'a ModelOptions) -> Option<&'a str> {
    let models = options
        .providers
        .iter()
        .flat_map(|provider| provider.models.iter().map(|model| model.id.as_str()));
    // A missing version suffix can be much longer than an ordinary typo.
    // So can a vendor prefix ("kimi" for "moonshotai/kimi-k2.5").
    let suffix = models.clone().find(|model| {
        let name = model.rsplit('/').next().unwrap_or(model);
        [*model, name].iter().any(|candidate| {
            candidate
                .strip_prefix(requested)
                .is_some_and(|rest| rest.starts_with('-'))
        })
    });
    suffix.or_else(|| {
        models
            .map(|model| (model, model_distance(requested, model)))
            .filter(|(model, distance)| *distance <= if model.len() >= 8 { 2 } else { 1 })
            .min_by_key(|(_, distance)| *distance)
            .map(|(model, _)| model)
    })
}

/// Handle the app's per-conversation model commands. Other slash commands
/// continue through the channel command dispatcher.
pub(crate) async fn slash(
    settings: &dyn SettingsStore,
    llm: &SharedLlmRuntime,
    config: Option<&toml::Table>,
    session_id: &str,
    command: &str,
    args: &str,
) -> Option<String> {
    match command {
        "model" => {
            let requested = args.trim();
            if requested.is_empty() {
                let current = current(settings, llm, session_id).await;
                return Some(match current.model {
                    ModelChoice::Pinned { provider, model } => {
                        let provider =
                            provider_name(&named(options(llm).await, config), &provider).to_owned();
                        format!("This conversation uses `{model}` ({provider}).")
                    }
                    ModelChoice::Agent { agent } => {
                        format!("Each message in this conversation goes straight to `{agent}`.")
                    }
                    _ => "This conversation uses automatic model routing.".to_string(),
                });
            }
            let choices = named(options(llm).await, config);
            let selected = choices.providers.iter().find_map(|provider| {
                provider
                    .models
                    .iter()
                    .any(|model| model.id == requested)
                    .then(|| ModelChoice::Pinned {
                        provider: provider.id.clone(),
                        model: requested.to_string(),
                    })
            });
            let Some(selected) = selected else {
                let suggestion = suggested_model(requested, &choices)
                    .map(|model| format!("Did you mean {model}?\n"))
                    .unwrap_or_default();
                return Some(format!(
                    "{suggestion}Unknown model {requested}.\n{}",
                    available_models(&choices)
                ));
            };
            Some(
                match set(settings, llm, session_id, Some(selected), None).await {
                    Ok(model) => match model.model {
                        ModelChoice::Pinned { provider, model } => {
                            let provider = provider_name(&choices, &provider);
                            format!("This conversation now uses `{model}` ({provider}).")
                        }
                        _ => "This conversation uses automatic model routing.".to_string(),
                    },
                    Err(error) => error,
                },
            )
        }
        "auto" => Some(
            match set(settings, llm, session_id, Some(ModelChoice::Auto), None).await {
                Ok(_) => "This conversation now uses automatic model routing.".to_string(),
                Err(error) => error,
            },
        ),
        _ => None,
    }
}

/// What `session_id` answers with now: a pin the runtime no longer has, or
/// an effort its provider does not take, reads as automatic, as the turn
/// treats it.
pub(crate) async fn current(
    settings: &dyn SettingsStore,
    llm: &SharedLlmRuntime,
    session_id: &str,
) -> SessionModel {
    let setting = session_model::get(settings, session_id).await;
    let snapshot = llm.snapshot();
    let pinned = setting
        .pinned
        .as_ref()
        .and_then(|pin| session_model::resolve(&snapshot, pin).map(|provider| (pin, provider)));
    let kind = pinned
        .as_ref()
        .map_or(snapshot.provider_kind(), |(_, provider)| provider.kind);
    if let Some(agent) = setting.agent {
        return SessionModel {
            session_id: session_id.to_string(),
            model: ModelChoice::Agent { agent },
            effort: Effort::Auto,
        };
    }
    SessionModel {
        session_id: session_id.to_string(),
        model: match pinned {
            Some((pin, _)) => ModelChoice::Pinned {
                provider: pin.provider.clone(),
                model: pin.model.clone(),
            },
            None => ModelChoice::Auto,
        },
        effort: setting
            .effort
            .as_deref()
            .filter(|effort| session_model::effort_valid(kind, effort))
            .map_or(Effort::Auto, effort_of),
    }
}

/// Apply `model` and `effort` (a `None` stays as it is) to `session_id`.
/// An effort the conversation's provider does not take is refused; moving
/// to a provider that takes none drops the effort.
/// The conversation leaves its coding agent for AIDaemon's own model: the
/// agent is remembered as the one whose work a coding agent set later takes
/// over (an earlier record, of work no agent took over since, stays).
fn left_agent(setting: &mut SessionModelSetting) {
    if let Some(before) = setting.agent.take()
        && setting.took_over_from.is_none()
    {
        setting.took_over_from = Some(before);
    }
}

pub(crate) async fn set(
    settings: &dyn SettingsStore,
    llm: &SharedLlmRuntime,
    session_id: &str,
    model: Option<ModelChoice>,
    effort: Option<Effort>,
) -> Result<SessionModel, String> {
    let snapshot = llm.snapshot();
    let mut setting: SessionModelSetting = session_model::get(settings, session_id).await;
    match model {
        None => {}
        Some(ModelChoice::Auto) => {
            setting.pinned = None;
            left_agent(&mut setting);
        }
        // The caller checked the agent is ready and the conversation has
        // a folder; it keeps its own model and effort.
        Some(ModelChoice::Agent { agent }) => {
            // Another agent than the one it was set to takes its work
            // over: that agent's next run is told whose
            // (`took_over_from`).
            let took_over_from = match (setting.agent.take(), setting.took_over_from.take()) {
                // The same agent again: as it was.
                (Some(before), pending) if before == agent => pending,
                // No agent's run has started since the record was made
                // (the agent it was set to never took the work over, or
                // AIDaemon had the conversation in between): the work is
                // still the earlier agent's, unless that is this agent
                // itself, back again.
                (_, Some(pending)) => Some(pending).filter(|pending| *pending != agent),
                (Some(before), None) => Some(before),
                (None, None) => None,
            };
            // Where its worktree starts from stays: it was chosen with
            // the conversation's first message.
            setting = SessionModelSetting {
                agent: Some(agent),
                start_from: setting.start_from.take(),
                worktree: setting.worktree.take(),
                took_over_from,
                ..SessionModelSetting::default()
            };
            session_model::set(settings, session_id, &setting)
                .await
                .map_err(|error| format!("Could not save the conversation's agent: {error}"))?;
            return Ok(current(settings, llm, session_id).await);
        }
        Some(ModelChoice::Pinned { provider, model }) => {
            left_agent(&mut setting);
            let pin = PinnedModel { provider, model };
            let Some(offered) = session_model::resolve(&snapshot, &pin) else {
                return Err(format!(
                    "{} is not a model this daemon is set up with",
                    pin.model
                ));
            };
            usable(llm, &offered, &pin.model).await?;
            setting.pinned = Some(pin);
        }
        Some(ModelChoice::Unknown) => return Err("Unknown model choice".to_string()),
    }
    if setting.agent.is_some() {
        if matches!(effort, Some(Effort::Low | Effort::Medium | Effort::High)) {
            return Err("A coding agent keeps its own effort".to_string());
        }
        return Ok(current(settings, llm, session_id).await);
    }
    let kind = setting
        .pinned
        .as_ref()
        .and_then(|pin| session_model::resolve(&snapshot, pin))
        .map_or(snapshot.provider_kind(), |provider| provider.kind);
    match effort {
        None => {
            if setting
                .effort
                .as_deref()
                .is_some_and(|effort| !session_model::effort_valid(kind, effort))
            {
                setting.effort = None;
            }
        }
        Some(Effort::Auto) => setting.effort = None,
        Some(level @ (Effort::Low | Effort::Medium | Effort::High)) => {
            let level = match level {
                Effort::Low => "low",
                Effort::Medium => "medium",
                _ => "high",
            };
            if !session_model::effort_valid(kind, level) {
                return Err(format!(
                    "{} takes no effort setting",
                    session_model::provider_name(kind)
                ));
            }
            setting.effort = Some(level.to_string());
        }
        Some(Effort::Unknown) => return Err("Unknown effort".to_string()),
    }
    session_model::set(settings, session_id, &setting)
        .await
        .map_err(|error| format!("Could not save the conversation's model: {error}"))?;
    Ok(current(settings, llm, session_id).await)
}

#[cfg(test)]
mod tests {
    use super::*;
    use aidaemon_core::testing::{ScriptedProvider, call, text, tool_calls};
    use aidaemon_runtime::llm::ProviderRuntimeTarget;
    use std::sync::Arc;

    /// A backend whose every model passes a trial (it calls the tool).
    fn ready() -> aidaemon_runtime::llm::ModelBackend {
        Arc::new(ScriptedProvider::new([]).then_repeat(tool_calls([call(
            "c1",
            "ready",
            serde_json::json!({"ok": true}),
        )])))
    }

    fn runtime() -> SharedLlmRuntime {
        runtime_with(ready())
    }

    /// [`runtime`] with `failover` as its failover provider's backend.
    fn runtime_with(failover: aidaemon_runtime::llm::ModelBackend) -> SharedLlmRuntime {
        let backend = ready;
        SharedLlmRuntime::new_with_failovers(
            backend(),
            None,
            ProviderKind::Anthropic,
            "synthetic-claude".into(),
            vec![
                ProviderRuntimeTarget::new(
                    failover,
                    None,
                    ProviderKind::GoogleGenai,
                    "synthetic-gemini".into(),
                )
                .with_offered_models(vec![
                    "synthetic-gemini".into(),
                    "synthetic-gemini-catalog".into(),
                    "synthetic-shared".into(),
                ]),
            ],
        )
        .with_offered_models(vec![
            "synthetic-claude".into(),
            "synthetic-claude-catalog".into(),
            "synthetic-shared".into(),
        ])
    }

    fn pin(provider: &str, model: &str) -> Option<ModelChoice> {
        Some(ModelChoice::Pinned {
            provider: provider.into(),
            model: model.into(),
        })
    }

    #[test]
    fn a_reply_a_coding_agent_wrote_is_named_by_the_agent() {
        let served = served_by(
            &runtime(),
            None,
            &format!("{}synthetic-coder", session_model::CODING_AGENT_AUTHOR),
        )
        .unwrap();
        assert_eq!(served.model, "synthetic-coder");
        assert!(served.preset.is_empty());
    }

    #[tokio::test]
    async fn options_append_catalog_models_per_provider_and_deduplicate() {
        let choices = options(&runtime()).await;
        let ids = |provider: usize| {
            choices.providers[provider]
                .models
                .iter()
                .map(|model| model.id.as_str())
                .collect::<Vec<_>>()
        };
        assert_eq!(
            ids(0),
            [
                "synthetic-claude",
                "synthetic-claude-catalog",
                "synthetic-shared"
            ]
        );
        assert_eq!(ids(1), ["synthetic-gemini", "synthetic-gemini-catalog"]);
    }

    #[tokio::test]
    async fn providers_are_named_as_settings_names_them() {
        let _keychain = crate::testing::KeychainIsolation::acquire();
        let config: toml::Table = r#"
            [provider]
            kind = "anthropic"
            [[provider.fallbacks]]
            kind = "openai_compatible"
            base_url = "https://openrouter.ai/api/v1"
        "#
        .parse()
        .unwrap();
        let mut choices = options(&runtime()).await;
        choices.providers[1].name = "OpenAI-compatible".into();
        let choices = named(choices, Some(&config));
        assert_eq!(choices.providers[0].name, "Anthropic");
        assert_eq!(choices.providers[1].name, "OpenRouter");
        assert_eq!(
            named(options(&runtime()).await, None),
            options(&runtime()).await
        );
    }

    #[test]
    fn a_reply_names_the_provider_that_offers_its_model() {
        let config: toml::Table = r#"
            [provider]
            kind = "anthropic"
            [[provider.fallbacks]]
            kind = "openai_compatible"
            base_url = "https://openrouter.ai/api/v1"
        "#
        .parse()
        .unwrap();
        let llm = runtime();
        let main = served_by(&llm, Some(&config), "synthetic-shared").unwrap();
        assert_eq!(main.provider, "Anthropic");
        assert_eq!(main.model, "synthetic-shared");
        assert!(!main.preset.is_empty());
        let failover = served_by(&llm, Some(&config), "synthetic-gemini-catalog").unwrap();
        assert_eq!(failover.provider, "OpenRouter");
        assert_eq!(failover.preset, "openrouter");
        // Without a config, the provider's kind names it and no mark is known.
        let bare = served_by(&llm, None, "synthetic-gemini").unwrap();
        assert_eq!(bare.preset, "");
        assert!(!bare.provider.is_empty());
        // A model no provider lists (a daemon-written reply) names none.
        assert_eq!(served_by(&llm, Some(&config), "system"), None);
    }

    #[tokio::test]
    async fn unknown_model_response_groups_by_display_name_and_suggests_only_close_names() {
        let choices = options(&runtime()).await;
        assert_eq!(
            available_models(&choices),
            "Available models:\nAnthropic: synthetic-claude, synthetic-claude-catalog, synthetic-shared\nGoogle Gemini: synthetic-gemini, synthetic-gemini-catalog"
        );
        assert_eq!(
            suggested_model("synthetic-gemni", &choices),
            Some("synthetic-gemini")
        );
        let mut versioned = choices.clone();
        versioned.providers[0].models.push(ModelOption {
            id: "synthetic-opus-5-5".into(),
            efforts: vec![],
        });
        assert_eq!(
            suggested_model("synthetic-opus", &versioned),
            Some("synthetic-opus-5-5"),
            "a missing version suffix is suggested"
        );
        versioned.providers[1].models.push(ModelOption {
            id: "synthetic-vendor/synthetic-kimi-k2".into(),
            efforts: vec![],
        });
        assert_eq!(
            suggested_model("synthetic-kimi", &versioned),
            Some("synthetic-vendor/synthetic-kimi-k2"),
            "a missing vendor prefix is suggested"
        );
        assert_eq!(suggested_model("unrelated", &choices), None);
        assert_eq!(
            available_models(&ModelOptions {
                providers: vec![],
                agents: vec![]
            }),
            "No models are available."
        );
    }

    /// Switching a conversation from one coding agent to another records
    /// whose work the new one takes over; setting it to the same agent
    /// again keeps that, and AIDaemon's own model clears it.
    #[tokio::test]
    async fn switching_coding_agents_records_whose_work_is_taken_over() {
        let harness = crate::testing::setup_test_agent(crate::testing::MockProvider::new())
            .await
            .unwrap();
        let settings = harness.state.as_ref();
        let llm = runtime();
        let agent = |name: &str| {
            Some(ModelChoice::Agent {
                agent: name.to_string(),
            })
        };
        set(settings, &llm, "app:s1", agent("synthetic-a"), None)
            .await
            .unwrap();
        assert_eq!(
            session_model::get(settings, "app:s1").await.took_over_from,
            None
        );
        set(settings, &llm, "app:s1", agent("synthetic-b"), None)
            .await
            .unwrap();
        let switched = session_model::get(settings, "app:s1").await;
        assert_eq!(switched.agent.as_deref(), Some("synthetic-b"));
        assert_eq!(switched.took_over_from.as_deref(), Some("synthetic-a"));
        set(settings, &llm, "app:s1", agent("synthetic-b"), None)
            .await
            .unwrap();
        assert_eq!(
            session_model::get(settings, "app:s1")
                .await
                .took_over_from
                .as_deref(),
            Some("synthetic-a")
        );
        // Switched on before the second agent ran: the work is still the
        // first one's; switched back to the first, it takes over from no one.
        set(settings, &llm, "app:s1", agent("synthetic-c"), None)
            .await
            .unwrap();
        assert_eq!(
            session_model::get(settings, "app:s1")
                .await
                .took_over_from
                .as_deref(),
            Some("synthetic-a")
        );
        set(settings, &llm, "app:s1", agent("synthetic-a"), None)
            .await
            .unwrap();
        assert_eq!(
            session_model::get(settings, "app:s1").await.took_over_from,
            None
        );
        // AIDaemon's own model in between: the agent set next still takes
        // over the work of the one the conversation left.
        set(settings, &llm, "app:s1", agent("synthetic-b"), None)
            .await
            .unwrap();
        set(settings, &llm, "app:s1", Some(ModelChoice::Auto), None)
            .await
            .unwrap();
        let left = session_model::get(settings, "app:s1").await;
        assert_eq!(left.agent, None);
        assert_eq!(left.took_over_from.as_deref(), Some("synthetic-a"));
        set(settings, &llm, "app:s1", agent("synthetic-c"), None)
            .await
            .unwrap();
        assert_eq!(
            session_model::get(settings, "app:s1")
                .await
                .took_over_from
                .as_deref(),
            Some("synthetic-a")
        );
    }

    #[tokio::test]
    async fn efforts_follow_the_provider_and_unknown_models_are_refused() {
        let harness = crate::testing::setup_test_agent(crate::testing::MockProvider::new())
            .await
            .unwrap();
        let settings = harness.state.as_ref();
        let llm = runtime();

        let options = options(&llm).await;
        assert_eq!(options.providers.len(), 2);
        assert_eq!(options.providers[0].models[0].efforts.len(), 3);
        assert!(options.providers[1].models[0].efforts.is_empty());

        let set_high = set(
            settings,
            &llm,
            "app:s1",
            pin("main", "synthetic-claude"),
            Some(Effort::High),
        )
        .await
        .unwrap();
        assert_eq!(set_high.effort, Effort::High);

        // Gemini takes no effort: asking for one is refused, and moving
        // there drops the one set.
        assert!(
            set(
                settings,
                &llm,
                "app:s1",
                pin("failover-0", "synthetic-gemini"),
                Some(Effort::Low)
            )
            .await
            .is_err()
        );
        let moved = set(
            settings,
            &llm,
            "app:s1",
            pin("failover-0", "synthetic-gemini"),
            None,
        )
        .await
        .unwrap();
        assert_eq!(moved.effort, Effort::Auto);
        assert_eq!(moved.model, pin("failover-0", "synthetic-gemini").unwrap());

        assert!(
            set(
                settings,
                &llm,
                "app:s1",
                pin("main", "synthetic-gemini"),
                None
            )
            .await
            .is_err()
        );
        let auto = set(settings, &llm, "app:s1", Some(ModelChoice::Auto), None)
            .await
            .unwrap();
        assert_eq!(auto.model, ModelChoice::Auto);
    }

    #[tokio::test]
    async fn slash_model_isolated_by_conversation_resolves_provider_and_auto_clears() {
        let harness = crate::testing::setup_test_agent(crate::testing::MockProvider::new())
            .await
            .unwrap();
        let settings = harness.state.as_ref();
        let llm = runtime();

        let selected = slash(
            settings,
            &llm,
            None,
            "app:synthetic-one",
            "model",
            "synthetic-gemini-catalog",
        )
        .await
        .unwrap();
        assert!(selected.contains("Google Gemini"), "{selected}");
        assert_eq!(
            current(settings, &llm, "app:synthetic-one").await.model,
            pin("failover-0", "synthetic-gemini-catalog").unwrap()
        );
        assert_eq!(
            current(settings, &llm, "app:synthetic-two").await.model,
            ModelChoice::Auto
        );

        let report = slash(settings, &llm, None, "app:synthetic-one", "model", "")
            .await
            .unwrap();
        assert!(report.contains("synthetic-gemini-catalog"), "{report}");

        let unknown = slash(
            settings,
            &llm,
            None,
            "app:synthetic-one",
            "model",
            "synthetic-missing",
        )
        .await
        .unwrap();
        assert_eq!(
            unknown,
            "Unknown model synthetic-missing.\nAvailable models:\nAnthropic: synthetic-claude, synthetic-claude-catalog, synthetic-shared\nGoogle Gemini: synthetic-gemini, synthetic-gemini-catalog"
        );
        let typo = slash(
            settings,
            &llm,
            None,
            "app:synthetic-one",
            "model",
            "synthetic-gemni",
        )
        .await
        .unwrap();
        assert!(
            typo.starts_with("Did you mean synthetic-gemini?\nUnknown model synthetic-gemni.\nAvailable models:\nAnthropic:"),
            "{typo}"
        );
        assert_eq!(
            current(settings, &llm, "app:synthetic-one").await.model,
            pin("failover-0", "synthetic-gemini-catalog").unwrap(),
            "an unknown model must not change the existing pin"
        );
        assert_eq!(
            slash(settings, &llm, None, "app:synthetic-one", "help", "").await,
            None
        );

        let auto = slash(settings, &llm, None, "app:synthetic-one", "auto", "")
            .await
            .unwrap();
        assert!(auto.contains("automatic model routing"));
        assert_eq!(
            current(settings, &llm, "app:synthetic-one").await.model,
            ModelChoice::Auto
        );
        let report = slash(settings, &llm, None, "app:synthetic-one", "model", "")
            .await
            .unwrap();
        assert!(report.contains("automatic model routing"), "{report}");
    }

    /// A provider whose account cannot pay (the trial call the listing
    /// refresh makes was refused) is left out until a trial passes, even
    /// when it says it could still afford a little output.
    #[tokio::test]
    async fn a_provider_that_cannot_pay_is_left_out() {
        let broke: aidaemon_runtime::llm::ModelBackend = Arc::new(ScriptedProvider::with_results(
            [Err(aidaemon_core::ProviderError::Billing {
                message: "synthetic: can only afford a little".into(),
                affordable_tokens: Some(1_000),
            })],
        ));
        let choices = options(&runtime_with(broke)).await;
        assert_eq!(choices.providers.len(), 1, "{choices:?}");
        assert_eq!(choices.providers[0].id, session_model::MAIN_PROVIDER);
    }

    /// A model the provider offers but no turn uses yet must call a tool
    /// once before a conversation is set to it; a configured one need not.
    #[tokio::test]
    async fn an_offered_model_is_tried_before_it_is_picked() {
        let harness = crate::testing::setup_test_agent(crate::testing::MockProvider::new())
            .await
            .unwrap();
        let settings = harness.state.as_ref();
        let talks: aidaemon_runtime::llm::ModelBackend =
            Arc::new(ScriptedProvider::new([]).then_repeat(text("hello")));
        let llm = runtime_with(talks);
        let refused = set(
            settings,
            &llm,
            "app:synthetic-trial",
            pin("failover-0", "synthetic-gemini-catalog"),
            None,
        )
        .await
        .unwrap_err();
        assert!(refused.contains("can't be used"), "{refused}");
        let configured = set(
            settings,
            &llm,
            "app:synthetic-trial",
            pin("failover-0", "synthetic-gemini"),
            None,
        )
        .await
        .unwrap();
        assert_eq!(
            configured.model,
            pin("failover-0", "synthetic-gemini").unwrap()
        );
    }
}

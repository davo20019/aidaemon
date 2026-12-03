use std::sync::Arc;

use tracing::{info, warn};

use crate::config::{AppConfig, ProviderConfig, ProviderKind};
use crate::llm_runtime::ProviderRuntimeTarget;
use crate::router::Router;

use super::sdk_backed::ModelList;

pub(crate) struct ProviderRouterBundle {
    pub provider: crate::llm_runtime::ModelBackend,
    pub models: ModelList,
    pub offered_models: Vec<String>,
    pub primary_model: String,
    pub router: Option<Router>,
    pub provider_kind: ProviderKind,
    pub failover_targets: Vec<ProviderRuntimeTarget>,
}

use aidaemon_providers::OPENAI_DEFAULT_BASE_URL;

pub(crate) fn provider_specific_base_url_override(config: &ProviderConfig) -> Option<&str> {
    let trimmed = config.base_url.trim();
    if trimmed.is_empty() || trimmed == OPENAI_DEFAULT_BASE_URL {
        None
    } else {
        Some(trimmed)
    }
}

/// The daemon's ChatGPT OAuth state as the SDK backend's credentials: the
/// process-wide manager serializes refresh-token rotation across every
/// subscription-backed adapter.
struct DaemonChatGptAuth {
    manager: Arc<crate::providers::chatgpt_login::ChatGptCredentialManager>,
    client: reqwest::Client,
}

#[async_trait::async_trait]
impl aidaemon_providers::ChatGptAuth for DaemonChatGptAuth {
    async fn credentials(&self) -> Result<aidaemon_providers::ChatGptCredentials, String> {
        self.manager
            .usable_credentials(&self.client)
            .await
            .map(sdk_credentials)
            .map_err(|error| error.to_string())
    }

    async fn refresh_after_rejection(
        &self,
        rejected_token: &str,
    ) -> Result<aidaemon_providers::ChatGptCredentials, String> {
        self.manager
            .refresh_after_rejection(&self.client, rejected_token)
            .await
            .map(sdk_credentials)
            .map_err(|error| error.to_string())
    }

    async fn mark_rejected(&self, token: &str, detail: &str) {
        self.manager.mark_rejected(token, detail).await;
    }
}

fn sdk_credentials(
    credentials: crate::providers::chatgpt_login::ChatGptCredentials,
) -> aidaemon_providers::ChatGptCredentials {
    aidaemon_providers::ChatGptCredentials {
        access_token: credentials.access_token,
        account_id: credentials.account_id,
    }
}

/// The ChatGPT-subscription backend on the daemon's OAuth login.
pub(crate) fn chatgpt_backend(
    base_override: Option<&str>,
    reasoning_effort: Option<&str>,
) -> anyhow::Result<aidaemon_providers::ChatGpt> {
    let client =
        super::build_http_client(std::time::Duration::from_secs(60)).map_err(anyhow::Error::msg)?;
    // A base URL the subscription token may not go to (one left over from
    // another provider, or plain http) is ignored, not obeyed: the token
    // and account id would reach that host on every request.
    let base_override =
        base_override.filter(
            |url| match aidaemon_providers::chatgpt_base_url_refusal(url) {
                None => true,
                Some(why) => {
                    tracing::warn!(base_url = %url, "Ignoring the ChatGPT base_url: {why}");
                    false
                }
            },
        );
    let mut builder = aidaemon_providers::ChatGpt::builder()
        .base_url(base_override.unwrap_or(crate::providers::chatgpt_login::OPENAI_API_BASE_URL))
        .auth(DaemonChatGptAuth {
            manager: crate::providers::chatgpt_login::shared_credential_manager(),
            client,
        });
    if let Some(effort) = reasoning_effort {
        builder = builder.reasoning_effort(effort);
    }
    builder.build().map_err(|error| anyhow::anyhow!("{error}"))
}

/// The configured models, for backends whose API the daemon does not list.
fn configured_models(config: &ProviderConfig) -> Vec<String> {
    let models = &config.models;
    let mut out = vec![
        models.primary.clone(),
        models.fast.clone(),
        models.smart.clone(),
    ];
    out.retain(|model| !model.is_empty());
    out.dedup();
    out
}

fn catalog_models(config: &ProviderConfig) -> Vec<String> {
    let base = if config.kind == ProviderKind::OpenaiCompatible {
        config.base_url.trim().trim_end_matches('/')
    } else {
        provider_specific_base_url_override(config)
            .unwrap_or_default()
            .trim_end_matches('/')
    };
    aidaemon_providers::catalog::CATALOG
        .iter()
        .find(|entry| {
            entry.kind == config.kind
                && (entry.kind == ProviderKind::OpenaiChatgpt
                    || (!entry.custom_base_url
                        && ((base.is_empty() && entry.kind != ProviderKind::OpenaiCompatible)
                            || (!base.is_empty()
                                && entry
                                    .base_url
                                    .trim_end_matches('/')
                                    .eq_ignore_ascii_case(base)))))
        })
        .map(|entry| entry.offered.models())
        .unwrap_or_default()
        .iter()
        .map(|model| model.to_string())
        .collect()
}

/// The SDK backend for `config`'s kind (behind a [`aidaemon_core::QuotaGuard`]),
/// and how its models are listed.
pub(crate) fn build_provider(
    config: &ProviderConfig,
) -> anyhow::Result<(crate::llm_runtime::ModelBackend, ModelList)> {
    use aidaemon_providers as backends;
    let config_error = |error: backends::ConfigError| anyhow::anyhow!("{error}");
    let base_override = provider_specific_base_url_override(config);
    let headers = config.extra_headers.clone().unwrap_or_default();
    // The provider's own listing; a backup left at the default address
    // lists at the provider's own.
    let mut models = ModelList::Catalog {
        kind: config.kind,
        base_url: base_override.unwrap_or_default().to_string(),
        api_key: config.api_key.clone(),
        known: configured_models(config),
    };
    let backend: Arc<dyn aidaemon_core::Provider> = match config.kind {
        // No model connected: a stand-in that answers every call with
        // `NotConfigured` and opens no connection. Nothing to guard.
        ProviderKind::None => {
            return Ok((Arc::new(backends::NoModel), ModelList::Fixed(Vec::new())));
        }
        ProviderKind::OpenaiCompatible => {
            if config.llama_cpp_thinking
                || config.slot_routing.enabled
                || !config.structured_answer_models.is_empty()
            {
                warn!(
                    "llama_cpp_thinking, slot_routing and structured_answer_models are no \
                     longer supported and are ignored"
                );
            }
            // The builder refuses plain http to a public host
            // (`aidaemon_providers::base_url_refusal`).
            let mut builder = backends::OpenAiCompatible::builder()
                .base_url(&config.base_url)
                .api_key(&config.api_key)
                .timeout(std::time::Duration::from_secs(360));
            if let Some(token) = config.gateway_token.as_deref().filter(|t| !t.is_empty()) {
                builder = builder.header("cf-aig-authorization", format!("Bearer {token}"));
            }
            for (name, value) in &headers {
                builder = builder.header(name, value);
            }
            if let Some(max) = config.max_tokens {
                builder = builder.max_tokens(max);
            }
            if let Some(effort) = &config.reasoning_effort {
                builder = builder.reasoning_effort(effort);
            }
            models = ModelList::OpenAiModels {
                base_url: config.base_url.clone(),
                api_key: Some(config.api_key.clone()).filter(|key| !key.is_empty()),
            };
            Arc::new(builder.build().map_err(config_error)?)
        }
        ProviderKind::XaiNative => {
            let mut builder = backends::Xai::builder()
                .api_key(&config.api_key)
                .timeout(std::time::Duration::from_secs(120));
            if let Some(base) = base_override {
                builder = builder.base_url(base);
            }
            for (name, value) in &headers {
                builder = builder.header(name, value);
            }
            if let Some(max) = config.max_tokens {
                builder = builder.max_tokens(max);
            }
            Arc::new(builder.build().map_err(config_error)?)
        }
        ProviderKind::GoogleGenai => {
            let mut builder = backends::GoogleGenai::builder()
                .api_key(&config.api_key)
                .timeout(std::time::Duration::from_secs(360));
            if let Some(base) = base_override {
                builder = builder.base_url(base);
            }
            for (name, value) in &headers {
                builder = builder.header(name, value);
            }
            Arc::new(builder.build().map_err(config_error)?)
        }
        ProviderKind::Anthropic => {
            let mut builder = backends::Anthropic::builder()
                .api_key(&config.api_key)
                .timeout(std::time::Duration::from_secs(360));
            if let Some(base) = base_override {
                builder = builder.base_url(base);
            }
            for (name, value) in &headers {
                builder = builder.header(name, value);
            }
            if let Some(max) = config.max_tokens {
                builder = builder.max_tokens(max);
            }
            if let Some(effort) = &config.reasoning_effort {
                builder = builder.reasoning_effort(effort);
            }
            Arc::new(builder.build().map_err(config_error)?)
        }
        ProviderKind::OpenaiChatgpt => {
            if config.max_tokens.is_some() {
                warn!(
                    "provider.max_tokens is ignored by the ChatGPT subscription provider; \
                     the Codex backend accepts no output cap"
                );
            }
            let backend = Arc::new(chatgpt_backend(
                base_override,
                config.reasoning_effort.as_deref(),
            )?);
            models = ModelList::ChatGpt {
                backend: backend.clone(),
                known: backends::CHATGPT_KNOWN_MODELS
                    .iter()
                    .map(|model| model.to_string())
                    .collect(),
            };
            backend
        }
    };
    // One guard per configured account: once the account's quota, credit
    // or credential fails, every caller skips it until that can have
    // changed, instead of sending each model and waiting out its retries.
    let backend: Arc<dyn aidaemon_core::Provider> =
        Arc::new(aidaemon_core::QuotaGuard::from_arc(backend));
    Ok((backend, models))
}

fn build_provider_target(config: &ProviderConfig) -> anyhow::Result<ProviderRuntimeTarget> {
    let (provider, models) = build_provider(config)?;

    let router = Router::new(config.models.clone());
    let primary_model = router.default_model().to_string();
    let router = (!router.is_uniform()).then_some(router);

    Ok(
        ProviderRuntimeTarget::new(provider, router, config.kind, primary_model)
            .with_models(models)
            .with_offered_models(catalog_models(config)),
    )
}

pub(crate) fn build_provider_router(config: &AppConfig) -> anyhow::Result<ProviderRouterBundle> {
    let primary_target = build_provider_target(&config.provider)?;
    // A hosted fallback that needs an API key and has none yet (added to the
    // config, key to come from `/setkey`) is left out of the chain instead
    // of stopping the daemon; the primary still must build.
    let failover_targets = config
        .provider
        .fallbacks
        .iter()
        .enumerate()
        .filter(|(index, fallback)| {
            if !fallback.enabled {
                tracing::info!(fallback = index, kind = ?fallback.kind, "fallback provider is turned off; left out of the failover chain");
                return false;
            }
            // Local OpenAI-compatible servers need no key; ChatGPT uses OAuth.
            let keyless = fallback.api_key.trim().is_empty()
                && matches!(
                    fallback.kind,
                    crate::config::ProviderKind::GoogleGenai
                        | crate::config::ProviderKind::Anthropic
                        | crate::config::ProviderKind::XaiNative
                );
            if keyless {
                tracing::warn!(
                    fallback = index,
                    kind = ?fallback.kind,
                    "fallback provider has no API key yet; left out of the failover chain"
                );
            }
            !keyless
        })
        .map(|(_, fallback)| build_provider_target(fallback))
        .collect::<anyhow::Result<Vec<_>>>()?;

    let primary_router = primary_target.router();
    let primary_model = primary_target.primary_model().to_string();
    info!(
        default_model = primary_model.as_str(),
        fallbacks = ?primary_router
            .as_ref()
            .map(|router| router.fallback_models().to_vec())
            .unwrap_or_default(),
        failover_providers = failover_targets.len(),
        "Model router configured"
    );

    Ok(ProviderRouterBundle {
        provider: primary_target.provider(),
        models: primary_target.models().clone(),
        offered_models: primary_target.offered_models().to_vec(),
        primary_model,
        router: primary_router,
        provider_kind: primary_target.provider_kind(),
        failover_targets,
    })
}

#[cfg(test)]
mod keyless_fallback_tests {
    use super::*;

    #[tokio::test]
    async fn starter_config_builds_a_router_that_answers_not_configured() {
        let config: AppConfig = toml::from_str(crate::setup::model::STARTER).unwrap();
        let bundle = build_provider_router(&config).unwrap();
        assert_eq!(bundle.provider_kind, ProviderKind::None);
        assert!(bundle.failover_targets.is_empty());
        let request = aidaemon_core::ModelRequest {
            model: bundle.primary_model.clone(),
            ..Default::default()
        };
        let error = bundle.provider.complete(&request).await.unwrap_err();
        assert_eq!(error, aidaemon_core::ProviderError::NotConfigured);
        let daemon = aidaemon_runtime::chat_bridge::sdk_backed::to_daemon_error(error);
        assert_eq!(
            daemon.kind,
            crate::providers::ProviderErrorKind::NotConfigured
        );
        assert_eq!(
            daemon.user_message(),
            "No model is connected. Connect one in the app's Settings."
        );
        assert!(!daemon.is_retryable());
        assert!(!daemon.kind.is_infrastructure_failure());
    }

    fn config(text: &str) -> AppConfig {
        let mut config: AppConfig = toml::from_str(text).unwrap();
        config.provider.apply_model_defaults_recursive();
        config
    }

    #[test]
    fn a_gemini_fallback_without_a_key_is_skipped_not_fatal() {
        let config = config(
            r#"
            [provider]
            api_key = "synthetic-primary-key"
            [[provider.fallbacks]]
            kind = "google_genai"
            api_key = ""
            [[provider.fallbacks]]
            kind = "openai_compatible"
            base_url = "http://localhost:11434/v1"
            api_key = ""
            [provider.fallbacks.models]
            default = "local-model"
            "#,
        );
        let bundle = build_provider_router(&config).expect("the daemon still starts");
        // The keyless Gemini entry is left out; the keyless local server stays.
        assert_eq!(bundle.failover_targets.len(), 1);
    }

    #[test]
    fn a_failover_turned_off_is_left_out_and_lends_no_key() {
        let config = config(
            r#"
            [provider]
            api_key = "synthetic-primary-key"
            [[provider.fallbacks]]
            kind = "google_genai"
            api_key = "synthetic-gemini-key"
            enabled = false
            [[provider.fallbacks]]
            kind = "anthropic"
            api_key = "synthetic-anthropic-key"
            "#,
        );
        let bundle = build_provider_router(&config).expect("builds");
        assert_eq!(bundle.failover_targets.len(), 1);
        assert_eq!(config.gemini_provider_api_key(), None);
    }

    #[test]
    fn decisions_reuse_the_gemini_fallback_key() {
        let config = config(
            r#"
            [provider]
            api_key = "synthetic-primary-key"
            [[provider.fallbacks]]
            kind = "google_genai"
            api_key = "synthetic-gemini-key"
            "#,
        );
        assert_eq!(
            config.gemini_provider_api_key().as_deref(),
            Some("synthetic-gemini-key")
        );
    }

    #[test]
    fn catalog_models_follow_the_configured_address() {
        let openrouter = config(
            r#"
            [provider]
            kind = "openai_compatible"
            base_url = "https://openrouter.ai/api/v1/"
            api_key = "synthetic-key"
            "#,
        );
        assert!(catalog_models(&openrouter.provider).is_empty());

        let custom = config(
            r#"
            [provider]
            kind = "openai_compatible"
            base_url = "https://models.example.test/v1"
            api_key = "synthetic-key"
            [provider.models]
            default = "synthetic-configured"
            "#,
        );
        assert!(catalog_models(&custom.provider).is_empty());

        let anthropic = config(
            r#"
            [provider]
            kind = "anthropic"
            api_key = "synthetic-key"
            "#,
        );
        assert!(
            catalog_models(&anthropic.provider)
                .iter()
                .any(|model| model == "claude-fable-5-2")
        );

        let proxy = config(
            r#"
            [provider]
            kind = "anthropic"
            base_url = "https://synthetic-proxy.example.test/v1"
            api_key = "synthetic-key"
            "#,
        );
        assert!(catalog_models(&proxy.provider).is_empty());
    }
}

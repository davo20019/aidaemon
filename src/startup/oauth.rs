//! The daemon's OAuth gateway: OAuth itself is
//! `aidaemon_tools::services::oauth`; this builds it over the daemon's
//! secret store, wires the memory/history origin disconnect hook, and exposes
//! a shared [`aidaemon_mcp::registry::OAuthBearerFactory`] for remote HTTP MCP
//! servers.

use std::sync::Arc;

use async_trait::async_trait;
use sqlx::SqlitePool;

use crate::config::AppConfig;
use crate::oauth::{OAuthGateway, SharedHttpProfiles};

/// The daemon's gateway: tokens in the daemon's secret store, and a missing
/// client credential named with the `aidaemon keychain set` command.
pub fn daemon_gateway(
    state_store: Arc<dyn crate::traits::OAuthGatewayStore>,
    http_profiles: SharedHttpProfiles,
    callback_base_url: String,
) -> OAuthGateway {
    OAuthGateway::new(
        state_store,
        crate::config::shared_secret_store(),
        http_profiles,
        callback_base_url,
    )
    .with_secret_set_command("aidaemon keychain set")
}

/// Register the memory + conversation-history governance disconnect hook on
/// `gateway`: whenever an OAuth connection (e.g. `google:personal`) is removed,
/// purge every derived memory row (`SqliteOriginStore::purge_origin`) and
/// redact every tagged conversation history row in place
/// (`HistoryOriginStore::redact_history_for_origin`).
pub fn register_origin_disconnect_hook(gateway: &OAuthGateway, pool: SqlitePool) {
    gateway.add_disconnect_hook(Arc::new(move |service: String| {
        let pool = pool.clone();
        Box::pin(async move {
            let origin_store = aidaemon_memory::SqliteOriginStore::new(pool.clone());
            match aidaemon_memory::origin::OriginStore::purge_origin(&origin_store, &service).await
            {
                Ok(report) => {
                    tracing::info!(
                        origin = %service,
                        facts = report.facts_deleted,
                        episodes = report.episodes_deleted,
                        people_facts = report.people_facts_deleted,
                        tags = report.tags_deleted,
                        "Purged derived memory for disconnected OAuth connector"
                    );
                }
                Err(error) => {
                    tracing::warn!(
                        origin = %service,
                        %error,
                        "Failed to purge derived memory for disconnected OAuth connector"
                    );
                }
            }
            match aidaemon_runtime::state::origin::HistoryOriginStore::redact_history_for_origin(
                &pool, &service,
            )
            .await
            {
                Ok(redacted) => {
                    tracing::info!(
                        origin = %service,
                        redacted_rows = redacted,
                        "Redacted conversation history for disconnected OAuth connector"
                    );
                }
                Err(error) => {
                    tracing::warn!(
                        origin = %service,
                        %error,
                        "Failed to redact conversation history for disconnected OAuth connector"
                    );
                }
            }
        })
    }));
}

/// Build the daemon's [`OAuthGateway`] with built-in providers, config
/// providers, the connector-origin disconnect hook, and restored connections.
pub async fn build_configured_gateway(
    config: &AppConfig,
    state_store: Arc<dyn crate::traits::OAuthGatewayStore>,
    http_profiles: SharedHttpProfiles,
    pool: SqlitePool,
) -> OAuthGateway {
    let callback_url = config
        .oauth
        .callback_url
        .clone()
        .unwrap_or_else(|| format!("http://localhost:{}", config.daemon.health_port));
    let gateway = daemon_gateway(state_store, http_profiles, callback_url);
    register_origin_disconnect_hook(&gateway, pool);

    // Register built-in providers.
    for name in crate::oauth::providers::builtin_provider_names() {
        if let Some(provider) = crate::oauth::providers::get_builtin_provider(name) {
            gateway.register_provider(provider).await;
        }
    }

    // Register custom providers from config.
    for (name, provider_config) in &config.oauth.providers {
        gateway
            .register_config_provider(name, provider_config)
            .await;
    }

    // Restore existing connections from DB + keychain.
    gateway.restore_connections().await;

    gateway
}

/// [`aidaemon_mcp::registry::OAuthBearerFactory`] backed by [`OAuthGateway`],
/// vending one shared [`aidaemon_mcp::BearerTokenProvider`] per OAuth service
/// profile (for example one provider shared by all nine Google Workspace
/// endpoints).
#[derive(Clone)]
pub struct OAuthGatewayBearerFactory {
    gateway: OAuthGateway,
}

impl OAuthGatewayBearerFactory {
    pub fn new(gateway: OAuthGateway) -> Self {
        Self { gateway }
    }
}

struct OAuthGatewayBearerProvider {
    gateway: OAuthGateway,
    oauth_service: String,
}

#[async_trait]
impl aidaemon_mcp::BearerTokenProvider for OAuthGatewayBearerProvider {
    async fn access_token(&self) -> Result<String, String> {
        self.gateway
            .get_valid_access_token(&self.oauth_service)
            .await
            .map_err(|err| err.to_string())
    }
}

impl aidaemon_mcp::registry::OAuthBearerFactory for OAuthGatewayBearerFactory {
    fn bearer_provider(&self, oauth_service: &str) -> Arc<dyn aidaemon_mcp::BearerTokenProvider> {
        Arc::new(OAuthGatewayBearerProvider {
            gateway: self.gateway.clone(),
            oauth_service: oauth_service.to_string(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::traits::store_prelude::*;
    use aidaemon_memory::origin::{OriginRecordKind, OriginStore, origin_tag_for_google_derived};
    use aidaemon_runtime::state::origin::{HistoryOriginStore, REDACTED_HISTORY_CONTENT};
    use aidaemon_tools::services::{OAuthConnection, OAuthGatewayStore};
    use chrono::{Duration, Utc};
    use sqlx::Row;

    #[tokio::test]
    async fn remove_connection_triggers_disconnect_hook_purging_memory_and_redacting_history() {
        let db_file = tempfile::NamedTempFile::new().unwrap();
        let embedding = Arc::new(crate::memory::embeddings::EmbeddingService::deterministic());
        let state = Arc::new(
            crate::state::SqliteStateStore::for_tests(
                db_file.path().to_str().unwrap(),
                100,
                None,
                embedding,
            )
            .await
            .unwrap(),
        );
        let pool = state.pool();
        let http_profiles: SharedHttpProfiles =
            Arc::new(tokio::sync::RwLock::new(std::collections::HashMap::new()));
        let secrets = Arc::new(aidaemon_secrets::MemorySecretStore::new());
        let gateway = OAuthGateway::new(
            state.clone() as Arc<dyn OAuthGatewayStore>,
            secrets,
            http_profiles,
            "http://localhost:8080".to_string(),
        );
        register_origin_disconnect_hook(&gateway, pool.clone());

        // Persist a synthetic OAuth connection row for `google:personal`.
        state
            .save_oauth_connection(&OAuthConnection {
                id: 0,
                service: "google:personal".to_string(),
                auth_type: "oauth2_pkce".to_string(),
                username: Some("alice.rivera@acme.test".to_string()),
                account_id: None,
                scopes: "[\"https://www.googleapis.com/auth/gmail.readonly\"]".to_string(),
                token_expires_at: None,
                created_at: Utc::now().to_rfc3339(),
                updated_at: Utc::now().to_rfc3339(),
            })
            .await
            .unwrap();

        let now = Utc::now();
        let now_str = now.to_rfc3339();
        // Insert a derived fact for google:personal and one for google:work.
        let personal_fact_id: i64 = sqlx::query_scalar(
            "INSERT INTO facts (category, key, value, source, created_at, updated_at)
             VALUES ('work', 'acme_personal_note', 'Alice Rivera personal email note', 'agent', ?1, ?1)
             RETURNING id",
        )
        .bind(&now_str)
        .fetch_one(&pool)
        .await
        .unwrap();
        let work_fact_id: i64 = sqlx::query_scalar(
            "INSERT INTO facts (category, key, value, source, created_at, updated_at)
             VALUES ('work', 'acme_work_note', 'Jordan Lee work note', 'agent', ?1, ?1)
             RETURNING id",
        )
        .bind(&now_str)
        .fetch_one(&pool)
        .await
        .unwrap();

        let origin_store = aidaemon_memory::SqliteOriginStore::new(pool.clone());
        origin_store
            .tag_origin(origin_tag_for_google_derived(
                OriginRecordKind::Fact,
                personal_fact_id.to_string(),
                "google:personal",
                now,
            ))
            .await
            .unwrap();
        origin_store
            .tag_origin(origin_tag_for_google_derived(
                OriginRecordKind::Fact,
                work_fact_id.to_string(),
                "google:work",
                now,
            ))
            .await
            .unwrap();

        // Insert tagged history events for google:personal and google:work.
        let personal_event_id: i64 = sqlx::query_scalar(
            "INSERT INTO events (session_id, event_type, data, created_at, turn_id)
             VALUES ('telegram:synthetic-user-1', 'assistant_response', ?1, ?2, 'turn-p')
             RETURNING id",
        )
        .bind(
            serde_json::json!({
                "message_id": "msg-personal-1",
                "content": "Personal Gmail summary for Alice Rivera",
                "turn_id": "turn-p",
                "model": "test"
            })
            .to_string(),
        )
        .bind(&now_str)
        .fetch_one(&pool)
        .await
        .unwrap();
        let work_event_id: i64 = sqlx::query_scalar(
            "INSERT INTO events (session_id, event_type, data, created_at, turn_id)
             VALUES ('telegram:synthetic-user-1', 'assistant_response', ?1, ?2, 'turn-w')
             RETURNING id",
        )
        .bind(
            serde_json::json!({
                "message_id": "msg-work-1",
                "content": "Work calendar summary for Jordan Lee",
                "turn_id": "turn-w",
                "model": "test"
            })
            .to_string(),
        )
        .bind(&now_str)
        .fetch_one(&pool)
        .await
        .unwrap();

        HistoryOriginStore::tag_history_message(&pool, "msg-personal-1", "google:personal")
            .await
            .unwrap();
        HistoryOriginStore::tag_history_message(&pool, "msg-work-1", "google:work")
            .await
            .unwrap();

        // Disconnect google:personal -> hook must purge personal fact & redact personal event,
        // leaving google:work completely untouched!
        gateway.remove_connection("google:personal").await.unwrap();

        let remaining_facts: Vec<i64> = sqlx::query_scalar("SELECT id FROM facts ORDER BY id")
            .fetch_all(&pool)
            .await
            .unwrap();
        assert_eq!(remaining_facts, vec![work_fact_id]);

        let personal_event_raw: String = sqlx::query("SELECT data FROM events WHERE id = ?1")
            .bind(personal_event_id)
            .fetch_one(&pool)
            .await
            .unwrap()
            .get("data");
        let personal_event: serde_json::Value = serde_json::from_str(&personal_event_raw).unwrap();
        assert_eq!(
            personal_event["content"].as_str(),
            Some(REDACTED_HISTORY_CONTENT)
        );

        let work_event_raw: String = sqlx::query("SELECT data FROM events WHERE id = ?1")
            .bind(work_event_id)
            .fetch_one(&pool)
            .await
            .unwrap()
            .get("data");
        let work_event: serde_json::Value = serde_json::from_str(&work_event_raw).unwrap();
        assert_eq!(
            work_event["content"].as_str(),
            Some("Work calendar summary for Jordan Lee")
        );

        // Also verify 30-day TTL sweep deletes expired derived rows and keeps fresh ones.
        let expired_fact_id: i64 = sqlx::query_scalar(
            "INSERT INTO facts (category, key, value, source, created_at, updated_at)
             VALUES ('work', 'acme_expired', 'Old derived note', 'agent', ?1, ?1)
             RETURNING id",
        )
        .bind(&now_str)
        .fetch_one(&pool)
        .await
        .unwrap();
        origin_store
            .tag_origin(origin_tag_for_google_derived(
                OriginRecordKind::Fact,
                expired_fact_id.to_string(),
                "google:work",
                now - Duration::days(31),
            ))
            .await
            .unwrap();

        let report = crate::startup::runtime::sweep_expired_origins_once(&pool)
            .await
            .unwrap();
        assert_eq!(report.facts_deleted, 1);
        let remaining_after_sweep: Vec<i64> =
            sqlx::query_scalar("SELECT id FROM facts ORDER BY id")
                .fetch_all(&pool)
                .await
                .unwrap();
        assert_eq!(remaining_after_sweep, vec![work_fact_id]);
    }
}

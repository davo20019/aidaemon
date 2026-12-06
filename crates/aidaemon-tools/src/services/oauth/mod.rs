//! OAuth connections for tools: the gateway that runs authorization flows
//! (PKCE, authorization code, client credentials), stores the tokens in a
//! [`SecretStore`] and the connection rows in an [`OAuthGatewayStore`], and
//! keeps the matching bearer profile in the shared HTTP auth profiles. The
//! host serves the browser callback (`/oauth/callback` under its callback
//! base URL) and passes it to [`OAuthGateway::handle_callback`].

pub mod providers;

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use base64::Engine;
use sha2::Digest;
use tokio::sync::{Mutex, RwLock, oneshot};
use tracing::{info, warn};

use aidaemon_secrets::{SecretStore, names};
use serde::Deserialize;

use crate::http_request::{HttpAuthProfile, HttpAuthType};
use crate::services::{OAuthConnection, OAuthGatewayStore, PendingOAuthFlow};

/// A custom OAuth provider as configured (`[oauth.providers.<name>]`).
#[derive(Debug, Deserialize, Clone)]
pub struct OAuthProviderConfig {
    #[serde(default)]
    pub display_name: Option<String>,
    pub auth_type: String,
    pub authorize_url: String,
    pub token_url: String,
    #[serde(default)]
    pub scopes: Vec<String>,
    #[serde(default)]
    pub allowed_domains: Vec<String>,
}

/// Timeout for OAuth flow completion (10 minutes).
const FLOW_TIMEOUT_SECS: u64 = 600;
const RECENT_FLOW_RESULT_TTL_SECS: i64 = 900;
const FLOW_EXPIRED_MESSAGE: &str = "OAuth flow expired (10 minutes). Please try again.";
const INVALID_OR_USED_FLOW_MESSAGE: &str =
    "OAuth flow expired or was already used. Please start a new connection attempt.";
const ACCESS_TOKEN_REFRESH_SKEW_SECS: i64 = 60;

fn access_token_needs_refresh(
    connection: &OAuthConnection,
    now: chrono::DateTime<chrono::Utc>,
) -> bool {
    let Some(expires_at) = connection.token_expires_at.as_deref() else {
        return false;
    };
    chrono::DateTime::parse_from_rfc3339(expires_at)
        .map(|expires_at| {
            expires_at.with_timezone(&chrono::Utc)
                <= now + chrono::Duration::seconds(ACCESS_TOKEN_REFRESH_SKEW_SECS)
        })
        // Corrupt expiry metadata must not cause an unknown-age bearer to be
        // loaded indefinitely. A bounded refresh either repairs it or leaves
        // the profile unavailable with a visible warning.
        .unwrap_or(true)
}

/// How an expired or missing bearer gets replaced without owner involvement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CredentialRefreshPath {
    /// A stored refresh token plus client credentials.
    RefreshToken,
    /// The client-credentials grant; no user token is involved.
    ClientCredentials,
}

/// Durable readiness of an OAuth-managed credential, derived from the stored
/// connection row plus secret-store presence.
///
/// This is a read-only projection. An owner audit must never exchange a
/// refresh token to find out whether it works — providers such as X rotate
/// the refresh token on every use — so the projection states what the next
/// authenticated call (and daemon startup) will do instead of doing it.
/// Without it, list surfaces printed only a raw `expires:` timestamp, and a
/// two-hour bearer that had expired since the last call read as "missing"
/// even though `refresh_access_token_if_needed` mints a fresh one before use.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CredentialReadiness {
    /// A bearer is stored and stays valid past the refresh skew.
    Ready { valid_until: Option<String> },
    /// The bearer is expired or not stored, but a refresh path exists, so the
    /// next call mints a fresh one automatically.
    Refreshable {
        expired_at: Option<String>,
        path: CredentialRefreshPath,
    },
    /// No usable bearer and no refresh path: the owner must reconnect.
    ReauthRequired { missing: Vec<&'static str> },
}

impl CredentialReadiness {
    /// Compute readiness for a stored connection at `now` without touching
    /// the network.
    pub fn for_connection(
        connection: &OAuthConnection,
        now: chrono::DateTime<chrono::Utc>,
        secrets: &dyn SecretStore,
    ) -> Self {
        let service = connection.service.as_str();
        let stored = |suffix: &str| secrets.contains(&names::oauth(service, suffix));
        let has_access_token = stored("access_token");
        let has_refresh_token = stored("refresh_token");
        let has_client_id = stored("client_id");
        let has_client_secret = stored("client_secret");
        let client_credentials_grant = connection.auth_type == "oauth2_client_credentials";

        if has_access_token && !access_token_needs_refresh(connection, now) {
            return Self::Ready {
                valid_until: connection.token_expires_at.clone(),
            };
        }

        let expired_at = has_access_token
            .then(|| connection.token_expires_at.clone())
            .flatten();
        if has_client_id && has_client_secret {
            if client_credentials_grant {
                return Self::Refreshable {
                    expired_at,
                    path: CredentialRefreshPath::ClientCredentials,
                };
            }
            if has_refresh_token {
                return Self::Refreshable {
                    expired_at,
                    path: CredentialRefreshPath::RefreshToken,
                };
            }
        }

        let mut missing = Vec::new();
        if !has_access_token {
            missing.push("access token");
        }
        if !client_credentials_grant && !has_refresh_token {
            missing.push("refresh token");
        }
        if !has_client_id {
            missing.push("client id");
        }
        if !has_client_secret {
            missing.push("client secret");
        }
        Self::ReauthRequired { missing }
    }

    /// Stable machine-readable state name.
    pub fn state(&self) -> &'static str {
        match self {
            Self::Ready { .. } => "ready",
            Self::Refreshable { .. } => "ready-via-refresh",
            Self::ReauthRequired { .. } => "reauth-required",
        }
    }

    /// One-line readout shared by every credential list surface so an audit
    /// reads the same typed answer wherever it looks: `<state> (<detail>)`.
    pub fn describe(&self) -> String {
        let detail = match self {
            Self::Ready {
                valid_until: Some(valid_until),
            } => format!("bearer valid until {valid_until}"),
            Self::Ready { valid_until: None } => "bearer stored, no expiry recorded".to_string(),
            Self::Refreshable { expired_at, path } => {
                let bearer = match expired_at {
                    Some(expired_at) => format!("bearer expired at {expired_at}"),
                    None => "no bearer stored".to_string(),
                };
                let path = match path {
                    CredentialRefreshPath::RefreshToken => "refresh token stored",
                    CredentialRefreshPath::ClientCredentials => "client-credentials grant",
                };
                format!(
                    "{bearer}; {path}; refreshed automatically before the next authenticated call"
                )
            }
            Self::ReauthRequired { missing } if missing.is_empty() => {
                "stored bearer is expired and no refresh path exists".to_string()
            }
            Self::ReauthRequired { missing } => format!("missing: {}", missing.join(", ")),
        };
        format!("{} ({detail})", self.state())
    }
}

/// OAuth type enum.
#[derive(Debug, Clone, PartialEq)]
pub enum OAuthType {
    OAuth2Pkce,
    OAuth2AuthorizationCode,
    OAuth2ClientCredentials,
    OAuth1a,
}

/// Defines an OAuth provider's endpoints and configuration.
#[derive(Debug, Clone)]
pub struct OAuthProvider {
    pub name: String,
    pub display_name: String,
    pub auth_type: OAuthType,
    pub authorize_url: String,
    pub token_url: String,
    pub scopes: Vec<String>,
    pub allowed_domains: Vec<String>,
}

/// Result of a completed OAuth flow.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct OAuthFlowResult {
    pub service: String,
    pub username: Option<String>,
    /// Whether the OAuth exchange succeeded and stored tokens.
    pub connected: bool,
    pub message: String,
}

/// A pending OAuth flow awaiting callback.
struct PendingFlow {
    provider_name: String,
    code_verifier: Option<String>,
    #[allow(dead_code)]
    session_id: String,
    #[allow(dead_code)]
    created_at: chrono::DateTime<chrono::Utc>,
    result_tx: oneshot::Sender<OAuthFlowResult>,
}

/// How a browser OAuth callback ended. The callback page shows the message
/// and picks success or error styling from the variant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OAuthCallbackOutcome {
    /// Tokens were exchanged and stored.
    Connected { message: String },
    /// The provider denied access, the flow expired or was already used, or
    /// the token exchange failed.
    Failed { message: String },
}

impl OAuthCallbackOutcome {
    fn failed(message: impl Into<String>) -> Self {
        Self::Failed {
            message: message.into(),
        }
    }

    pub fn is_connected(&self) -> bool {
        matches!(self, Self::Connected { .. })
    }

    pub fn message(&self) -> &str {
        match self {
            Self::Connected { message } | Self::Failed { message } => message,
        }
    }
}

struct RecentFlowResult {
    outcome: OAuthCallbackOutcome,
    recorded_at: chrono::DateTime<chrono::Utc>,
}

struct ResolvedPendingFlow {
    state: String,
    provider_name: String,
    code_verifier: Option<String>,
    created_at: chrono::DateTime<chrono::Utc>,
    result_tx: Option<oneshot::Sender<OAuthFlowResult>>,
}

/// Query parameters as (name, value) pairs.
type AuthParams = Vec<(String, String)>;

/// Shared HTTP auth profiles map type.
pub use crate::http_request::SharedHttpProfiles;

/// Called with the service name (`google`, `google:work`) after
/// [`OAuthGateway::remove_connection`] has removed that connection's row,
/// tokens and HTTP profile, so a host can drop what it holds for it (data
/// fetched under that credential, a remote MCP session using its bearer).
pub type DisconnectHook =
    Arc<dyn Fn(String) -> Pin<Box<dyn Future<Output = ()> + Send>> + Send + Sync>;

/// The separator between a provider and a named account profile in a
/// service name: `google:work` is the `work` account of provider `google`.
pub const PROFILE_SEPARATOR: char = ':';

/// The provider a service name is an account of: `google` for
/// `google:work`, the name itself when it names no profile.
pub fn base_provider_name(service: &str) -> &str {
    service
        .split_once(PROFILE_SEPARATOR)
        .map_or(service, |(base, _)| base)
}

/// The account profile a service name names (`work` for `google:work`), or
/// `None` for a bare provider name.
pub fn profile_name(service: &str) -> Option<&str> {
    service
        .split_once(PROFILE_SEPARATOR)
        .map(|(_, profile)| profile)
        .filter(|profile| !profile.is_empty())
}

/// Authorization-request parameters every Google account needs: without
/// `access_type=offline` Google issues no refresh token, so the bearer dies
/// after an hour; `prompt=consent` makes a reconnect issue a new refresh
/// token instead of reusing the grant silently without one.
fn default_extra_auth_params(base_provider: &str) -> Vec<(String, String)> {
    match base_provider {
        "google" => vec![
            ("access_type".to_string(), "offline".to_string()),
            ("prompt".to_string(), "consent".to_string()),
        ],
        _ => Vec::new(),
    }
}

/// The scopes a new account profile of `base_provider` asks for when none
/// were chosen, when they differ from the provider's: a Google profile
/// starts read-only ([`providers::GOOGLE_DEFAULT_SCOPE_BUNDLE`]).
fn default_profile_scopes(base_provider: &str) -> Option<Vec<String>> {
    match base_provider {
        "google" => providers::google_scope_bundle(providers::GOOGLE_DEFAULT_SCOPE_BUNDLE)
            .map(providers::GoogleScopeBundle::scope_urls),
        _ => None,
    }
}

/// Query parameters the gateway itself sets on an authorization URL; extra
/// parameters never replace them.
const RESERVED_AUTH_PARAMS: &[&str] = &[
    "response_type",
    "client_id",
    "redirect_uri",
    "scope",
    "state",
    "code_challenge",
    "code_challenge_method",
];

/// Whether a URL's host is this machine (`localhost`, `127.0.0.0/8`, `::1`).
pub fn is_loopback_url(url: &str) -> bool {
    let Ok(parsed) = reqwest::Url::parse(url.trim()) else {
        return false;
    };
    let Some(host) = parsed.host_str() else {
        return false;
    };
    let host = host.trim_start_matches('[').trim_end_matches(']');
    if let Ok(address) = host.parse::<std::net::IpAddr>() {
        return address.is_loopback();
    }
    let host = host.trim_end_matches('.').to_ascii_lowercase();
    host == "localhost" || host.ends_with(".localhost")
}

/// The OAuth gateway manages OAuth flows and stores tokens.
#[derive(Clone)]
pub struct OAuthGateway {
    providers: Arc<RwLock<HashMap<String, OAuthProvider>>>,
    pending_flows: Arc<RwLock<HashMap<String, PendingFlow>>>,
    recent_flow_results: Arc<RwLock<HashMap<String, RecentFlowResult>>>,
    state_store: Arc<dyn OAuthGatewayStore>,
    secrets: Arc<dyn SecretStore>,
    http_profiles: SharedHttpProfiles,
    callback_base_url: String,
    /// The command a host's owner runs to store a missing client secret,
    /// named in the error (`aidaemon keychain set`).
    secret_set_command: Option<String>,
    /// Serializes token exchanges so concurrent authenticated requests cannot
    /// race a rotating refresh token or overwrite a newer bearer with an older
    /// response.
    refresh_lock: Arc<Mutex<()>>,
    /// Extra authorization-URL parameters per service or base provider, set
    /// by [`OAuthGateway::set_extra_auth_params`]; they replace the
    /// provider's defaults.
    extra_auth_params: Arc<std::sync::RwLock<HashMap<String, AuthParams>>>,
    /// Scopes a service asks for instead of its provider's, set by
    /// [`OAuthGateway::set_profile_scopes`].
    scope_overrides: Arc<std::sync::RwLock<HashMap<String, Vec<String>>>>,
    disconnect_hooks: Arc<std::sync::RwLock<Vec<DisconnectHook>>>,
}

impl OAuthGateway {
    /// A gateway keeping connections in `state_store` and tokens and client
    /// credentials in `secrets` (under [`names::oauth`]), with the browser
    /// callback at `{callback_base_url}/oauth/callback`.
    pub fn new(
        state_store: Arc<dyn OAuthGatewayStore>,
        secrets: Arc<dyn SecretStore>,
        http_profiles: SharedHttpProfiles,
        callback_base_url: String,
    ) -> Self {
        Self {
            providers: Arc::new(RwLock::new(HashMap::new())),
            pending_flows: Arc::new(RwLock::new(HashMap::new())),
            recent_flow_results: Arc::new(RwLock::new(HashMap::new())),
            state_store,
            secrets,
            http_profiles,
            callback_base_url,
            secret_set_command: None,
            refresh_lock: Arc::new(Mutex::new(())),
            extra_auth_params: Arc::new(std::sync::RwLock::new(HashMap::new())),
            scope_overrides: Arc::new(std::sync::RwLock::new(HashMap::new())),
            disconnect_hooks: Arc::new(std::sync::RwLock::new(Vec::new())),
        }
    }

    /// Name the command that stores a missing client credential, so the error
    /// tells the owner how (`"aidaemon keychain set"`).
    pub fn with_secret_set_command(mut self, command: impl Into<String>) -> Self {
        self.secret_set_command = Some(command.into());
        self
    }

    /// Where the gateway keeps tokens and client credentials.
    pub fn secrets(&self) -> &Arc<dyn SecretStore> {
        &self.secrets
    }

    /// Register a built-in OAuth provider.
    pub async fn register_provider(&self, provider: OAuthProvider) {
        let mut providers = self.providers.write().await;
        providers.insert(provider.name.clone(), provider);
    }

    /// Register a custom provider from config.
    pub async fn register_config_provider(&self, name: &str, config: &OAuthProviderConfig) {
        let auth_type = match config.auth_type.as_str() {
            "oauth2_authorization_code" | "authorization_code" | "auth_code" => {
                OAuthType::OAuth2AuthorizationCode
            }
            "oauth2_client_credentials" | "client_credentials" => {
                OAuthType::OAuth2ClientCredentials
            }
            "oauth1a" => OAuthType::OAuth1a,
            _ => OAuthType::OAuth2Pkce,
        };
        let provider = OAuthProvider {
            name: name.to_string(),
            display_name: config
                .display_name
                .clone()
                .filter(|value| !value.trim().is_empty())
                .unwrap_or_else(|| name.to_string()),
            auth_type,
            authorize_url: config.authorize_url.clone(),
            token_url: config.token_url.clone(),
            scopes: config.scopes.clone(),
            allowed_domains: config.allowed_domains.clone(),
        };
        self.register_provider(provider).await;
    }

    /// Remove a registered OAuth provider definition from the live gateway.
    pub async fn unregister_provider(&self, name: &str) -> bool {
        let mut providers = self.providers.write().await;
        providers.remove(name).is_some()
    }

    /// List all registered providers.
    pub async fn list_providers(&self) -> Vec<(String, String)> {
        let providers = self.providers.read().await;
        providers
            .values()
            .map(|p| (p.name.clone(), p.display_name.clone()))
            .collect()
    }

    /// Get a provider by name. A named account profile (`google:work`) that
    /// is not registered itself inherits its base provider's definition
    /// (`google`) under its own name, so its client credentials, tokens,
    /// connection row and HTTP profile stay its own. Scopes set with
    /// [`OAuthGateway::set_profile_scopes`] replace the provider's.
    pub async fn get_provider(&self, name: &str) -> Option<OAuthProvider> {
        let mut provider = {
            let providers = self.providers.read().await;
            match providers.get(name) {
                Some(provider) => provider.clone(),
                None => {
                    let profile = profile_name(name)?;
                    let base_name = base_provider_name(name);
                    let base = providers.get(base_name)?;
                    OAuthProvider {
                        name: name.to_string(),
                        display_name: format!("{} ({profile})", base.display_name),
                        scopes: default_profile_scopes(base_name)
                            .unwrap_or_else(|| base.scopes.clone()),
                        ..base.clone()
                    }
                }
            }
        };
        if let Some(scopes) = self.scope_overrides_read().get(name) {
            provider.scopes = scopes.clone();
        }
        Some(provider)
    }

    fn scope_overrides_read(&self) -> std::sync::RwLockReadGuard<'_, HashMap<String, Vec<String>>> {
        self.scope_overrides
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Ask for `scopes` instead of the provider's when `service` next
    /// connects (a narrower or wider grant for one account profile). An empty
    /// list clears the override.
    pub fn set_profile_scopes(&self, service: &str, scopes: Vec<String>) {
        let mut overrides = self
            .scope_overrides
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if scopes.is_empty() {
            overrides.remove(service);
        } else {
            overrides.insert(service.to_string(), scopes);
        }
    }

    /// Extra query parameters for `provider`'s authorization URL (a service
    /// such as `google:work`, or a base provider for all its profiles). They
    /// replace the provider's defaults; an empty list sends none. Parameters
    /// the gateway sets itself (`client_id`, `scope`, `state`, ...) are
    /// never replaced.
    pub fn set_extra_auth_params(&self, provider: &str, params: Vec<(String, String)>) {
        self.extra_auth_params
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(provider.to_string(), params);
    }

    /// The extra authorization-URL parameters `service` sends: its own, else
    /// its base provider's, else the base provider's defaults
    /// (`access_type=offline` and `prompt=consent` for Google).
    pub fn extra_auth_params(&self, service: &str) -> Vec<(String, String)> {
        let base = base_provider_name(service);
        let configured = self
            .extra_auth_params
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        configured
            .get(service)
            .or_else(|| configured.get(base))
            .cloned()
            .unwrap_or_else(|| default_extra_auth_params(base))
            .into_iter()
            .filter(|(key, _)| !key.is_empty() && !RESERVED_AUTH_PARAMS.contains(&key.as_str()))
            .collect()
    }

    /// Run `hook` with the service name each time a connection is removed.
    pub fn add_disconnect_hook(&self, hook: DisconnectHook) {
        self.disconnect_hooks
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(hook);
    }

    pub fn callback_url(&self) -> String {
        Self::normalize_callback_url(&self.callback_base_url)
    }

    /// Whether the browser callback is on this machine (`localhost`,
    /// `127.0.0.1`, `::1`). A provider console registers such a client as a
    /// desktop/installed app; a public HTTPS callback needs a web-app client,
    /// and only it lets a flow finish from another device.
    pub fn is_loopback_callback(&self) -> bool {
        is_loopback_url(&self.callback_url())
    }

    /// Finish a sign-in from the address its browser ended on, sent by the
    /// owner as a message. A loopback callback approved on another device (a
    /// phone) lands on a page that cannot load there; its address still
    /// carries the state and the one-time code, and the code is only good
    /// with the verifier and client secret this gateway holds.
    ///
    /// `None` when `text` is not this gateway's callback address, so the
    /// message goes on as an ordinary one. Any message that is that address
    /// is answered here, even for a flow that is unknown or used, so a code
    /// never reaches a model or the chat history.
    pub async fn complete_pasted_callback(&self, text: &str) -> Option<OAuthCallbackOutcome> {
        let pasted = Self::parse_pasted_callback(&self.callback_url(), text)?;
        let query: HashMap<String, String> = pasted.query_pairs().into_owned().collect();
        let Some(state) = query.get("state") else {
            return Some(OAuthCallbackOutcome::failed(INVALID_OR_USED_FLOW_MESSAGE));
        };
        let outcome = self
            .handle_callback(
                state,
                query.get("code").map(String::as_str),
                query.get("error").map(String::as_str),
            )
            .await;
        Some(outcome.unwrap_or_else(|error| OAuthCallbackOutcome::failed(error.to_string())))
    }

    /// `text` as this gateway's callback address: one URL alone in the
    /// message with the callback's host, port and path. Machine format: a
    /// URL, compared parsed, never as a substring of prose.
    fn parse_pasted_callback(callback_url: &str, text: &str) -> Option<reqwest::Url> {
        let text = text.trim().trim_matches(|c| matches!(c, '<' | '>' | '`'));
        if text.is_empty() || text.chars().any(char::is_whitespace) {
            return None;
        }
        let callback = reqwest::Url::parse(callback_url).ok()?;
        // Some browsers copy the address without its scheme.
        let pasted = reqwest::Url::parse(text)
            .ok()
            .filter(|url| url.has_host())
            .or_else(|| reqwest::Url::parse(&format!("{}://{text}", callback.scheme())).ok())?;
        let same_place = pasted.host_str() == callback.host_str()
            && pasted.port_or_known_default() == callback.port_or_known_default()
            && pasted.path().trim_end_matches('/') == callback.path().trim_end_matches('/');
        (same_place && pasted.query().is_some()).then_some(pasted)
    }

    fn normalize_callback_url(callback_base_url: &str) -> String {
        let trimmed = callback_base_url.trim().trim_end_matches('/');
        if trimmed.ends_with("/oauth/callback") {
            trimmed.to_string()
        } else {
            format!("{trimmed}/oauth/callback")
        }
    }

    /// Generate a PKCE code verifier (43-128 chars, URL-safe).
    fn generate_code_verifier() -> String {
        use rand::RngExt;
        let mut rng = rand::rng();
        let bytes: Vec<u8> = (0..32).map(|_| rng.random()).collect();
        base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(&bytes)
    }

    /// Generate PKCE code challenge from verifier: BASE64URL(SHA256(verifier)).
    fn generate_code_challenge(verifier: &str) -> String {
        let hash = sha2::Sha256::digest(verifier.as_bytes());
        base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(hash)
    }

    /// Generate a random state parameter for CSRF protection.
    fn generate_state() -> String {
        uuid::Uuid::new_v4().to_string()
    }

    pub fn expired_flow_message() -> &'static str {
        FLOW_EXPIRED_MESSAGE
    }

    fn parse_pending_flow_created_at(raw: &str) -> Option<chrono::DateTime<chrono::Utc>> {
        chrono::DateTime::parse_from_rfc3339(raw)
            .ok()
            .map(|parsed| parsed.with_timezone(&chrono::Utc))
    }

    fn flow_cutoff() -> chrono::DateTime<chrono::Utc> {
        chrono::Utc::now() - chrono::Duration::seconds(FLOW_TIMEOUT_SECS as i64)
    }

    fn flow_is_expired(created_at: chrono::DateTime<chrono::Utc>) -> bool {
        created_at < Self::flow_cutoff()
    }

    async fn remember_recent_flow_result(&self, state: &str, outcome: OAuthCallbackOutcome) {
        let cutoff = chrono::Utc::now() - chrono::Duration::seconds(RECENT_FLOW_RESULT_TTL_SECS);
        let mut recent = self.recent_flow_results.write().await;
        recent.retain(|_, result| result.recorded_at >= cutoff);
        recent.insert(
            state.to_string(),
            RecentFlowResult {
                outcome,
                recorded_at: chrono::Utc::now(),
            },
        );
    }

    async fn recent_flow_result(&self, state: &str) -> Option<OAuthCallbackOutcome> {
        let cutoff = chrono::Utc::now() - chrono::Duration::seconds(RECENT_FLOW_RESULT_TTL_SECS);
        let mut recent = self.recent_flow_results.write().await;
        recent.retain(|_, result| result.recorded_at >= cutoff);
        recent.get(state).map(|result| result.outcome.clone())
    }

    async fn finalize_flow_result(
        &self,
        flow: ResolvedPendingFlow,
        outcome: OAuthCallbackOutcome,
    ) -> OAuthCallbackOutcome {
        self.remember_recent_flow_result(&flow.state, outcome.clone())
            .await;
        if let Some(result_tx) = flow.result_tx {
            let _ = result_tx.send(OAuthFlowResult {
                service: flow.provider_name,
                username: None,
                connected: outcome.is_connected(),
                message: outcome.message().to_string(),
            });
        }
        outcome
    }

    async fn resolve_pending_flow(
        &self,
        state: &str,
    ) -> anyhow::Result<Option<ResolvedPendingFlow>> {
        if let Some(stored) = self.state_store.get_pending_oauth_flow(state).await? {
            self.state_store.delete_pending_oauth_flow(state).await?;
            let result_tx = {
                let mut flows = self.pending_flows.write().await;
                flows.remove(state).map(|flow| flow.result_tx)
            };
            let created_at = match Self::parse_pending_flow_created_at(&stored.created_at) {
                Some(created_at) => created_at,
                None => {
                    warn!(
                        state = %state,
                        stored_created_at = %stored.created_at,
                        "Pending OAuth flow has an invalid timestamp; treating it as expired"
                    );
                    chrono::Utc::now() - chrono::Duration::seconds((FLOW_TIMEOUT_SECS as i64) + 1)
                }
            };
            return Ok(Some(ResolvedPendingFlow {
                state: stored.state,
                provider_name: stored.service,
                code_verifier: stored.code_verifier,
                created_at,
                result_tx,
            }));
        }

        let flow = {
            let mut flows = self.pending_flows.write().await;
            flows.remove(state)
        };
        Ok(flow.map(|flow| ResolvedPendingFlow {
            state: state.to_string(),
            provider_name: flow.provider_name,
            code_verifier: flow.code_verifier,
            created_at: flow.created_at,
            result_tx: Some(flow.result_tx),
        }))
    }

    pub async fn expire_pending_flow(
        &self,
        state: &str,
        message: Option<String>,
    ) -> anyhow::Result<bool> {
        let Some(flow) = self.resolve_pending_flow(state).await? else {
            return Ok(false);
        };
        let service = flow.provider_name.clone();
        let message = message.unwrap_or_else(|| Self::expired_flow_message().to_string());
        let final_outcome = self
            .finalize_flow_result(flow, OAuthCallbackOutcome::failed(message))
            .await;
        info!(
            service = %service,
            state = %state,
            message = %final_outcome.message(),
            "Expired pending OAuth flow"
        );
        Ok(true)
    }

    /// Check if client credentials exist in the secret store for a service.
    pub fn has_credentials(&self, service: &str) -> bool {
        self.secrets.contains(&names::oauth(service, "client_id"))
    }

    /// Check if both `client_id` and `client_secret` exist in the secret store
    /// for a service (what interactive OAuth flows require).
    pub fn has_client_credentials(&self, service: &str) -> bool {
        self.secrets.contains(&names::oauth(service, "client_id"))
            && self
                .secrets
                .contains(&names::oauth(service, "client_secret"))
    }

    fn missing_credential(&self, what: &str, key: &str) -> anyhow::Error {
        match self.secret_set_command.as_deref() {
            Some(command) => anyhow::anyhow!(
                "{} not found in keychain. Set it with: {} {}",
                what,
                command,
                key
            ),
            None => anyhow::anyhow!("{} not found in the secret store under '{}'", what, key),
        }
    }

    /// Get client credentials from the secret store.
    fn get_credentials(&self, service: &str) -> anyhow::Result<(String, String)> {
        let client_id_key = names::oauth(service, "client_id");
        let client_secret_key = names::oauth(service, "client_secret");
        let client_id = self
            .secrets
            .get(&client_id_key)
            .map_err(|_| self.missing_credential("Client ID", &client_id_key))?
            .into_exposed();
        let client_secret = self
            .secrets
            .get(&client_secret_key)
            .map_err(|_| self.missing_credential("Client secret", &client_secret_key))?
            .into_exposed();
        Ok((client_id, client_secret))
    }

    /// Start an interactive OAuth authorization flow.
    /// Returns the authorize URL and a receiver for the flow result.
    pub async fn start_oauth2_flow(
        &self,
        service: &str,
        session_id: &str,
    ) -> anyhow::Result<(String, oneshot::Receiver<OAuthFlowResult>)> {
        let provider = self
            .get_provider(service)
            .await
            .ok_or_else(|| anyhow::anyhow!("Unknown OAuth provider: {}", service))?;

        if !matches!(
            provider.auth_type,
            OAuthType::OAuth2Pkce | OAuthType::OAuth2AuthorizationCode
        ) {
            return Err(anyhow::anyhow!(
                "Provider '{}' does not support interactive OAuth authorization flows",
                service
            ));
        }

        let (client_id, _) = self.get_credentials(service)?;

        let state = Self::generate_state();
        let code_verifier = if provider.auth_type == OAuthType::OAuth2Pkce {
            Some(Self::generate_code_verifier())
        } else {
            None
        };

        let callback_url = self.callback_url();
        let scopes = provider.scopes.join(" ");

        let mut authorize_url = format!(
            "{}?response_type=code&client_id={}&redirect_uri={}&scope={}&state={}",
            provider.authorize_url,
            urlencoded(&client_id),
            urlencoded(&callback_url),
            urlencoded(&scopes),
            urlencoded(&state),
        );
        if let Some(ref verifier) = code_verifier {
            let code_challenge = Self::generate_code_challenge(verifier);
            authorize_url.push_str(&format!(
                "&code_challenge={}&code_challenge_method=S256",
                urlencoded(&code_challenge)
            ));
        }
        for (key, value) in self.extra_auth_params(service) {
            authorize_url.push_str(&format!("&{}={}", urlencoded(&key), urlencoded(&value)));
        }

        let (result_tx, result_rx) = oneshot::channel();
        let created_at = chrono::Utc::now();

        let flow = PendingFlow {
            provider_name: service.to_string(),
            code_verifier,
            session_id: session_id.to_string(),
            created_at,
            result_tx,
        };

        let pending_flow = PendingOAuthFlow {
            state: state.clone(),
            service: service.to_string(),
            code_verifier: flow.code_verifier.clone(),
            session_id: session_id.to_string(),
            created_at: created_at.to_rfc3339(),
        };
        self.state_store
            .save_pending_oauth_flow(&pending_flow)
            .await?;

        {
            let mut flows = self.pending_flows.write().await;
            flows.insert(state.clone(), flow);
        }

        Ok((authorize_url, result_rx))
    }

    fn oauth_type_label(auth_type: &OAuthType) -> &'static str {
        match auth_type {
            OAuthType::OAuth2Pkce => "oauth2_pkce",
            OAuthType::OAuth2AuthorizationCode => "oauth2_authorization_code",
            OAuthType::OAuth2ClientCredentials => "oauth2_client_credentials",
            OAuthType::OAuth1a => "oauth1a",
        }
    }

    async fn store_connected_bearer_profile(
        &self,
        service: &str,
        provider: &OAuthProvider,
        access_token: &str,
        refresh_token: Option<&str>,
        expires_in: Option<u64>,
        preserve_account_binding: bool,
    ) -> anyhow::Result<String> {
        let at_key = names::oauth(service, "access_token");
        self.secrets.set(&at_key, access_token)?;

        if let Some(rt) = refresh_token {
            let rt_key = names::oauth(service, "refresh_token");
            self.secrets.set(&rt_key, rt)?;
        }

        let expires_at = expires_in
            .map(|secs| (chrono::Utc::now() + chrono::Duration::seconds(secs as i64)).to_rfc3339());

        let account_id = if preserve_account_binding {
            self.state_store
                .get_oauth_connection(service)
                .await?
                .and_then(|connection| connection.account_id)
        } else {
            None
        };
        let conn = OAuthConnection {
            id: 0,
            service: service.to_string(),
            auth_type: Self::oauth_type_label(&provider.auth_type).to_string(),
            username: None,
            account_id: account_id.clone(),
            scopes: serde_json::to_string(&provider.scopes).unwrap_or_default(),
            token_expires_at: expires_at,
            created_at: chrono::Utc::now().to_rfc3339(),
            updated_at: chrono::Utc::now().to_rfc3339(),
        };
        self.state_store.save_oauth_connection(&conn).await?;

        let profile = HttpAuthProfile {
            auth_type: HttpAuthType::Bearer,
            allowed_domains: provider.allowed_domains.clone(),
            api_key: None,
            api_secret: None,
            access_token: None,
            access_token_secret: None,
            user_id: account_id,
            token: Some(access_token.to_string()),
            header_name: None,
            header_value: None,
            username: None,
            password: None,
        };
        {
            let mut profiles = self.http_profiles.write().await;
            profiles.insert(service.to_string(), profile);
        }

        Ok(format!(
            "Connected to {}! Use `http_request` with auth_profile=\"{}\" to make API calls.",
            provider.display_name, service
        ))
    }

    async fn exchange_client_credentials_token(
        &self,
        service: &str,
        provider: &OAuthProvider,
    ) -> anyhow::Result<(String, Option<String>, Option<u64>)> {
        let (client_id, client_secret) = self.get_credentials(service)?;

        let mut params = HashMap::new();
        params.insert("grant_type", "client_credentials".to_string());
        if !provider.scopes.is_empty() {
            params.insert("scope", provider.scopes.join(" "));
        }

        let client = reqwest::Client::new();
        let resp = client
            .post(&provider.token_url)
            .basic_auth(&client_id, Some(&client_secret))
            .form(&params)
            .timeout(Duration::from_secs(30))
            .send()
            .await
            .map_err(|e| anyhow::anyhow!("Client credentials token request failed: {}", e))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            anyhow::bail!(
                "Client credentials token exchange failed (HTTP {}): {}",
                status,
                body
            );
        }

        let token_data: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| anyhow::anyhow!("Failed to parse token response: {}", e))?;

        let access_token = token_data["access_token"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("No access_token in response"))?
            .to_string();
        let refresh_token = token_data["refresh_token"]
            .as_str()
            .map(ToString::to_string);
        let expires_in = token_data["expires_in"].as_u64();
        Ok((access_token, refresh_token, expires_in))
    }

    pub async fn connect_client_credentials(&self, service: &str) -> anyhow::Result<String> {
        let provider = self
            .get_provider(service)
            .await
            .ok_or_else(|| anyhow::anyhow!("Unknown OAuth provider: {}", service))?;

        anyhow::ensure!(
            provider.auth_type == OAuthType::OAuth2ClientCredentials,
            "Provider '{}' is not configured for oauth2_client_credentials",
            service
        );

        let (access_token, refresh_token, expires_in) = self
            .exchange_client_credentials_token(service, &provider)
            .await?;
        self.store_connected_bearer_profile(
            service,
            &provider,
            &access_token,
            refresh_token.as_deref(),
            expires_in,
            false,
        )
        .await
    }

    /// Handle an OAuth callback from the browser redirect.
    pub async fn handle_callback(
        &self,
        state: &str,
        code: Option<&str>,
        error: Option<&str>,
    ) -> anyhow::Result<OAuthCallbackOutcome> {
        let Some(flow) = self.resolve_pending_flow(state).await? else {
            if let Some(outcome) = self.recent_flow_result(state).await {
                return Ok(outcome);
            }
            return Ok(OAuthCallbackOutcome::failed(INVALID_OR_USED_FLOW_MESSAGE));
        };

        if Self::flow_is_expired(flow.created_at) {
            return Ok(self
                .finalize_flow_result(
                    flow,
                    OAuthCallbackOutcome::failed(Self::expired_flow_message()),
                )
                .await);
        }

        // Check for error from provider
        if let Some(err) = error {
            let msg = format!("OAuth authorization denied: {}", err);
            return Ok(self
                .finalize_flow_result(flow, OAuthCallbackOutcome::failed(msg))
                .await);
        }

        let service = flow.provider_name.clone();
        let outcome = match async {
            let code = code.ok_or_else(|| anyhow::anyhow!("No authorization code in callback"))?;

            let provider = self
                .get_provider(&flow.provider_name)
                .await
                .ok_or_else(|| anyhow::anyhow!("Provider '{}' not found", flow.provider_name))?;

            let (client_id, client_secret) = self.get_credentials(&flow.provider_name)?;
            let callback_url = self.callback_url();

            let mut params = HashMap::new();
            params.insert("grant_type", "authorization_code".to_string());
            params.insert("code", code.to_string());
            params.insert("redirect_uri", callback_url);

            if let Some(ref verifier) = flow.code_verifier {
                params.insert("code_verifier", verifier.clone());
            }

            let client = reqwest::Client::new();
            let resp = client
                .post(&provider.token_url)
                .basic_auth(&client_id, Some(&client_secret))
                .form(&params)
                .timeout(Duration::from_secs(30))
                .send()
                .await
                .map_err(|e| anyhow::anyhow!("Token exchange request failed: {}", e))?;

            if !resp.status().is_success() {
                let status = resp.status();
                let body = resp.text().await.unwrap_or_default();
                anyhow::bail!("Token exchange failed (HTTP {}): {}", status, body);
            }

            let token_data: serde_json::Value = resp
                .json()
                .await
                .map_err(|e| anyhow::anyhow!("Failed to parse token response: {}", e))?;

            let access_token = token_data["access_token"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("No access_token in response"))?;
            let refresh_token = token_data["refresh_token"].as_str();
            let expires_in = token_data["expires_in"].as_u64();

            self.store_connected_bearer_profile(
                &flow.provider_name,
                &provider,
                access_token,
                refresh_token,
                expires_in,
                false,
            )
            .await
        }
        .await
        {
            Ok(message) => {
                info!(service = %service, "OAuth connection established");
                OAuthCallbackOutcome::Connected { message }
            }
            Err(err) => {
                warn!(
                    service = %service,
                    state = %state,
                    error = %err,
                    "OAuth callback failed"
                );
                OAuthCallbackOutcome::failed(err.to_string())
            }
        };

        Ok(self.finalize_flow_result(flow, outcome).await)
    }

    /// Remove expired pending flows (older than 10 minutes).
    pub async fn cleanup_expired_flows(&self) {
        let cutoff = Self::flow_cutoff();
        let mut expired_states = Vec::new();
        match self.state_store.list_pending_oauth_flows().await {
            Ok(flows) => {
                for flow in flows {
                    let created_at = Self::parse_pending_flow_created_at(&flow.created_at)
                        .unwrap_or_else(|| {
                            warn!(
                                state = %flow.state,
                                stored_created_at = %flow.created_at,
                                "Pending OAuth flow has an invalid timestamp; expiring it"
                            );
                            chrono::Utc::now()
                                - chrono::Duration::seconds((FLOW_TIMEOUT_SECS as i64) + 1)
                        });
                    if created_at < cutoff {
                        expired_states.push(flow.state);
                    }
                }
            }
            Err(err) => {
                warn!(error = %err, "Failed to enumerate pending OAuth flows for cleanup");
            }
        }

        let in_memory_expired: Vec<String> = {
            let flows = self.pending_flows.read().await;
            flows
                .iter()
                .filter(|(_, flow)| flow.created_at < cutoff)
                .map(|(state, _)| state.clone())
                .collect()
        };
        for state in in_memory_expired {
            if !expired_states.contains(&state) {
                expired_states.push(state);
            }
        }

        for state in &expired_states {
            if let Err(err) = self
                .expire_pending_flow(state, Some(Self::expired_flow_message().to_string()))
                .await
            {
                warn!(state = %state, error = %err, "Failed to expire pending OAuth flow");
            }
        }

        if !expired_states.is_empty() {
            info!(
                count = expired_states.len(),
                "Cleaned up expired OAuth flows"
            );
        }
    }

    /// Restore connections from DB + keychain on startup.
    pub async fn restore_connections(&self) {
        match self.state_store.list_oauth_connections().await {
            Ok(connections) => {
                for conn in connections {
                    self.restore_profile_scopes(&conn).await;
                    if access_token_needs_refresh(&conn, chrono::Utc::now()) {
                        match self.refresh_token(&conn.service).await {
                            Ok(_) => {
                                info!(
                                    service = %conn.service,
                                    "Restored OAuth connection via proactive token refresh"
                                );
                            }
                            Err(error) => {
                                warn!(
                                    service = %conn.service,
                                    %error,
                                    "Expired OAuth connection could not be refreshed; stale access token was not loaded"
                                );
                            }
                        }
                        continue;
                    }
                    let at_key = names::oauth(&conn.service, "access_token");
                    match self.secrets.get(&at_key) {
                        Ok(token) => {
                            // Look up provider for allowed_domains
                            let allowed_domains = self
                                .get_provider(&conn.service)
                                .await
                                .map(|p| p.allowed_domains.clone())
                                .unwrap_or_default();

                            let profile = HttpAuthProfile {
                                auth_type: HttpAuthType::Bearer,
                                allowed_domains,
                                api_key: None,
                                api_secret: None,
                                access_token: None,
                                access_token_secret: None,
                                user_id: conn.account_id.clone(),
                                token: Some(token.into_exposed()),
                                header_name: None,
                                header_value: None,
                                username: None,
                                password: None,
                            };
                            {
                                let mut profiles = self.http_profiles.write().await;
                                profiles.insert(conn.service.clone(), profile);
                            }
                            info!(service = %conn.service, "Restored OAuth connection");
                        }
                        Err(_) => {
                            // The stored access token is unavailable — e.g.
                            // NO_KEYCHAIN mode reading a .env that only carries
                            // the refresh token + client creds, or an
                            // expired/missing bearer. Mint a fresh one from the
                            // refresh token instead of giving up;
                            // refresh_token() populates the in-memory http
                            // profile on success.
                            match self.refresh_token(&conn.service).await {
                                Ok(_) => {
                                    info!(
                                        service = %conn.service,
                                        "Restored OAuth connection via token refresh (access token was unavailable)"
                                    );
                                }
                                Err(e) => {
                                    warn!(
                                        service = %conn.service,
                                        error = %e,
                                        "OAuth connection in DB but access token unavailable and refresh failed"
                                    );
                                }
                            }
                        }
                    }
                }
            }
            Err(e) => {
                warn!("Failed to restore OAuth connections: {}", e);
            }
        }
    }

    /// A named profile that inherits its provider keeps the scopes it was
    /// connected with (recorded on its connection row) across restarts, so
    /// a later reconnect asks for the same grant.
    async fn restore_profile_scopes(&self, conn: &OAuthConnection) {
        if profile_name(&conn.service).is_none()
            || self.providers.read().await.contains_key(&conn.service)
            || self.scope_overrides_read().contains_key(&conn.service)
        {
            return;
        }
        if let Ok(scopes) = serde_json::from_str::<Vec<String>>(&conn.scopes)
            && !scopes.is_empty()
        {
            self.set_profile_scopes(&conn.service, scopes);
        }
    }

    /// A live bearer for `service`, refreshed first when it is expired, inside
    /// the refresh skew or not stored (serialized with every other exchange).
    /// One call serves every endpoint the credential reaches, e.g. all of a
    /// provider's remote MCP servers sharing one Google token.
    pub async fn get_valid_access_token(&self, service: &str) -> anyhow::Result<String> {
        let connection = self
            .state_store
            .get_oauth_connection(service)
            .await?
            .ok_or_else(|| anyhow::anyhow!("No OAuth connection for '{}'", service))?;
        let readiness = CredentialReadiness::for_connection(
            &connection,
            chrono::Utc::now(),
            self.secrets.as_ref(),
        );
        if let CredentialReadiness::ReauthRequired { .. } = readiness {
            anyhow::bail!(
                "OAuth connection '{}' must be reconnected: {}",
                service,
                readiness.describe()
            );
        }
        self.refresh_access_token_if_needed(service).await?;

        let key = names::oauth(service, "access_token");
        if let Ok(token) = self.secrets.get(&key) {
            return Ok(token.into_exposed());
        }
        // Refreshable but no bearer stored (and no expiry recorded to trip
        // the check above): mint one, unless a concurrent call just did.
        let _refresh_guard = self.refresh_lock.lock().await;
        if let Ok(token) = self.secrets.get(&key) {
            return Ok(token.into_exposed());
        }
        self.refresh_token_locked(service).await?;
        Ok(self.secrets.get(&key)?.into_exposed())
    }

    /// Refresh the bearer only when its durable expiry is inside the safety
    /// window. The expiry is re-read while holding the refresh lock so a burst
    /// of requests causes at most one token exchange.
    pub async fn refresh_access_token_if_needed(&self, service: &str) -> anyhow::Result<bool> {
        let _refresh_guard = self.refresh_lock.lock().await;
        let Some(connection) = self.state_store.get_oauth_connection(service).await? else {
            return Ok(false);
        };
        if !access_token_needs_refresh(&connection, chrono::Utc::now()) {
            return Ok(false);
        }

        self.refresh_token_locked(service).await?;
        Ok(true)
    }

    /// Refresh an access token using the refresh token.
    pub async fn refresh_token(&self, service: &str) -> anyhow::Result<String> {
        let _refresh_guard = self.refresh_lock.lock().await;
        self.refresh_token_locked(service).await
    }

    async fn refresh_token_locked(&self, service: &str) -> anyhow::Result<String> {
        let provider = self
            .get_provider(service)
            .await
            .ok_or_else(|| anyhow::anyhow!("Unknown OAuth provider: {}", service))?;

        if provider.auth_type == OAuthType::OAuth2ClientCredentials {
            let (access_token, refresh_token, expires_in) = self
                .exchange_client_credentials_token(service, &provider)
                .await?;
            self.store_connected_bearer_profile(
                service,
                &provider,
                &access_token,
                refresh_token.as_deref(),
                expires_in,
                true,
            )
            .await?;
            info!(service = %service, "OAuth client-credentials token refreshed");
            return Ok(format!("Token refreshed for {}", service));
        }

        let rt_key = names::oauth(service, "refresh_token");
        let refresh_token = self
            .secrets
            .get(&rt_key)
            .map_err(|_| anyhow::anyhow!("No refresh token found for '{}'", service))?
            .into_exposed();

        let (client_id, client_secret) = self.get_credentials(service)?;

        let mut params = HashMap::new();
        params.insert("grant_type", "refresh_token".to_string());
        params.insert("refresh_token", refresh_token);

        let client = reqwest::Client::new();
        let resp = client
            .post(&provider.token_url)
            .basic_auth(&client_id, Some(&client_secret))
            .form(&params)
            .timeout(Duration::from_secs(30))
            .send()
            .await
            .map_err(|e| anyhow::anyhow!("Refresh request failed: {}", e))?;

        if !resp.status().is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(anyhow::anyhow!("Token refresh failed: {}", body));
        }

        let token_data: serde_json::Value = resp.json().await?;
        let new_access_token = token_data["access_token"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("No access_token in refresh response"))?;

        // Store new access token
        let at_key = names::oauth(service, "access_token");
        self.secrets.set(&at_key, new_access_token)?;

        // Update refresh token if a new one was issued
        if let Some(new_rt) = token_data["refresh_token"].as_str() {
            let rt_key = names::oauth(service, "refresh_token");
            self.secrets.set(&rt_key, new_rt)?;
        }

        // Update expiry
        let expires_in = token_data["expires_in"].as_u64();
        let expires_at = expires_in
            .map(|secs| (chrono::Utc::now() + chrono::Duration::seconds(secs as i64)).to_rfc3339());
        self.state_store
            .update_oauth_token_expiry(service, expires_at.as_deref())
            .await?;

        let account_id = self
            .state_store
            .get_oauth_connection(service)
            .await?
            .and_then(|connection| connection.account_id);

        // Update in-memory profile while preserving the independently verified
        // remote identity. Token refresh must never discard mandate binding.
        {
            let mut profiles = self.http_profiles.write().await;
            let had_profile = profiles.contains_key(service);
            profiles.insert(
                service.to_string(),
                HttpAuthProfile {
                    auth_type: HttpAuthType::Bearer,
                    allowed_domains: provider.allowed_domains.clone(),
                    api_key: None,
                    api_secret: None,
                    access_token: None,
                    access_token_secret: None,
                    user_id: account_id,
                    token: Some(new_access_token.to_string()),
                    header_name: None,
                    header_value: None,
                    username: None,
                    password: None,
                },
            );
            if !had_profile {
                info!(
                    service = %service,
                    "Rebuilt missing OAuth auth profile during token refresh"
                );
            }
        }

        info!(service = %service, "OAuth token refreshed");
        Ok(format!("Token refreshed for {}", service))
    }

    /// Persist a verified remote identity and apply it to the live HTTP auth
    /// profile. Callers must prove the identity through the provider before
    /// invoking this commit point.
    pub async fn bind_account_id(&self, service: &str, account_id: &str) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.state_store
                .get_oauth_connection(service)
                .await?
                .is_some(),
            "No OAuth connection found for '{}'",
            service
        );
        {
            let profiles = self.http_profiles.read().await;
            anyhow::ensure!(
                profiles.contains_key(service),
                "OAuth profile '{}' is not loaded; reconnect or refresh it before binding identity",
                service
            );
        }
        anyhow::ensure!(
            self.state_store
                .update_oauth_account_id(service, Some(account_id))
                .await?,
            "OAuth connection '{}' disappeared before identity binding",
            service
        );
        let mut profiles = self.http_profiles.write().await;
        let profile = profiles
            .get_mut(service)
            .ok_or_else(|| anyhow::anyhow!("OAuth profile '{}' disappeared", service))?;
        profile.user_id = Some(account_id.to_string());
        info!(service = %service, account_id = %account_id, "Bound verified OAuth account identity");
        Ok(())
    }

    /// Remove an OAuth connection: delete from DB, keychain, and profiles.
    pub async fn remove_connection(&self, service: &str) -> anyhow::Result<String> {
        // Remove from DB
        self.state_store.delete_oauth_connection(service).await?;

        // Remove tokens from keychain (best effort)
        for suffix in &["access_token", "refresh_token"] {
            let key = names::oauth(service, suffix);
            let _ = self.secrets.delete(&key);
        }

        // Remove from in-memory profiles
        {
            let mut profiles = self.http_profiles.write().await;
            profiles.remove(service);
        }

        let hooks: Vec<DisconnectHook> = self
            .disconnect_hooks
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        for hook in hooks {
            hook(service.to_string()).await;
        }

        info!(service = %service, "OAuth connection removed");
        Ok(format!("Disconnected from {}", service))
    }

    /// Get the flow timeout in seconds (for tool to know how long to wait).
    pub fn flow_timeout() -> Duration {
        Duration::from_secs(FLOW_TIMEOUT_SECS)
    }
}

/// Simple URL-encoding for query parameter values.
fn urlencoded(s: &str) -> String {
    let mut result = String::with_capacity(s.len() * 2);
    for byte in s.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                result.push(byte as char);
            }
            _ => {
                result.push_str(&format!("%{:02X}", byte));
            }
        }
    }
    result
}

#[async_trait::async_trait]
impl crate::http_request::OAuthTokens for OAuthGateway {
    async fn managed_scopes(&self, profile: &str) -> Option<Vec<String>> {
        self.get_provider(profile)
            .await
            .map(|provider| provider.scopes)
    }

    async fn refresh_token(&self, profile: &str) -> anyhow::Result<String> {
        OAuthGateway::refresh_token(self, profile).await
    }

    async fn refresh_access_token_if_needed(&self, profile: &str) -> anyhow::Result<bool> {
        OAuthGateway::refresh_access_token_if_needed(self, profile).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::net::SocketAddr;
    use std::sync::Arc;

    use axum::{Json, Router, extract::Form, routing::post};
    use tempfile::NamedTempFile;
    use tokio::net::TcpListener;

    use aidaemon_secrets::EnvSecretStore;

    use crate::services::InMemoryOAuthStore;

    /// Secrets in a fresh env file, so a test can write the file directly.
    struct TestSecrets {
        env_file: NamedTempFile,
        store: Arc<dyn SecretStore>,
    }

    impl TestSecrets {
        fn new() -> Self {
            let env_file = NamedTempFile::new().expect("create env file");
            let store = Arc::new(EnvSecretStore::at(env_file.path()));
            Self { env_file, store }
        }

        fn env_file_path(&self) -> &std::path::Path {
            self.env_file.path()
        }
    }

    fn state_from_authorize_url(authorize_url: &str) -> String {
        reqwest::Url::parse(authorize_url)
            .unwrap()
            .query_pairs()
            .find_map(|(key, value)| (key == "state").then(|| value.into_owned()))
            .unwrap()
    }

    async fn test_gateway(secrets: &TestSecrets) -> anyhow::Result<OAuthGateway> {
        let state = Arc::new(InMemoryOAuthStore::new());
        let profiles: SharedHttpProfiles = Arc::new(RwLock::new(HashMap::new()));
        Ok(OAuthGateway::new(
            state as Arc<dyn OAuthGatewayStore>,
            secrets.store.clone(),
            profiles,
            "http://localhost:8080".to_string(),
        ))
    }

    #[test]
    fn startup_refreshes_expired_or_invalid_expiry_but_preserves_nonexpiring_tokens() {
        let now = chrono::Utc::now();
        let mut connection = OAuthConnection {
            id: 0,
            service: "twitter".to_string(),
            auth_type: "oauth2_pkce".to_string(),
            username: None,
            account_id: Some("synthetic-account".to_string()),
            scopes: r#"["tweet.read"]"#.to_string(),
            token_expires_at: Some((now - chrono::Duration::minutes(1)).to_rfc3339()),
            created_at: now.to_rfc3339(),
            updated_at: now.to_rfc3339(),
        };
        assert!(access_token_needs_refresh(&connection, now));
        connection.token_expires_at = Some("not-a-timestamp".to_string());
        assert!(access_token_needs_refresh(&connection, now));
        connection.token_expires_at = Some((now + chrono::Duration::minutes(5)).to_rfc3339());
        assert!(!access_token_needs_refresh(&connection, now));
        connection.token_expires_at = None;
        assert!(!access_token_needs_refresh(&connection, now));
    }

    #[test]
    fn test_pkce_code_verifier_length() {
        let verifier = OAuthGateway::generate_code_verifier();
        assert!(verifier.len() >= 43);
        assert!(verifier.len() <= 128);
    }

    #[test]
    fn test_pkce_code_challenge_is_deterministic() {
        let verifier = "test_verifier_string";
        let c1 = OAuthGateway::generate_code_challenge(verifier);
        let c2 = OAuthGateway::generate_code_challenge(verifier);
        assert_eq!(c1, c2);
    }

    #[test]
    fn test_pkce_code_challenge_uses_sha256() {
        // Known test vector: SHA256("test") = base64url encoded
        let challenge = OAuthGateway::generate_code_challenge("test");
        // SHA256("test") = 9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08
        // base64url: n4bQgYhMfWWaL-qgxVrQFaO_TxsrC4Is0V1sFbDwCgg
        assert_eq!(challenge, "n4bQgYhMfWWaL-qgxVrQFaO_TxsrC4Is0V1sFbDwCgg");
    }

    #[test]
    fn test_state_parameter_uniqueness() {
        let s1 = OAuthGateway::generate_state();
        let s2 = OAuthGateway::generate_state();
        assert_ne!(s1, s2);
        // Should be a valid UUID
        assert!(uuid::Uuid::parse_str(&s1).is_ok());
    }

    #[tokio::test]
    async fn bind_account_id_updates_persistence_and_live_profile() {
        let gateway = test_gateway(&TestSecrets::new()).await.unwrap();
        gateway
            .state_store
            .save_oauth_connection(&OAuthConnection {
                id: 0,
                service: "synthetic".to_string(),
                auth_type: "oauth2_pkce".to_string(),
                username: None,
                account_id: None,
                scopes: "[]".to_string(),
                token_expires_at: None,
                created_at: chrono::Utc::now().to_rfc3339(),
                updated_at: chrono::Utc::now().to_rfc3339(),
            })
            .await
            .unwrap();
        gateway.http_profiles.write().await.insert(
            "synthetic".to_string(),
            HttpAuthProfile {
                auth_type: HttpAuthType::Bearer,
                allowed_domains: vec!["api.example.test".to_string()],
                api_key: None,
                api_secret: None,
                access_token: None,
                access_token_secret: None,
                user_id: None,
                token: Some("synthetic-token".to_string()),
                header_name: None,
                header_value: None,
                username: None,
                password: None,
            },
        );

        gateway
            .bind_account_id("synthetic", "stable-remote-account")
            .await
            .unwrap();

        let stored = gateway
            .state_store
            .get_oauth_connection("synthetic")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(stored.account_id.as_deref(), Some("stable-remote-account"));
        let profiles = gateway.http_profiles.read().await;
        assert_eq!(
            profiles
                .get("synthetic")
                .and_then(|profile| profile.user_id.as_deref()),
            Some("stable-remote-account")
        );
    }

    #[test]
    fn test_urlencoded() {
        assert_eq!(urlencoded("hello"), "hello");
        assert_eq!(urlencoded("hello world"), "hello%20world");
        assert_eq!(urlencoded("a=b&c=d"), "a%3Db%26c%3Dd");
        assert_eq!(
            urlencoded("https://example.com"),
            "https%3A%2F%2Fexample.com"
        );
    }

    #[test]
    fn test_callback_url_accepts_base_url() {
        assert_eq!(
            OAuthGateway::normalize_callback_url("http://localhost:8080"),
            "http://localhost:8080/oauth/callback"
        );
    }

    #[test]
    fn test_callback_url_accepts_full_callback_url() {
        assert_eq!(
            OAuthGateway::normalize_callback_url("http://localhost:8080/oauth/callback"),
            "http://localhost:8080/oauth/callback"
        );
    }

    #[tokio::test]
    async fn authorization_code_flow_omits_pkce_challenge() {
        let isolation = TestSecrets::new();
        let gateway = test_gateway(&isolation).await.unwrap();
        gateway
            .register_provider(OAuthProvider {
                name: "linear".to_string(),
                display_name: "Linear".to_string(),
                auth_type: OAuthType::OAuth2AuthorizationCode,
                authorize_url: "https://linear.app/oauth/authorize".to_string(),
                token_url: "https://api.linear.app/oauth/token".to_string(),
                scopes: vec!["read".to_string()],
                allowed_domains: vec!["api.linear.app".to_string()],
            })
            .await;

        std::fs::write(
            isolation.env_file_path(),
            "OAUTH_LINEAR_CLIENT_ID=abc\nOAUTH_LINEAR_CLIENT_SECRET=def\n",
        )
        .unwrap();
        let (authorize_url, _) = gateway.start_oauth2_flow("linear", "test").await.unwrap();

        assert!(authorize_url.contains("response_type=code"));
        assert!(!authorize_url.contains("code_challenge="));
    }

    #[tokio::test]
    async fn client_credentials_flow_stores_connection_and_profile() {
        let isolation = TestSecrets::new();

        async fn token_handler(
            Form(form): Form<HashMap<String, String>>,
        ) -> Json<serde_json::Value> {
            assert_eq!(
                form.get("grant_type").map(String::as_str),
                Some("client_credentials")
            );
            Json(serde_json::json!({
                "access_token": "test-access",
                "expires_in": 3600
            }))
        }

        let app = Router::new().route("/oauth/token", post(token_handler));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr: SocketAddr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let gateway = test_gateway(&isolation).await.unwrap();
        gateway
            .register_provider(OAuthProvider {
                name: "service".to_string(),
                display_name: "Service".to_string(),
                auth_type: OAuthType::OAuth2ClientCredentials,
                authorize_url: String::new(),
                token_url: format!("http://{}/oauth/token", addr),
                scopes: vec!["read".to_string()],
                allowed_domains: vec!["api.example.com".to_string()],
            })
            .await;

        std::fs::write(
            isolation.env_file_path(),
            "OAUTH_SERVICE_CLIENT_ID=abc\nOAUTH_SERVICE_CLIENT_SECRET=def\n",
        )
        .unwrap();
        let result = gateway.connect_client_credentials("service").await.unwrap();

        assert!(result.contains("Connected to Service"));
        let conn = gateway
            .state_store
            .get_oauth_connection("service")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(conn.auth_type, "oauth2_client_credentials");
        let profiles = gateway.http_profiles.read().await;
        let profile = profiles.get("service").unwrap();
        assert_eq!(profile.token.as_deref(), Some("test-access"));
    }

    #[tokio::test]
    async fn callback_survives_restart_using_persisted_pending_flow() {
        let isolation = TestSecrets::new();

        async fn token_handler(
            Form(form): Form<HashMap<String, String>>,
        ) -> Json<serde_json::Value> {
            assert_eq!(
                form.get("grant_type").map(String::as_str),
                Some("authorization_code")
            );
            assert_eq!(form.get("code").map(String::as_str), Some("auth-code"));
            assert!(form.contains_key("code_verifier"));
            Json(serde_json::json!({
                "access_token": "restart-safe-token",
                "refresh_token": "refresh-123",
                "expires_in": 3600
            }))
        }

        let app = Router::new().route("/oauth/token", post(token_handler));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr: SocketAddr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let gateway = test_gateway(&isolation).await.unwrap();
        gateway
            .register_provider(OAuthProvider {
                name: "linear".to_string(),
                display_name: "Linear".to_string(),
                auth_type: OAuthType::OAuth2Pkce,
                authorize_url: "https://linear.app/oauth/authorize".to_string(),
                token_url: format!("http://{addr}/oauth/token"),
                scopes: vec!["read".to_string()],
                allowed_domains: vec!["api.linear.app".to_string()],
            })
            .await;

        std::fs::write(
            isolation.env_file_path(),
            "OAUTH_LINEAR_CLIENT_ID=abc\nOAUTH_LINEAR_CLIENT_SECRET=def\n",
        )
        .unwrap();
        let (authorize_url, _result_rx) =
            gateway.start_oauth2_flow("linear", "test").await.unwrap();
        let state = state_from_authorize_url(&authorize_url);
        {
            let mut flows = gateway.pending_flows.write().await;
            flows.clear();
        }

        let result = gateway
            .handle_callback(&state, Some("auth-code"), None)
            .await
            .unwrap();

        assert!(result.is_connected());
        assert!(result.message().contains("Connected to Linear"));
        assert!(
            gateway
                .state_store
                .get_pending_oauth_flow(&state)
                .await
                .unwrap()
                .is_none()
        );
        assert!(
            gateway
                .state_store
                .get_oauth_connection("linear")
                .await
                .unwrap()
                .is_some()
        );
    }

    #[tokio::test]
    async fn callback_refresh_reuses_recent_result_message() {
        let isolation = TestSecrets::new();

        let gateway = test_gateway(&isolation).await.unwrap();
        gateway
            .register_provider(OAuthProvider {
                name: "linear".to_string(),
                display_name: "Linear".to_string(),
                auth_type: OAuthType::OAuth2AuthorizationCode,
                authorize_url: "https://linear.app/oauth/authorize".to_string(),
                token_url: "https://api.linear.app/oauth/token".to_string(),
                scopes: vec!["read".to_string()],
                allowed_domains: vec!["api.linear.app".to_string()],
            })
            .await;

        std::fs::write(
            isolation.env_file_path(),
            "OAUTH_LINEAR_CLIENT_ID=abc\nOAUTH_LINEAR_CLIENT_SECRET=def\n",
        )
        .unwrap();
        let (authorize_url, _result_rx) =
            gateway.start_oauth2_flow("linear", "test").await.unwrap();
        let state = state_from_authorize_url(&authorize_url);
        let first = gateway
            .handle_callback(&state, None, Some("access_denied"))
            .await
            .unwrap();
        let second = gateway.handle_callback(&state, None, None).await.unwrap();

        assert_eq!(
            first,
            OAuthCallbackOutcome::Failed {
                message: "OAuth authorization denied: access_denied".to_string()
            }
        );
        assert_eq!(second, first);
    }

    #[test]
    fn a_pasted_address_counts_only_when_it_is_the_callback_alone() {
        let callback = "http://localhost:8080/oauth/callback";
        let accepted = [
            "http://localhost:8080/oauth/callback?state=s1&code=c1",
            "  http://localhost:8080/oauth/callback/?state=s1&code=c1\n",
            "localhost:8080/oauth/callback?state=s1&code=c1",
            "<http://localhost:8080/oauth/callback?state=s1&code=c1>",
        ];
        for text in accepted {
            assert!(
                OAuthGateway::parse_pasted_callback(callback, text).is_some(),
                "{text}"
            );
        }
        let refused = [
            "http://localhost:9090/oauth/callback?state=s1&code=c1",
            "http://example.invalid:8080/oauth/callback?state=s1&code=c1",
            "http://localhost:8080/other?state=s1&code=c1",
            "http://localhost:8080/oauth/callback",
            "here it is http://localhost:8080/oauth/callback?state=s1&code=c1",
            "connect my calendar",
        ];
        for text in refused {
            assert!(
                OAuthGateway::parse_pasted_callback(callback, text).is_none(),
                "{text}"
            );
        }
    }

    #[tokio::test]
    async fn a_pasted_callback_address_finishes_the_waiting_flow() {
        let isolation = TestSecrets::new();
        let gateway = test_gateway(&isolation).await.unwrap();
        gateway
            .register_provider(OAuthProvider {
                name: "linear".to_string(),
                display_name: "Linear".to_string(),
                auth_type: OAuthType::OAuth2AuthorizationCode,
                authorize_url: "https://linear.app/oauth/authorize".to_string(),
                token_url: "https://api.linear.app/oauth/token".to_string(),
                scopes: vec!["read".to_string()],
                allowed_domains: vec!["api.linear.app".to_string()],
            })
            .await;
        std::fs::write(
            isolation.env_file_path(),
            "OAUTH_LINEAR_CLIENT_ID=abc\nOAUTH_LINEAR_CLIENT_SECRET=def\n",
        )
        .unwrap();
        let (authorize_url, result_rx) = gateway.start_oauth2_flow("linear", "test").await.unwrap();
        let state = state_from_authorize_url(&authorize_url);

        assert!(
            gateway
                .complete_pasted_callback("connect my calendar")
                .await
                .is_none()
        );
        let pasted = format!(
            "{}?state={state}&error=access_denied",
            gateway.callback_url()
        );
        let outcome = gateway.complete_pasted_callback(&pasted).await.unwrap();
        let denied = OAuthCallbackOutcome::Failed {
            message: "OAuth authorization denied: access_denied".to_string(),
        };
        assert_eq!(outcome, denied);
        assert_eq!(result_rx.await.unwrap().message, denied.message());

        // The address of a flow this gateway never started is still kept
        // from the model: answered here, as an expired or used flow.
        let stray = format!("{}?state=never-issued&code=c1", gateway.callback_url());
        assert!(
            !gateway
                .complete_pasted_callback(&stray)
                .await
                .unwrap()
                .is_connected()
        );
    }

    #[tokio::test]
    async fn callback_without_code_is_a_failed_outcome() {
        let isolation = TestSecrets::new();

        let gateway = test_gateway(&isolation).await.unwrap();
        gateway
            .register_provider(OAuthProvider {
                name: "linear".to_string(),
                display_name: "Linear".to_string(),
                auth_type: OAuthType::OAuth2AuthorizationCode,
                authorize_url: "https://linear.app/oauth/authorize".to_string(),
                token_url: "https://api.linear.app/oauth/token".to_string(),
                scopes: vec!["read".to_string()],
                allowed_domains: vec!["api.linear.app".to_string()],
            })
            .await;

        std::fs::write(
            isolation.env_file_path(),
            "OAUTH_LINEAR_CLIENT_ID=abc\nOAUTH_LINEAR_CLIENT_SECRET=def\n",
        )
        .unwrap();
        let (authorize_url, _result_rx) =
            gateway.start_oauth2_flow("linear", "test").await.unwrap();
        let state = state_from_authorize_url(&authorize_url);

        // The error text says nothing like "failed" or "denied"; the outcome
        // is still a failure because the variant says so.
        let outcome = gateway.handle_callback(&state, None, None).await.unwrap();
        assert_eq!(
            outcome,
            OAuthCallbackOutcome::Failed {
                message: "No authorization code in callback".to_string()
            }
        );
        let unknown = gateway
            .handle_callback("never-issued", Some("code"), None)
            .await
            .unwrap();
        assert!(!unknown.is_connected());
    }

    #[tokio::test]
    async fn cleanup_expires_persisted_flows_and_keeps_callback_message() {
        let gateway = test_gateway(&TestSecrets::new()).await.unwrap();
        gateway
            .state_store
            .save_pending_oauth_flow(&PendingOAuthFlow {
                state: "expired-state".to_string(),
                service: "linear".to_string(),
                code_verifier: Some("verifier".to_string()),
                session_id: "session-1".to_string(),
                created_at: (chrono::Utc::now()
                    - chrono::Duration::seconds((FLOW_TIMEOUT_SECS as i64) + 30))
                .to_rfc3339(),
            })
            .await
            .unwrap();

        gateway.cleanup_expired_flows().await;

        assert!(
            gateway
                .state_store
                .get_pending_oauth_flow("expired-state")
                .await
                .unwrap()
                .is_none()
        );
        let outcome = gateway
            .handle_callback("expired-state", Some("unused"), None)
            .await
            .unwrap();
        assert!(!outcome.is_connected());
        assert_eq!(outcome.message(), OAuthGateway::expired_flow_message());
    }

    #[tokio::test]
    async fn refresh_token_rebuilds_missing_http_profile() {
        let isolation = TestSecrets::new();

        async fn token_handler(
            Form(form): Form<HashMap<String, String>>,
        ) -> Json<serde_json::Value> {
            assert_eq!(
                form.get("grant_type").map(String::as_str),
                Some("refresh_token")
            );
            assert_eq!(
                form.get("refresh_token").map(String::as_str),
                Some("refresh-123")
            );
            Json(serde_json::json!({
                "access_token": "refreshed-access",
                "expires_in": 3600
            }))
        }

        let app = Router::new().route("/oauth/token", post(token_handler));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr: SocketAddr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let gateway = test_gateway(&isolation).await.unwrap();
        gateway
            .register_provider(OAuthProvider {
                name: "twitter".to_string(),
                display_name: "Twitter/X".to_string(),
                auth_type: OAuthType::OAuth2Pkce,
                authorize_url: "https://twitter.com/i/oauth2/authorize".to_string(),
                token_url: format!("http://{addr}/oauth/token"),
                scopes: vec!["tweet.read".to_string()],
                allowed_domains: vec!["api.twitter.com".to_string(), "api.x.com".to_string()],
            })
            .await;

        std::fs::write(
            isolation.env_file_path(),
            "OAUTH_TWITTER_CLIENT_ID=abc\nOAUTH_TWITTER_CLIENT_SECRET=def\nOAUTH_TWITTER_REFRESH_TOKEN=refresh-123\n",
        )
        .unwrap();
        gateway
            .state_store
            .save_oauth_connection(&OAuthConnection {
                id: 0,
                service: "twitter".to_string(),
                auth_type: "oauth2_pkce".to_string(),
                username: None,
                account_id: Some("stable-account-123".to_string()),
                scopes: r#"["tweet.read"]"#.to_string(),
                token_expires_at: None,
                created_at: chrono::Utc::now().to_rfc3339(),
                updated_at: chrono::Utc::now().to_rfc3339(),
            })
            .await
            .unwrap();

        let result = gateway.refresh_token("twitter").await.unwrap();

        assert_eq!(result, "Token refreshed for twitter");
        let profiles = gateway.http_profiles.read().await;
        let profile = profiles.get("twitter").expect("twitter profile rebuilt");
        assert_eq!(profile.token.as_deref(), Some("refreshed-access"));
        assert_eq!(profile.user_id.as_deref(), Some("stable-account-123"));
        assert!(
            profile
                .allowed_domains
                .iter()
                .any(|domain| domain == "api.x.com")
        );
    }

    #[tokio::test]
    async fn expired_token_preflight_is_serialized_and_preserves_account_binding() {
        let isolation = TestSecrets::new();

        async fn token_handler(
            Form(form): Form<HashMap<String, String>>,
        ) -> Json<serde_json::Value> {
            assert_eq!(
                form.get("grant_type").map(String::as_str),
                Some("refresh_token")
            );
            Json(serde_json::json!({
                "access_token": "preflight-access",
                "expires_in": 3600
            }))
        }

        let app = Router::new().route("/oauth/token", post(token_handler));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr: SocketAddr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let gateway = test_gateway(&isolation).await.unwrap();
        gateway
            .register_provider(OAuthProvider {
                name: "twitter".to_string(),
                display_name: "Twitter/X".to_string(),
                auth_type: OAuthType::OAuth2Pkce,
                authorize_url: "https://twitter.com/i/oauth2/authorize".to_string(),
                token_url: format!("http://{addr}/oauth/token"),
                scopes: vec!["tweet.read".to_string()],
                allowed_domains: vec!["api.twitter.com".to_string(), "api.x.com".to_string()],
            })
            .await;

        std::fs::write(
            isolation.env_file_path(),
            "OAUTH_TWITTER_CLIENT_ID=abc\nOAUTH_TWITTER_CLIENT_SECRET=def\nOAUTH_TWITTER_REFRESH_TOKEN=refresh-123\n",
        )
        .unwrap();
        gateway
            .state_store
            .save_oauth_connection(&OAuthConnection {
                id: 0,
                service: "twitter".to_string(),
                auth_type: "oauth2_pkce".to_string(),
                username: None,
                account_id: Some("stable-account-789".to_string()),
                scopes: r#"["tweet.read"]"#.to_string(),
                token_expires_at: Some(
                    (chrono::Utc::now() - chrono::Duration::minutes(1)).to_rfc3339(),
                ),
                created_at: chrono::Utc::now().to_rfc3339(),
                updated_at: chrono::Utc::now().to_rfc3339(),
            })
            .await
            .unwrap();

        let (first, second) = tokio::join!(
            gateway.refresh_access_token_if_needed("twitter"),
            gateway.refresh_access_token_if_needed("twitter")
        );

        let refresh_results = [first.unwrap(), second.unwrap()];
        assert_eq!(
            refresh_results
                .into_iter()
                .filter(|refreshed| *refreshed)
                .count(),
            1,
            "concurrent expiry checks must perform exactly one token exchange"
        );
        let profiles = gateway.http_profiles.read().await;
        let profile = profiles.get("twitter").expect("refreshed HTTP profile");
        assert_eq!(profile.token.as_deref(), Some("preflight-access"));
        assert_eq!(profile.user_id.as_deref(), Some("stable-account-789"));
    }

    #[tokio::test]
    async fn restore_connections_refreshes_when_access_token_missing() {
        let isolation = TestSecrets::new();

        async fn token_handler(
            Form(form): Form<HashMap<String, String>>,
        ) -> Json<serde_json::Value> {
            assert_eq!(
                form.get("grant_type").map(String::as_str),
                Some("refresh_token")
            );
            Json(serde_json::json!({
                "access_token": "restored-via-refresh",
                "expires_in": 3600
            }))
        }

        let app = Router::new().route("/oauth/token", post(token_handler));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr: SocketAddr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let gateway = test_gateway(&isolation).await.unwrap();
        gateway
            .register_provider(OAuthProvider {
                name: "twitter".to_string(),
                display_name: "Twitter/X".to_string(),
                auth_type: OAuthType::OAuth2Pkce,
                authorize_url: "https://twitter.com/i/oauth2/authorize".to_string(),
                token_url: format!("http://{addr}/oauth/token"),
                scopes: vec!["tweet.read".to_string()],
                allowed_domains: vec!["api.twitter.com".to_string(), "api.x.com".to_string()],
            })
            .await;

        // Reproduce the real failure: NO_KEYCHAIN mode reading a .env that has
        // the refresh token + client creds but NOT the access token.
        std::fs::write(
            isolation.env_file_path(),
            "OAUTH_TWITTER_CLIENT_ID=abc\nOAUTH_TWITTER_CLIENT_SECRET=def\nOAUTH_TWITTER_REFRESH_TOKEN=refresh-123\n",
        )
        .unwrap();
        gateway
            .state_store
            .save_oauth_connection(&OAuthConnection {
                id: 0,
                service: "twitter".to_string(),
                auth_type: "oauth2_pkce".to_string(),
                username: None,
                account_id: Some("stable-account-456".to_string()),
                scopes: r#"["tweet.read"]"#.to_string(),
                token_expires_at: None,
                created_at: chrono::Utc::now().to_rfc3339(),
                updated_at: chrono::Utc::now().to_rfc3339(),
            })
            .await
            .unwrap();

        // Startup restore must mint a bearer via refresh when the access token
        // is absent, instead of leaving the profile unloaded.
        gateway.restore_connections().await;

        let profiles = gateway.http_profiles.read().await;
        let profile = profiles
            .get("twitter")
            .expect("twitter profile should be restored via refresh");
        assert_eq!(profile.token.as_deref(), Some("restored-via-refresh"));
        assert_eq!(profile.user_id.as_deref(), Some("stable-account-456"));
    }

    fn query_pairs(authorize_url: &str) -> Vec<(String, String)> {
        reqwest::Url::parse(authorize_url)
            .unwrap()
            .query_pairs()
            .map(|(key, value)| (key.into_owned(), value.into_owned()))
            .collect()
    }

    fn query_value<'a>(pairs: &'a [(String, String)], key: &str) -> Option<&'a str> {
        pairs
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value.as_str())
    }

    async fn gateway_with_google(isolation: &TestSecrets, token_url: &str) -> OAuthGateway {
        let gateway = test_gateway(isolation).await.unwrap();
        let mut google = providers::get_builtin_provider("google").unwrap();
        google.token_url = token_url.to_string();
        gateway.register_provider(google).await;
        gateway
    }

    /// A token endpoint that answers a refresh with a bearer named after the
    /// client that asked, and counts the refreshes it served.
    async fn per_client_token_server() -> (SocketAddr, Arc<std::sync::atomic::AtomicUsize>) {
        use axum::http::HeaderMap;
        let served = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counter = served.clone();
        let app = Router::new().route(
            "/token",
            post(
                move |headers: HeaderMap, Form(form): Form<HashMap<String, String>>| {
                    let counter = counter.clone();
                    async move {
                        counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        let basic = headers
                            .get("authorization")
                            .and_then(|value| value.to_str().ok())
                            .and_then(|value| value.strip_prefix("Basic "))
                            .unwrap_or_default();
                        let decoded = String::from_utf8(
                            base64::engine::general_purpose::STANDARD
                                .decode(basic)
                                .unwrap_or_default(),
                        )
                        .unwrap_or_default();
                        let client_id = decoded.split(':').next().unwrap_or_default().to_string();
                        let refresh = form.get("refresh_token").cloned().unwrap_or_default();
                        Json(serde_json::json!({
                            "access_token": format!("bearer-for-{client_id}-{refresh}"),
                            "expires_in": 3600
                        }))
                    }
                },
            ),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (addr, served)
    }

    fn profile_connection(service: &str, expires_at: Option<String>) -> OAuthConnection {
        OAuthConnection {
            id: 0,
            service: service.to_string(),
            auth_type: "oauth2_pkce".to_string(),
            username: None,
            account_id: None,
            scopes: "[]".to_string(),
            token_expires_at: expires_at,
            created_at: chrono::Utc::now().to_rfc3339(),
            updated_at: chrono::Utc::now().to_rfc3339(),
        }
    }

    #[test]
    fn service_names_split_into_provider_and_profile() {
        assert_eq!(base_provider_name("google:work"), "google");
        assert_eq!(base_provider_name("google"), "google");
        assert_eq!(profile_name("google:personal"), Some("personal"));
        assert_eq!(profile_name("google"), None);
        assert_eq!(profile_name("google:"), None);
    }

    #[tokio::test]
    async fn google_authorization_url_asks_for_offline_access_and_consent() {
        let isolation = TestSecrets::new();
        let gateway = gateway_with_google(&isolation, "https://oauth2.googleapis.com/token").await;
        std::fs::write(
            isolation.env_file_path(),
            "OAUTH_GOOGLE_CLIENT_ID=acme-client\nOAUTH_GOOGLE_CLIENT_SECRET=acme-secret\nOAUTH_GOOGLE:WORK_CLIENT_ID=work-client\nOAUTH_GOOGLE:WORK_CLIENT_SECRET=work-secret\n",
        )
        .unwrap();

        for service in ["google", "google:work"] {
            let (authorize_url, _rx) = gateway.start_oauth2_flow(service, "test").await.unwrap();
            let pairs = query_pairs(&authorize_url);
            assert_eq!(
                query_value(&pairs, "access_type"),
                Some("offline"),
                "{service}"
            );
            assert_eq!(query_value(&pairs, "prompt"), Some("consent"), "{service}");
            assert!(query_value(&pairs, "code_challenge").is_some());
        }
    }

    #[tokio::test]
    async fn extra_auth_params_are_configurable_and_never_replace_gateway_params() {
        let isolation = TestSecrets::new();
        let gateway = test_gateway(&isolation).await.unwrap();
        gateway
            .register_provider(OAuthProvider {
                name: "acme".to_string(),
                display_name: "Acme Corp".to_string(),
                auth_type: OAuthType::OAuth2AuthorizationCode,
                authorize_url: "https://auth.acme.example/authorize".to_string(),
                token_url: "https://auth.acme.example/token".to_string(),
                scopes: vec!["read".to_string()],
                allowed_domains: vec!["api.acme.example".to_string()],
            })
            .await;
        std::fs::write(
            isolation.env_file_path(),
            "OAUTH_ACME_CLIENT_ID=abc\nOAUTH_ACME_CLIENT_SECRET=def\n",
        )
        .unwrap();
        assert!(gateway.extra_auth_params("acme").is_empty());

        gateway.set_extra_auth_params(
            "acme",
            vec![
                ("audience".to_string(), "api.acme.example".to_string()),
                ("client_id".to_string(), "hijacked".to_string()),
            ],
        );
        let (authorize_url, _rx) = gateway.start_oauth2_flow("acme", "test").await.unwrap();
        let pairs = query_pairs(&authorize_url);
        assert_eq!(query_value(&pairs, "audience"), Some("api.acme.example"));
        let client_ids: Vec<_> = pairs.iter().filter(|(key, _)| key == "client_id").collect();
        assert_eq!(client_ids.len(), 1);
        assert_eq!(client_ids[0].1, "abc");

        // A profile's own parameters beat its provider's defaults.
        gateway.set_extra_auth_params(
            "google:personal",
            vec![("prompt".to_string(), "select_account".to_string())],
        );
        assert_eq!(
            gateway.extra_auth_params("google:personal"),
            vec![("prompt".to_string(), "select_account".to_string())]
        );
        assert_eq!(
            gateway.extra_auth_params("google:work"),
            vec![
                ("access_type".to_string(), "offline".to_string()),
                ("prompt".to_string(), "consent".to_string())
            ]
        );
    }

    #[tokio::test]
    async fn named_profiles_inherit_the_provider_with_their_own_name_and_scopes() {
        let isolation = TestSecrets::new();
        let gateway = gateway_with_google(&isolation, "https://oauth2.googleapis.com/token").await;

        let base = gateway.get_provider("google").await.unwrap();
        let builtin = providers::get_builtin_provider("google").unwrap();
        assert_eq!(base.name, builtin.name);
        assert_eq!(base.scopes, builtin.scopes, "bare google keeps its scopes");

        let work = gateway.get_provider("google:work").await.unwrap();
        assert_eq!(work.name, "google:work");
        assert_eq!(work.token_url, base.token_url);
        assert_eq!(work.allowed_domains, base.allowed_domains);
        assert!(work.display_name.ends_with("(work)"));
        assert_eq!(
            work.scopes,
            providers::google_scope_bundle("readonly")
                .unwrap()
                .scope_urls(),
            "a new Google profile starts read-only"
        );

        gateway.set_profile_scopes(
            "google:work",
            providers::expand_google_scopes(&["readonly".to_string(), "gmail_write".to_string()]),
        );
        let widened = gateway.get_provider("google:work").await.unwrap();
        assert!(
            widened
                .scopes
                .iter()
                .any(|scope| scope.ends_with("/gmail.send"))
        );
        let personal = gateway.get_provider("google:personal").await.unwrap();
        assert!(
            !personal
                .scopes
                .iter()
                .any(|scope| scope.ends_with("/gmail.send"))
        );

        assert!(gateway.get_provider("unknown:work").await.is_none());
    }

    #[tokio::test]
    async fn named_profiles_keep_separate_secrets_rows_and_refreshes() {
        let isolation = TestSecrets::new();
        let (addr, _served) = per_client_token_server().await;
        let gateway = gateway_with_google(&isolation, &format!("http://{addr}/token")).await;
        std::fs::write(
            isolation.env_file_path(),
            "OAUTH_GOOGLE:PERSONAL_CLIENT_ID=alice-rivera-client\nOAUTH_GOOGLE:PERSONAL_CLIENT_SECRET=alice-secret\nOAUTH_GOOGLE:PERSONAL_REFRESH_TOKEN=alice-refresh\nOAUTH_GOOGLE:WORK_CLIENT_ID=acme-corp-client\nOAUTH_GOOGLE:WORK_CLIENT_SECRET=acme-secret\nOAUTH_GOOGLE:WORK_REFRESH_TOKEN=jordan-refresh\n",
        )
        .unwrap();
        let expired = Some((chrono::Utc::now() - chrono::Duration::minutes(5)).to_rfc3339());
        for service in ["google:personal", "google:work"] {
            gateway
                .state_store
                .save_oauth_connection(&profile_connection(service, expired.clone()))
                .await
                .unwrap();
        }

        let personal = gateway
            .get_valid_access_token("google:personal")
            .await
            .unwrap();
        let work = gateway.get_valid_access_token("google:work").await.unwrap();
        assert_eq!(personal, "bearer-for-alice-rivera-client-alice-refresh");
        assert_eq!(work, "bearer-for-acme-corp-client-jordan-refresh");

        let profiles = gateway.http_profiles.read().await;
        assert_eq!(
            profiles.get("google:personal").unwrap().token.as_deref(),
            Some(personal.as_str())
        );
        assert_eq!(
            profiles.get("google:work").unwrap().token.as_deref(),
            Some(work.as_str())
        );
        assert!(!profiles.contains_key("google"));
        drop(profiles);

        gateway.remove_connection("google:work").await.unwrap();
        assert!(
            gateway
                .state_store
                .get_oauth_connection("google:personal")
                .await
                .unwrap()
                .is_some()
        );
        assert!(
            isolation
                .store
                .contains(&names::oauth("google:personal", "access_token"))
        );
        assert!(
            !isolation
                .store
                .contains(&names::oauth("google:work", "access_token"))
        );
    }

    #[tokio::test]
    async fn get_valid_access_token_reuses_a_live_bearer_and_refreshes_an_expired_one() {
        let isolation = TestSecrets::new();
        let (addr, served) = per_client_token_server().await;
        let gateway = gateway_with_google(&isolation, &format!("http://{addr}/token")).await;
        std::fs::write(
            isolation.env_file_path(),
            "OAUTH_GOOGLE_CLIENT_ID=acme-client\nOAUTH_GOOGLE_CLIENT_SECRET=acme-secret\nOAUTH_GOOGLE_REFRESH_TOKEN=rt\nOAUTH_GOOGLE_ACCESS_TOKEN=live-bearer\n",
        )
        .unwrap();
        let live = Some((chrono::Utc::now() + chrono::Duration::hours(1)).to_rfc3339());
        gateway
            .state_store
            .save_oauth_connection(&profile_connection("google", live))
            .await
            .unwrap();

        // Many endpoints asking at once share the one live bearer.
        let tokens =
            futures::future::join_all((0..9).map(|_| gateway.get_valid_access_token("google")))
                .await;
        assert!(
            tokens
                .iter()
                .all(|token| token.as_deref().ok() == Some("live-bearer"))
        );
        assert_eq!(served.load(std::sync::atomic::Ordering::SeqCst), 0);

        gateway
            .state_store
            .update_oauth_token_expiry(
                "google",
                Some(&(chrono::Utc::now() - chrono::Duration::minutes(1)).to_rfc3339()),
            )
            .await
            .unwrap();
        let tokens =
            futures::future::join_all((0..9).map(|_| gateway.get_valid_access_token("google")))
                .await;
        assert!(
            tokens
                .iter()
                .all(|token| token.as_deref().ok() == Some("bearer-for-acme-client-rt"))
        );
        assert_eq!(
            served.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "concurrent callers must share one refresh"
        );
    }

    #[tokio::test]
    async fn get_valid_access_token_mints_a_missing_bearer_and_refuses_without_a_refresh_path() {
        let isolation = TestSecrets::new();
        let (addr, _served) = per_client_token_server().await;
        let gateway = gateway_with_google(&isolation, &format!("http://{addr}/token")).await;
        std::fs::write(
            isolation.env_file_path(),
            "OAUTH_GOOGLE_CLIENT_ID=acme-client\nOAUTH_GOOGLE_CLIENT_SECRET=acme-secret\nOAUTH_GOOGLE_REFRESH_TOKEN=rt\n",
        )
        .unwrap();
        gateway
            .state_store
            .save_oauth_connection(&profile_connection("google", None))
            .await
            .unwrap();
        assert_eq!(
            gateway.get_valid_access_token("google").await.unwrap(),
            "bearer-for-acme-client-rt"
        );

        gateway
            .state_store
            .save_oauth_connection(&profile_connection("google:work", None))
            .await
            .unwrap();
        let error = gateway
            .get_valid_access_token("google:work")
            .await
            .unwrap_err()
            .to_string();
        assert!(error.contains("reauth-required"), "{error}");
        assert!(
            gateway
                .get_valid_access_token("google:never-connected")
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn remove_connection_runs_every_disconnect_hook_with_the_service() {
        let gateway = test_gateway(&TestSecrets::new()).await.unwrap();
        let seen = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        for _ in 0..2 {
            let seen = seen.clone();
            gateway.add_disconnect_hook(Arc::new(move |service: String| {
                let seen = seen.clone();
                Box::pin(async move {
                    seen.lock().unwrap().push(service);
                })
            }));
        }
        gateway
            .state_store
            .save_oauth_connection(&profile_connection("google:personal", None))
            .await
            .unwrap();

        gateway.remove_connection("google:personal").await.unwrap();

        assert_eq!(
            *seen.lock().unwrap(),
            vec!["google:personal".to_string(), "google:personal".to_string()]
        );
    }

    #[tokio::test]
    async fn restore_keeps_a_profiles_connected_scopes() {
        let isolation = TestSecrets::new();
        let gateway = gateway_with_google(&isolation, "https://oauth2.googleapis.com/token").await;
        std::fs::write(
            isolation.env_file_path(),
            "OAUTH_GOOGLE:WORK_ACCESS_TOKEN=work-bearer\n",
        )
        .unwrap();
        let scopes = providers::expand_google_scopes(&["calendar_write".to_string()]);
        let mut connection = profile_connection("google:work", None);
        connection.scopes = serde_json::to_string(&scopes).unwrap();
        gateway
            .state_store
            .save_oauth_connection(&connection)
            .await
            .unwrap();

        gateway.restore_connections().await;

        assert_eq!(
            gateway.get_provider("google:work").await.unwrap().scopes,
            scopes
        );
        assert!(
            gateway
                .http_profiles
                .read()
                .await
                .contains_key("google:work")
        );
    }

    #[test]
    fn loopback_callbacks_are_told_apart_from_public_ones() {
        for url in [
            "http://localhost:8080",
            "http://127.0.0.1:8787/oauth/callback",
            "http://127.0.0.2:9000",
            "http://[::1]:8080",
            "http://app.localhost:8080",
        ] {
            assert!(is_loopback_url(url), "{url}");
        }
        for url in [
            "https://assistant.acme.example",
            "https://localhost.acme.example",
            "https://203.0.113.10",
            "not a url",
        ] {
            assert!(!is_loopback_url(url), "{url}");
        }
    }

    #[tokio::test]
    async fn is_loopback_callback_reads_the_gateways_callback() {
        let local = test_gateway(&TestSecrets::new()).await.unwrap();
        assert!(local.is_loopback_callback());
        let public = OAuthGateway::new(
            Arc::new(InMemoryOAuthStore::new()) as Arc<dyn OAuthGatewayStore>,
            TestSecrets::new().store.clone(),
            Arc::new(RwLock::new(HashMap::new())),
            "https://assistant.acme.example".to_string(),
        );
        assert!(!public.is_loopback_callback());
    }

    fn synthetic_connection(auth_type: &str, expires_at: Option<&str>) -> OAuthConnection {
        OAuthConnection {
            id: 0,
            service: "twitter".to_string(),
            auth_type: auth_type.to_string(),
            username: None,
            account_id: Some("1000000000000000001".to_string()),
            scopes: r#"["tweet.read"]"#.to_string(),
            token_expires_at: expires_at.map(str::to_string),
            created_at: chrono::Utc::now().to_rfc3339(),
            updated_at: chrono::Utc::now().to_rfc3339(),
        }
    }

    #[test]
    fn credential_readiness_treats_an_expired_bearer_with_a_refresh_path_as_ready() {
        // Residual from R50–R53: the X bearer lives two hours, so by audit
        // time it has usually lapsed. The projection must say the next call
        // refreshes it, not that the credential is missing.
        let isolation = TestSecrets::new();
        std::fs::write(
            isolation.env_file_path(),
            "OAUTH_TWITTER_ACCESS_TOKEN=stale\nOAUTH_TWITTER_REFRESH_TOKEN=rt\nOAUTH_TWITTER_CLIENT_ID=id\nOAUTH_TWITTER_CLIENT_SECRET=secret\n",
        )
        .unwrap();
        let now = chrono::Utc::now();
        let expired = (now - chrono::Duration::hours(3)).to_rfc3339();
        let connection = synthetic_connection("oauth2_pkce", Some(&expired));

        let readiness =
            CredentialReadiness::for_connection(&connection, now, isolation.store.as_ref());
        assert_eq!(
            readiness,
            CredentialReadiness::Refreshable {
                expired_at: Some(expired.clone()),
                path: CredentialRefreshPath::RefreshToken,
            }
        );
        assert_eq!(readiness.state(), "ready-via-refresh");
        let text = readiness.describe();
        assert!(text.starts_with("ready-via-refresh ("), "{text}");
        assert!(text.contains(&expired), "{text}");
        assert!(text.contains("refresh token stored"), "{text}");
    }

    #[test]
    fn credential_readiness_reports_a_live_bearer_as_ready() {
        let isolation = TestSecrets::new();
        std::fs::write(
            isolation.env_file_path(),
            "OAUTH_TWITTER_ACCESS_TOKEN=live\n",
        )
        .unwrap();
        let now = chrono::Utc::now();
        let valid_until = (now + chrono::Duration::hours(1)).to_rfc3339();
        let connection = synthetic_connection("oauth2_pkce", Some(&valid_until));

        let readiness =
            CredentialReadiness::for_connection(&connection, now, isolation.store.as_ref());
        assert_eq!(
            readiness,
            CredentialReadiness::Ready {
                valid_until: Some(valid_until.clone()),
            }
        );
        assert_eq!(readiness.state(), "ready");
        assert!(readiness.describe().contains(&valid_until));
    }

    #[test]
    fn credential_readiness_inside_the_refresh_skew_is_not_ready_without_a_refresh_path() {
        let isolation = TestSecrets::new();
        std::fs::write(
            isolation.env_file_path(),
            "OAUTH_TWITTER_ACCESS_TOKEN=nearly-stale\nOAUTH_TWITTER_CLIENT_ID=id\nOAUTH_TWITTER_CLIENT_SECRET=secret\n",
        )
        .unwrap();
        let now = chrono::Utc::now();
        let almost =
            (now + chrono::Duration::seconds(ACCESS_TOKEN_REFRESH_SKEW_SECS / 2)).to_rfc3339();
        let connection = synthetic_connection("oauth2_pkce", Some(&almost));

        let readiness =
            CredentialReadiness::for_connection(&connection, now, isolation.store.as_ref());
        assert_eq!(
            readiness,
            CredentialReadiness::ReauthRequired {
                missing: vec!["refresh token"],
            }
        );
        assert_eq!(readiness.state(), "reauth-required");
        assert!(
            readiness
                .describe()
                .contains("reauth-required (missing: refresh token)")
        );
    }

    #[test]
    fn credential_readiness_uses_the_client_credentials_grant_when_no_bearer_is_stored() {
        let isolation = TestSecrets::new();
        std::fs::write(
            isolation.env_file_path(),
            "OAUTH_TWITTER_CLIENT_ID=id\nOAUTH_TWITTER_CLIENT_SECRET=secret\n",
        )
        .unwrap();
        let connection = synthetic_connection("oauth2_client_credentials", None);

        let readiness = CredentialReadiness::for_connection(
            &connection,
            chrono::Utc::now(),
            isolation.store.as_ref(),
        );
        assert_eq!(
            readiness,
            CredentialReadiness::Refreshable {
                expired_at: None,
                path: CredentialRefreshPath::ClientCredentials,
            }
        );
        let text = readiness.describe();
        assert!(text.contains("no bearer stored"), "{text}");
        assert!(text.contains("client-credentials grant"), "{text}");
    }

    #[test]
    fn credential_readiness_lists_every_missing_secret_when_nothing_is_stored() {
        let isolation = TestSecrets::new();
        std::fs::write(isolation.env_file_path(), "").unwrap();
        let connection = synthetic_connection("oauth2_pkce", None);

        let readiness = CredentialReadiness::for_connection(
            &connection,
            chrono::Utc::now(),
            isolation.store.as_ref(),
        );
        assert_eq!(
            readiness,
            CredentialReadiness::ReauthRequired {
                missing: vec![
                    "access token",
                    "refresh token",
                    "client id",
                    "client secret"
                ],
            }
        );
    }
}

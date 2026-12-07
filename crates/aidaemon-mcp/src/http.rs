//! Stateless Streamable HTTP transport for remote MCP servers.
//!
//! This is the `2026-07-28` transport Google's remote MCP servers speak: one
//! `POST` per JSON-RPC message, a plain JSON or `text/event-stream` response,
//! and no session state between calls. Hooks let a caller inject a freshly
//! fetched OAuth bearer token, relay human-in-the-loop form elicitation, and
//! spill large Base64 downloads to disk.
//!
//! The client is transport only. It does not store tokens; [`BearerTokenProvider`]
//! is asked for a token on every request so a refresh happens exactly when the
//! previous token expired.

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use reqwest::header::{ACCEPT, ACCEPT_LANGUAGE, AUTHORIZATION, CONTENT_TYPE};
use serde_json::{Map, Value, json};

use crate::binary_spill::{BinarySpillConfig, spill_base64_fields};
use crate::elicitation::{
    ElicitationDecision, ElicitationHandler, ElicitationUrlPrompt, InputRequest,
    MISSING_REQUIRED_CLIENT_CAPABILITY, URL_ELICITATION_REQUIRED, build_retry_params,
    build_url_retry_params, input_required_shape, is_elicitation_complete_error, is_input_required,
    parse_elicitation_failure, parse_input_request, parse_url_elicitation_required,
};

/// The stateless Streamable HTTP protocol version this client speaks.
pub const STATELESS_PROTOCOL_VERSION: &str = "2026-07-28";
/// Upper bound on `tools/list` pages, against servers that loop forever.
const MAX_LIST_PAGES: usize = 100;
/// Header name for the negotiated protocol version.
const PROTOCOL_HEADER: &str = "MCP-Protocol-Version";
/// Header naming the request's JSON-RPC method (`2026-07-28`); servers such
/// as Google's reject a request without it ("Header missing").
const METHOD_HEADER: &str = "Mcp-Method";
/// Header naming what a `tools/call`, `prompts/get` or `resources/read`
/// targets (`2026-07-28`); it must match the body ("Header mismatch").
const NAME_HEADER: &str = "Mcp-Name";
/// `_meta` key carrying the protocol version.
const META_PROTOCOL_VERSION: &str = "io.modelcontextprotocol/protocolVersion";
/// `_meta` key carrying the client identity.
const META_CLIENT_INFO: &str = "io.modelcontextprotocol/clientInfo";
/// `_meta` key carrying the advertised client capabilities.
const META_CLIENT_CAPABILITIES: &str = "io.modelcontextprotocol/clientCapabilities";
/// `_meta` key a stateless `server/discover` result carries the server identity in.
const META_SERVER_INFO: &str = "io.modelcontextprotocol/serverInfo";

/// Supplies a bearer token just before each request.
///
/// Implementations can refresh an expired token here; the transport holds no
/// token of its own.
#[async_trait]
pub trait BearerTokenProvider: Send + Sync {
    /// The current access token. `Err` aborts the request as
    /// [`HttpMcpError::Auth`].
    async fn access_token(&self) -> Result<String, String>;
}

/// Everything [`HttpMcpClient`] needs.
#[non_exhaustive]
pub struct HttpMcpConfig {
    /// The client-side name for this server (used in errors and prompts).
    pub name: String,
    /// The server's MCP endpoint (for example `https://gmailmcp.googleapis.com/mcp/v1`).
    pub url: String,
    /// Protocol version sent in the header and `_meta`.
    pub protocol_version: String,
    /// Client name advertised in `clientInfo`.
    pub client_name: String,
    /// Client version advertised in `clientInfo`.
    pub client_version: String,
    /// Optional `Accept-Language` header.
    pub accept_language: Option<String>,
    /// Per-request timeout.
    pub request_timeout: Duration,
    /// Advertise and handle form elicitation.
    pub enable_form_elicitation: bool,
    /// Maximum `input_required` rounds before giving up.
    pub max_elicitation_rounds: u8,
    /// Fetched fresh for every request.
    pub bearer_provider: Option<Arc<dyn BearerTokenProvider>>,
    /// Answers form prompts; required when elicitation is enabled and a server
    /// asks for input.
    pub elicitation_handler: Option<Arc<dyn ElicitationHandler>>,
    /// Optional Base64-to-disk spill for completed results.
    pub binary_spill: Option<BinarySpillConfig>,
}

impl HttpMcpConfig {
    /// A config for `url` with the stateless protocol defaults.
    pub fn new(name: impl Into<String>, url: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            url: url.into(),
            protocol_version: STATELESS_PROTOCOL_VERSION.to_string(),
            client_name: "aidaemon".to_string(),
            client_version: env!("CARGO_PKG_VERSION").to_string(),
            accept_language: None,
            request_timeout: Duration::from_secs(60),
            enable_form_elicitation: false,
            max_elicitation_rounds: 3,
            bearer_provider: None,
            elicitation_handler: None,
            binary_spill: None,
        }
    }

    pub fn with_protocol_version(mut self, version: impl Into<String>) -> Self {
        self.protocol_version = version.into();
        self
    }

    pub fn with_client_info(mut self, name: impl Into<String>, version: impl Into<String>) -> Self {
        self.client_name = name.into();
        self.client_version = version.into();
        self
    }

    pub fn with_accept_language(mut self, language: impl Into<String>) -> Self {
        self.accept_language = Some(language.into());
        self
    }

    pub fn with_request_timeout(mut self, timeout: Duration) -> Self {
        self.request_timeout = timeout;
        self
    }

    pub fn with_form_elicitation(mut self, enabled: bool) -> Self {
        self.enable_form_elicitation = enabled;
        self
    }

    pub fn with_max_elicitation_rounds(mut self, rounds: u8) -> Self {
        self.max_elicitation_rounds = rounds;
        self
    }

    pub fn with_bearer_provider(mut self, provider: Arc<dyn BearerTokenProvider>) -> Self {
        self.bearer_provider = Some(provider);
        self
    }

    pub fn with_elicitation_handler(mut self, handler: Arc<dyn ElicitationHandler>) -> Self {
        self.elicitation_handler = Some(handler);
        self
    }

    pub fn with_binary_spill(mut self, spill: BinarySpillConfig) -> Self {
        self.binary_spill = Some(spill);
        self
    }
}

impl fmt::Debug for HttpMcpConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HttpMcpConfig")
            .field("name", &self.name)
            .field("url", &self.url)
            .field("protocol_version", &self.protocol_version)
            .field("client_name", &self.client_name)
            .field("client_version", &self.client_version)
            .field("accept_language", &self.accept_language)
            .field("request_timeout", &self.request_timeout)
            .field("enable_form_elicitation", &self.enable_form_elicitation)
            .field("max_elicitation_rounds", &self.max_elicitation_rounds)
            .field("has_bearer_provider", &self.bearer_provider.is_some())
            .field(
                "has_elicitation_handler",
                &self.elicitation_handler.is_some(),
            )
            .field("binary_spill", &self.binary_spill)
            .finish()
    }
}

/// What a server reported during [`HttpMcpClient::discover`].
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct HttpDiscovery {
    pub protocol_version: String,
    pub server_info: Value,
    pub capabilities: Value,
    pub instructions: Option<String>,
}

impl HttpDiscovery {
    fn from_value(value: &Value) -> Self {
        Self::from_value_asked(value, "")
    }

    /// Read a `server/discover` or `initialize` result. A stateless
    /// `server/discover` answer lists `supportedVersions` instead of one
    /// `protocolVersion` and carries `serverInfo` in `_meta`; `asked` is the
    /// version this client asked for, taken when the server lists it.
    fn from_value_asked(value: &Value, asked: &str) -> Self {
        let supported = value
            .get("supportedVersions")
            .and_then(Value::as_array)
            .is_some_and(|versions| versions.iter().any(|v| v.as_str() == Some(asked)));
        let protocol_version = value
            .get("protocolVersion")
            .and_then(Value::as_str)
            .map(str::to_string)
            .or_else(|| supported.then(|| asked.to_string()))
            .unwrap_or_default();
        let server_info = value
            .get("serverInfo")
            .or_else(|| {
                value
                    .get("_meta")
                    .and_then(|meta| meta.get(META_SERVER_INFO))
            })
            .cloned()
            .unwrap_or(Value::Null);
        Self {
            protocol_version,
            server_info,
            capabilities: value.get("capabilities").cloned().unwrap_or(Value::Null),
            instructions: value
                .get("instructions")
                .and_then(Value::as_str)
                .map(str::to_string),
        }
    }
}

/// Everything that can go wrong talking to a remote MCP server.
#[derive(Debug, Clone, thiserror::Error)]
#[non_exhaustive]
pub enum HttpMcpError {
    #[error("HTTP transport error: {0}")]
    Http(String),
    #[error("JSON-RPC error {code}: {message}")]
    Rpc {
        code: i64,
        message: String,
        data: Option<Value>,
    },
    #[error("server requires form elicitation that the client did not advertise or cannot handle")]
    ElicitationRequired,
    #[error("elicitation rejected: {0}")]
    ElicitationRejected(String),
    #[error("request timed out")]
    Timeout,
    /// The server refused the request for now (HTTP 429 Too Many Requests
    /// or 503 Service Unavailable): nothing ran, and the same call may
    /// succeed later. `retry_after_secs` is how long to wait: the
    /// response's `Retry-After` in seconds, or the client's own backoff
    /// when the server sent none. `detail` is the server's response body.
    #[error("{}", throttled_text(*.status, *.retry_after_secs))]
    Throttled {
        status: u16,
        retry_after_secs: Option<u64>,
        detail: String,
    },
    /// The server needs the owner to open `url` and finish something there
    /// (a URL-mode elicitation) and the owner was not asked or did not
    /// finish. Sending the same call again gets the same request.
    #[error(
        "the server needs the owner to open a link and finish there before this call can run: {message} (link: {url}). Sending the same call again returns the same request"
    )]
    OwnerActionRequired { message: String, url: String },
    /// The server asked for owner input in a shape this client cannot show
    /// (`shape` names its keys, no values). Sending the same call again
    /// gets the same request.
    #[error(
        "the server asked for owner input in a form this client cannot show ({shape}). Sending the same call again returns the same request"
    )]
    UnsupportedInputRequest { shape: String },
    #[error("protocol error: {0}")]
    Protocol(String),
    #[error("authentication failed: {0}")]
    Auth(String),
}

impl HttpMcpError {
    /// Whether the server refused the request for now (HTTP 429 or 503),
    /// so the same call may succeed later.
    pub fn is_throttled(&self) -> bool {
        matches!(self, Self::Throttled { .. })
    }

    /// How long the server asked the client to wait before retrying.
    pub fn retry_after(&self) -> Option<Duration> {
        match self {
            Self::Throttled {
                retry_after_secs, ..
            } => retry_after_secs.map(Duration::from_secs),
            _ => None,
        }
    }

    /// The server's response body for a refusal, when it sent one.
    pub fn throttle_detail(&self) -> Option<&str> {
        match self {
            Self::Throttled { detail, .. } => Some(detail.as_str()).filter(|d| !d.is_empty()),
            _ => None,
        }
    }

    /// The HTTP status the server answered with, when the error carries one.
    pub fn http_status(&self) -> Option<u16> {
        match self {
            Self::Throttled { status, .. } => Some(*status),
            _ => None,
        }
    }
}

fn throttled_text(status: u16, retry_after_secs: Option<u64>) -> String {
    let what = if status == 429 {
        "rate limited by the server"
    } else {
        "the server is temporarily unavailable"
    };
    match retry_after_secs {
        Some(secs) => format!("{what} (HTTP {status}); retry after {secs} s"),
        None => format!("{what} (HTTP {status}); retry later"),
    }
}

/// `Retry-After` as seconds: its delta-seconds form. The HTTP-date form is
/// not read (no date parser here); the error then says to retry later.
fn retry_after_secs(headers: &reqwest::header::HeaderMap) -> Option<u64> {
    headers
        .get(reqwest::header::RETRY_AFTER)?
        .to_str()
        .ok()?
        .trim()
        .parse::<u64>()
        .ok()
}

/// How a client paces a server that refused requests for now (HTTP 429 or
/// 503).
#[derive(Debug, Clone, Copy)]
struct ThrottlePolicy {
    /// The wait after a first refusal without `Retry-After`; it doubles
    /// with each refusal in a row.
    base_backoff: Duration,
    /// The longest wait the client picks itself. A server's own
    /// `Retry-After` is honored whatever its length.
    max_backoff: Duration,
    /// The longest cooldown a request waits out before it is sent; a longer
    /// one refuses the request at once, without sending it.
    max_wait: Duration,
    /// How many times one request is sent before its refusal is returned.
    max_attempts: u32,
}

impl Default for ThrottlePolicy {
    fn default() -> Self {
        Self {
            base_backoff: Duration::from_secs(2),
            max_backoff: Duration::from_secs(300),
            max_wait: Duration::from_secs(20),
            max_attempts: 3,
        }
    }
}

#[derive(Debug, Default)]
struct ThrottleState {
    /// Requests are not sent before this instant.
    until: Option<Instant>,
    /// Refusals in a row since the last answered request.
    streak: u32,
    /// The last refusal's status and body, for a request refused locally.
    last: Option<(u16, String)>,
}

/// One server's cooldown, shared by every clone of its client (so by every
/// tool of the server): after a refusal, no request reaches the server
/// until the wait is over.
#[derive(Debug, Default)]
struct Throttle {
    policy: ThrottlePolicy,
    state: std::sync::Mutex<ThrottleState>,
}

impl Throttle {
    fn state(&self) -> std::sync::MutexGuard<'_, ThrottleState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// The cooldown left at `now`, if any.
    fn remaining(&self, now: Instant) -> Option<Duration> {
        self.state()
            .until
            .and_then(|until| until.checked_duration_since(now))
            .filter(|left| !left.is_zero())
    }

    /// Record a refusal at `now` and return how long to wait: the server's
    /// `Retry-After`, or a doubling backoff when it sent none.
    fn refused(
        &self,
        now: Instant,
        status: u16,
        retry_after_secs: Option<u64>,
        detail: &str,
    ) -> Duration {
        let mut state = self.state();
        state.streak = state.streak.saturating_add(1);
        let wait = match retry_after_secs {
            Some(secs) => Duration::from_secs(secs),
            None => {
                let doublings = state.streak.saturating_sub(1).min(16);
                self.policy
                    .base_backoff
                    .saturating_mul(1u32 << doublings)
                    .min(self.policy.max_backoff)
            }
        };
        let until = now + wait;
        state.until = Some(state.until.map_or(until, |current| current.max(until)));
        state.last = Some((status, detail.to_string()));
        wait
    }

    /// The server answered: the cooldown and backoff start over.
    fn answered(&self) {
        let mut state = self.state();
        state.until = None;
        state.streak = 0;
    }

    /// The refusal a request gets without being sent, `left` before the
    /// cooldown ends.
    fn local_refusal(&self, left: Duration) -> HttpMcpError {
        let (status, detail) = self.state().last.clone().unwrap_or((429, String::new()));
        HttpMcpError::Throttled {
            status,
            retry_after_secs: Some(whole_secs(left)),
            detail,
        }
    }
}

/// `duration` in whole seconds, rounded up so a wait is never cut short.
fn whole_secs(duration: Duration) -> u64 {
    duration.as_secs() + u64::from(duration.subsec_nanos() > 0)
}

/// A stateless Streamable HTTP MCP client.
#[derive(Clone)]
pub struct HttpMcpClient {
    config: Arc<HttpMcpConfig>,
    client: reqwest::Client,
    next_id: Arc<AtomicU64>,
    /// The version requests carry: the configured one until a classic
    /// `initialize` fallback negotiates another.
    version: Arc<std::sync::RwLock<String>>,
    /// The server's cooldown after it refused a request for now.
    throttle: Arc<Throttle>,
}

impl fmt::Debug for HttpMcpClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HttpMcpClient")
            .field("name", &self.config.name)
            .field("url", &self.config.url)
            .field("protocol_version", &self.config.protocol_version)
            .finish()
    }
}

impl HttpMcpClient {
    /// Build a client from `config`.
    pub fn new(config: HttpMcpConfig) -> Result<Self, HttpMcpError> {
        let client = reqwest::Client::builder()
            .timeout(config.request_timeout)
            .build()
            .map_err(|e| HttpMcpError::Http(e.to_string()))?;
        let version = Arc::new(std::sync::RwLock::new(config.protocol_version.clone()));
        Ok(Self {
            config: Arc::new(config),
            client,
            next_id: Arc::new(AtomicU64::new(1)),
            version,
            throttle: Arc::new(Throttle::default()),
        })
    }

    /// The client with its throttle replaced by one under `policy`.
    #[cfg(test)]
    fn with_throttle_policy(mut self, policy: ThrottlePolicy) -> Self {
        self.throttle = Arc::new(Throttle {
            policy,
            state: Default::default(),
        });
        self
    }

    /// Build a client and discover the server it points at.
    pub async fn connect(config: HttpMcpConfig) -> Result<(Self, HttpDiscovery), HttpMcpError> {
        let client = Self::new(config)?;
        let discovery = client.discover().await?;
        Ok((client, discovery))
    }

    /// The configured server name.
    pub fn name(&self) -> &str {
        &self.config.name
    }

    /// The configured endpoint.
    pub fn url(&self) -> &str {
        &self.config.url
    }

    /// The negotiated protocol version.
    pub fn protocol_version(&self) -> String {
        self.version()
    }

    fn version(&self) -> String {
        self.version
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    fn set_version(&self, version: &str) {
        *self
            .version
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = version.to_string();
    }

    /// Ask the server about itself.
    ///
    /// `server/discover` is the stateless `2026-07-28` handshake. Servers that
    /// do not implement it fall back to the classic `initialize` handshake.
    pub async fn discover(&self) -> Result<HttpDiscovery, HttpMcpError> {
        let asked = self.version();
        match self
            .request("server/discover", self.params_with_meta(json!({})))
            .await
        {
            Ok(result) => Ok(HttpDiscovery::from_value_asked(&result, &asked)),
            Err(error) if falls_back_to_initialize(&error) => self.initialize().await,
            Err(error) => Err(error),
        }
    }

    async fn initialize(&self) -> Result<HttpDiscovery, HttpMcpError> {
        // `initialize` belongs to the classic protocol: a server that also
        // speaks the stateless version refuses it under that version's header
        // ("Method not supported"), so the fallback asks in the classic one
        // and keeps whatever the server settles on.
        if !crate::client::SUPPORTED_PROTOCOL_VERSIONS.contains(&self.version().as_str()) {
            self.set_version(crate::client::PROTOCOL_VERSION);
        }
        let params = json!({
            "protocolVersion": self.version(),
            "capabilities": self.client_capabilities(),
            "clientInfo": {
                "name": self.config.client_name,
                "version": self.config.client_version,
            },
        });
        let result = self.request("initialize", params).await?;
        let discovery = HttpDiscovery::from_value(&result);
        if !discovery.protocol_version.is_empty() {
            self.set_version(&discovery.protocol_version);
        }
        // Best effort: the stateless transport does not need the notification,
        // but stateful servers expect it after `initialize`.
        let _ = self.notify("notifications/initialized", json!({})).await;
        Ok(discovery)
    }

    /// List every tool, following cursor pagination (up to 100 pages).
    pub async fn list_tools(&self) -> Result<Vec<Value>, HttpMcpError> {
        let mut tools = Vec::new();
        let mut cursor: Option<String> = None;
        for _ in 0..MAX_LIST_PAGES {
            let mut params = Map::new();
            if let Some(cursor) = &cursor {
                params.insert("cursor".to_string(), json!(cursor));
            }
            let result = self
                .request("tools/list", self.params_with_meta(Value::Object(params)))
                .await?;
            if let Some(page) = result.get("tools").and_then(Value::as_array) {
                tools.extend(page.iter().cloned());
            }
            cursor = result
                .get("nextCursor")
                .and_then(Value::as_str)
                .map(str::to_string);
            if cursor.is_none() {
                return Ok(tools);
            }
        }
        Err(HttpMcpError::Protocol(format!(
            "tools/list exceeded {MAX_LIST_PAGES} pages"
        )))
    }

    /// Call a tool, running the stateless elicitation loop and any configured
    /// Base64 spill.
    pub async fn call_tool(&self, name: &str, arguments: Value) -> Result<Value, HttpMcpError> {
        let mut params = json!({ "name": name, "arguments": arguments });
        let mut rounds: u8 = 0;
        loop {
            let request_params = self.params_with_meta(params.clone());
            let result = match self.request("tools/call", request_params).await {
                Ok(result) => result,
                Err(HttpMcpError::Rpc { code, .. })
                    if code == MISSING_REQUIRED_CLIENT_CAPABILITY =>
                {
                    return Err(HttpMcpError::ElicitationRequired);
                }
                // The call cannot go on until the owner finishes a URL-mode
                // elicitation; once they have, it is sent again unchanged.
                Err(HttpMcpError::Rpc {
                    code,
                    message,
                    data,
                }) if code == URL_ELICITATION_REQUIRED => {
                    let exact_arguments = params.get("arguments").cloned().unwrap_or(Value::Null);
                    let Some(prompt) = parse_url_elicitation_required(
                        data.as_ref(),
                        &self.config.name,
                        name,
                        &exact_arguments,
                    ) else {
                        return Err(HttpMcpError::Rpc {
                            code,
                            message,
                            data,
                        });
                    };
                    self.check_elicitation_round(rounds)?;
                    self.ask_owner_to_open(prompt).await?;
                    rounds += 1;
                    continue;
                }
                Err(error) => return Err(error),
            };

            if is_elicitation_complete_error(&result)
                && let Some(failure) = parse_elicitation_failure(&result)
            {
                return Err(HttpMcpError::ElicitationRejected(
                    failure.reason.to_string(),
                ));
            }

            if is_input_required(&result) {
                self.check_elicitation_round(rounds)?;
                let exact_arguments = params.get("arguments").cloned().unwrap_or(Value::Null);
                let request = match parse_input_request(
                    &result,
                    &self.config.name,
                    name,
                    &exact_arguments,
                ) {
                    Ok(request) => request,
                    Err(_) if !self.config.enable_form_elicitation => {
                        return Err(HttpMcpError::ElicitationRequired);
                    }
                    Err(error) => {
                        let shape = input_required_shape(&result);
                        tracing::warn!(
                            server = %self.config.name,
                            tool = %name,
                            %error,
                            %shape,
                            "MCP input_required result has a request shape this client cannot handle"
                        );
                        return Err(HttpMcpError::UnsupportedInputRequest { shape });
                    }
                };
                let prompt = match request {
                    InputRequest::Form(_) if !self.config.enable_form_elicitation => {
                        return Err(HttpMcpError::ElicitationRequired);
                    }
                    InputRequest::Form(prompt) => prompt,
                    InputRequest::Url(prompt) => {
                        let request_state = prompt.request_state.clone().unwrap_or_default();
                        let request_key = prompt.request_key.clone().unwrap_or_default();
                        self.ask_owner_to_open(prompt).await?;
                        params = build_url_retry_params(&params, &request_state, &request_key)
                            .map_err(HttpMcpError::Protocol)?;
                        rounds += 1;
                        continue;
                    }
                };
                let handler = self
                    .config
                    .elicitation_handler
                    .clone()
                    .ok_or(HttpMcpError::ElicitationRequired)?;
                let request_state = prompt.request_state.clone();
                let decision = handler
                    .prompt(prompt)
                    .await
                    .map_err(HttpMcpError::ElicitationRejected)?;
                match decision {
                    ElicitationDecision::Accept { choice_id } => {
                        params = build_retry_params(
                            &params,
                            &request_state,
                            &ElicitationDecision::Accept { choice_id },
                        )
                        .map_err(HttpMcpError::Protocol)?;
                    }
                    ElicitationDecision::Decline => {
                        return Err(HttpMcpError::ElicitationRejected(
                            "owner declined the action".to_string(),
                        ));
                    }
                    ElicitationDecision::Cancel => {
                        return Err(HttpMcpError::ElicitationRejected(
                            "owner cancelled the action".to_string(),
                        ));
                    }
                }
                rounds += 1;
                continue;
            }

            let mut result = result;
            if let Some(spill) = &self.config.binary_spill {
                spill_base64_fields(spill, name, &mut result).map_err(|error| {
                    HttpMcpError::Protocol(format!("binary spill failed: {error}"))
                })?;
            }
            return Ok(result);
        }
    }

    fn check_elicitation_round(&self, rounds: u8) -> Result<(), HttpMcpError> {
        if rounds >= self.config.max_elicitation_rounds {
            return Err(HttpMcpError::Protocol(format!(
                "elicitation exceeded {} rounds",
                self.config.max_elicitation_rounds
            )));
        }
        Ok(())
    }

    /// Show the owner a URL-mode request through the elicitation handler.
    /// `Ok` once they say they finished there; a decline or cancel is
    /// [`HttpMcpError::ElicitationRejected`]. With no handler, or one that
    /// cannot reach the owner, the call ends with
    /// [`HttpMcpError::OwnerActionRequired`], which carries the message and
    /// the link.
    async fn ask_owner_to_open(&self, prompt: ElicitationUrlPrompt) -> Result<(), HttpMcpError> {
        let owner_action = || HttpMcpError::OwnerActionRequired {
            message: prompt.message.clone(),
            url: prompt.url.clone(),
        };
        let Some(handler) = self
            .config
            .elicitation_handler
            .clone()
            .filter(|_| self.config.enable_form_elicitation)
        else {
            return Err(owner_action());
        };
        match handler.prompt_url(prompt.clone()).await {
            Ok(ElicitationDecision::Accept { .. }) => Ok(()),
            Ok(ElicitationDecision::Decline) => Err(HttpMcpError::ElicitationRejected(
                "owner declined the action".to_string(),
            )),
            Ok(ElicitationDecision::Cancel) => Err(HttpMcpError::ElicitationRejected(
                "owner cancelled the action".to_string(),
            )),
            Err(error) => {
                tracing::warn!(
                    server = %self.config.name,
                    tool = %prompt.tool_name,
                    %error,
                    "Could not show the owner an MCP URL elicitation"
                );
                Err(owner_action())
            }
        }
    }

    /// Send an arbitrary JSON-RPC request.
    pub async fn request(&self, method: &str, params: Value) -> Result<Value, HttpMcpError> {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let body = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        self.post(Some(id), &body)
            .await?
            .ok_or_else(|| HttpMcpError::Protocol(format!("empty response to `{method}`")))
    }

    async fn notify(&self, method: &str, params: Value) -> Result<(), HttpMcpError> {
        let body = json!({ "jsonrpc": "2.0", "method": method, "params": params });
        self.post(None, &body).await.map(|_| ())
    }

    fn client_capabilities(&self) -> Value {
        if self.config.enable_form_elicitation {
            json!({ "elicitation": { "form": {}, "url": {} } })
        } else {
            json!({})
        }
    }

    fn meta(&self) -> Value {
        // Capabilities are always sent, `{}` when there are none: a stateless
        // server refuses a request whose `_meta` lacks them.
        json!({
            META_PROTOCOL_VERSION: self.version(),
            META_CLIENT_INFO: {
                "name": self.config.client_name,
                "version": self.config.client_version,
            },
            META_CLIENT_CAPABILITIES: self.client_capabilities(),
        })
    }

    fn params_with_meta(&self, params: Value) -> Value {
        let mut object = match params {
            Value::Object(object) => object,
            _ => Map::new(),
        };
        object.insert("_meta".to_string(), self.meta());
        Value::Object(object)
    }

    /// Send `body`, pacing the server: a request waits out a short
    /// cooldown left by an earlier refusal (HTTP 429 or 503) and is refused
    /// without being sent during a long one, and a refused request is sent
    /// again after its wait, up to [`ThrottlePolicy::max_attempts`] times.
    /// A refused request ran nothing on the server, so sending it again is
    /// safe for any method.
    async fn post(&self, id: Option<u64>, body: &Value) -> Result<Option<Value>, HttpMcpError> {
        let policy = self.throttle.policy;
        let mut attempts = 0;
        loop {
            if let Some(left) = self.throttle.remaining(Instant::now()) {
                if left > policy.max_wait {
                    return Err(self.throttle.local_refusal(left));
                }
                tokio::time::sleep(left).await;
            }
            attempts += 1;
            match self.post_once(id, body).await {
                Err(HttpMcpError::Throttled {
                    status,
                    retry_after_secs,
                    detail,
                }) => {
                    let wait =
                        self.throttle
                            .refused(Instant::now(), status, retry_after_secs, &detail);
                    tracing::warn!(
                        server = %self.config.name,
                        status,
                        wait_secs = whole_secs(wait),
                        attempts,
                        "MCP server refused a request for now; backing off"
                    );
                    if attempts >= policy.max_attempts || wait > policy.max_wait {
                        return Err(HttpMcpError::Throttled {
                            status,
                            retry_after_secs: Some(whole_secs(wait)),
                            detail,
                        });
                    }
                }
                Err(error) => return Err(error),
                Ok(answer) => {
                    self.throttle.answered();
                    return Ok(answer);
                }
            }
        }
    }

    async fn post_once(
        &self,
        id: Option<u64>,
        body: &Value,
    ) -> Result<Option<Value>, HttpMcpError> {
        let mut request = self
            .client
            .post(&self.config.url)
            .header(CONTENT_TYPE, "application/json")
            .header(ACCEPT, "application/json, text/event-stream")
            .header(PROTOCOL_HEADER, self.version())
            .json(body);
        for (name, value) in routing_headers(body) {
            request = request.header(name, value);
        }
        if let Some(language) = &self.config.accept_language {
            request = request.header(ACCEPT_LANGUAGE, language);
        }
        if let Some(provider) = &self.config.bearer_provider {
            let token = provider.access_token().await.map_err(HttpMcpError::Auth)?;
            request = request.header(AUTHORIZATION, format!("Bearer {token}"));
        }

        let response = request.send().await.map_err(|error| {
            if error.is_timeout() {
                HttpMcpError::Timeout
            } else {
                HttpMcpError::Http(error.to_string())
            }
        })?;
        let status = response.status();
        let retry_after = retry_after_secs(response.headers());
        let content_type = response
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default()
            .to_string();
        let text = response
            .text()
            .await
            .map_err(|error| HttpMcpError::Http(error.to_string()))?;

        if status == reqwest::StatusCode::UNAUTHORIZED || status == reqwest::StatusCode::FORBIDDEN {
            return Err(HttpMcpError::Auth(format!(
                "HTTP {status}: {}",
                snippet(&text)
            )));
        }
        // The status code is the typed signal: the server refused the
        // request for now, whatever its body says.
        if status == reqwest::StatusCode::TOO_MANY_REQUESTS
            || status == reqwest::StatusCode::SERVICE_UNAVAILABLE
        {
            return Err(HttpMcpError::Throttled {
                status: status.as_u16(),
                retry_after_secs: retry_after,
                detail: snippet(&text),
            });
        }
        if !status.is_success() {
            if let Ok(value) = serde_json::from_str::<Value>(&text)
                && value.get("error").is_some()
            {
                interpret(value)?;
            }
            return Err(HttpMcpError::Http(format!(
                "HTTP {status}: {}",
                snippet(&text)
            )));
        }
        if text.trim().is_empty() {
            return Ok(None);
        }
        if content_type.contains("text/event-stream") {
            let Some(id) = id else {
                return Ok(None);
            };
            let message = parse_sse_for_id(&text, id)?;
            return interpret(message).map(Some);
        }
        let message: Value = serde_json::from_str(&text)
            .map_err(|error| HttpMcpError::Protocol(format!("invalid JSON response: {error}")))?;
        match id {
            Some(_) => interpret(message).map(Some),
            None => Ok(None),
        }
    }
}

/// The `Mcp-Method` and `Mcp-Name` headers for a JSON-RPC message: the
/// method, and for a call that targets one thing its name (a tool or prompt)
/// or URI (a resource), copied from the body they must match.
fn routing_headers(body: &Value) -> Vec<(&'static str, String)> {
    let Some(method) = body.get("method").and_then(Value::as_str) else {
        return Vec::new();
    };
    let mut headers = vec![(METHOD_HEADER, method.to_string())];
    let target = match method {
        "tools/call" | "prompts/get" => "name",
        "resources/read" => "uri",
        _ => return headers,
    };
    if let Some(name) = body
        .get("params")
        .and_then(|params| params.get(target))
        .and_then(Value::as_str)
    {
        headers.push((NAME_HEADER, name.to_string()));
    }
    headers
}

fn falls_back_to_initialize(error: &HttpMcpError) -> bool {
    matches!(
        error,
        HttpMcpError::Rpc { .. } | HttpMcpError::Protocol(_) | HttpMcpError::Http(_)
    )
}

fn interpret(message: Value) -> Result<Value, HttpMcpError> {
    if let Some(error) = message.get("error") {
        return Err(HttpMcpError::Rpc {
            code: error.get("code").and_then(Value::as_i64).unwrap_or(0),
            message: error
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            data: error.get("data").cloned(),
        });
    }
    if let Some(result) = message.get("result") {
        return Ok(result.clone());
    }
    Ok(message)
}

fn parse_sse_for_id(text: &str, id: u64) -> Result<Value, HttpMcpError> {
    let mut data = Vec::new();
    let mut events = Vec::new();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("data:") {
            data.push(rest.strip_prefix(' ').unwrap_or(rest).to_string());
        } else if line.trim().is_empty() && !data.is_empty() {
            events.push(data.join("\n"));
            data.clear();
        }
    }
    if !data.is_empty() {
        events.push(data.join("\n"));
    }

    let mut last = None;
    for event in events {
        if event.trim() == "[DONE]" {
            continue;
        }
        let Ok(value) = serde_json::from_str::<Value>(&event) else {
            continue;
        };
        if response_id_matches(&value, id) {
            return Ok(value);
        }
        if value.get("result").is_some() || value.get("error").is_some() {
            last = Some(value);
        }
    }
    last.ok_or_else(|| HttpMcpError::Protocol("SSE stream had no JSON-RPC response".to_string()))
}

fn response_id_matches(value: &Value, id: u64) -> bool {
    match value.get("id") {
        Some(Value::Number(number)) => number.as_u64() == Some(id),
        Some(Value::String(text)) => text.parse::<u64>().ok() == Some(id),
        _ => false,
    }
}

fn snippet(text: &str) -> String {
    const LIMIT: usize = 512;
    let trimmed = text.trim();
    if trimmed.len() <= LIMIT {
        trimmed.to_string()
    } else {
        format!("{}...", &trimmed[..LIMIT])
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicUsize;

    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    use super::*;
    use crate::binary_spill::BinarySpillConfig;
    use crate::elicitation::{ElicitationFormPrompt, ElicitationHandler};

    #[derive(Clone)]
    struct FakeRequest {
        body: Value,
        headers: HashMap<String, String>,
    }

    struct FakeResponse {
        status: u16,
        content_type: &'static str,
        body: String,
    }

    type Seen = Arc<Mutex<Vec<FakeRequest>>>;

    async fn spawn_fake<F>(handler: F) -> (String, Seen)
    where
        F: Fn(FakeRequest) -> FakeResponse + Send + Sync + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let url = format!("http://{addr}/mcp/v1");
        let seen: Seen = Arc::new(Mutex::new(Vec::new()));
        let handler = Arc::new(handler);
        let seen_task = seen.clone();
        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let handler = handler.clone();
                let seen = seen_task.clone();
                tokio::spawn(async move {
                    let Some((headers, body)) = read_http(&mut socket).await else {
                        return;
                    };
                    let value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                    seen.lock().unwrap().push(FakeRequest {
                        body: value.clone(),
                        headers: headers.clone(),
                    });
                    let response = handler(FakeRequest {
                        body: value,
                        headers,
                    });
                    let payload = response.body;
                    let head = format!(
                        "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        response.status,
                        response.content_type,
                        payload.len()
                    );
                    let _ = socket.write_all(head.as_bytes()).await;
                    let _ = socket.write_all(payload.as_bytes()).await;
                    let _ = socket.flush().await;
                });
            }
        });
        (url, seen)
    }

    async fn read_http(
        socket: &mut tokio::net::TcpStream,
    ) -> Option<(HashMap<String, String>, Vec<u8>)> {
        let mut buffer = Vec::new();
        let mut chunk = [0u8; 4096];
        loop {
            let read = socket.read(&mut chunk).await.ok()?;
            if read == 0 {
                return None;
            }
            buffer.extend_from_slice(&chunk[..read]);
            if let Some(position) = find(&buffer, b"\r\n\r\n") {
                let head = String::from_utf8_lossy(&buffer[..position]);
                let mut headers = HashMap::new();
                for line in head.lines().skip(1) {
                    if let Some((key, value)) = line.split_once(':') {
                        headers.insert(key.trim().to_ascii_lowercase(), value.trim().to_string());
                    }
                }
                let length = headers
                    .get("content-length")
                    .and_then(|value| value.parse::<usize>().ok())
                    .unwrap_or(0);
                let start = position + 4;
                while buffer.len() < start + length {
                    let read = socket.read(&mut chunk).await.ok()?;
                    if read == 0 {
                        break;
                    }
                    buffer.extend_from_slice(&chunk[..read]);
                }
                let end = (start + length).min(buffer.len());
                return Some((headers, buffer[start..end].to_vec()));
            }
        }
    }

    fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
        haystack
            .windows(needle.len())
            .position(|window| window == needle)
    }

    fn id_of(body: &Value) -> Value {
        body.get("id").cloned().unwrap_or(Value::Null)
    }

    fn json_response(body: &Value, result: Value) -> FakeResponse {
        FakeResponse {
            status: 200,
            content_type: "application/json",
            body: json!({ "jsonrpc": "2.0", "id": id_of(body), "result": result }).to_string(),
        }
    }

    fn error_response(body: &Value, code: i64, message: &str) -> FakeResponse {
        FakeResponse {
            status: 200,
            content_type: "application/json",
            body: json!({
                "jsonrpc": "2.0",
                "id": id_of(body),
                "error": { "code": code, "message": message },
            })
            .to_string(),
        }
    }

    #[tokio::test]
    async fn list_tools_accepts_plain_json() {
        let (url, _seen) = spawn_fake(|request| {
            json_response(
                &request.body,
                json!({ "tools": [{ "name": "get_file_metadata" }] }),
            )
        })
        .await;
        let client = HttpMcpClient::new(HttpMcpConfig::new("drive", &url)).unwrap();
        let tools = client.list_tools().await.expect("lists");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0]["name"], "get_file_metadata");
    }

    #[tokio::test]
    async fn list_tools_accepts_sse() {
        let (url, _seen) = spawn_fake(|request| {
            let message = json!({
                "jsonrpc": "2.0",
                "id": id_of(&request.body),
                "result": { "tools": [{ "name": "search_files" }] },
            });
            FakeResponse {
                status: 200,
                content_type: "text/event-stream",
                body: format!("event: message\ndata: {message}\n\n"),
            }
        })
        .await;
        let client = HttpMcpClient::new(HttpMcpConfig::new("drive", &url)).unwrap();
        let tools = client.list_tools().await.expect("lists");
        assert_eq!(tools[0]["name"], "search_files");
    }

    #[tokio::test]
    async fn list_tools_paginates() {
        let (url, seen) = spawn_fake(|request| {
            let has_cursor = request.body["params"]["cursor"].as_str().is_some();
            if has_cursor {
                json_response(&request.body, json!({ "tools": [{ "name": "second" }] }))
            } else {
                json_response(
                    &request.body,
                    json!({ "tools": [{ "name": "first" }], "nextCursor": "page-2" }),
                )
            }
        })
        .await;
        let client = HttpMcpClient::new(HttpMcpConfig::new("drive", &url)).unwrap();
        let tools = client.list_tools().await.expect("lists");
        assert_eq!(tools.len(), 2);
        assert_eq!(seen.lock().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn sends_required_headers_and_fresh_bearer() {
        struct Token;
        #[async_trait]
        impl BearerTokenProvider for Token {
            async fn access_token(&self) -> Result<String, String> {
                Ok("synthetic-token".to_string())
            }
        }

        let (url, seen) =
            spawn_fake(|request| json_response(&request.body, json!({ "tools": [] }))).await;
        let config = HttpMcpConfig::new("gmail", &url)
            .with_accept_language("en-US")
            .with_bearer_provider(Arc::new(Token));
        let client = HttpMcpClient::new(config).unwrap();
        client.list_tools().await.expect("lists");

        let seen = seen.lock().unwrap();
        let request = &seen[0];
        assert_eq!(
            request.headers.get("content-type").map(String::as_str),
            Some("application/json")
        );
        assert_eq!(
            request.headers.get("accept").map(String::as_str),
            Some("application/json, text/event-stream")
        );
        assert_eq!(
            request
                .headers
                .get("mcp-protocol-version")
                .map(String::as_str),
            Some(STATELESS_PROTOCOL_VERSION)
        );
        assert_eq!(
            request.headers.get("accept-language").map(String::as_str),
            Some("en-US")
        );
        assert_eq!(
            request.headers.get("authorization").map(String::as_str),
            Some("Bearer synthetic-token")
        );
    }

    #[tokio::test]
    async fn attaches_client_meta_and_capabilities() {
        let (url, seen) =
            spawn_fake(|request| json_response(&request.body, json!({ "tools": [] }))).await;
        let config = HttpMcpConfig::new("gmail", &url)
            .with_form_elicitation(true)
            .with_client_info("aidaemon-test", "9.9.9");
        let client = HttpMcpClient::new(config).unwrap();
        client.list_tools().await.expect("lists");

        let seen = seen.lock().unwrap();
        let meta = &seen[0].body["params"]["_meta"];
        assert_eq!(meta[META_PROTOCOL_VERSION], STATELESS_PROTOCOL_VERSION);
        assert_eq!(meta[META_CLIENT_INFO]["name"], "aidaemon-test");
        assert_eq!(meta[META_CLIENT_INFO]["version"], "9.9.9");
        assert_eq!(
            meta[META_CLIENT_CAPABILITIES]["elicitation"]["form"],
            json!({})
        );
    }

    #[tokio::test]
    async fn sends_empty_capabilities_when_elicitation_is_disabled() {
        let (url, seen) =
            spawn_fake(|request| json_response(&request.body, json!({ "tools": [] }))).await;
        let client = HttpMcpClient::new(HttpMcpConfig::new("gmail", &url)).unwrap();
        client.list_tools().await.expect("lists");
        let seen = seen.lock().unwrap();
        // A stateless server refuses `_meta` without capabilities; none is `{}`.
        assert_eq!(
            seen[0].body["params"]["_meta"][META_CLIENT_CAPABILITIES],
            json!({})
        );
    }

    struct FixedDecision(ElicitationDecision);

    #[async_trait]
    impl ElicitationHandler for FixedDecision {
        async fn prompt(&self, _req: ElicitationFormPrompt) -> Result<ElicitationDecision, String> {
            Ok(self.0.clone())
        }
    }

    fn input_required() -> Value {
        json!({
            "resultType": "input_required",
            "inputRequests": {
                "approval_choice": {
                    "method": "elicitation/create",
                    "params": {
                        "mode": "form",
                        "message": "Allow Gmail to send this message?",
                        "requestedSchema": {
                            "type": "object",
                            "properties": {
                                "approval_choice": {
                                    "type": "string",
                                    "title": "Approve send",
                                    "enum": ["approve", "decline"],
                                    "enumNames": ["Approve", "Decline"]
                                }
                            }
                        }
                    }
                }
            },
            "requestState": "server-state-42"
        })
    }

    #[tokio::test]
    async fn runs_elicitation_and_retries_with_identical_arguments() {
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_task = calls.clone();
        let (url, seen) = spawn_fake(move |request| {
            let index = calls_task.fetch_add(1, Ordering::SeqCst);
            if index == 0 {
                json_response(&request.body, input_required())
            } else {
                json_response(
                    &request.body,
                    json!({ "resultType": "complete", "content": [{ "type": "text", "text": "sent" }] }),
                )
            }
        })
        .await;

        let config = HttpMcpConfig::new("gmail", &url)
            .with_form_elicitation(true)
            .with_elicitation_handler(Arc::new(FixedDecision(ElicitationDecision::Accept {
                choice_id: "approve".to_string(),
            })));
        let client = HttpMcpClient::new(config).unwrap();
        let result = client
            .call_tool(
                "send_message",
                json!({ "to": "synthetic-user-1@example.com" }),
            )
            .await
            .expect("completes");
        assert_eq!(result["resultType"], "complete");

        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 2);
        let first = &seen[0].body["params"];
        let second = &seen[1].body["params"];
        assert_eq!(first["name"], second["name"]);
        assert_eq!(first["arguments"], second["arguments"]);
        assert_eq!(second["requestState"], "server-state-42");
        assert_eq!(
            second["inputResponses"]["approval_choice"]["action"],
            "accept"
        );
        assert_eq!(
            second["inputResponses"]["approval_choice"]["content"]["approval_choice"],
            "approve"
        );
        assert!(second.get("_meta").is_some());
        assert!(second["_meta"].get("requestState").is_none());
    }

    #[tokio::test]
    async fn decline_is_rejected() {
        let (url, _seen) =
            spawn_fake(|request| json_response(&request.body, input_required())).await;
        let config = HttpMcpConfig::new("gmail", &url)
            .with_form_elicitation(true)
            .with_elicitation_handler(Arc::new(FixedDecision(ElicitationDecision::Decline)));
        let client = HttpMcpClient::new(config).unwrap();
        let error = client
            .call_tool("send_message", json!({}))
            .await
            .unwrap_err();
        assert!(matches!(error, HttpMcpError::ElicitationRejected(_)));
    }

    #[tokio::test]
    async fn cancel_is_rejected() {
        let (url, _seen) =
            spawn_fake(|request| json_response(&request.body, input_required())).await;
        let config = HttpMcpConfig::new("gmail", &url)
            .with_form_elicitation(true)
            .with_elicitation_handler(Arc::new(FixedDecision(ElicitationDecision::Cancel)));
        let client = HttpMcpClient::new(config).unwrap();
        let error = client
            .call_tool("send_message", json!({}))
            .await
            .unwrap_err();
        assert!(matches!(error, HttpMcpError::ElicitationRejected(_)));
    }

    #[tokio::test]
    async fn missing_capability_error_maps_to_elicitation_required() {
        let (url, _seen) = spawn_fake(|request| {
            error_response(
                &request.body,
                MISSING_REQUIRED_CLIENT_CAPABILITY,
                "capability",
            )
        })
        .await;
        let client = HttpMcpClient::new(HttpMcpConfig::new("gmail", &url)).unwrap();
        let error = client
            .call_tool("send_message", json!({}))
            .await
            .unwrap_err();
        assert!(matches!(error, HttpMcpError::ElicitationRequired));
    }

    #[tokio::test]
    async fn completion_error_maps_to_rejected() {
        let (url, _seen) = spawn_fake(|request| {
            json_response(
                &request.body,
                json!({
                    "resultType": "complete",
                    "isError": true,
                    "result": {
                        "_meta": {
                            "google.com/error": {
                                "details": [{ "reason": "AdminPolicyBlock" }]
                            }
                        }
                    }
                }),
            )
        })
        .await;
        let client = HttpMcpClient::new(HttpMcpConfig::new("drive", &url)).unwrap();
        let error = client
            .call_tool("delete_file", json!({}))
            .await
            .unwrap_err();
        assert!(matches!(error, HttpMcpError::ElicitationRejected(_)));
    }

    #[tokio::test]
    async fn raises_authentication_errors() {
        let (url, _seen) = spawn_fake(|_request| FakeResponse {
            status: 401,
            content_type: "application/json",
            body: "{\"error\":\"unauthorized\"}".to_string(),
        })
        .await;
        let client = HttpMcpClient::new(HttpMcpConfig::new("gmail", &url)).unwrap();
        let error = client.list_tools().await.unwrap_err();
        assert!(matches!(error, HttpMcpError::Auth(_)));
    }

    #[tokio::test]
    async fn spills_base64_downloads_to_disk() {
        let dir = tempfile::tempdir().unwrap();
        let payload = b"synthetic drive download payload";
        let encoded = {
            use base64::Engine;
            base64::engine::general_purpose::STANDARD.encode(payload)
        };
        let uri = format!("data:application/pdf;base64,{encoded}");
        let (url, _seen) = spawn_fake(move |request| {
            json_response(
                &request.body,
                json!({
                    "resultType": "complete",
                    "content": [{ "type": "text", "text": uri }]
                }),
            )
        })
        .await;
        let spill = BinarySpillConfig::new(dir.path())
            .with_min_base64_chars(8)
            .with_target_tools(["download_file_content"]);
        let client =
            HttpMcpClient::new(HttpMcpConfig::new("drive", &url).with_binary_spill(spill)).unwrap();
        let result = client
            .call_tool("download_file_content", json!({ "fileId": "synthetic" }))
            .await
            .expect("completes");
        let text = result["content"][0]["text"].as_str().expect("text");
        let summary: Value = serde_json::from_str(text).expect("summary");
        assert_eq!(summary["spilled_from_base64"], true);
        let saved = std::fs::read(summary["saved_path"].as_str().unwrap()).unwrap();
        assert_eq!(saved, payload);
    }

    #[tokio::test]
    async fn enforces_the_spill_size_limit() {
        let dir = tempfile::tempdir().unwrap();
        let payload = vec![b'x'; 256];
        let encoded = {
            use base64::Engine;
            base64::engine::general_purpose::STANDARD.encode(&payload)
        };
        let uri = format!("data:application/octet-stream;base64,{encoded}");
        let (url, _seen) = spawn_fake(move |request| {
            json_response(
                &request.body,
                json!({
                    "resultType": "complete",
                    "content": [{ "type": "text", "text": uri }]
                }),
            )
        })
        .await;
        let spill = BinarySpillConfig::new(dir.path())
            .with_min_base64_chars(8)
            .with_max_bytes(64);
        let client =
            HttpMcpClient::new(HttpMcpConfig::new("drive", &url).with_binary_spill(spill)).unwrap();
        let error = client
            .call_tool("download_file_content", json!({}))
            .await
            .unwrap_err();
        assert!(matches!(error, HttpMcpError::Protocol(_)));
    }

    #[tokio::test]
    async fn discover_falls_back_to_initialize() {
        let (url, seen) =
            spawn_fake(
                |request| match request.body["method"].as_str().unwrap_or_default() {
                    "server/discover" => error_response(&request.body, -32601, "method not found"),
                    "initialize" => json_response(
                        &request.body,
                        json!({
                            "protocolVersion": STATELESS_PROTOCOL_VERSION,
                            "serverInfo": { "name": "synthetic-server", "version": "1.0.0" },
                            "capabilities": { "tools": {} }
                        }),
                    ),
                    _ => FakeResponse {
                        status: 202,
                        content_type: "application/json",
                        body: String::new(),
                    },
                },
            )
            .await;
        let client = HttpMcpClient::new(HttpMcpConfig::new("generic", &url)).unwrap();
        let discovery = client.discover().await.expect("discovers");
        assert_eq!(discovery.server_info["name"], "synthetic-server");
        assert_eq!(discovery.protocol_version, STATELESS_PROTOCOL_VERSION);
        let methods: Vec<String> = seen
            .lock()
            .unwrap()
            .iter()
            .map(|request| {
                request.body["method"]
                    .as_str()
                    .unwrap_or_default()
                    .to_string()
            })
            .filter(|method| !method.starts_with("notifications/"))
            .collect();
        assert_eq!(methods, vec!["server/discover", "initialize"]);
    }

    #[tokio::test]
    async fn discover_uses_server_discover_when_available() {
        let (url, _seen) = spawn_fake(|request| {
            json_response(
                &request.body,
                json!({
                    "protocolVersion": STATELESS_PROTOCOL_VERSION,
                    "serverInfo": { "name": "gmail", "version": "1.0.0" },
                    "capabilities": { "tools": {} }
                }),
            )
        })
        .await;
        let client = HttpMcpClient::new(HttpMcpConfig::new("gmail", &url)).unwrap();
        let discovery = client.discover().await.expect("discovers");
        assert_eq!(discovery.server_info["name"], "gmail");
    }

    #[tokio::test]
    async fn missing_elicitation_handler_requires_elicitation() {
        let (url, _seen) =
            spawn_fake(|request| json_response(&request.body, input_required())).await;
        let config = HttpMcpConfig::new("gmail", &url).with_form_elicitation(true);
        let client = HttpMcpClient::new(config).unwrap();
        let error = client
            .call_tool("send_message", json!({}))
            .await
            .unwrap_err();
        assert!(matches!(error, HttpMcpError::ElicitationRequired));
    }

    /// A server that, like Google's Workspace servers, speaks both protocol
    /// versions and checks the stateless version's headers and `_meta`.
    fn strict_stateless_server(request: FakeRequest) -> FakeResponse {
        let body = &request.body;
        let method = body["method"].as_str().unwrap_or_default();
        let header = |name: &str| request.headers.get(name).cloned();
        let bad = |message: &str| FakeResponse {
            status: 400,
            content_type: "application/json",
            body: json!({
                "jsonrpc": "2.0",
                "id": id_of(body),
                "error": { "code": -32020, "message": message },
            })
            .to_string(),
        };
        let stateless =
            header("mcp-protocol-version").as_deref() == Some(STATELESS_PROTOCOL_VERSION);
        if method == "initialize" && stateless {
            return error_response(body, -32601, "Method not supported");
        }
        if !stateless {
            return error_response(body, -32601, "classic path not expected");
        }
        if header("mcp-method").as_deref() != Some(method) {
            return bad("Header missing");
        }
        let meta = &body["params"]["_meta"];
        if meta[META_PROTOCOL_VERSION].is_null() || meta[META_CLIENT_CAPABILITIES].is_null() {
            return bad("Missing or invalid _meta");
        }
        match method {
            "server/discover" => json_response(
                body,
                json!({
                    "_meta": { META_SERVER_INFO: { "name": "synthetic-mail", "version": "1" } },
                    "capabilities": { "tools": {} },
                    "supportedVersions": ["2025-06-18", STATELESS_PROTOCOL_VERSION],
                }),
            ),
            "tools/list" => json_response(body, json!({ "tools": [{ "name": "list_labels" }] })),
            "tools/call" => {
                if header("mcp-name").as_deref() != body["params"]["name"].as_str() {
                    return bad("Header mismatch");
                }
                json_response(
                    body,
                    json!({ "resultType": "complete", "content": [{ "type": "text", "text": "ok" }] }),
                )
            }
            _ => error_response(body, -32601, "Method not supported"),
        }
    }

    #[tokio::test]
    async fn a_strict_stateless_server_is_discovered_listed_and_called() {
        let (url, seen) = spawn_fake(strict_stateless_server).await;
        let client = HttpMcpClient::new(HttpMcpConfig::new("gmail", &url)).unwrap();
        let discovery = client.discover().await.expect("discovers");
        assert_eq!(discovery.protocol_version, STATELESS_PROTOCOL_VERSION);
        assert_eq!(discovery.server_info["name"], "synthetic-mail");
        assert_eq!(client.list_tools().await.expect("lists").len(), 1);
        let result = client
            .call_tool("list_labels", json!({}))
            .await
            .expect("calls");
        assert_eq!(result["content"][0]["text"], "ok");
        let methods: Vec<String> = seen
            .lock()
            .unwrap()
            .iter()
            .map(|request| {
                request.body["method"]
                    .as_str()
                    .unwrap_or_default()
                    .to_string()
            })
            .collect();
        assert_eq!(methods, vec!["server/discover", "tools/list", "tools/call"]);
    }

    #[tokio::test]
    async fn the_initialize_fallback_asks_in_the_classic_version() {
        let (url, seen) =
            spawn_fake(
                |request| match request.body["method"].as_str().unwrap_or_default() {
                    "server/discover" => {
                        error_response(&request.body, -32601, "Method not supported")
                    }
                    "initialize" => {
                        if request
                            .headers
                            .get("mcp-protocol-version")
                            .map(String::as_str)
                            == Some(STATELESS_PROTOCOL_VERSION)
                        {
                            return error_response(&request.body, -32601, "Method not supported");
                        }
                        let asked = request.body["params"]["protocolVersion"].clone();
                        json_response(
                            &request.body,
                            json!({
                                "protocolVersion": asked,
                                "serverInfo": { "name": "synthetic-people", "version": "1" },
                                "capabilities": { "tools": {} }
                            }),
                        )
                    }
                    "tools/list" => json_response(&request.body, json!({ "tools": [] })),
                    _ => FakeResponse {
                        status: 202,
                        content_type: "application/json",
                        body: String::new(),
                    },
                },
            )
            .await;
        let client = HttpMcpClient::new(HttpMcpConfig::new("people", &url)).unwrap();
        let discovery = client.discover().await.expect("falls back");
        assert_eq!(discovery.protocol_version, crate::client::PROTOCOL_VERSION);
        assert_eq!(client.protocol_version(), crate::client::PROTOCOL_VERSION);
        client.list_tools().await.expect("lists");
        let last = seen.lock().unwrap().last().cloned().expect("a request");
        assert_eq!(
            last.headers.get("mcp-protocol-version").map(String::as_str),
            Some(crate::client::PROTOCOL_VERSION)
        );
    }

    /// Records each URL card it is shown and answers with a fixed choice.
    struct UrlCards {
        answer: &'static str,
        seen: Arc<Mutex<Vec<ElicitationFormPrompt>>>,
    }

    #[async_trait]
    impl ElicitationHandler for UrlCards {
        async fn prompt(&self, req: ElicitationFormPrompt) -> Result<ElicitationDecision, String> {
            self.seen.lock().unwrap().push(req);
            Ok(ElicitationDecision::Accept {
                choice_id: self.answer.to_string(),
            })
        }
    }

    fn url_input_required() -> Value {
        json!({
            "resultType": "input_required",
            "inputRequests": {
                "confirm_link": {
                    "method": "elicitation/create",
                    "params": {
                        "mode": "url",
                        "message": "Confirm in your account.",
                        "url": "https://accounts.example.com/confirm?s=synthetic",
                        "elicitationId": "elic-synthetic"
                    }
                }
            },
            "requestState": "state-url-1"
        })
    }

    fn done_after_url_retry(request: FakeRequest) -> FakeResponse {
        if request.body["params"].get("inputResponses").is_some() {
            json_response(
                &request.body,
                json!({ "resultType": "complete", "content": [{"type": "text", "text": "moved"}] }),
            )
        } else {
            json_response(&request.body, url_input_required())
        }
    }

    /// A URL-mode request reaches the owner as a card with the message and
    /// the full link; once they choose Done the call is retried with an
    /// accept under the request's key and the original arguments.
    #[tokio::test]
    async fn url_mode_elicitation_asks_the_owner_and_retries_on_done() {
        let (url, seen) = spawn_fake(done_after_url_retry).await;
        let cards = Arc::new(Mutex::new(Vec::new()));
        let config = HttpMcpConfig::new("gmail", &url)
            .with_form_elicitation(true)
            .with_elicitation_handler(Arc::new(UrlCards {
                answer: crate::elicitation::URL_DONE,
                seen: cards.clone(),
            }));
        let client = HttpMcpClient::new(config).unwrap();
        let result = client
            .call_tool("trash_thread", json!({"thread_id": "synthetic-thread"}))
            .await
            .expect("completes after the owner is done");
        assert_eq!(result["content"][0]["text"], "moved");

        let cards = cards.lock().unwrap();
        assert_eq!(cards.len(), 1);
        assert!(
            cards[0]
                .message
                .contains("https://accounts.example.com/confirm?s=synthetic")
        );
        let requests = seen.lock().unwrap();
        assert_eq!(requests.len(), 2);
        let retry = &requests[1].body["params"];
        assert_eq!(retry["arguments"], json!({"thread_id": "synthetic-thread"}));
        assert_eq!(retry["requestState"], "state-url-1");
        assert_eq!(
            retry["inputResponses"],
            json!({"confirm_link": {"action": "accept"}})
        );
        let advertised = &requests[0].body["params"]["_meta"][META_CLIENT_CAPABILITIES];
        assert!(advertised["elicitation"]["url"].is_object());
    }

    #[tokio::test]
    async fn url_mode_cancel_ends_the_call_without_a_retry() {
        let (url, seen) = spawn_fake(done_after_url_retry).await;
        let config = HttpMcpConfig::new("gmail", &url)
            .with_form_elicitation(true)
            .with_elicitation_handler(Arc::new(UrlCards {
                answer: crate::elicitation::URL_CANCEL,
                seen: Arc::new(Mutex::new(Vec::new())),
            }));
        let client = HttpMcpClient::new(config).unwrap();
        let error = client
            .call_tool("trash_thread", json!({}))
            .await
            .unwrap_err();
        assert!(
            matches!(error, HttpMcpError::ElicitationRejected(_)),
            "{error}"
        );
        assert_eq!(seen.lock().unwrap().len(), 1);
    }

    /// With nobody to ask, a URL-mode request ends the call with the
    /// message and the link, typed, instead of a protocol error.
    #[tokio::test]
    async fn url_mode_without_a_handler_names_the_owner_action() {
        let (url, _seen) = spawn_fake(done_after_url_retry).await;
        let client = HttpMcpClient::new(HttpMcpConfig::new("gmail", &url)).unwrap();
        let error = client
            .call_tool("trash_thread", json!({}))
            .await
            .unwrap_err();
        match &error {
            HttpMcpError::OwnerActionRequired { message, url } => {
                assert_eq!(message, "Confirm in your account.");
                assert_eq!(url, "https://accounts.example.com/confirm?s=synthetic");
            }
            other => panic!("unexpected {other:?}"),
        }
        assert!(error.to_string().contains("returns the same request"));
    }

    /// A `URLElicitationRequired` error is shown to the owner and the call
    /// sent again unchanged once they are done.
    #[tokio::test]
    async fn url_elicitation_required_error_retries_unchanged_after_done() {
        let calls = Arc::new(AtomicUsize::new(0));
        let counter = calls.clone();
        let (url, seen) = spawn_fake(move |request| {
            if counter.fetch_add(1, Ordering::SeqCst) == 0 {
                FakeResponse {
                    status: 200,
                    content_type: "application/json",
                    body: json!({
                        "jsonrpc": "2.0",
                        "id": id_of(&request.body),
                        "error": {
                            "code": URL_ELICITATION_REQUIRED,
                            "message": "authorization required",
                            "data": { "elicitations": [{
                                "mode": "url",
                                "elicitationId": "e-1",
                                "url": "https://auth.example.com/connect",
                                "message": "Connect your account."
                            }]}
                        }
                    })
                    .to_string(),
                }
            } else {
                json_response(&request.body, json!({ "content": [] }))
            }
        })
        .await;
        let config = HttpMcpConfig::new("drive", &url)
            .with_form_elicitation(true)
            .with_elicitation_handler(Arc::new(UrlCards {
                answer: crate::elicitation::URL_DONE,
                seen: Arc::new(Mutex::new(Vec::new())),
            }));
        let client = HttpMcpClient::new(config).unwrap();
        client
            .call_tool("list_files", json!({"q": "x"}))
            .await
            .expect("retried");
        let requests = seen.lock().unwrap();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[1].body["params"]["arguments"], json!({"q": "x"}));
        assert!(requests[1].body["params"].get("inputResponses").is_none());
    }

    /// An input request this client cannot show is a typed error naming the
    /// request's keys, with none of its values.
    #[tokio::test]
    async fn unknown_input_request_shape_is_typed_and_redacted() {
        let (url, _seen) = spawn_fake(|request| {
            json_response(
                &request.body,
                json!({
                    "resultType": "input_required",
                    "inputRequests": {
                        "pick": {
                            "method": "sampling/createMessage",
                            "params": { "messages": [{"role": "user", "content": "secret-synthetic"}] }
                        }
                    },
                    "requestState": "opaque"
                }),
            )
        })
        .await;
        let config = HttpMcpConfig::new("gmail", &url)
            .with_form_elicitation(true)
            .with_elicitation_handler(Arc::new(FixedDecision(ElicitationDecision::Cancel)));
        let client = HttpMcpClient::new(config).unwrap();
        let error = client
            .call_tool("trash_thread", json!({}))
            .await
            .unwrap_err();
        let HttpMcpError::UnsupportedInputRequest { shape } = &error else {
            panic!("unexpected {error:?}");
        };
        assert!(shape.contains("method=sampling/createMessage"), "{shape}");
        assert!(!shape.contains("secret-synthetic"), "{shape}");
    }

    /// HTTP 429 and 503 are typed by their status, with the wait: the
    /// server's `Retry-After` in seconds, or the client's first backoff
    /// when it sent none.
    #[tokio::test]
    async fn throttled_responses_carry_status_and_retry_after() {
        for (status, retry_after, expected) in [(429u16, Some("30"), 30u64), (503, None, 2)] {
            let (url, _seen) = spawn_fake(move |_request| FakeResponse {
                status,
                // The fake writes this value after `Content-Type: `, so a
                // header line can ride along.
                content_type: match retry_after {
                    Some(_) => "application/json\r\nRetry-After: 30",
                    None => "application/json",
                },
                body: json!({"error": {"code": status, "message": "slow down"}}).to_string(),
            })
            .await;
            let client = HttpMcpClient::new(HttpMcpConfig::new("gmail", &url))
                .unwrap()
                .with_throttle_policy(ThrottlePolicy {
                    max_attempts: 1,
                    ..ThrottlePolicy::default()
                });
            let error = client
                .call_tool("trash_thread", json!({}))
                .await
                .unwrap_err();
            assert!(error.is_throttled(), "{error:?}");
            assert_eq!(error.http_status(), Some(status));
            assert_eq!(
                error.retry_after(),
                Some(std::time::Duration::from_secs(expected))
            );
            let text = error.to_string();
            assert!(
                text.contains(&format!("retry after {expected} s")),
                "{text}"
            );
            assert!(error.throttle_detail().unwrap().contains("slow down"));
        }
    }

    /// Without `Retry-After` the wait doubles with each refusal in a row,
    /// up to the cap; a server's own `Retry-After` is honored whatever its
    /// length; an answered request starts the backoff over.
    #[test]
    fn the_backoff_doubles_honors_retry_after_and_resets() {
        let throttle = Throttle::default();
        let now = Instant::now();
        let waits: Vec<u64> = (0..10)
            .map(|_| throttle.refused(now, 429, None, "").as_secs())
            .collect();
        assert_eq!(waits, [2, 4, 8, 16, 32, 64, 128, 256, 300, 300]);
        assert_eq!(
            throttle.refused(now, 429, Some(3600), "").as_secs(),
            3600,
            "the server's Retry-After is not capped"
        );
        assert_eq!(
            throttle.remaining(now).map(|left| left.as_secs()),
            Some(3600)
        );
        throttle.answered();
        assert_eq!(throttle.remaining(now), None);
        assert_eq!(throttle.refused(now, 429, None, "").as_secs(), 2);
    }

    /// A refused call is sent again after a short wait and its answer is
    /// returned.
    #[tokio::test]
    async fn a_refused_call_is_sent_again_after_its_wait() {
        let refusals = Arc::new(AtomicU64::new(0));
        let counter = refusals.clone();
        let (url, seen) = spawn_fake(move |request| {
            if counter.fetch_add(1, Ordering::SeqCst) == 0 {
                FakeResponse {
                    status: 429,
                    content_type: "application/json",
                    body: "{}".to_string(),
                }
            } else {
                json_response(
                    &request.body,
                    json!({"content": [{"type": "text", "text": "done"}]}),
                )
            }
        })
        .await;
        let client = HttpMcpClient::new(HttpMcpConfig::new("gmail", &url))
            .unwrap()
            .with_throttle_policy(ThrottlePolicy {
                base_backoff: Duration::from_millis(20),
                ..ThrottlePolicy::default()
            });
        let started = Instant::now();
        let result = client
            .call_tool("trash_thread", json!({}))
            .await
            .expect("answered on the second send");
        assert_eq!(result["content"][0]["text"], "done");
        assert_eq!(seen.lock().unwrap().len(), 2);
        assert!(started.elapsed() >= Duration::from_millis(20));
    }

    /// During a long cooldown no request reaches the server: every tool of
    /// the server (every clone of its client) is refused at once with the
    /// time left and the server's last reason.
    #[tokio::test]
    async fn a_long_cooldown_refuses_calls_without_sending_them() {
        let (url, seen) = spawn_fake(|_request| FakeResponse {
            status: 429,
            content_type: "application/json",
            body: "daily limit reached".to_string(),
        })
        .await;
        let client = HttpMcpClient::new(HttpMcpConfig::new("gmail", &url))
            .unwrap()
            .with_throttle_policy(ThrottlePolicy {
                base_backoff: Duration::from_secs(60),
                ..ThrottlePolicy::default()
            });
        let first = client
            .call_tool("trash_thread", json!({}))
            .await
            .unwrap_err();
        assert_eq!(first.retry_after(), Some(Duration::from_secs(60)));
        assert_eq!(seen.lock().unwrap().len(), 1);

        let other_tool = client.clone();
        for _ in 0..5 {
            let error = other_tool
                .call_tool("search_threads", json!({}))
                .await
                .unwrap_err();
            assert!(error.is_throttled(), "{error:?}");
            assert_eq!(error.http_status(), Some(429));
            assert!(error.retry_after().unwrap() <= Duration::from_secs(60));
            assert_eq!(error.throttle_detail(), Some("daily limit reached"));
        }
        assert_eq!(
            seen.lock().unwrap().len(),
            1,
            "nothing more reached the server"
        );
    }
}

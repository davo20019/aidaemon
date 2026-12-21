//! The gateway's routes: the WebSocket at `/client/v1/ws`, and the HTTP
//! mode for clients that cannot hold a socket (watches, scripts):
//! `POST /client/v1/commands` and the long-poll `GET /client/v1/events`.

// Handlers return a refusal as the response itself (`Result<_, Response>`).
#![allow(clippy::result_large_err)]

use std::sync::Arc;
use std::time::Duration;

use aidaemon_client_protocol::{
    Capability, ChallengeRequest, ClientFrame, ClientKind, Command, ErrorCode, Event, EventsPage,
    OfferRequest, PairingDecision, ProtocolError, ProtocolVersion, RedeemRequest, Scope,
    ServerFrame, SessionRequest,
};
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use tokio::sync::{broadcast, mpsc};
use tracing::{debug, info};

use crate::pairing::Principal;
use crate::{Caller, ClientGateway};

/// The largest frame or request body accepted.
pub(crate) const MAX_BODY: usize = 256 * 1024;
/// The largest command a signed-in client may send: an `upload_file`
/// carries its file as base64.
const MAX_COMMAND: usize = crate::files::MAX_UPLOAD_BYTES / 3 * 4 + 64 * 1024;
/// How long a socket may take to say hello.
const HELLO_WITHIN: Duration = Duration::from_secs(10);
/// A socket that says nothing for this long (clients ping every 25 s) is
/// closed; the client reconnects with `resume_from`.
const IDLE_LIMIT: Duration = Duration::from_secs(60);
/// Log rows read per page when replaying.
const REPLAY_PAGE: u32 = 500;
/// The longest a long-poll waits.
const MAX_WAIT: Duration = Duration::from_secs(25);

/// The gateway's routes.
pub fn router(gateway: Arc<ClientGateway>) -> Router {
    Router::new()
        .route("/client/v1/ws", get(websocket))
        .route(
            "/client/v1/commands",
            post(http_command).layer(axum::extract::DefaultBodyLimit::max(MAX_COMMAND)),
        )
        .route("/client/v1/files/{id}/{signature}/{name}", get(file))
        .route("/client/v1/events", get(http_events))
        .route("/client/v1/pairing/offers", post(create_offer))
        .route("/client/v1/pairing/offers/{offer_id}", get(offer_status))
        .route(
            "/client/v1/pairing/offers/{offer_id}/decision",
            post(decide_offer),
        )
        .route("/client/v1/enrollments/redeem", post(redeem))
        .route("/client/v1/enrollments/{offer_id}", get(enrollment))
        .route("/client/v1/sessions/challenge", post(challenge))
        .route("/client/v1/sessions", post(open_session))
        .route("/client/v1/bridge/pair", post(pair_bridge_device))
        .route("/client/v1/headset-pair/{nameplate}", get(headset_mail))
        .route("/client/v1/devices", get(devices))
        .route("/client/v1/devices/{device_id}/revoke", post(revoke_device))
        .route(
            "/client/v1/devices/{device_id}/scopes",
            post(set_device_scopes),
        )
        .route(
            "/client/v1/surfaces/{live_id}/ws",
            get(crate::surfaces::media_socket),
        )
        .route(
            "/client/v1/shells/{shell_id}/ws",
            get(crate::shells::shell_socket),
        )
        .route(
            "/client/v1/surfaces/provide/{surface_id}/ws",
            get(crate::surfaces::provider_socket),
        )
        // aidaemon_client_protocol::PAIRING_PAGE_PATH
        .route("/client/v1/pair", get(pair_page))
        .route("/client/v1/app", get(web_page))
        .route("/client/v1/app/", get(web_page))
        .route("/client/v1/next", get(app_root))
        .route("/client/v1/next/", get(app_index))
        .route("/client/v1/next/{*path}", get(app_file))
        .layer(axum::extract::DefaultBodyLimit::max(MAX_BODY))
        .with_state(gateway)
}

/// A message's file, at the link the gateway signed: pictures in place,
/// anything else as a download, never run as a page.
async fn file(
    State(gateway): State<Arc<ClientGateway>>,
    Path((id, signature, _name)): Path<(String, String, String)>,
) -> Response {
    let Some(record) = gateway
        .files
        .as_ref()
        .and_then(|files| files.signed(&id, &signature))
    else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let Ok(bytes) = tokio::fs::read(&record.path).await else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let inline = crate::files::FileStore::inline(&record.mime);
    let content_type = if inline {
        record.mime.clone()
    } else {
        "application/octet-stream".to_string()
    };
    let name: String = record
        .name
        .chars()
        .filter(|c| c.is_ascii_graphic() && *c != '"' && *c != '\\' || *c == ' ')
        .collect();
    let disposition = format!(
        "{}; filename=\"{}\"",
        if inline { "inline" } else { "attachment" },
        if name.is_empty() { "file" } else { &name }
    );
    let mut response = bytes.into_response();
    let headers = response.headers_mut();
    for (key, value) in [
        (axum::http::header::CONTENT_TYPE, content_type),
        (axum::http::header::CONTENT_DISPOSITION, disposition),
        (
            axum::http::header::CACHE_CONTROL,
            "private, max-age=31536000, immutable".to_string(),
        ),
        (
            axum::http::header::X_CONTENT_TYPE_OPTIONS,
            "nosniff".to_string(),
        ),
        (
            axum::http::header::CONTENT_SECURITY_POLICY,
            "default-src 'none'; sandbox".to_string(),
        ),
    ] {
        if let Ok(value) = axum::http::HeaderValue::from_str(&value) {
            headers.insert(key, value);
        }
    }
    response
}

/// Listen on the configured loopback address until the process ends. A
/// request a reverse proxy forwarded is served as [`exposed_router`]
/// serves it.
pub async fn serve(gateway: Arc<ClientGateway>) -> anyhow::Result<()> {
    let addr = gateway.config.bind_addr()?;
    let listener = tokio::net::TcpListener::bind(addr).await?;
    info!(%addr, "Client Gateway listening");
    // Nagle off: a terminal's keystrokes and echoes are a few bytes each,
    // and must not wait for the previous segment's ACK.
    use axum::serve::ListenerExt;
    let listener = listener.tap_io(|tcp| {
        let _ = tcp.set_nodelay(true);
    });
    axum::serve(listener, local_router(gateway)).await?;
    Ok(())
}

/// The gateway's routes as its loopback listener serves them: the local
/// token works, except on a request a reverse proxy forwarded.
pub fn local_router(gateway: Arc<ClientGateway>) -> Router {
    router(gateway.clone())
        .layer(axum::middleware::from_fn_with_state(
            (gateway.clone(), false),
            exposed_guard,
        ))
        .layer(axum::middleware::from_fn_with_state(gateway, host_guard))
}

/// Whether the loopback listener serves a request naming `host` (the
/// `Host` header, a machine format): an IP address, `localhost` (or a name
/// under it), or the host of an origin devices are told to use (config
/// `public_url`, a live tunnel's). Any other name is a page whose own
/// domain was pointed at this computer (DNS rebinding): it would read
/// whatever answers without a token, from the owner's own browser.
fn host_served(host: &str, origins: &[String]) -> bool {
    let name = host_name(host);
    if name.is_empty() {
        return false;
    }
    if name.parse::<std::net::IpAddr>().is_ok()
        || name == "localhost"
        || name.ends_with(".localhost")
    {
        return true;
    }
    origins.iter().any(|origin| {
        let authority = origin
            .split_once("://")
            .map_or(origin.as_str(), |(_, rest)| rest)
            .split(['/', '?', '#'])
            .next()
            .unwrap_or_default();
        host_name(authority) == name
    })
}

/// A `Host` value's name: lowercase, without its port, brackets or
/// trailing dot.
fn host_name(host: &str) -> String {
    let host = host.trim();
    let name = match host.strip_prefix('[') {
        Some(rest) => rest.split(']').next().unwrap_or_default(),
        None => host.rsplit_once(':').map_or(host, |(name, port)| {
            if port.bytes().all(|b| b.is_ascii_digit()) {
                name
            } else {
                host
            }
        }),
    };
    name.trim_end_matches('.').to_ascii_lowercase()
}

async fn host_guard(
    State(gateway): State<Arc<ClientGateway>>,
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    // HTTP/1.1 requires a Host and every browser sends one; a client with
    // none is not a page.
    let Some(host) = request.headers().get(axum::http::header::HOST) else {
        return next.run(request).await;
    };
    let mut origins = gateway.endpoints.current();
    origins.push(gateway.config.public_url());
    if host.to_str().is_ok_and(|host| host_served(host, &origins)) {
        return next.run(request).await;
    }
    tracing::warn!(
        host = %String::from_utf8_lossy(host.as_bytes()),
        "Client Gateway refused a request for a host it is not published at; \
         a reverse proxy in front of it should set [client_gateway] public_url"
    );
    error_response(
        ErrorCode::Forbidden,
        "This gateway is not published at that host",
    )
}

/// Marks a request that came from off this computer (a tunnel, a reverse
/// proxy, a peer-to-peer transport): the owner's local token is refused on
/// it, in the header and in a socket's `hello` alike.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Exposed;

/// The gateway's routes as a tunnel serves them: the local token, which is
/// for this computer only, is refused; paired devices sign in as anywhere.
/// Tunnel adapters publish a listener serving this, never the loopback one.
pub fn exposed_router(gateway: Arc<ClientGateway>) -> Router {
    router(gateway.clone()).layer(axum::middleware::from_fn_with_state(
        (gateway, true),
        exposed_guard,
    ))
}

/// The routes a device paired over the bridge (an e-ink reader) reaches,
/// and nothing else: signing in with its key, commands and its message
/// files. No pairing offers, devices, sockets, shells, surfaces or pages
/// exist on this router, so none can be reached by any path spelling.
pub(crate) fn bridge_routes(gateway: Arc<ClientGateway>) -> Router {
    let routes = Router::new()
        .route(
            "/client/v1/commands",
            post(http_command).layer(axum::extract::DefaultBodyLimit::max(MAX_COMMAND)),
        )
        .route("/client/v1/files/{id}/{signature}/{name}", get(file))
        .route("/client/v1/sessions/challenge", post(challenge))
        .route("/client/v1/sessions", post(open_session))
        .layer(axum::extract::DefaultBodyLimit::max(MAX_BODY))
        .with_state(gateway.clone());
    // Exposed: never this computer, so the local token is refused.
    routes.layer(axum::middleware::from_fn_with_state(
        (gateway, true),
        exposed_guard,
    ))
}

/// Whether a reverse proxy forwarded the request. Machine format: standard
/// proxy headers, which a proxy adds and a client behind it cannot take
/// away; a client on this computer sends none.
fn forwarded(headers: &HeaderMap) -> bool {
    const PROXY_HEADERS: [&str; 6] = [
        "forwarded",
        "x-forwarded-for",
        "x-forwarded-host",
        "x-real-ip",
        "cf-connecting-ip",
        "tailscale-user-login",
    ];
    PROXY_HEADERS.iter().any(|name| headers.contains_key(*name))
}

async fn exposed_guard(
    State((gateway, always)): State<(Arc<ClientGateway>, bool)>,
    mut request: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let exposed =
        always || request.extensions().get::<Exposed>().is_some() || forwarded(request.headers());
    if !exposed {
        return next.run(request).await;
    }
    if principal(&gateway, bearer(request.headers())).is_some_and(|p| p.is_owner()) {
        return error_response(
            ErrorCode::Unauthorized,
            "The local token works on this computer only; sign in as a paired device",
        );
    }
    request.extensions_mut().insert(Exposed);
    next.run(request).await
}

pub(crate) fn bearer(headers: &HeaderMap) -> Option<&str> {
    headers
        .get(axum::http::header::AUTHORIZATION)?
        .to_str()
        .ok()?
        .strip_prefix("Bearer ")
        .map(str::trim)
}

fn principal(gateway: &ClientGateway, token: Option<&str>) -> Option<Principal> {
    gateway.principal(token?)
}

/// The caller with this token, or the response refusing it.
fn authenticate(gateway: &ClientGateway, headers: &HeaderMap) -> Result<Principal, Response> {
    principal(gateway, bearer(headers))
        .ok_or_else(|| error_response(ErrorCode::Unauthorized, "A valid client token is required"))
}

pub(crate) fn status_of(code: ErrorCode) -> StatusCode {
    match code {
        ErrorCode::Unauthorized => StatusCode::UNAUTHORIZED,
        ErrorCode::Forbidden => StatusCode::FORBIDDEN,
        ErrorCode::NotFound => StatusCode::NOT_FOUND,
        ErrorCode::Conflict => StatusCode::CONFLICT,
        ErrorCode::RateLimited => StatusCode::TOO_MANY_REQUESTS,
        ErrorCode::Invalid
        | ErrorCode::VersionUnsupported
        | ErrorCode::FolderMissing
        | ErrorCode::NoModel => StatusCode::BAD_REQUEST,
        ErrorCode::Internal | ErrorCode::Unknown => StatusCode::INTERNAL_SERVER_ERROR,
    }
}

pub(crate) fn error_response(code: ErrorCode, message: &str) -> Response {
    (
        status_of(code),
        Json(ServerFrame::Error {
            request_id: None,
            error: ProtocolError::new(code, message),
        }),
    )
        .into_response()
}

/// A frame as `caller` gets it: compact clients get no turn streaming and
/// approvals without their detail. `None`: not sent at all.
fn fit(frame: &ServerFrame, compact: bool) -> Option<ServerFrame> {
    if !compact {
        return Some(frame.clone());
    }
    use aidaemon_client_protocol::CommandResult;
    let mut frame = frame.clone();
    match &mut frame {
        ServerFrame::Event { event, .. } => match event {
            Event::TurnDelta { .. } | Event::TurnStatus { .. } => return None,
            Event::ApprovalRequested { approval } => {
                *approval = approval.clone().compact();
            }
            _ => {}
        },
        ServerFrame::Snapshot { state, .. }
        | ServerFrame::Ack {
            result: CommandResult::Snapshot { state, .. },
            ..
        } => {
            state.pending_approvals = std::mem::take(&mut state.pending_approvals)
                .into_iter()
                .map(|a| a.compact())
                .collect();
            // As its streamed text and status events, a compact client
            // goes without what running turns have got to.
            state.live_turns.clear();
        }
        _ => {}
    }
    Some(frame)
}

/// The caller an HTTP request names: `X-Aidaemon-Client` (its kind),
/// `X-Aidaemon-Device` and `X-Aidaemon-Capabilities` (comma-separated).
/// A watch is compact unless it says otherwise.
fn http_caller(headers: &HeaderMap, principal: Principal) -> Caller {
    let header = |name: &str| {
        headers
            .get(name)
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .map(str::to_string)
    };
    let kind = header("x-aidaemon-client")
        .and_then(|kind| serde_json::from_value(serde_json::Value::String(kind)).ok());
    let capabilities: Vec<Capability> = header("x-aidaemon-capabilities")
        .map(|list| {
            list.split(',')
                .filter_map(|c| {
                    serde_json::from_value(serde_json::Value::String(c.trim().to_string())).ok()
                })
                .collect()
        })
        .unwrap_or_default();
    caller_of(kind, header("x-aidaemon-device"), &capabilities, principal)
}

fn server_capabilities(gateway: &ClientGateway) -> Vec<Capability> {
    let mut offered = vec![Capability::Compact, Capability::ViewActions];
    if gateway.surface_desk().is_some() {
        offered.push(Capability::Surfaces);
    }
    if gateway.shell_desk().is_some() {
        offered.push(Capability::Shells);
        offered.push(Capability::Terminals);
    }
    if gateway.voice_on() {
        offered.push(Capability::Voice);
    }
    offered
}

fn caller_of(
    kind: Option<ClientKind>,
    device: Option<String>,
    capabilities: &[Capability],
    principal: Principal,
) -> Caller {
    Caller {
        compact: capabilities.contains(&Capability::Compact) || kind == Some(ClientKind::Watch),
        kind,
        device,
        principal,
        view_connection: None,
        terminals: capabilities.contains(&Capability::Terminals),
    }
}

pub(crate) fn refusal(error: ProtocolError) -> Response {
    (
        status_of(error.code),
        Json(ServerFrame::Error {
            request_id: None,
            error,
        }),
    )
        .into_response()
}

pub(crate) fn reply<T: serde::Serialize>(result: Result<T, ProtocolError>) -> Response {
    match result {
        Ok(value) => Json(value).into_response(),
        Err(error) => refusal(error),
    }
}

/// Only the owner's local token may pair and revoke devices.
fn owner_only(gateway: &ClientGateway, headers: &HeaderMap) -> Result<(), Response> {
    let principal = authenticate(gateway, headers)?;
    if principal.is_owner() {
        Ok(())
    } else {
        Err(error_response(
            ErrorCode::Forbidden,
            "Only the owner's local token may manage devices",
        ))
    }
}

pub(crate) fn body<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Result<T, Response> {
    serde_json::from_slice(bytes)
        .map_err(|error| error_response(ErrorCode::Invalid, &error.to_string()))
}

/// What the owner sends to pair an e-ink device: the code its screen shows.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct BridgePairRequest {
    code: String,
}

/// Pair an e-ink device over the bridge from the code the owner read off
/// its screen: the owner's local token only, like making an offer.
async fn pair_bridge_device(
    State(gateway): State<Arc<ClientGateway>>,
    headers: HeaderMap,
    bytes: axum::body::Bytes,
) -> Response {
    if let Err(refused) = owner_only(&gateway, &headers) {
        return refused;
    }
    let request: BridgePairRequest = match body(&bytes) {
        Ok(request) => request,
        Err(refused) => return refused,
    };
    reply(
        gateway
            .pairing
            .pair_bridge_device(&request.code)
            .await
            .map(|name| serde_json::json!({ "paired": name })),
    )
}

/// A headset's mailbox ([`crate::headset_code`]): the pairing link sealed
/// for the code it shows, once the owner has typed that code, else 404.
/// Anyone may ask: only the headset showing the code can open it.
async fn headset_mail(
    State(gateway): State<Arc<ClientGateway>>,
    Path(nameplate): Path<String>,
) -> Response {
    if !crate::headset_code::is_nameplate(&nameplate) {
        return StatusCode::NOT_FOUND.into_response();
    }
    match gateway
        .pairing
        .headset_mail
        .get(&nameplate, crate::bus::now_ms())
    {
        Some(sealed) => ([(axum::http::header::CACHE_CONTROL, "no-store")], sealed).into_response(),
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

async fn create_offer(
    State(gateway): State<Arc<ClientGateway>>,
    headers: HeaderMap,
    bytes: axum::body::Bytes,
) -> Response {
    if let Err(refused) = owner_only(&gateway, &headers) {
        return refused;
    }
    let request: OfferRequest = if bytes.is_empty() {
        OfferRequest::default()
    } else {
        match body(&bytes) {
            Ok(request) => request,
            Err(refused) => return refused,
        }
    };
    // Without a chat to confirm in, the owner confirms on the screen that
    // shows the code (`decide_offer`).
    reply(gateway.pairing.offer(request.confirm_in_session).await)
}

async fn offer_status(
    State(gateway): State<Arc<ClientGateway>>,
    headers: HeaderMap,
    Path(offer_id): Path<String>,
) -> Response {
    if let Err(refused) = owner_only(&gateway, &headers) {
        return refused;
    }
    reply(gateway.pairing.enrollment(&offer_id).await)
}

async fn decide_offer(
    State(gateway): State<Arc<ClientGateway>>,
    headers: HeaderMap,
    Path(offer_id): Path<String>,
    bytes: axum::body::Bytes,
) -> Response {
    if let Err(refused) = owner_only(&gateway, &headers) {
        return refused;
    }
    let decision: PairingDecision = match body(&bytes) {
        Ok(decision) => decision,
        Err(refused) => return refused,
    };
    reply(gateway.pairing.decide(&offer_id, decision.approve).await)
}

async fn redeem(State(gateway): State<Arc<ClientGateway>>, bytes: axum::body::Bytes) -> Response {
    let request: RedeemRequest = match body(&bytes) {
        Ok(request) => request,
        Err(refused) => return refused,
    };
    match gateway.pairing.redeem(request).await {
        Ok(enrollment) => (StatusCode::ACCEPTED, Json(enrollment)).into_response(),
        Err(error) => refusal(error),
    }
}

async fn enrollment(
    State(gateway): State<Arc<ClientGateway>>,
    Path(offer_id): Path<String>,
) -> Response {
    reply(gateway.pairing.enrollment(&offer_id).await)
}

async fn challenge(
    State(gateway): State<Arc<ClientGateway>>,
    bytes: axum::body::Bytes,
) -> Response {
    let request: ChallengeRequest = match body(&bytes) {
        Ok(request) => request,
        Err(refused) => return refused,
    };
    let result = gateway
        .pairing
        .challenge(&request.device_id, request.endpoint.as_deref())
        .await;
    match &result {
        // Debug: an app too old to bind its sign-in asks for one every few
        // seconds (its refusal is logged hourly), and "Device signed in"
        // already marks each sign-in.
        Ok(_) => tracing::debug!(device = %request.device_id, "Device sign-in: challenge sent"),
        Err(error) => tracing::warn!(
            device = %request.device_id,
            reason = %error.message,
            "Device sign-in: challenge refused"
        ),
    }
    reply(result)
}

async fn open_session(
    State(gateway): State<Arc<ClientGateway>>,
    exposed: Option<axum::Extension<Exposed>>,
    bytes: axum::body::Bytes,
) -> Response {
    let request: SessionRequest = match body(&bytes) {
        Ok(request) => request,
        Err(refused) => return refused,
    };
    // On this computer: not through a tunnel, a proxy or a peer-to-peer
    // transport (each marks the request `Exposed`).
    let local = exposed.is_none();
    let result = gateway
        .pairing
        .open_session(
            &request.challenge_id,
            &request.signature,
            request.audience.as_deref(),
            local,
        )
        .await;
    match &result {
        Ok(grant) => tracing::info!(device = %grant.device_id, "Device signed in"),
        // A daemon-written refusal (exact constant) pairing logs itself,
        // hourly: an old app retries it every few seconds.
        Err(error) if error.message == crate::pairing::UNBOUND_SIGN_IN => {}
        Err(error) => tracing::warn!(reason = %error.message, "Device sign-in refused"),
    }
    reply(result)
}

async fn devices(State(gateway): State<Arc<ClientGateway>>, headers: HeaderMap) -> Response {
    if let Err(refused) = owner_only(&gateway, &headers) {
        return refused;
    }
    reply(gateway.pairing.devices().await)
}

/// `POST /client/v1/devices/{device_id}/scopes`, owner only: what a device
/// may do (`{"scopes": ["observe", "control", ...]}`). Answers with the
/// devices as they are after.
async fn set_device_scopes(
    State(gateway): State<Arc<ClientGateway>>,
    headers: HeaderMap,
    Path(device_id): Path<String>,
    Json(body): Json<DeviceScopes>,
) -> Response {
    if let Err(refused) = owner_only(&gateway, &headers) {
        return refused;
    }
    match gateway.pairing.set_scopes(&device_id, &body.scopes).await {
        Ok(true) => reply(gateway.pairing.devices().await),
        Ok(false) => error_response(ErrorCode::NotFound, "No such device"),
        Err(error) => refusal(error),
    }
}

#[derive(serde::Deserialize)]
struct DeviceScopes {
    scopes: Vec<Scope>,
}

async fn revoke_device(
    State(gateway): State<Arc<ClientGateway>>,
    headers: HeaderMap,
    Path(device_id): Path<String>,
) -> Response {
    if let Err(refused) = owner_only(&gateway, &headers) {
        return refused;
    }
    if let Err(error) = gateway.pairing.revoke(&device_id).await {
        return refusal(error);
    }
    reply(gateway.pairing.devices().await)
}

/// Shown at `/client/v1/app` when no web build of the app is installed.
/// Self-contained: no scripts and no external assets.
pub(crate) const NOT_INSTALLED_PAGE: &str = r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AIDaemon</title>
<style>
body { font: 16px/1.5 system-ui, sans-serif; max-width: 36rem; margin: 3rem auto; padding: 0 1rem; color: #1f2328; background: #fff; }
code { font-family: ui-monospace, monospace; font-size: 0.9em; background: #f0f1f3; padding: 0.1em 0.3em; border-radius: 4px; }
@media (prefers-color-scheme: dark) { body { color: #e6e6e6; background: #16181c; } code { background: #2a2d33; } }
</style>
</head>
<body>
<h1>The AIDaemon web app is not installed</h1>
<p>This daemon serves the web app from <code>~/.aidaemon/app-web</code>, and nothing is there yet.</p>
<p>To get it, re-run the install script, which installs the web app with each release:</p>
<p><code>curl -sSfL https://get.aidaemon.ai | bash</code></p>
<p>Or build it from a checkout: in <code>clients/app</code> run <code>nsh package --target web</code> and copy the contents of <code>.nsh/out/AIDaemon/</code> to <code>~/.aidaemon/app-web</code>.</p>
<p>Then reload this page.</p>
</body>
</html>
"#;

/// The page a pairing link opens (`/pair_device`'s, the QR codes'): it
/// hands the offer in its fragment to the phone app, or pairs this browser
/// through the web app. Static: the offer never reaches the server.
async fn pair_page(State(gateway): State<Arc<ClientGateway>>) -> Response {
    let mut origins = gateway.endpoints.current();
    origins.push(gateway.config.public_url());
    let page = crate::pair_page::pair_page(
        gateway.web_app_path(),
        &origins,
        gateway.pairing.own_remote_key().as_deref(),
    );
    (
        [
            (axum::http::header::CONTENT_TYPE, "text/html; charset=utf-8"),
            (
                axum::http::header::CONTENT_SECURITY_POLICY,
                "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; \
                 base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
            ),
            (axum::http::header::REFERRER_POLICY, "no-referrer"),
            (axum::http::header::CACHE_CONTROL, "no-store"),
        ],
        page,
    )
        .into_response()
}

#[cfg(test)]
#[test]
fn the_loopback_listener_serves_only_its_own_hosts() {
    let origins = vec![
        "https://daemon.example.test".to_string(),
        "http://127.0.0.1:8788".to_string(),
    ];
    for host in [
        "127.0.0.1:8788",
        "127.0.0.1",
        "[::1]:8788",
        "localhost:8788",
        "LOCALHOST",
        "app.localhost:8788",
        "daemon.example.test",
        "Daemon.Example.Test.:443",
    ] {
        assert!(host_served(host, &origins), "{host}");
    }
    // A page's own domain rebound to this computer.
    for host in [
        "attacker.example",
        "attacker.example:8788",
        "localhost.attacker.example",
        "daemon.example.test.attacker.example",
        "",
    ] {
        assert!(!host_served(host, &origins), "{host}");
    }
}

#[cfg(test)]
#[test]
fn the_pair_page_route_is_the_protocols() {
    assert_eq!(
        aidaemon_client_protocol::PAIRING_PAGE_PATH,
        "/client/v1/pair"
    );
}

async fn web_page(State(gateway): State<Arc<ClientGateway>>) -> Response {
    web_page_for(&gateway.config)
}

/// The gateway's page: the app's web build when one is served (links to
/// this path, pairing links and bookmarks, open it; the browser keeps the
/// `#offer=...`), else a page saying it is not installed.
pub(crate) fn web_page_for(config: &crate::ClientGatewayConfig) -> Response {
    if config
        .app_dir
        .as_deref()
        .is_some_and(|d| !d.trim().is_empty())
    {
        return axum::response::Redirect::temporary("/client/v1/next/").into_response();
    }
    (
        [
            (axum::http::header::CONTENT_TYPE, "text/html; charset=utf-8"),
            (
                axum::http::header::CONTENT_SECURITY_POLICY,
                "default-src 'none'; style-src 'unsafe-inline'",
            ),
        ],
        NOT_INSTALLED_PAGE,
    )
        .into_response()
}

/// The nsh app's web build: `app_dir` from the config, read file by file.
/// Only plain relative paths inside the directory are served.
pub(crate) async fn app_root() -> Response {
    axum::response::Redirect::permanent("/client/v1/next/").into_response()
}

async fn app_index(State(gateway): State<Arc<ClientGateway>>, headers: HeaderMap) -> Response {
    serve_app_file(&gateway.config, "index.html", &headers).await
}

async fn app_file(
    State(gateway): State<Arc<ClientGateway>>,
    Path(path): Path<String>,
    headers: HeaderMap,
) -> Response {
    serve_app_file(&gateway.config, &path, &headers).await
}

/// The served web app's policy, as the hosted copy's (`deploy/web/_headers`):
/// no inline script (the build's only inline `<script>`s are JSON data,
/// which never run), and nothing fetched over plain `ws:`/`http:` from
/// another host. Its own origin, and over iroh the relays (`https:`/`wss:`).
const APP_CSP: &str = "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; \
     connect-src 'self' https: wss:; style-src 'self' 'unsafe-inline'; \
     img-src 'self' data: blob:; font-src 'self' data:; worker-src 'self'; \
     manifest-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'none'";

pub(crate) async fn serve_app_file(
    config: &crate::ClientGatewayConfig,
    path: &str,
    request: &HeaderMap,
) -> Response {
    let Some(dir) = config
        .app_dir
        .as_deref()
        .map(str::trim)
        .filter(|d| !d.is_empty())
    else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let Some(relative) = app_path(path) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let root = std::path::Path::new(dir);
    let file = root.join(&relative);
    // Symlinks must stay inside the directory too.
    let (Ok(root), Ok(real)) = (
        tokio::fs::canonicalize(root)
            .await
            .map(|p| dunce::simplified(&p).to_path_buf()),
        tokio::fs::canonicalize(&file)
            .await
            .map(|p| dunce::simplified(&p).to_path_buf()),
    ) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    if !real.starts_with(&root) {
        return StatusCode::NOT_FOUND.into_response();
    }
    // The build ships Brotli and gzip copies beside each file.
    let accepts = request
        .get(axum::http::header::ACCEPT_ENCODING)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default();
    let mut encoding = None;
    let mut bytes = None;
    for (name, suffix) in [("br", ".br"), ("gzip", ".gz")] {
        if accepts
            .split(',')
            .any(|e| e.trim().split(';').next() == Some(name))
            && let Ok(found) = tokio::fs::read(format!("{}{suffix}", real.display())).await
        {
            encoding = Some(name);
            bytes = Some(found);
            break;
        }
    }
    let bytes = match bytes {
        Some(bytes) => bytes,
        None => match tokio::fs::read(&real).await {
            Ok(bytes) => bytes,
            Err(_) => return StatusCode::NOT_FOUND.into_response(),
        },
    };
    let mut headers = vec![(axum::http::header::CONTENT_TYPE, content_type(&relative))];
    if let Some(encoding) = encoding {
        headers.push((axum::http::header::CONTENT_ENCODING, encoding));
        headers.push((axum::http::header::VARY, "accept-encoding"));
    }
    // The page names its files by content hash: they never change, and the
    // page itself is always checked, so a new build shows on the next load.
    if relative.ends_with(".html") || relative.ends_with(".webmanifest") {
        headers.push((axum::http::header::CACHE_CONTROL, "no-cache"));
    } else if relative
        .split('/')
        .next_back()
        .is_some_and(|name| name.split('.').count() >= 3)
    {
        headers.push((
            axum::http::header::CACHE_CONTROL,
            "public, max-age=31536000, immutable",
        ));
    }
    if relative.ends_with(".html") {
        headers.push((axum::http::header::CONTENT_SECURITY_POLICY, APP_CSP));
        // The app answers approvals: no other page may frame it.
        headers.push((axum::http::header::X_FRAME_OPTIONS, "DENY"));
        headers.push((axum::http::header::REFERRER_POLICY, "no-referrer"));
    }
    let mut response = (StatusCode::OK, bytes).into_response();
    for (name, value) in headers {
        if let Ok(value) = value.parse() {
            response.headers_mut().insert(name, value);
        }
    }
    response
}

/// `path` as plain relative components, or `None` for anything that could
/// leave the directory.
fn app_path(path: &str) -> Option<String> {
    let path = path.trim_start_matches('/');
    let path = if path.is_empty() { "index.html" } else { path };
    let parts: Vec<&str> = path.split('/').collect();
    let plain = parts
        .iter()
        .all(|part| !part.is_empty() && *part != "." && *part != ".." && !part.contains('\\'));
    plain.then(|| parts.join("/"))
}

fn content_type(path: &str) -> &'static str {
    match path.rsplit('.').next().unwrap_or_default() {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "wasm" => "application/wasm",
        "css" => "text/css; charset=utf-8",
        "json" => "application/json",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "woff2" => "font/woff2",
        "ttf" => "font/ttf",
        "otf" => "font/otf",
        _ => "application/octet-stream",
    }
}

async fn http_command(
    State(gateway): State<Arc<ClientGateway>>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Response {
    let principal = match authenticate(&gateway, &headers) {
        Ok(principal) => principal,
        Err(refused) => return refused,
    };
    let frame: ClientFrame = match serde_json::from_slice(&body) {
        Ok(frame) => frame,
        Err(error) => return error_response(ErrorCode::Invalid, &error.to_string()),
    };
    let ClientFrame::Command {
        request_id,
        command,
    } = frame
    else {
        return error_response(ErrorCode::Invalid, "Send a command frame");
    };
    let caller = http_caller(&headers, principal);
    let reply = gateway.command(&request_id, command, &caller).await;
    let reply = fit(&reply, caller.compact).unwrap_or(reply);
    Json(reply).into_response()
}

#[derive(Debug, Deserialize)]
struct EventsQuery {
    /// The last `seq` applied; absent: start from a snapshot.
    since: Option<u64>,
    /// Seconds to wait for an event when there is none (at most 25).
    #[serde(default)]
    wait: u64,
    #[serde(default = "default_page")]
    limit: u32,
}

fn default_page() -> u32 {
    REPLAY_PAGE
}

async fn http_events(
    State(gateway): State<Arc<ClientGateway>>,
    headers: HeaderMap,
    Query(query): Query<EventsQuery>,
) -> Response {
    let principal = match authenticate(&gateway, &headers) {
        Ok(principal) => principal,
        Err(refused) => return refused,
    };
    if !principal.may(Scope::Observe) {
        return error_response(ErrorCode::Forbidden, "This device may not read events");
    }
    gateway.approvals.presence().polled();
    let caller = http_caller(&headers, principal);
    let limit = query.limit.clamp(1, REPLAY_PAGE);
    let since = match query.since {
        Some(since) if gateway.bus.can_resume(since).await => since,
        _ => {
            let (seq, mut state) = gateway.snapshot().await;
            // The HTTP mode has no live surfaces or shells.
            state.surfaces.clear();
            state.shells.clear();
            let frame = ServerFrame::Snapshot { seq, state };
            let frames = fit(&frame, caller.compact).into_iter().collect();
            return Json(EventsPage {
                frames,
                next_since: seq,
            })
            .into_response();
        }
    };
    // Subscribe before reading, so an event logged in between wakes us.
    let mut live = gateway.bus.subscribe();
    let mut frames = gateway.bus.after(since, limit).await.unwrap_or_default();
    if frames.is_empty() && query.wait > 0 {
        let wait = Duration::from_secs(query.wait).min(MAX_WAIT);
        let _ = tokio::time::timeout(wait, async {
            loop {
                match live.recv().await {
                    Ok(frame) if matches!(*frame, ServerFrame::Event { seq: Some(_), .. }) => {
                        return;
                    }
                    Ok(_) | Err(broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(broadcast::error::RecvError::Closed) => return,
                }
            }
        })
        .await;
        frames = gateway.bus.after(since, limit).await.unwrap_or_default();
    }
    let next_since = frames
        .iter()
        .filter_map(|frame| match frame {
            ServerFrame::Event { seq, .. } => *seq,
            _ => None,
        })
        .max()
        .unwrap_or(since);
    let frames = frames
        .iter()
        .filter_map(|frame| fit(frame, caller.compact))
        .collect();
    Json(EventsPage { frames, next_since }).into_response()
}

async fn websocket(
    State(gateway): State<Arc<ClientGateway>>,
    exposed: Option<axum::Extension<Exposed>>,
    headers: HeaderMap,
    upgrade: WebSocketUpgrade,
) -> Response {
    let exposed = exposed.is_some();
    // A token in the header is checked now; without one, `hello` must
    // carry it.
    let by_header = match bearer(&headers) {
        Some(token) => match principal(&gateway, Some(token)) {
            Some(principal) => Some(principal),
            None => {
                return error_response(ErrorCode::Unauthorized, "A valid client token is required");
            }
        },
        None => None,
    };
    upgrade
        .max_message_size(MAX_COMMAND)
        .on_upgrade(move |socket| async move {
            if let Err(error) = run_socket(gateway, socket, by_header, exposed).await {
                debug!(%error, "Client socket closed");
            }
        })
}

pub(crate) async fn send(socket: &mut WebSocket, frame: &ServerFrame) -> anyhow::Result<()> {
    let text = serde_json::to_string(frame)?;
    socket.send(Message::Text(text.into())).await?;
    Ok(())
}

pub(crate) async fn refuse(
    socket: &mut WebSocket,
    code: ErrorCode,
    message: &str,
) -> anyhow::Result<()> {
    send(
        socket,
        &ServerFrame::Error {
            request_id: None,
            error: ProtocolError::new(code, message),
        },
    )
    .await?;
    let _ = socket.send(Message::Close(None)).await;
    anyhow::bail!("{message}")
}

/// Reserve positions while frames are still in socket order. Spawning
/// first and then taking a mutex would order by scheduler arrival instead.
#[derive(Default)]
struct SessionWrites(std::collections::HashMap<String, tokio::sync::oneshot::Receiver<()>>);

impl SessionWrites {
    fn reserve(
        &mut self,
        command: &Command,
    ) -> impl std::future::Future<Output = Option<tokio::sync::oneshot::Sender<()>>> + use<> {
        let key = match command {
            Command::SendMessage {
                session_id: Some(session_id),
                ..
            }
            | Command::ClearSession { session_id }
            | Command::RunSlash { session_id, .. }
            | Command::SetSessionProject { session_id, .. }
            | Command::SetSessionModel { session_id, .. }
            | Command::RenameSession { session_id, .. }
            | Command::RenameAgent { session_id, .. }
            | Command::ArchiveSession { session_id, .. }
            | Command::DeleteSession { session_id }
            | Command::RevertFile { session_id, .. }
            | Command::MergeWorktree { session_id, .. }
            | Command::CheckOutWorktree { session_id, .. }
            | Command::EditQueued { session_id, .. } => Some(session_id),
            // Reads, stop and approval responses must stay responsive.
            _ => None,
        };
        let mut previous = None;
        let guard = key.map(|session| {
            self.0.retain(|_, tail| {
                matches!(
                    tail.try_recv(),
                    Err(tokio::sync::oneshot::error::TryRecvError::Empty)
                )
            });
            let (tx, rx) = tokio::sync::oneshot::channel();
            previous = self.0.insert(session.clone(), rx);
            tx
        });
        async move {
            if let Some(rx) = previous {
                let _ = rx.await;
            }
            // Dropping this sender releases the next write even on error.
            guard
        }
    }
}

async fn run_socket(
    gateway: Arc<ClientGateway>,
    mut socket: WebSocket,
    by_header: Option<Principal>,
    exposed: bool,
) -> anyhow::Result<()> {
    let accepted = tokio::time::Instant::now();
    let hello = match tokio::time::timeout(HELLO_WITHIN, socket.recv()).await {
        Ok(Some(Ok(Message::Text(text)))) => serde_json::from_str::<ClientFrame>(&text).ok(),
        _ => None,
    };
    let Some(ClientFrame::Hello {
        version,
        client,
        capabilities,
        resume_from,
        token,
    }) = hello
    else {
        return refuse(&mut socket, ErrorCode::Invalid, "Say hello first").await;
    };
    let hello_ms = accepted.elapsed().as_millis();
    let Some(principal) = by_header.or_else(|| principal(&gateway, token.as_deref())) else {
        return refuse(
            &mut socket,
            ErrorCode::Unauthorized,
            "A valid client token is required",
        )
        .await;
    };
    if exposed && principal.is_owner() {
        return refuse(
            &mut socket,
            ErrorCode::Unauthorized,
            "The local token works on this computer only; sign in as a paired device",
        )
        .await;
    }
    if !principal.may(Scope::Observe) {
        return refuse(
            &mut socket,
            ErrorCode::Forbidden,
            "This device may not read events",
        )
        .await;
    }
    if !ProtocolVersion::CURRENT.compatible_with(version) {
        return refuse(
            &mut socket,
            ErrorCode::VersionUnsupported,
            &format!(
                "This daemon speaks protocol {}.x",
                ProtocolVersion::CURRENT.major
            ),
        )
        .await;
    }
    // An app is connected while its socket is open.
    let gateway_for_presence = gateway.clone();
    let _open = gateway_for_presence.approvals.presence().socket_open();
    let revoked = principal.revoked.clone();
    // A device given more since its last socket: this one starts from a
    // snapshot (what it was not sent before), and a later raise closes it.
    let raised_device = principal.device_id.clone();
    let mut raises = gateway.pairing.raises();
    let resume_from = resume_from.filter(|_| {
        !raised_device
            .as_deref()
            .is_some_and(|id| gateway.pairing.take_refresh(id))
    });
    let mut caller = caller_of(
        Some(client.kind),
        client.device.clone(),
        &capabilities,
        principal,
    );
    // A socket that can be moved gets its own outbox for view actions.
    let mut view = capabilities
        .contains(&Capability::ViewActions)
        .then(|| gateway.views.connect());
    caller.view_connection = view.as_ref().map(|view| view.id);

    let wants_surfaces = capabilities.contains(&Capability::Surfaces)
        && gateway.surface_desk().is_some()
        && gateway.pairing.may_now(&caller.principal, Scope::Control);
    // The same standing serves a shell and connecting a model.
    let may_shell = gateway.pairing.may_shell_now(&caller.principal);
    let wants_shells =
        capabilities.contains(&Capability::Shells) && gateway.shell_desk().is_some() && may_shell;
    // The owner's own terminals only to an app that knows them: an older
    // one would take one for a conversation's.
    let wants_terminals = wants_shells && capabilities.contains(&Capability::Terminals);

    // Subscribe before reading the log, so nothing falls between them.
    let mut live = gateway.bus.subscribe();
    let latest = gateway.bus.latest().await;
    send(
        &mut socket,
        &ServerFrame::Welcome {
            version: ProtocolVersion::CURRENT,
            server_capabilities: server_capabilities(&gateway),
            owner: gateway.owner(),
            latest_seq: latest,
            setup: gateway.setup().await,
            model_connected: Some(gateway.model_connected()),
            // `model_setup` asks Chat, then a shell's standing.
            may_connect_model: Some(
                may_shell && gateway.pairing.may_now(&caller.principal, Scope::Chat),
            ),
        },
    )
    .await?;

    // Catch up: everything after the client's seq, or a snapshot.
    let mut resumed = true;
    let mut sent = match resume_from {
        Some(seq) if gateway.bus.can_resume(seq).await => seq,
        _ => {
            resumed = false;
            let (seq, mut state) = gateway.snapshot().await;
            if !wants_surfaces {
                state.surfaces.clear();
            }
            if !wants_shells {
                state.shells.clear();
            }
            if !wants_terminals {
                state.shells.retain(|shell| !shell.session_id.is_empty());
            }
            if let Some(frame) = fit(&ServerFrame::Snapshot { seq, state }, caller.compact) {
                send(&mut socket, &frame).await?;
            }
            seq
        }
    };
    sent = replay(&gateway, &mut socket, sent, caller.compact).await?;

    let (replies_tx, mut replies) = mpsc::channel::<ServerFrame>(64);
    let mut last_heard = tokio::time::Instant::now();
    let opened = tokio::time::Instant::now();
    let who = format!("{:?}", client.kind).to_lowercase();
    // The paired device's id (as the voice and pairing lines give it),
    // else what the client calls itself; "owner" for the local token.
    let device = caller
        .principal
        .device_id
        .clone()
        .or_else(|| client.device.clone())
        .unwrap_or_else(|| "owner".to_string());
    // How long a (re)connect takes before commands can flow: a phone
    // coming back to the tab waits this long before its first reply.
    info!(
        client = %who,
        device = %device,
        resumed,
        hello_ms,
        ready_ms = accepted.elapsed().as_millis(),
        "Client socket opened"
    );
    let mut writes = SessionWrites::default();
    let ended = async {
    loop {
        let idle = tokio::time::sleep_until(last_heard + IDLE_LIMIT);
        tokio::select! {
            incoming = socket.recv() => {
                let Some(Ok(message)) = incoming else { return Ok("the client went away") };
                last_heard = tokio::time::Instant::now();
                let text = match message {
                    Message::Text(text) => text,
                    Message::Close(_) => return Ok("the client closed it"),
                    _ => continue,
                };
                match serde_json::from_str::<ClientFrame>(&text) {
                    Ok(ClientFrame::Ping) => send(&mut socket, &ServerFrame::Pong).await?,
                    Ok(ClientFrame::Command { request_id, command }) => {
                        // Commands run beside the event stream; each sends
                        // exactly one reply.
                        let gateway = gateway.clone();
                        let caller = caller.clone();
                        let replies = replies_tx.clone();
                        let position = writes.reserve(&command);
                        tokio::spawn(async move {
                            let _guard = position.await;
                            let file_read = match &command {
                                Command::ListProjectFiles { .. } => Some("list_project_files"),
                                Command::ReadProjectFile { .. } => Some("read_project_file"),
                                _ => None,
                            };
                            let started = tokio::time::Instant::now();
                            let reply = gateway.command(&request_id, command, &caller).await;
                            if let Some(command) = file_read {
                                let bytes = serde_json::to_vec(&reply).map_or(0, |v| v.len());
                                info!(
                                    command,
                                    ms = started.elapsed().as_millis(),
                                    bytes,
                                    "Client file command served"
                                );
                            }
                            let _ = replies.send(reply).await;
                        });
                    }
                    Ok(ClientFrame::Hello { .. }) => {
                        send(&mut socket, &ServerFrame::Error {
                            request_id: None,
                            error: ProtocolError::new(ErrorCode::Invalid, "Already said hello"),
                        }).await?;
                    }
                    Err(error) => {
                        send(&mut socket, &ServerFrame::Error {
                            request_id: None,
                            error: ProtocolError::new(ErrorCode::Invalid, error.to_string()),
                        }).await?;
                    }
                }
            }
            Some(frame) = async {
                match view.as_mut() {
                    Some(view) => view.outbox.recv().await,
                    None => std::future::pending().await,
                }
            } => {
                send(&mut socket, &frame).await?;
            }
            Some(reply) = replies.recv() => {
                if let Some(reply) = fit(&reply, caller.compact) {
                    send(&mut socket, &reply).await?;
                }
            }
            frame = live.recv() => match frame {
                Ok(frame) => {
                    match &*frame {
                        // Already sent from the log.
                        ServerFrame::Event { seq: Some(seq), .. } if *seq <= sent => continue,
                        // A gap means frames were missed: read them from the log.
                        ServerFrame::Event { seq: Some(seq), .. } if *seq > sent + 1 => {
                            sent = replay(&gateway, &mut socket, sent, caller.compact).await?;
                            continue;
                        }
                        ServerFrame::Event { seq: Some(seq), .. } => sent = *seq,
                        _ => {}
                    }
                    if let ServerFrame::Event {
                        event: Event::SurfaceUpdated { .. } | Event::SurfaceClosed { .. },
                        ..
                    } = &*frame
                        && !wants_surfaces
                    {
                        continue;
                    }
                    if let ServerFrame::Event {
                        event: Event::ShellUpdated { .. } | Event::ShellClosed { .. },
                        ..
                    } = &*frame
                        && !wants_shells
                    {
                        continue;
                    }
                    if let ServerFrame::Event {
                        event:
                            Event::ShellUpdated {
                                shell: aidaemon_client_protocol::ShellInfo { session_id, .. },
                            }
                            | Event::ShellClosed { session_id, .. },
                        ..
                    } = &*frame
                        && session_id.is_empty()
                        && !wants_terminals
                    {
                        continue;
                    }
                    if let Some(frame) = fit(&frame, caller.compact) {
                        send(&mut socket, &frame).await?;
                    }
                }
                Err(broadcast::error::RecvError::Lagged(_)) => {
                    sent = replay(&gateway, &mut socket, sent, caller.compact).await?;
                }
                Err(broadcast::error::RecvError::Closed) => return Ok("the gateway stopped"),
            },
            _ = idle => {
                let _ = socket.send(Message::Close(None)).await;
                return Ok("nothing heard for a minute");
            }
            raise = raises.recv() => {
                let mine = match raise {
                    Ok(id) => raised_device.as_deref() == Some(id.as_str()),
                    // Missed some: close only if this device is among them.
                    Err(broadcast::error::RecvError::Lagged(_)) => raised_device
                        .as_deref()
                        .is_some_and(|id| gateway.pairing.refresh_owed(id)),
                    Err(broadcast::error::RecvError::Closed) => false,
                };
                if mine {
                    // A plain close, as an idle one: the client resumes
                    // quietly with the token it has and hears the new
                    // standing in its next welcome.
                    let _ = socket.send(Message::Close(None)).await;
                    return Ok("the device may do more");
                }
            }
            _ = revoked.cancelled() => {
                send(&mut socket, &ServerFrame::Error {
                    request_id: None,
                    error: ProtocolError::new(ErrorCode::Unauthorized, "This device was revoked"),
                }).await?;
                let _ = socket.send(Message::Close(None)).await;
                return Ok("the device was revoked");
            }
        }
    }
    }
    .await;
    // Every close, with why and after how long: a client's "connection
    // lost" is otherwise only guessable.
    let why = match &ended {
        Ok(why) => (*why).to_string(),
        Err(error) => format!("sending failed: {error}"),
    };
    info!(
        client = %who,
        device = %device,
        secs = opened.elapsed().as_secs(),
        reason = %why,
        "Client socket closed"
    );
    ended.map(|_| ())
}

/// Send every logged event after `sent`; returns the last `seq` sent.
async fn replay(
    gateway: &ClientGateway,
    socket: &mut WebSocket,
    mut sent: u64,
    compact: bool,
) -> anyhow::Result<u64> {
    loop {
        let frames = gateway.bus.after(sent, REPLAY_PAGE).await?;
        if frames.is_empty() {
            return Ok(sent);
        }
        for frame in &frames {
            if let ServerFrame::Event { seq: Some(seq), .. } = frame {
                sent = *seq;
            }
            if let Some(frame) = fit(frame, compact) {
                send(socket, &frame).await?;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #[tokio::test]
    async fn dependent_writes_wait_in_issue_order_and_independent_work_does_not() {
        use super::{Command, SessionWrites};
        let mut q = SessionWrites::default();
        let rename = |s: &str| Command::RenameSession {
            session_id: s.into(),
            title: None,
        };
        let first = q.reserve(&rename("a"));
        let mut second = std::pin::pin!(q.reserve(&rename("a")));
        let mut third = std::pin::pin!(q.reserve(&rename("a")));
        assert!(futures::poll!(&mut second).is_pending());
        assert!(futures::poll!(&mut third).is_pending());
        assert!(q.reserve(&rename("b")).await.is_some());
        assert!(
            q.reserve(&Command::GetSessionModel {
                session_id: "a".into()
            })
            .await
            .is_none()
        );
        assert!(
            q.reserve(&Command::StopTurn {
                session_id: "a".into()
            })
            .await
            .is_none()
        );
        drop(first.await);
        let guard = second.await;
        assert!(futures::poll!(&mut third).is_pending());
        drop(guard);
        assert!(third.await.is_some());
    }

    #[test]
    fn the_app_runs_no_inline_script_and_reaches_no_plain_ws_host() {
        let csp = super::APP_CSP;
        let script = csp
            .split(';')
            .find(|d| d.trim().starts_with("script-src"))
            .unwrap();
        assert!(!script.contains("unsafe-inline"), "{script}");
        let connect = csp
            .split(';')
            .find(|d| d.trim().starts_with("connect-src"))
            .unwrap();
        assert!(
            !connect.contains(" ws:") && !connect.contains(" http:"),
            "{connect}"
        );
        assert!(csp.contains("frame-ancestors 'none'"));
    }

    #[test]
    fn app_paths_stay_inside_the_directory() {
        use super::app_path;
        assert_eq!(app_path("").as_deref(), Some("index.html"));
        assert_eq!(app_path("nsh.wasm").as_deref(), Some("nsh.wasm"));
        assert_eq!(
            app_path("assets/fonts/a.woff2").as_deref(),
            Some("assets/fonts/a.woff2")
        );
        for escape in ["../config.toml", "a/../../b", "a//b", "./x", "a\\..\\b"] {
            assert_eq!(app_path(escape), None, "{escape}");
        }
    }

    use super::*;

    /// Every route this listener mounts sits under `/client/v1`: an exposure
    /// adapter forwards the whole port, so nothing else may be served here.
    #[test]
    fn every_route_is_under_the_service_prefix() {
        let source = include_str!("server.rs");
        let body = source
            .split("pub fn router(gateway: Arc<ClientGateway>) -> Router {")
            .nth(1)
            .expect("router() is in this file")
            .split("\n}\n")
            .next()
            .unwrap();
        let routes: Vec<&str> = body
            .split(".route(")
            .skip(1)
            .map(|rest| rest.trim_start().trim_start_matches('"'))
            .collect();
        assert!(!routes.is_empty());
        for route in routes {
            assert!(
                route.starts_with("/client/v1/"),
                "route outside /client/v1: {}",
                route.lines().next().unwrap_or_default()
            );
        }
        assert!(!body.contains(".nest(") && !body.contains(".fallback("));
    }
    use aidaemon_client_protocol::{Approval, ApprovalDecision, ApprovalKind, Risk, TurnStatus};

    fn approval() -> Approval {
        Approval {
            id: "a1".into(),
            session_id: "app:s".into(),
            kind: ApprovalKind::Command,
            risk: Risk::Medium,
            summary: "Run the synthetic report".into(),
            detail: Some("report --all".into()),
            card: None,
            warnings: Vec::new(),
            options: vec![ApprovalDecision::ApproveOnce, ApprovalDecision::Deny],
            choices: Vec::new(),
            body_markdown: None,
            requested_at_ms: 1,
            expires_at_ms: None,
            channel: None,
        }
    }

    fn event(event: Event) -> ServerFrame {
        ServerFrame::Event {
            seq: Some(1),
            at_ms: 1,
            session_id: None,
            event,
        }
    }

    #[test]
    fn compact_drops_streaming_and_approval_detail() {
        let status = ServerFrame::Event {
            seq: None,
            at_ms: 1,
            session_id: None,
            event: Event::TurnStatus {
                turn_id: "t".into(),
                status: TurnStatus::Thinking,
            },
        };
        assert!(fit(&status, true).is_none());
        assert!(fit(&status, false).is_some());
        let asked = event(Event::ApprovalRequested {
            approval: approval(),
        });
        let Some(ServerFrame::Event {
            event: Event::ApprovalRequested { approval },
            ..
        }) = fit(&asked, true)
        else {
            panic!("kept");
        };
        assert_eq!(approval.detail, None);
        assert_eq!(approval.summary, "Run the synthetic report");
    }

    #[test]
    fn a_watch_is_compact_by_default() {
        let mut headers = HeaderMap::new();
        headers.insert("x-aidaemon-client", "watch".parse().unwrap());
        headers.insert("x-aidaemon-device", "Synthetic Watch".parse().unwrap());
        let caller = http_caller(&headers, Principal::owner());
        assert!(caller.compact);
        assert_eq!(caller.kind, Some(ClientKind::Watch));
        assert_eq!(caller.device.as_deref(), Some("Synthetic Watch"));
        let mut headers = HeaderMap::new();
        headers.insert("x-aidaemon-capabilities", "compact, goals".parse().unwrap());
        assert!(http_caller(&headers, Principal::owner()).compact);
        assert!(!http_caller(&HeaderMap::new(), Principal::owner()).compact);
    }
}

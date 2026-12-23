//! Shared HTTP plumbing: error mapping and the SSE streaming driver used by
//! every provider in this crate.

use std::collections::VecDeque;
use std::time::Duration;

use aidaemon_core::{ModelResponse, ProviderError, StreamEvent};
use bytes::Bytes;
use futures::stream::{self, BoxStream, StreamExt};
use reqwest::StatusCode;
use reqwest::header::HeaderMap;
use serde_json::Value;

use crate::sse::{SseEvent, SseParser};
use crate::timing;

/// Default whole-request timeout (connect, headers and full streamed body).
pub(crate) const DEFAULT_TIMEOUT: Duration = Duration::from_secs(600);
/// Default TCP/TLS connect timeout.
pub(crate) const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
/// How often a connection with a request open is asked whether it is still
/// there, and how long its answer may take.
const HEALTH_CHECK_EVERY: Duration = Duration::from_secs(10);
const HEALTH_CHECK_ANSWER: Duration = Duration::from_secs(10);

const BODY_EXCERPT_CHARS: usize = 300;

/// Misconfiguration caught when building a provider.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ConfigError {
    #[error("missing API key")]
    MissingApiKey,
    #[error("missing {0}")]
    Missing(&'static str),
    #[error("invalid header `{0}`")]
    InvalidHeader(String),
    #[error("could not build HTTP client: {0}")]
    Client(String),
    #[error("refused base URL `{0}`: {1}")]
    BaseUrl(String, &'static str),
}

/// Why a provider's API key and the conversation may not be sent to
/// `base_url`, or `None` when they may: `https` anywhere, plain `http` only
/// to a host that cannot be on the public internet (loopback; a private,
/// link-local or unique-local address; a single-label name; a name under
/// `.local`, `.lan`, `.home.arpa`, `.internal` or `.localhost`), never
/// credentials in the URL, and no other scheme. A model server on the LAN
/// keeps working; a public host over plain http would carry the key and
/// every prompt in cleartext.
pub fn base_url_refusal(base_url: &str) -> Option<&'static str> {
    let Ok(url) = reqwest::Url::parse(base_url.trim()) else {
        return Some("not a URL");
    };
    if !url.username().is_empty() || url.password().is_some() {
        return Some("credentials in the URL");
    }
    match url.scheme() {
        "https" => None,
        "http" if url.host_str().is_some_and(is_local_host) => None,
        "http" => Some("plain http only to this machine or the local network; use https"),
        _ => Some("only http(s)"),
    }
}

/// A URL host (`host_str`, IPv6 in brackets) that is this machine.
pub(crate) fn is_loopback_host(host: &str) -> bool {
    match parse_host(host) {
        Host::Ip(ip) => ip.is_loopback(),
        Host::Name(name) => name == "localhost" || name.ends_with(".localhost"),
    }
}

enum Host {
    Ip(std::net::IpAddr),
    Name(String),
}

fn parse_host(host: &str) -> Host {
    let bare = host.trim_start_matches('[').trim_end_matches(']');
    match bare.parse::<std::net::IpAddr>() {
        Ok(ip) => Host::Ip(ip),
        Err(_) => Host::Name(bare.trim_end_matches('.').to_ascii_lowercase()),
    }
}

/// A host that cannot be reached from the public internet: this machine,
/// a private / link-local / unique-local address, or a local-only name.
fn is_local_host(host: &str) -> bool {
    if is_loopback_host(host) {
        return true;
    }
    match parse_host(host) {
        // A machine name (DNS name format, not prose).
        Host::Name(name) => {
            !name.contains('.')
                || [".local", ".lan", ".home.arpa", ".internal"]
                    .iter()
                    .any(|suffix| name.ends_with(suffix))
        }
        Host::Ip(std::net::IpAddr::V4(ip)) => ip.is_private() || ip.is_link_local(),
        Host::Ip(std::net::IpAddr::V6(ip)) => {
            let first = ip.segments()[0];
            // fc00::/7 unique-local, fe80::/10 link-local.
            (first & 0xfe00) == 0xfc00 || (first & 0xffc0) == 0xfe80
        }
    }
}

/// [`base_url_refusal`] as a builder error.
pub(crate) fn check_base_url(base_url: &str) -> Result<(), ConfigError> {
    base_url_refusal(base_url).map_or(Ok(()), |why| {
        Err(ConfigError::BaseUrl(base_url.to_string(), why))
    })
}

pub(crate) fn build_client(connect_timeout: Duration) -> Result<reqwest::Client, ConfigError> {
    // No redirects: a provider endpoint that answers 3xx would otherwise
    // carry the request body and custom key headers (`x-api-key`,
    // `x-goog-api-key`, extra headers) to whatever host it names; reqwest
    // strips only `Authorization` across hosts.
    health_checked(
        reqwest::Client::builder()
            .connect_timeout(connect_timeout)
            .redirect(reqwest::redirect::Policy::none()),
        HEALTH_CHECK_EVERY,
        HEALTH_CHECK_ANSWER,
    )
    .build()
    .map_err(|err| ConfigError::Client(err.to_string()))
}

/// Drops an HTTP/2 connection whose other end stopped answering. A network
/// change can leave one open but dead: the system resends for a minute or
/// more before giving up, and every request on it waits (live 2026-12-22:
/// 70 seconds, then the retry took 4). The server answers the ping itself,
/// so a model that thinks for minutes is not cut off. HTTP/1 has no ping;
/// such a connection still ends at the request's own limits.
fn health_checked(
    builder: reqwest::ClientBuilder,
    every: Duration,
    answer: Duration,
) -> reqwest::ClientBuilder {
    builder
        .http2_keep_alive_interval(every)
        .http2_keep_alive_timeout(answer)
}

/// An API key whose `Debug` output is redacted.
#[derive(Clone, Default, PartialEq, Eq)]
pub(crate) struct Secret(pub String);

impl std::fmt::Debug for Secret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Secret(***)")
    }
}

/// Validate user-supplied extra headers.
pub(crate) fn header_map(headers: &[(String, String)]) -> Result<HeaderMap, ConfigError> {
    let mut map = HeaderMap::new();
    for (name, value) in headers {
        let header_name = reqwest::header::HeaderName::from_bytes(name.as_bytes())
            .map_err(|_| ConfigError::InvalidHeader(name.clone()))?;
        let mut header_value = reqwest::header::HeaderValue::from_str(value)
            .map_err(|_| ConfigError::InvalidHeader(name.clone()))?;
        // Keep custom auth-style headers out of Debug output.
        header_value.set_sensitive(true);
        map.insert(header_name, header_value);
    }
    Ok(map)
}

/// How a transport-level failure was raised: the request never got an
/// answer from the provider (it timed out, could not connect, or its body
/// broke mid-flight). `map_reqwest_error` writes the kind as the
/// message's leading marker; [`TransportFailure::of`] reads it back, so a
/// caller holding only the [`ProviderError::Transient`] message tells a
/// network failure from a failure the provider itself reported.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransportFailure {
    Timeout,
    Connect,
    Body,
}

impl TransportFailure {
    const fn marker(self) -> &'static str {
        match self {
            Self::Timeout => "request timed out: ",
            Self::Connect => "connection failed: ",
            Self::Body => "http error: ",
        }
    }

    /// The transport failure a [`ProviderError::Transient`] message was
    /// raised for, by the marker this crate wrote at its start; `None` for
    /// a failure the provider reported (a stream error event, an overload).
    pub fn of(message: &str) -> Option<Self> {
        [Self::Timeout, Self::Connect, Self::Body]
            .into_iter()
            .find(|kind| message.starts_with(kind.marker()))
    }

    /// The message for this failure.
    pub fn message(self, detail: impl std::fmt::Display) -> String {
        format!("{}{detail}", self.marker())
    }
}

/// Map a transport-level failure (connect, timeout, broken body).
pub(crate) fn map_reqwest_error(err: reqwest::Error) -> ProviderError {
    if err.is_builder() {
        return ProviderError::InvalidRequest(format!("could not build request: {err}"));
    }
    if err.is_timeout() {
        return ProviderError::Transient(TransportFailure::Timeout.message(err));
    }
    if err.is_connect() {
        return ProviderError::Transient(TransportFailure::Connect.message(err));
    }
    // Body/decode/request errors mid-flight are network trouble, so retryable.
    ProviderError::Transient(TransportFailure::Body.message(err))
}

/// Map a non-success HTTP status to a [`ProviderError`].
pub(crate) fn map_status(status: StatusCode, headers: &HeaderMap, body: &str) -> ProviderError {
    let excerpt = body_excerpt(body);
    let detail = format!("HTTP {}: {}", status.as_u16(), excerpt);
    // Some kinds (a rate limit) keep no message, so the body is only here.
    tracing::warn!(
        status = status.as_u16(),
        retry_after = ?retry_after(headers),
        body = %excerpt,
        "provider HTTP error"
    );
    match status.as_u16() {
        429 if !crate::errors::out_of_credit(429, body) => ProviderError::RateLimited {
            retry_after: retry_after(headers),
        },
        status => crate::errors::error_for_status(status, body, detail),
    }
}

/// Parse `retry-after-ms` or `retry-after` (seconds, possibly fractional).
/// HTTP-date values are ignored.
pub(crate) fn retry_after(headers: &HeaderMap) -> Option<Duration> {
    let get = |name: &str| {
        headers
            .get(name)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
    };
    if let Some(ms) = get("retry-after-ms") {
        return Some(Duration::from_secs_f64(ms / 1000.0));
    }
    get("retry-after").map(Duration::from_secs_f64)
}

/// A short, human-readable excerpt of an error body. Prefers the standard
/// `{"error": {"message": ...}}` shape used by both OpenAI and Anthropic.
pub(crate) fn body_excerpt(body: &str) -> String {
    let message = serde_json::from_str::<Value>(body).ok().and_then(|v| {
        v.pointer("/error/message")
            .or_else(|| v.get("message"))
            .or_else(|| v.get("error").filter(|e| e.is_string()))
            .and_then(Value::as_str)
            .map(str::to_string)
    });
    let text = message.unwrap_or_else(|| body.trim().to_string());
    truncate(&text, BODY_EXCERPT_CHARS)
}

fn truncate(text: &str, max_chars: usize) -> String {
    match text.char_indices().nth(max_chars) {
        Some((idx, _)) => format!("{}…", &text[..idx]),
        None => text.to_string(),
    }
}

/// Parse a model-produced argument string. Empty means "no arguments";
/// invalid JSON is preserved as `{"_raw": "<string>"}` so nothing is lost
/// and the tool's validation can report it to the model.
pub(crate) fn parse_arguments(raw: &str) -> Value {
    if raw.trim().is_empty() {
        return Value::Object(Default::default());
    }
    serde_json::from_str(raw).unwrap_or_else(|_| serde_json::json!({ "_raw": raw }))
}

/// Inverse of [`parse_arguments`] for replaying a transcript: a `{"_raw": s}`
/// placeholder goes back on the wire as the original string.
pub(crate) fn raw_arguments(arguments: &Value) -> Option<&str> {
    let obj = arguments.as_object()?;
    if obj.len() == 1 {
        obj.get("_raw").and_then(Value::as_str)
    } else {
        None
    }
}

/// Wire-format decoder plugged into [`drive`].
pub(crate) trait SseDecoder: Send + 'static {
    /// Handle one SSE event, pushing visible text deltas into `deltas`.
    /// Returns `Ok(true)` once the provider signalled the end of the reply.
    fn on_event(
        &mut self,
        event: &SseEvent,
        deltas: &mut Vec<String>,
    ) -> Result<bool, ProviderError>;

    /// Assemble the final response. `terminated` is false when the body
    /// ended before the provider's terminal event.
    fn finish(&mut self, terminated: bool) -> Result<ModelResponse, ProviderError>;
}

enum Phase {
    Start(Box<reqwest::RequestBuilder>),
    Body(BoxStream<'static, reqwest::Result<Bytes>>),
    Done,
}

struct Driver<D> {
    phase: Phase,
    parser: SseParser,
    decoder: D,
    queue: VecDeque<Result<StreamEvent, ProviderError>>,
}

impl<D: SseDecoder> Driver<D> {
    /// Run decoded events; returns true when the stream is over (terminal
    /// event or error), with the final item already queued.
    fn feed(&mut self, events: Vec<SseEvent>) -> bool {
        let mut deltas = Vec::new();
        for event in &events {
            match self.decoder.on_event(event, &mut deltas) {
                Ok(false) => {}
                Ok(true) => {
                    self.queue_deltas(deltas);
                    let done = self.decoder.finish(true).map(StreamEvent::Done);
                    timing::finished();
                    self.queue.push_back(done);
                    return true;
                }
                Err(err) => {
                    self.queue_deltas(deltas);
                    self.queue.push_back(Err(err));
                    return true;
                }
            }
        }
        self.queue_deltas(deltas);
        false
    }

    fn queue_deltas(&mut self, deltas: Vec<String>) {
        self.queue.extend(
            deltas
                .into_iter()
                .filter(|d| !d.is_empty())
                .map(|d| Ok(StreamEvent::TextDelta(d))),
        );
    }
}

/// Send `request` and turn its SSE body into core stream events: text
/// deltas as they arrive, then exactly one `Done` (or one error).
pub(crate) fn drive<D: SseDecoder>(
    request: reqwest::RequestBuilder,
    decoder: D,
) -> BoxStream<'static, Result<StreamEvent, ProviderError>> {
    run(Phase::Start(Box::new(request)), decoder)
}

/// Like [`drive`], for a successful response the caller already received
/// (after its own authentication handshake, for example).
pub(crate) fn drive_response<D: SseDecoder>(
    response: reqwest::Response,
    decoder: D,
) -> BoxStream<'static, Result<StreamEvent, ProviderError>> {
    run(Phase::Body(response.bytes_stream().boxed()), decoder)
}

fn run<D: SseDecoder>(
    phase: Phase,
    decoder: D,
) -> BoxStream<'static, Result<StreamEvent, ProviderError>> {
    let driver = Driver {
        phase,
        parser: SseParser::default(),
        decoder,
        queue: VecDeque::new(),
    };
    Box::pin(stream::unfold(driver, |mut d| async move {
        loop {
            if let Some(item) = d.queue.pop_front() {
                return Some((item, d));
            }
            match std::mem::replace(&mut d.phase, Phase::Done) {
                Phase::Done => return None,
                Phase::Start(request) => {
                    timing::attempt_started();
                    match request.send().await {
                        Err(err) => d.queue.push_back(Err(map_reqwest_error(err))),
                        Ok(response) if !response.status().is_success() => {
                            let status = response.status();
                            let headers = response.headers().clone();
                            let body = response.text().await.unwrap_or_default();
                            d.queue.push_back(Err(map_status(status, &headers, &body)));
                        }
                        Ok(response) => {
                            timing::headers();
                            d.phase = Phase::Body(response.bytes_stream().boxed());
                        }
                    }
                }
                Phase::Body(mut body) => match body.next().await {
                    Some(Ok(chunk)) => {
                        aidaemon_core::liveness::note_bytes();
                        let events = d.parser.push(&chunk);
                        if !d.feed(events) {
                            d.phase = Phase::Body(body);
                        }
                    }
                    Some(Err(err)) => d.queue.push_back(Err(map_reqwest_error(err))),
                    None => {
                        let events = d.parser.finish();
                        if !d.feed(events) {
                            let done = d.decoder.finish(false).map(StreamEvent::Done);
                            timing::finished();
                            d.queue.push_back(done);
                        }
                    }
                },
            }
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use reqwest::header::HeaderValue;
    use serde_json::json;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    /// An HTTP/2 server for one connection. It answers pings if `alive`, and
    /// the request with a bare 200 once it has seen `reply_after` pings.
    async fn h2_server(alive: bool, reply_after: usize) -> String {
        const PING: u8 = 6;
        const SETTINGS: u8 = 4;
        const HEADERS: u8 = 1;
        fn frame(kind: u8, flags: u8, stream: u32, payload: &[u8]) -> Vec<u8> {
            let mut out = (payload.len() as u32).to_be_bytes()[1..].to_vec();
            out.extend([kind, flags]);
            out.extend(stream.to_be_bytes());
            out.extend(payload);
            out
        }
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/", listener.local_addr().unwrap());
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut preface = [0u8; 24];
            socket.read_exact(&mut preface).await.unwrap();
            socket.write_all(&frame(SETTINGS, 0, 0, &[])).await.unwrap();
            let mut pings = 0;
            let mut head = [0u8; 9];
            while socket.read_exact(&mut head).await.is_ok() {
                let len = u32::from_be_bytes([0, head[0], head[1], head[2]]) as usize;
                let mut payload = vec![0u8; len];
                socket.read_exact(&mut payload).await.unwrap();
                let ack = head[4] & 1 == 1;
                if !alive || ack {
                    continue;
                }
                match head[3] {
                    SETTINGS => socket.write_all(&frame(SETTINGS, 1, 0, &[])).await.unwrap(),
                    PING => {
                        socket
                            .write_all(&frame(PING, 1, 0, &payload))
                            .await
                            .unwrap();
                        pings += 1;
                        if pings == reply_after {
                            // END_STREAM | END_HEADERS, `:status: 200`.
                            let reply = frame(HEADERS, 5, 1, &[0x88]);
                            socket.write_all(&reply).await.unwrap();
                        }
                    }
                    _ => {}
                }
            }
        });
        url
    }

    fn quick_client() -> reqwest::Client {
        health_checked(
            reqwest::Client::builder()
                .no_proxy()
                .http2_prior_knowledge(),
            Duration::from_millis(100),
            Duration::from_secs(1),
        )
        .build()
        .unwrap()
    }

    #[tokio::test]
    async fn a_dead_connection_fails_the_request_instead_of_hanging() {
        let url = h2_server(false, 0).await;
        let sent = quick_client().get(url).send();
        let result = tokio::time::timeout(Duration::from_secs(20), sent).await;
        let error = result
            .expect("the request ends")
            .expect_err("no answer came");
        // The retry policy takes it as a passing fault.
        assert!(
            matches!(map_reqwest_error(error), ProviderError::Transient(_)),
            "a dead connection is retried"
        );
    }

    #[tokio::test]
    async fn a_slow_answer_on_a_live_connection_is_waited_for() {
        let url = h2_server(true, 15).await;
        let started = std::time::Instant::now();
        let sent = quick_client().get(url).send();
        let result = tokio::time::timeout(Duration::from_secs(20), sent).await;
        let response = result.expect("pings were sent").expect("answered");
        assert_eq!(response.status(), StatusCode::OK);
        // Longer than the interval and the answer time together.
        assert!(started.elapsed() > Duration::from_millis(1_100));
    }

    #[test]
    fn status_mapping() {
        let mut headers = HeaderMap::new();
        headers.insert("retry-after", HeaderValue::from_static("7"));
        assert_eq!(
            map_status(StatusCode::TOO_MANY_REQUESTS, &headers, ""),
            ProviderError::RateLimited {
                retry_after: Some(Duration::from_secs(7))
            }
        );
        assert!(matches!(
            map_status(
                StatusCode::TOO_MANY_REQUESTS,
                &headers,
                r#"{"error":{"type":"insufficient_quota","code":"insufficient_quota"}}"#
            ),
            ProviderError::Billing { .. }
        ));
        assert!(matches!(
            map_status(StatusCode::UNAUTHORIZED, &HeaderMap::new(), "x"),
            ProviderError::Auth(_)
        ));
        assert!(matches!(
            map_status(StatusCode::BAD_GATEWAY, &HeaderMap::new(), "x"),
            ProviderError::Transient(_)
        ));
        match map_status(
            StatusCode::BAD_REQUEST,
            &HeaderMap::new(),
            r#"{"error":{"message":"bad field"}}"#,
        ) {
            ProviderError::InvalidRequest(msg) => assert_eq!(msg, "HTTP 400: bad field"),
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn excerpt_is_truncated() {
        let long = "x".repeat(1000);
        assert!(body_excerpt(&long).chars().count() <= BODY_EXCERPT_CHARS + 1);
    }

    #[test]
    fn argument_parsing_round_trip() {
        assert_eq!(parse_arguments(r#"{"a":1}"#), json!({"a": 1}));
        assert_eq!(parse_arguments(""), json!({}));
        let broken = parse_arguments(r#"{"a":"#);
        assert_eq!(broken, json!({"_raw": r#"{"a":"#}));
        assert_eq!(raw_arguments(&broken), Some(r#"{"a":"#));
        assert_eq!(raw_arguments(&json!({"a": 1})), None);
    }
}

#[cfg(test)]
mod base_url_tests {
    use super::base_url_refusal;

    #[test]
    fn https_anywhere_plain_http_only_off_the_public_internet() {
        for ok in [
            "https://api.example.com/v1",
            "http://localhost:11434/v1",
            "http://127.0.0.1:8080",
            "http://[::1]:8080",
            "http://192.168.1.20:1234/v1",
            "http://10.0.0.5",
            "http://172.16.0.9",
            "http://169.254.1.1",
            "http://[fd00::1]:8000",
            "http://gpu-box:8000/v1",
            "http://studio.local:1234",
            "http://models.home.arpa",
            "http://llm.internal",
        ] {
            assert_eq!(base_url_refusal(ok), None, "{ok}");
        }
        for refused in [
            "http://api.example.com/v1",
            "http://8.8.8.8",
            "http://172.32.0.1",
            "https://user:pass@api.example.com",
            "ftp://api.example.com",
            "not a url",
        ] {
            assert!(base_url_refusal(refused).is_some(), "{refused}");
        }
    }
}

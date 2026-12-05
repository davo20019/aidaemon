//! Dialing a daemon by key over iroh: an address `iroh://<key>@<relay>`
//! where others are `https://…`, kept in a [`StoredDevice`] like any
//! gateway address. Sign-in, pairing and the link go over it, directly
//! between the devices when the network allows and through a relay (which
//! sees only ciphertext) otherwise.
//!
//! A paired device dials with an endpoint key derived from its own device
//! key, so the daemon ties each session it grants to that endpoint; while
//! pairing, before there is a device key, it dials with a throwaway one.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use aidaemon_remote::tokio_tungstenite::{self, WebSocketStream};
use aidaemon_remote::{
    EndpointId, Relays, RemoteClient, RemoteConnection, RemoteStream, SecretKey, WebSocketError,
};
use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use bytes::Bytes;
use futures::lock::Mutex;
use http_body_util::Full;

pub use aidaemon_remote::RemoteUrl;
/// A message on a [`websocket`].
pub use aidaemon_remote::tokio_tungstenite::tungstenite::Message;

use crate::keystore::StoredDevice;
use crate::signin::{Http, HttpReply, SignInError};

/// The longest reaching a daemon may take before it reads as unreachable.
const DIAL_TIMEOUT: Duration = Duration::from_secs(20);

/// Whether `url` names a daemon by key (`iroh://…`).
pub fn is_remote(url: &str) -> bool {
    RemoteUrl::is_remote(url)
}

/// Which endpoint key dials.
#[derive(Clone)]
pub enum Dialer {
    /// A paired device: the key derived from its device key.
    Device(Box<SecretKey>),
    /// One throwaway key per run. Not for pairing a device: the daemon
    /// records the key that redeemed an offer as the device's endpoint and
    /// admits only that one, so a device pairs with [`Dialer::for_key`]
    /// of the key it keeps.
    Pairing,
}

impl Dialer {
    /// The dialer of a paired `device`.
    pub fn for_device(device: &StoredDevice) -> Result<Self, SignInError> {
        let seed = URL_SAFE_NO_PAD
            .decode(device.secret_key.trim())
            .map_err(|_| SignInError::Refused("the stored device key is damaged".into()))?;
        Ok(Self::Device(Box::new(aidaemon_remote::derive_key(&seed))))
    }

    /// The dialer a device holding `key` dials with, before and after it
    /// pairs: [`Dialer::for_device`] of the device it becomes. Pairing
    /// dials with it, so the key the daemon records for the device (the
    /// one that redeemed the offer) is the key the device signs in from.
    pub fn for_key(key: &crate::signin::DeviceKey) -> Result<Self, SignInError> {
        Self::for_device(&StoredDevice {
            gateway: String::new(),
            device_id: String::new(),
            secret_key: key.secret_b64(),
        })
    }

    /// The dialer with endpoint key `secret` (32 bytes): a browser keeps
    /// one of its own, apart from its signing key.
    pub fn with_key(secret: [u8; 32]) -> Self {
        Self::Device(Box::new(SecretKey::from_bytes(&secret)))
    }

    /// The endpoint key (hex) this dialer dials with, as sign-in names it.
    pub fn endpoint(&self) -> String {
        aidaemon_remote::endpoint_hex(&self.key().public())
    }

    pub(crate) fn key(&self) -> SecretKey {
        match self {
            Self::Device(key) => (**key).clone(),
            Self::Pairing => {
                static THROWAWAY: OnceLock<SecretKey> = OnceLock::new();
                THROWAWAY.get_or_init(SecretKey::generate).clone()
            }
        }
    }
}

/// The endpoint key (hex) a paired `device` dials with, as sign-in names
/// it; `None` when its stored key is damaged.
pub fn device_endpoint(device: &StoredDevice) -> Option<String> {
    let key = Dialer::for_device(device).ok()?.key();
    Some(aidaemon_remote::endpoint_hex(&key.public()))
}

type Key = [u8; 32];

type Clients = Mutex<HashMap<(Key, Relays), Arc<RemoteClient>>>;

/// One endpoint per key and relay set.
fn clients() -> &'static Clients {
    static CLIENTS: OnceLock<Clients> = OnceLock::new();
    CLIENTS.get_or_init(Mutex::default)
}

/// One connection per key and daemon, kept while it is open.
fn connections() -> &'static Mutex<HashMap<(Key, EndpointId), RemoteConnection>> {
    static CONNECTIONS: OnceLock<Mutex<HashMap<(Key, EndpointId), RemoteConnection>>> =
        OnceLock::new();
    CONNECTIONS.get_or_init(Mutex::default)
}

/// Addresses learned outside a daemon's URL, by key: tried beside the
/// URL's relays (a daemon on the same network, tests with no relay).
fn learned() -> &'static std::sync::Mutex<HashMap<EndpointId, aidaemon_remote::EndpointAddr>> {
    static LEARNED: OnceLock<std::sync::Mutex<HashMap<EndpointId, aidaemon_remote::EndpointAddr>>> =
        OnceLock::new();
    LEARNED.get_or_init(Default::default)
}

/// Also dial the daemon `addr.id` at `addr`'s addresses from now on.
pub fn learn(addr: aidaemon_remote::EndpointAddr) {
    learned()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .insert(addr.id, addr);
}

fn parse(url: &str) -> Result<RemoteUrl, SignInError> {
    RemoteUrl::parse(url)
        .ok_or_else(|| SignInError::Refused(format!("not a daemon address: {url}")))
}

/// The open connection to `url`'s daemon, dialing it when there is none.
pub(crate) async fn connection(
    url: &RemoteUrl,
    dialer: &Dialer,
) -> Result<RemoteConnection, SignInError> {
    let key = dialer.key();
    let slot = (key.to_bytes(), url.id);
    let mut open = connections().lock().await;
    if let Some(conn) = open.get(&slot)
        && !conn.is_closed()
    {
        return Ok(conn.clone());
    }
    // The daemon's own relays when it runs them: no other relay learns
    // which devices reach it.
    let relays = url.dial_relays();
    let client = {
        let mut clients = clients().lock().await;
        let client_slot = (slot.0, relays.clone());
        match clients.get(&client_slot) {
            Some(client) => client.clone(),
            None => {
                let client = Arc::new(
                    RemoteClient::bind(key, &relays)
                        .await
                        .map_err(|e| SignInError::Failed(format!("{e:#}")))?,
                );
                clients.insert(client_slot, client.clone());
                client
            }
        }
    };
    let mut addr = url.addr(&relays);
    if let Some(known) = learned()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .get(&url.id)
    {
        addr.addrs.extend(known.addrs.iter().cloned());
    }
    let dialed = match n0_future::time::timeout(DIAL_TIMEOUT, client.connect(addr)).await {
        Ok(Ok(conn)) => Ok(conn),
        Ok(Err(e)) => Err(SignInError::Unreachable(format!("{e:#}"))),
        Err(_) => Err(SignInError::Unreachable(
            "reaching the daemon over iroh timed out".into(),
        )),
    };
    match dialed {
        Ok(conn) => {
            open.insert(slot, conn.clone());
            Ok(conn)
        }
        Err(why) => {
            // An endpoint that could not dial may have lost its relay
            // without knowing it (the network moved, the device slept):
            // the next dial binds a fresh one rather than waiting on it.
            drop_endpoint(slot.0, &relays).await;
            Err(why)
        }
    }
}

/// A stream to `url`'s daemon for a protocol other than the gateway's
/// (`aidaemon_remote::SSH_ALPN`, `SSH_TERMINALS_ALPN`), on an endpoint of
/// its own (a one-shot `ssh-proxy`, say). Keep the client as long as the
/// stream: closing it ends the stream.
pub async fn open_protocol(
    url: &str,
    dialer: &Dialer,
    alpn: &[u8],
) -> Result<(RemoteStream, RemoteClient), SignInError> {
    let daemon = parse(url)?;
    let relays = daemon.dial_relays();
    let client = RemoteClient::bind(dialer.key(), &relays)
        .await
        .map_err(|e| SignInError::Failed(format!("{e:#}")))?;
    let conn = match n0_future::time::timeout(DIAL_TIMEOUT, client.connect_url_with(&daemon, alpn))
        .await
    {
        Ok(Ok(conn)) => conn,
        Ok(Err(e)) => return Err(SignInError::Unreachable(format!("{e:#}"))),
        Err(_) => {
            return Err(SignInError::Unreachable(
                "reaching the daemon over iroh timed out".into(),
            ));
        }
    };
    let stream = conn
        .open_stream()
        .await
        .map_err(|e| SignInError::Failed(format!("{e:#}")))?;
    Ok((stream, client))
}

/// Close the endpoint `key` dials with on `relays`, if one is bound: its
/// connections end and a dial in flight on it fails at once; the next call
/// binds a fresh endpoint.
async fn drop_endpoint(key: Key, relays: &Relays) {
    let client = clients().lock().await.remove(&(key, relays.clone()));
    if let Some(client) = client {
        n0_future::task::spawn(async move { client.close().await });
    }
}

/// Start over with `url`'s daemon: close the endpoint that reaches it (so a
/// dial waiting on a dead relay link fails now instead of at
/// `DIAL_TIMEOUT`) and forget its connection; the next call dials afresh.
/// For when the link dropped, or the page or device woke while it was
/// still dialing.
pub async fn reset(url: &str, dialer: &Dialer) -> Result<(), SignInError> {
    let daemon = parse(url)?;
    drop_endpoint(dialer.key().to_bytes(), &daemon.dial_relays()).await;
    forget(&daemon, dialer).await;
    Ok(())
}

/// Dial `url`'s daemon ahead of the first request, so the relay and the
/// connection are up by then: a page that loads knowing the daemon's address
/// starts this before its app has started. A connection already open is
/// kept; a request made meanwhile waits for this dial and takes it.
pub async fn dial(url: &str, dialer: &Dialer) -> Result<(), SignInError> {
    connection(&parse(url)?, dialer).await.map(drop)
}

/// Forget the connection to `url`'s daemon, so the next call dials again.
pub(crate) async fn forget(url: &RemoteUrl, dialer: &Dialer) {
    connections()
        .lock()
        .await
        .remove(&(dialer.key().to_bytes(), url.id));
}

/// The path the open connection to `url`'s daemon uses now (`None`: no
/// open connection, or no path chosen yet). Dials nothing.
pub async fn path(url: &str, dialer: &Dialer) -> Option<aidaemon_remote::PathKind> {
    let daemon = RemoteUrl::parse(url)?;
    let open = connections().lock().await;
    open.get(&(dialer.key().to_bytes(), daemon.id))
        .filter(|conn| !conn.is_closed())
        .and_then(RemoteConnection::path)
}

/// The path and query of `url` (`iroh://key@relay/client/v1/…`).
fn path_of(url: &str) -> &str {
    let rest = url.split_once("://").map_or(url, |(_, rest)| rest);
    rest.find('/').map_or("/", |at| &rest[at..])
}

/// Sign-in and pairing's HTTP, over iroh to one daemon.
#[derive(Clone)]
pub struct RemoteHttp {
    url: RemoteUrl,
    dialer: Dialer,
}

impl RemoteHttp {
    /// HTTP to the daemon at `gateway` (`iroh://…`) as `dialer`.
    pub fn new(gateway: &str, dialer: Dialer) -> Result<Self, SignInError> {
        Ok(Self {
            url: parse(gateway)?,
            dialer,
        })
    }

    async fn call(&self, request: http::Request<Full<Bytes>>) -> Result<HttpReply, SignInError> {
        let conn = connection(&self.url, &self.dialer).await?;
        match conn.send(request).await {
            Ok(response) => Ok(HttpReply {
                status: response.status().as_u16(),
                body: String::from_utf8_lossy(response.body()).into_owned(),
            }),
            Err(error) => {
                forget(&self.url, &self.dialer).await;
                Err(SignInError::Unreachable(format!("{error:#}")))
            }
        }
    }
}

impl Http for RemoteHttp {
    async fn post_json(&self, url: &str, body: String) -> Result<HttpReply, SignInError> {
        let request = http::Request::post(path_of(url))
            .header("content-type", "application/json")
            .body(Full::new(Bytes::from(body)))
            .map_err(|e| SignInError::Failed(e.to_string()))?;
        self.call(request).await
    }

    async fn get(&self, url: &str) -> Result<HttpReply, SignInError> {
        let request = http::Request::get(path_of(url))
            .body(Full::default())
            .map_err(|e| SignInError::Failed(e.to_string()))?;
        self.call(request).await
    }

    async fn sleep(&self, duration: Duration) {
        n0_future::time::sleep(duration).await;
    }
}

/// Send `request` (its URI a path, e.g. `/client/v1/files/…`) to the
/// daemon at `gateway` (`iroh://…`) as `dialer`, and read the whole reply.
pub async fn send(
    gateway: &str,
    dialer: &Dialer,
    request: http::Request<Full<Bytes>>,
) -> Result<http::Response<Bytes>, SignInError> {
    let daemon = parse(gateway)?;
    let conn = connection(&daemon, dialer).await?;
    match conn.send(request).await {
        Ok(response) => Ok(response),
        Err(error) => {
            forget(&daemon, dialer).await;
            Err(SignInError::Unreachable(format!("{error:#}")))
        }
    }
}

/// Open the client socket at `url` (`iroh://…/client/v1/ws`) with `token`.
/// A refused token is [`SignInError::Refused`].
pub async fn websocket(
    url: &str,
    token: &str,
    dialer: &Dialer,
) -> Result<WebSocketStream<RemoteStream>, SignInError> {
    let mut headers = http::HeaderMap::new();
    headers.insert(
        http::header::AUTHORIZATION,
        format!("Bearer {token}")
            .parse()
            .map_err(|_| SignInError::Failed("the token is not a header value".into()))?,
    );
    websocket_with(url, &headers, dialer).await
}

/// Open a WebSocket at `url` (`iroh://…/client/v1/…`) with `headers`; a
/// 401 is [`SignInError::Refused`].
pub async fn websocket_with(
    url: &str,
    headers: &http::HeaderMap,
    dialer: &Dialer,
) -> Result<WebSocketStream<RemoteStream>, SignInError> {
    let daemon = parse(url)?;
    let conn = connection(&daemon, dialer).await?;
    match conn.websocket(path_of(url), headers).await {
        Ok(socket) => Ok(socket),
        Err(WebSocketError::Handshake(tokio_tungstenite::tungstenite::Error::Http(response)))
            if response.status().as_u16() == 401 =>
        {
            Err(SignInError::Refused(
                "the daemon refused this client's token".into(),
            ))
        }
        Err(error) => {
            forget(&daemon, dialer).await;
            Err(SignInError::Unreachable(error.to_string()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A device pairs from the endpoint key it signs in from afterwards:
    /// the daemon admits only the key that redeemed its offer.
    #[test]
    fn a_device_pairs_from_the_key_it_signs_in_from() {
        let key = crate::signin::DeviceKey::generate();
        let paired = StoredDevice {
            gateway: "iroh://synthetic@relay.example.invalid".into(),
            device_id: "dv-synthetic-1".into(),
            secret_key: key.secret_b64(),
        };
        assert_eq!(
            Dialer::for_key(&key).unwrap().endpoint(),
            Dialer::for_device(&paired).unwrap().endpoint()
        );
    }

    /// A dial that cannot get anywhere (its only relay does not exist)
    /// waits out its timeout; `reset` ends it at once.
    #[tokio::test]
    async fn reset_ends_a_dial_in_flight() {
        let daemon = SecretKey::from_bytes(&[3; 32]).public();
        let url = format!("iroh://{daemon}@relay.example.invalid");
        let dialer = Dialer::with_key([7; 32]);
        let dialing = tokio::spawn({
            let (url, dialer) = (url.clone(), dialer.clone());
            async move { dial(&url, &dialer).await }
        });
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert!(!dialing.is_finished(), "the dial should still be waiting");
        reset(&url, &dialer).await.unwrap();
        let ended = tokio::time::timeout(Duration::from_secs(5), dialing)
            .await
            .expect("reset ends the dial")
            .unwrap();
        assert!(ended.is_err());
    }

    #[test]
    fn the_path_follows_the_authority() {
        assert_eq!(
            path_of("iroh://k@relay.example.invalid/client/v1/ws"),
            "/client/v1/ws"
        );
        assert_eq!(path_of("iroh://k@relay.example.invalid"), "/");
        assert_eq!(
            path_of("iroh://k/client/v1/enrollments/of-1"),
            "/client/v1/enrollments/of-1"
        );
    }

    #[test]
    fn a_device_dials_with_a_key_of_its_own() {
        let device = |secret: &str| StoredDevice {
            gateway: "iroh://unused".into(),
            device_id: "dev-synthetic-1".into(),
            secret_key: secret.into(),
        };
        let a = crate::signin::DeviceKey::generate().secret_b64();
        let b = crate::signin::DeviceKey::generate().secret_b64();
        let key = |secret: &str| Dialer::for_device(&device(secret)).unwrap().key().public();
        assert_eq!(key(&a), key(&a));
        assert_ne!(key(&a), key(&b));
        assert!(Dialer::for_device(&device("!!")).is_err());
    }
}

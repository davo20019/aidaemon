//! Device-key sign-in: pair once (redeem an offer with a fresh P-256
//! public key, wait for the owner to confirm),
//! then on each connection ask for a challenge, sign
//! [`challenge_message_v2`] for the daemon it dialed and trade the
//! signature for a 15-minute
//! [`AccessGrant`], renewed before it runs out.

use std::time::Duration;

use aidaemon_client_protocol::{
    AccessGrant, Challenge, ChallengeRequest, ClientKind, Enrollment, EnrollmentState,
    RedeemRequest, ServerFrame, SessionRequest, SocketSignIn, challenge_message_v2,
    sign_in_audience, socket_sign_in_message,
};
use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use p256::ecdsa::signature::Signer as _;
use p256::ecdsa::{Signature, SigningKey};
use p256::elliptic_curve::Generate;

use crate::keystore::StoredDevice;

/// A grant this close to its end is renewed before it is used.
pub const RENEW_BEFORE: Duration = Duration::from_secs(60);

/// A device's private key.
#[derive(Clone)]
pub struct DeviceKey(SigningKey);

impl std::fmt::Debug for DeviceKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DeviceKey(<redacted>)")
    }
}

impl DeviceKey {
    pub fn generate() -> Self {
        Self(SigningKey::generate_from_rng(&mut rand::rng()))
    }

    /// The key a stored identity holds.
    pub fn from_stored(device: &StoredDevice) -> anyhow::Result<Self> {
        let bytes = URL_SAFE_NO_PAD.decode(device.secret_key.trim())?;
        Ok(Self(SigningKey::from_slice(&bytes).map_err(|_| {
            anyhow::anyhow!("the stored device key is not a P-256 key")
        })?))
    }

    /// The private scalar, base64url, as a [`StoredDevice`] keeps it.
    pub fn secret_b64(&self) -> String {
        URL_SAFE_NO_PAD.encode(self.0.to_bytes())
    }

    /// The public key as the gateway takes it: SEC1 uncompressed, base64url.
    pub fn public_key_b64(&self) -> String {
        URL_SAFE_NO_PAD.encode(self.0.verifying_key().to_sec1_point(false).as_bytes())
    }

    /// The signature (`r || s`, base64url) the gateway checks for a
    /// challenge from the daemon `audience` names ([`sign_in_audience`]),
    /// asked for with `endpoint`.
    pub fn sign_challenge(
        &self,
        challenge: &Challenge,
        audience: &str,
        endpoint: Option<&str>,
    ) -> String {
        let signature: Signature = self.0.sign(
            challenge_message_v2(
                &challenge.challenge_id,
                &challenge.nonce,
                audience,
                endpoint,
            )
            .as_bytes(),
        );
        URL_SAFE_NO_PAD.encode(signature.to_bytes())
    }
}

/// Why signing in did not work.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SignInError {
    /// Nothing answered at the gateway's address (the daemon is not
    /// running, or the address is wrong).
    Unreachable(String),
    /// The gateway refused the device (unknown, revoked, a bad signature):
    /// pairing again is the way back.
    Refused(String),
    /// Anything else (a server error, a malformed reply); worth retrying.
    Failed(String),
}

impl std::fmt::Display for SignInError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unreachable(why) => write!(f, "the daemon did not answer ({why})"),
            Self::Refused(why) => write!(f, "the daemon refused this device: {why}"),
            Self::Failed(why) => write!(f, "sign-in failed: {why}"),
        }
    }
}

impl std::error::Error for SignInError {}

/// A reply as the sign-in code reads it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpReply {
    pub status: u16,
    pub body: String,
}

/// The few HTTP calls sign-in and pairing make, so any client can bring its
/// own network stack (reqwest natively, a UI framework's `fetch` in a
/// browser). Futures need not be `Send`.
pub trait Http {
    /// POST a JSON body. A failure to reach the gateway at all is
    /// [`SignInError::Unreachable`].
    fn post_json(
        &self,
        url: &str,
        body: String,
    ) -> impl std::future::Future<Output = Result<HttpReply, SignInError>>;
    fn get(&self, url: &str) -> impl std::future::Future<Output = Result<HttpReply, SignInError>>;
    /// Wait `duration` (between pairing polls).
    fn sleep(&self, duration: Duration) -> impl std::future::Future<Output = ()>;
    /// The daemon a sign-in at `gateway` names ([`sign_in_audience`]): the
    /// one the device means to reach, so a challenge another daemon relays
    /// is useless there. A client whose requests go somewhere other than
    /// `gateway` names (a page whose service worker carries them over
    /// iroh) answers with the daemon they really reach.
    fn audience(&self, gateway: &str) -> Option<String> {
        sign_in_audience(gateway)
    }
}

/// POST `body` to `base + path` and read a `T`, or the gateway's error.
async fn post<B: serde::Serialize, T: serde::de::DeserializeOwned>(
    http: &impl Http,
    base: &str,
    path: &str,
    body: &B,
) -> Result<T, SignInError> {
    let body = serde_json::to_string(body).map_err(|e| SignInError::Failed(e.to_string()))?;
    read(
        http.post_json(&format!("{}{path}", base.trim_end_matches('/')), body)
            .await?,
    )
}

/// A gateway reply as a `T`, or as the error it names.
pub fn read<T: serde::de::DeserializeOwned>(reply: HttpReply) -> Result<T, SignInError> {
    if (200..300).contains(&reply.status) {
        return serde_json::from_str(&reply.body).map_err(|e| SignInError::Failed(e.to_string()));
    }
    let message = match serde_json::from_str::<ServerFrame>(&reply.body) {
        Ok(ServerFrame::Error { error, .. }) => error.message,
        _ => format!("HTTP {}", reply.status),
    };
    if (400..500).contains(&reply.status) {
        Err(SignInError::Refused(message))
    } else {
        Err(SignInError::Failed(message))
    }
}

/// What signs a sign-in challenge: a [`DeviceKey`] held in memory, or a key
/// the platform keeps and never hands out (a browser's non-extractable
/// WebCrypto key).
pub trait Signer {
    /// The signature (`r || s`, base64url) of `message`.
    fn sign(&self, message: &str)
    -> impl std::future::Future<Output = Result<String, SignInError>>;
}

impl Signer for DeviceKey {
    async fn sign(&self, message: &str) -> Result<String, SignInError> {
        let signature: Signature = self.0.sign(message.as_bytes());
        Ok(URL_SAFE_NO_PAD.encode(signature.to_bytes()))
    }
}

/// The sign-in a socket's upgrade carries to the daemon at peer-to-peer
/// address `daemon_url` (`iroh://<key>@…`), from endpoint key `endpoint`
/// (hex), for `device_id` at `now_ms` (protocol 1.48): the JSON for
/// [`aidaemon_client_protocol::SOCKET_SIGN_IN_HEADER`]. It signs in and
/// opens the socket in one round trip; a daemon that refuses it answers
/// 401, and the device signs in with a challenge instead.
pub async fn socket_sign_in(
    daemon_url: &str,
    endpoint: &str,
    device_id: &str,
    now_ms: u64,
    signer: &impl Signer,
) -> Result<String, SignInError> {
    let daemon = daemon_key(daemon_url)
        .ok_or_else(|| SignInError::Failed(format!("not a daemon address: {daemon_url}")))?;
    let endpoint = endpoint.trim().to_ascii_lowercase();
    if !is_key_hex(&endpoint) {
        return Err(SignInError::Failed("the endpoint key is malformed".into()));
    }
    // 122 random bits, never used again.
    let nonce = uuid::Uuid::new_v4().simple().to_string();
    let signature = signer
        .sign(&socket_sign_in_message(
            &daemon, &endpoint, device_id, now_ms, &nonce,
        ))
        .await?;
    serde_json::to_string(&SocketSignIn {
        device_id: device_id.to_owned(),
        issued_at_ms: now_ms,
        nonce,
        signature,
    })
    .map_err(|e| SignInError::Failed(e.to_string()))
}

/// The daemon's endpoint key (64 lowercase hex digits) in its peer-to-peer
/// address `iroh://<key>@<relay>` (a machine format of our own).
fn daemon_key(url: &str) -> Option<String> {
    let key = url
        .split_once("://")?
        .1
        .split(['@', '/'])
        .next()?
        .to_ascii_lowercase();
    is_key_hex(&key).then_some(key)
}

fn is_key_hex(text: &str) -> bool {
    text.len() == 64 && text.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Sign device `device_id` in at `gateway` over `http`, with `signer`.
pub async fn sign_in_as(
    http: &impl Http,
    gateway: &str,
    device_id: &str,
    signer: &impl Signer,
) -> Result<AccessGrant, SignInError> {
    sign_in_from(http, gateway, device_id, signer, None).await
}

/// [`sign_in_as`], naming the endpoint key the device dials the daemon's
/// peer-to-peer address with, so that address admits it from now on.
async fn sign_in_from(
    http: &impl Http,
    gateway: &str,
    device_id: &str,
    signer: &impl Signer,
    endpoint: Option<String>,
) -> Result<AccessGrant, SignInError> {
    refuse_plaintext(gateway)?;
    let audience = http.audience(gateway).ok_or_else(|| {
        SignInError::Refused(format!(
            "{gateway} is not an address a device can sign in at"
        ))
    })?;
    let challenge: Challenge = post(
        http,
        gateway,
        "/client/v1/sessions/challenge",
        &ChallengeRequest {
            device_id: device_id.to_owned(),
            endpoint: endpoint.clone(),
        },
    )
    .await?;
    let signature = signer
        .sign(&challenge_message_v2(
            &challenge.challenge_id,
            &challenge.nonce,
            &audience,
            endpoint.as_deref(),
        ))
        .await?;
    post(
        http,
        gateway,
        "/client/v1/sessions",
        &SessionRequest {
            signature,
            challenge_id: challenge.challenge_id,
            audience: Some(audience),
        },
    )
    .await
}

/// Sign `device` in over `http`: a challenge, its signature, a grant.
pub async fn sign_in_with(
    http: &impl Http,
    device: &StoredDevice,
) -> Result<AccessGrant, SignInError> {
    let key = DeviceKey::from_stored(device).map_err(|e| SignInError::Refused(e.to_string()))?;
    #[cfg(feature = "dial")]
    let endpoint = crate::remote::device_endpoint(device);
    #[cfg(not(feature = "dial"))]
    let endpoint = None;
    sign_in_from(http, &device.gateway, &device.device_id, &key, endpoint).await
}

/// What a pairing needs: the offer from the owner's `/pair_device` or
/// `aidaemon pair`, and how the device should be known.
#[derive(Debug, Clone)]
pub struct PairRequest {
    /// The gateway's HTTP base.
    pub gateway: String,
    pub offer_id: String,
    pub code: String,
    pub device_name: String,
    pub device_kind: ClientKind,
    /// The daemon's fingerprint from the pairing link; checked against the
    /// redeem reply when given.
    pub fingerprint: Option<String>,
}

/// Set to allow an unencrypted `http://` gateway on another computer (a
/// test network): the pairing code, sign-in and every message would cross
/// it in the clear.
pub const ALLOW_PLAINTEXT_ENV: &str = "AIDAEMON_ALLOW_PLAINTEXT_GATEWAY";

/// Refuse `gateway` when it is unencrypted (`http://`, `ws://`) and not on
/// this computer, unless [`ALLOW_PLAINTEXT_ENV`] is set: anyone on the way
/// would read the pairing code, the sign-in and the token. Loopback, HTTPS
/// and peer-to-peer (`iroh://`, encrypted end to end) addresses pass.
pub fn refuse_plaintext(gateway: &str) -> Result<(), SignInError> {
    let scheme = gateway
        .trim()
        .split_once("://")
        .map(|(scheme, _)| scheme.to_ascii_lowercase());
    let plaintext = matches!(scheme.as_deref(), Some("http" | "ws"));
    if !plaintext || aidaemon_client_protocol::is_loopback_url(gateway) {
        return Ok(());
    }
    if std::env::var_os(ALLOW_PLAINTEXT_ENV).is_some() {
        return Ok(());
    }
    Err(SignInError::Refused(format!(
        "{gateway} is not encrypted, so the pairing code and everything after it would \
         cross the network in the clear. Use the daemon's https:// or iroh:// address \
         (or set {ALLOW_PLAINTEXT_ENV}=1 on a network you trust)."
    )))
}

/// Redeem the offer with `public_key` (SEC1 uncompressed, base64url), then
/// wait (polling every `poll`) until the owner approves. Returns the device
/// id the gateway gave.
pub async fn redeem_and_wait(
    http: &impl Http,
    request: &PairRequest,
    public_key: String,
    poll: Duration,
) -> anyhow::Result<String> {
    refuse_plaintext(&request.gateway)?;
    let mut enrollment: Enrollment = post(
        http,
        &request.gateway,
        "/client/v1/enrollments/redeem",
        &RedeemRequest {
            offer_id: request.offer_id.clone(),
            code: request.code.clone(),
            device_name: request.device_name.clone(),
            device_kind: request.device_kind,
            public_key,
            scopes: Vec::new(),
        },
    )
    .await?;
    if let Some(expected) = &request.fingerprint
        && &enrollment.fingerprint != expected
    {
        anyhow::bail!("this is not the daemon the pairing code came from");
    }
    while matches!(
        enrollment.state,
        EnrollmentState::Open | EnrollmentState::Pending
    ) {
        http.sleep(poll).await;
        let url = format!(
            "{}/client/v1/enrollments/{}",
            request.gateway.trim_end_matches('/'),
            request.offer_id
        );
        enrollment = read(http.get(&url).await?)?;
    }
    match (enrollment.state, enrollment.device_id) {
        (EnrollmentState::Approved, Some(device_id)) => Ok(device_id),
        (state, _) => anyhow::bail!("the pairing ended {state:?}"),
    }
}

/// Pair over `http` with a new in-memory key. Returns the identity to keep.
pub async fn pair_with(
    http: &impl Http,
    request: &PairRequest,
    poll: Duration,
) -> anyhow::Result<StoredDevice> {
    pair_with_key(http, request, DeviceKey::generate(), poll).await
}

/// Pair over `http` as `key`: over iroh, `http` dials with that key's
/// endpoint ([`crate::remote::Dialer::for_key`]), the one the daemon then
/// admits. Returns the identity to keep.
pub async fn pair_with_key(
    http: &impl Http,
    request: &PairRequest,
    key: DeviceKey,
    poll: Duration,
) -> anyhow::Result<StoredDevice> {
    let device_id = redeem_and_wait(http, request, key.public_key_b64(), poll).await?;
    Ok(StoredDevice {
        gateway: request.gateway.trim_end_matches('/').to_string(),
        device_id,
        secret_key: key.secret_b64(),
    })
}

/// A grant kept between connections and renewed when it nears its end.
#[derive(Debug, Default)]
pub struct GrantCache {
    grant: Option<AccessGrant>,
}

impl GrantCache {
    /// A token good for at least [`RENEW_BEFORE`], signing in again over
    /// `http` when the one held is older.
    pub async fn token_with(
        &mut self,
        http: &impl Http,
        device: &StoredDevice,
        now_ms: u64,
    ) -> Result<String, SignInError> {
        let margin = u64::try_from(RENEW_BEFORE.as_millis()).unwrap_or(60_000);
        if let Some(grant) = &self.grant
            && grant.expires_at_ms > now_ms.saturating_add(margin)
        {
            return Ok(grant.access_token.clone());
        }
        let grant = sign_in_with(http, device).await?;
        let token = grant.access_token.clone();
        self.grant = Some(grant);
        Ok(token)
    }

    /// [`GrantCache::token_with`] for a key the platform keeps: `device`'s
    /// gateway and id, signed by `signer`.
    pub async fn token_signed(
        &mut self,
        http: &impl Http,
        device: &StoredDevice,
        signer: &impl Signer,
        now_ms: u64,
    ) -> Result<String, SignInError> {
        let margin = u64::try_from(RENEW_BEFORE.as_millis()).unwrap_or(60_000);
        if let Some(grant) = &self.grant
            && grant.expires_at_ms > now_ms.saturating_add(margin)
        {
            return Ok(grant.access_token.clone());
        }
        let grant = sign_in_as(http, &device.gateway, &device.device_id, signer).await?;
        let token = grant.access_token.clone();
        self.grant = Some(grant);
        Ok(token)
    }

    /// Forget the grant (the gateway refused it).
    pub fn drop_grant(&mut self) {
        self.grant = None;
    }
}

#[cfg(feature = "native")]
pub use native::*;

/// reqwest and tokio: what the terminal UI and the nsh app's desktop and
/// terminal builds use.
#[cfg(feature = "native")]
mod native {
    use super::*;

    impl Http for reqwest::Client {
        async fn post_json(&self, url: &str, body: String) -> Result<HttpReply, SignInError> {
            let response = self
                .post(url)
                .header("content-type", "application/json")
                .body(body)
                .send()
                .await
                .map_err(classify)?;
            reply(response).await
        }

        async fn get(&self, url: &str) -> Result<HttpReply, SignInError> {
            reply(self.get(url).send().await.map_err(classify)?).await
        }

        async fn sleep(&self, duration: Duration) {
            tokio::time::sleep(duration).await;
        }
    }

    fn classify(error: reqwest::Error) -> SignInError {
        let why = with_causes(&error);
        if error.is_connect() || error.is_timeout() {
            SignInError::Unreachable(why)
        } else {
            SignInError::Failed(why)
        }
    }

    /// `error` with what caused it ("error sending request: … : connection
    /// refused"): reqwest's own words alone do not say why.
    fn with_causes(error: &dyn std::error::Error) -> String {
        let mut text = error.to_string();
        let mut cause = error.source();
        while let Some(next) = cause {
            let more = next.to_string();
            if !text.contains(&more) {
                text.push_str(": ");
                text.push_str(&more);
            }
            cause = next.source();
        }
        text
    }

    async fn reply(response: reqwest::Response) -> Result<HttpReply, SignInError> {
        let status = response.status().as_u16();
        let body = response.text().await.map_err(classify)?;
        Ok(HttpReply { status, body })
    }

    /// Sign `device` in: a challenge, its signature, a grant.
    pub async fn sign_in(
        http: &reqwest::Client,
        device: &StoredDevice,
    ) -> Result<AccessGrant, SignInError> {
        sign_in_with(http, device).await
    }

    /// Pair: redeem the offer with a new key, then wait (polling every
    /// `poll`) until the owner approves. Returns the identity to keep.
    pub async fn pair(
        http: &reqwest::Client,
        request: &PairRequest,
        poll: Duration,
    ) -> anyhow::Result<StoredDevice> {
        pair_with(http, request, poll).await
    }

    impl GrantCache {
        /// [`GrantCache::token_with`] over reqwest.
        pub async fn token(
            &mut self,
            http: &reqwest::Client,
            device: &StoredDevice,
            now_ms: u64,
        ) -> Result<String, SignInError> {
            self.token_with(http, device, now_ms).await
        }
    }
}

#[cfg(feature = "native")]
pub(crate) fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_socket_sign_in_signs_the_message_the_daemon_checks() {
        use p256::ecdsa::signature::Verifier as _;
        let key = DeviceKey::generate();
        let daemon = "AB".repeat(32);
        let endpoint = "cd".repeat(32);
        let text = socket_sign_in(
            &format!("iroh://{daemon}@relay.example.test"),
            &endpoint,
            "dev-synthetic-1",
            1_767_225_600_000,
            &key,
        )
        .await
        .unwrap();
        let proof: SocketSignIn = serde_json::from_str(&text).unwrap();
        assert_eq!(proof.device_id, "dev-synthetic-1");
        assert_eq!(proof.issued_at_ms, 1_767_225_600_000);
        assert_eq!(proof.nonce.len(), 32);
        let signature =
            Signature::from_slice(&URL_SAFE_NO_PAD.decode(&proof.signature).unwrap()).unwrap();
        let message = socket_sign_in_message(
            &daemon.to_lowercase(),
            &endpoint,
            "dev-synthetic-1",
            proof.issued_at_ms,
            &proof.nonce,
        );
        assert!(
            key.0
                .verifying_key()
                .verify(message.as_bytes(), &signature)
                .is_ok()
        );
        // Each is new.
        let again: SocketSignIn = serde_json::from_str(
            &socket_sign_in(
                &format!("iroh://{daemon}@relay.example.test"),
                &endpoint,
                "dev-synthetic-1",
                1_767_225_600_000,
                &key,
            )
            .await
            .unwrap(),
        )
        .unwrap();
        assert_ne!(again.nonce, proof.nonce);
        // Not a daemon address, or a damaged endpoint key: nothing to sign.
        for (url, endpoint) in [
            ("http://127.0.0.1:8788", endpoint.as_str()),
            ("iroh://short@relay.example.test", endpoint.as_str()),
        ] {
            assert!(socket_sign_in(url, endpoint, "d", 1, &key).await.is_err());
        }
        assert!(
            socket_sign_in(&format!("iroh://{daemon}@r"), "zz", "d", 1, &key)
                .await
                .is_err()
        );
    }

    #[test]
    fn a_key_survives_the_store_and_signs_what_the_gateway_checks() {
        let key = DeviceKey::generate();
        let stored = StoredDevice {
            gateway: "http://127.0.0.1:1".into(),
            device_id: "dev-synthetic-1".into(),
            secret_key: key.secret_b64(),
        };
        let back = DeviceKey::from_stored(&stored).unwrap();
        assert_eq!(back.public_key_b64(), key.public_key_b64());
        let challenge = Challenge {
            challenge_id: "c1".into(),
            nonce: "n1".into(),
            expires_at_ms: 1,
        };
        let signature = URL_SAFE_NO_PAD
            .decode(back.sign_challenge(&challenge, "http://127.0.0.1:1", None))
            .unwrap();
        assert_eq!(signature.len(), 64);
        let public = URL_SAFE_NO_PAD.decode(key.public_key_b64()).unwrap();
        let verifying = p256::ecdsa::VerifyingKey::from_sec1_bytes(&public).unwrap();
        use p256::ecdsa::signature::Verifier;
        verifying
            .verify(
                challenge_message_v2("c1", "n1", "http://127.0.0.1:1", None).as_bytes(),
                &Signature::from_slice(&signature).unwrap(),
            )
            .unwrap();
        assert!(!format!("{key:?}").contains(&key.secret_b64()));
    }

    #[cfg(feature = "native")]
    #[tokio::test]
    async fn a_gateway_that_is_not_there_is_unreachable() {
        let stored = StoredDevice {
            gateway: "http://127.0.0.1:9".into(),
            device_id: "dev-synthetic-1".into(),
            secret_key: DeviceKey::generate().secret_b64(),
        };
        let error = sign_in(&reqwest::Client::new(), &stored).await.unwrap_err();
        assert!(matches!(error, SignInError::Unreachable(_)), "{error:?}");
    }
}

/// A pairing link's parts: the gateway's HTTP base, the offer, its code
/// and the daemon's fingerprint. Read from the web link
/// (`http://host/client/v1/next/#offer=…&code=…&fp=…`), an
/// `aidaemon-pair:?gateway=…` link or the gateway's pairing page's
/// (`https://host/client/v1/pair#gateway=…`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PairingLink {
    pub gateway: String,
    pub offer_id: String,
    pub code: String,
    pub fingerprint: Option<String>,
    /// The daemon's peer-to-peer address (`iroh://<key>@<relay>`), when it
    /// offers remote access: reachable from anywhere, unlike a loopback
    /// `gateway`.
    pub remote: Option<String>,
}

impl PairingLink {
    pub fn parse(link: &str) -> Option<Self> {
        let link = link.trim();
        let (base, query) = if let Some(rest) = link.strip_prefix("aidaemon-pair:?") {
            (None, rest)
        } else {
            let (url, fragment) = link.split_once('#')?;
            (Some(crate::machine::http_base(url)), fragment)
        };
        let mut gateway = base;
        let (mut offer, mut code, mut fp, mut remote) = (None, None, None, None);
        for pair in query.split('&') {
            let (key, value) = pair.split_once('=')?;
            let value = percent_decode(value);
            match key {
                "gateway" => gateway = Some(value.trim_end_matches('/').to_owned()),
                "offer" => offer = Some(value),
                "code" => code = Some(value),
                "fp" => fp = Some(value),
                "remote" => remote = Some(value),
                _ => {}
            }
        }
        Some(Self {
            gateway: gateway?,
            offer_id: offer?,
            code: code?,
            fingerprint: fp,
            remote,
        })
    }
}

/// `text` with its `%XX` escapes decoded.
pub fn percent_decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let Ok(byte) = u8::from_str_radix(&text[i + 1..i + 3], 16)
        {
            out.push(byte);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[cfg(test)]
mod pairing_link_tests {
    use super::PairingLink;

    #[test]
    fn an_unencrypted_gateway_elsewhere_is_refused() {
        use super::refuse_plaintext;
        assert!(refuse_plaintext("http://127.0.0.1:8788").is_ok());
        assert!(refuse_plaintext("http://localhost:8788").is_ok());
        assert!(refuse_plaintext("https://app.example.com").is_ok());
        assert!(refuse_plaintext(&format!("iroh://{}@relay.example.test", "a".repeat(64))).is_ok());
        if std::env::var_os(super::ALLOW_PLAINTEXT_ENV).is_none() {
            assert!(refuse_plaintext("http://192.0.2.10:8788").is_err());
            assert!(refuse_plaintext("HTTP://daemon.example.com").is_err());
        }
    }

    #[test]
    fn both_pairing_link_forms_read_back() {
        let web = PairingLink::parse(
            "http://127.0.0.1:8788/client/v1/next/#offer=of-1&code=K7Q2-9FZD&fp=abc",
        )
        .unwrap();
        assert_eq!(web.gateway, "http://127.0.0.1:8788");
        assert_eq!(
            (web.offer_id.as_str(), web.code.as_str()),
            ("of-1", "K7Q2-9FZD")
        );
        let app = PairingLink::parse(
            "aidaemon-pair:?gateway=https%3A%2F%2Fd.example.invalid&offer=of-2&code=AB&fp=f",
        )
        .unwrap();
        assert_eq!(app.gateway, "https://d.example.invalid");
        let page = PairingLink::parse(
            "https://d.example.invalid/client/v1/pair#gateway=https%3A%2F%2Fd.example.invalid&offer=of-3&code=CD&fp=f",
        )
        .unwrap();
        assert_eq!(page.gateway, "https://d.example.invalid");
        assert_eq!(page.offer_id, "of-3");
        assert_eq!(page.remote, None);
        let remote = PairingLink::parse(
            "aidaemon-pair:?gateway=http%3A%2F%2F127.0.0.1%3A8788&offer=of-4&code=EF&fp=f&remote=iroh%3A%2F%2Fk%40relay.example.invalid",
        )
        .unwrap();
        assert_eq!(remote.gateway, "http://127.0.0.1:8788");
        assert_eq!(
            remote.remote.as_deref(),
            Some("iroh://k@relay.example.invalid")
        );
        assert!(PairingLink::parse("hello").is_none());
    }
}

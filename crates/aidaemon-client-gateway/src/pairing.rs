//! Pairing devices and their short-lived access tokens.
//!
//! The owner makes a single-use offer (a code and a link, valid ten
//! minutes); a device redeems it with its P-256 public key; the owner
//! confirms on a chat they already use (an approval card through the hub)
//! or, for an offer made at the terminal, there. Each connection proves the
//! key by signing a challenge and gets a 15-minute access token carrying
//! the device's scopes and risk ceiling. Over a peer-to-peer transport a
//! socket's upgrade may carry the proof instead ([`Pairing::sign_in_socket`]):
//! the device signs its own time and a random value, bound to this daemon
//! and its endpoint key, and the daemon takes each such proof once. Revoking a device ends its tokens
//! and its open sockets at once.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use aidaemon_channels::hub::ApprovalRequest;
use aidaemon_client_protocol::{
    ALL_SCOPES, AccessGrant, Challenge, ClientKind, DeviceInfo, EinkAccess, Enrollment,
    EnrollmentState, ErrorCode, HEADSET_SCOPES, PairingOffer, ProtocolError, RedeemRequest, Risk,
    SOCKET_SIGN_IN_MAX_AGE_MS, SOCKET_SIGN_IN_MAX_AHEAD_MS, Scope, SocketSignIn, challenge_message,
    challenge_message_v2, is_loopback_url, pairing_grants_shell, sign_in_audience,
    socket_sign_in_message,
};
use aidaemon_store_sqlite::{DeviceRow, PairingRow, SqliteClientEventLog};
use aidaemon_tools::command_risk::{PermissionMode, RiskLevel};
use aidaemon_tools::semantics::{ApprovalKind, ApprovalResponse};
use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use p256::ecdsa::signature::Verifier;
use p256::ecdsa::{Signature, VerifyingKey};
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

use crate::bus::now_ms;

const OFFER_TTL: Duration = Duration::from_secs(10 * 60);
const CHALLENGE_TTL: Duration = Duration::from_secs(60);
pub const ACCESS_TTL: Duration = Duration::from_secs(15 * 60);
/// How long devices paired before endpoint keys were recorded keep the
/// peer-to-peer door open to any key, from when recording began: after it,
/// each must sign in once on this computer's network (or pair again).
const UNRECORDED_GRACE: Duration = Duration::from_secs(14 * 24 * 60 * 60);
/// Wrong codes an offer takes before it closes.
const MAX_ATTEMPTS: u32 = 5;
/// The code's letters: no 0/O, 1/I/L.
const CODE_ALPHABET: &[u8] = b"23456789ABCDEFGHJKMNPQRSTUVWXYZ";
const ACCESS_PREFIX: &str = "acs_";
/// Unanswered challenges held at once.
const MAX_OPEN_CHALLENGES: usize = 1024;
/// One device signs in a few sockets at once at most.
const MAX_OPEN_CHALLENGES_PER_DEVICE: usize = 8;
/// Socket sign-ins remembered at once (each until it could no longer be
/// fresh), so none is taken twice.
const MAX_SOCKET_SIGN_INS: usize = 4096;
/// One device's socket sign-ins within that time: a page reconnecting now
/// and then, never this many.
const MAX_SOCKET_SIGN_INS_PER_DEVICE: usize = 32;

/// What a bridge (e-ink) device may do, whatever it asks for.
const EINK_SCOPES: [Scope; 3] = [Scope::Observe, Scope::Chat, Scope::Approve];

fn ms(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

use crate::util::sha;

fn random_hex() -> String {
    format!(
        "{}{}",
        uuid::Uuid::new_v4().simple(),
        uuid::Uuid::new_v4().simple()
    )
}

/// How long a headset has to pick up the link its code sealed.
pub const HEADSET_CODE_WAIT: Duration = Duration::from_secs(120);

/// Pairs an e-ink device over the bridge (the daemon's bridge connector).
#[async_trait::async_trait]
pub trait BridgePairer: Send + Sync {
    /// Pair the device whose screen shows `code`; its name once paired.
    async fn pair(&self, code: &str) -> Result<String, ProtocolError>;
}

/// Who a request comes from.
#[derive(Debug, Clone, PartialEq)]
pub struct Principal {
    /// `None`: the owner's local token.
    pub device_id: Option<String>,
    pub device_name: Option<String>,
    pub scopes: Vec<Scope>,
    pub ceiling: Option<Risk>,
    /// A device paired over the bridge (an e-ink reader): limited to
    /// the e-ink module's commands and approvals. From the device's record,
    /// never from what a request says.
    pub eink: bool,
    /// Revoking the device cancels this.
    pub revoked: CancellationToken,
}

impl Principal {
    pub fn owner() -> Self {
        Self {
            device_id: None,
            device_name: None,
            scopes: ALL_SCOPES.to_vec(),
            ceiling: None,
            eink: false,
            revoked: CancellationToken::new(),
        }
    }

    /// The owner at the machine: may pair and revoke devices.
    pub fn is_owner(&self) -> bool {
        self.device_id.is_none()
    }

    pub fn may(&self, scope: Scope) -> bool {
        self.scopes.contains(&scope)
    }
}

struct Access {
    principal: Principal,
    expires_at_ms: u64,
}

struct PendingChallenge {
    device_id: String,
    nonce: String,
    expires_at_ms: u64,
    /// The endpoint key the device says it dials with, recorded once the
    /// signature verifies.
    endpoint: Option<String>,
    /// That endpoint as the request named it: a daemon-bound signature
    /// ([`challenge_message_v2`]) covers it.
    named_endpoint: Option<String>,
    /// When it was made: the oldest goes first when a device has too many.
    created_ms: u64,
}

/// Who the peer-to-peer listener lets past its handshake.
#[derive(Default)]
struct Admission {
    /// Endpoint keys (hex) of active devices.
    known: HashSet<String>,
    /// Any key until then: offers still open when the daemon started,
    /// read from the database once (their ids are not kept there).
    open_until_ms: u64,
    /// Whether [`Self::open_until_ms`] was read: later reloads leave it.
    offers_loaded: bool,
    /// Any key while each offer made since is open to redeem, by offer
    /// id; redeeming one closes its door.
    offers: HashMap<String, u64>,
    /// The endpoint key that redeemed each offer waiting for the owner,
    /// and until when: only that key is let in to wait and sign in, and
    /// approving records it as the new device's.
    redeemers: HashMap<String, (String, u64)>,
    /// Any key until then: devices paired before endpoint keys were
    /// recorded have not signed in since, and the grace for them runs to
    /// it ([`UNRECORDED_GRACE`]); 0 when there are none.
    unrecorded_until_ms: u64,
}

impl Admission {
    fn admits(&self, endpoint: &str, now_ms: u64) -> bool {
        self.known.contains(endpoint)
            || now_ms < self.open_until_ms
            || now_ms < self.unrecorded_until_ms
            || self.offers.values().any(|until| now_ms < *until)
            || self
                .redeemers
                .values()
                .any(|(key, until)| key == endpoint && now_ms < *until)
    }

    fn prune(&mut self, now_ms: u64) {
        self.offers.retain(|_, until| now_ms < *until);
        self.redeemers.retain(|_, (_, until)| now_ms < *until);
    }
}

/// Whether `signature` (base64url, `r || s` or DER) is `device`'s key's
/// signature of `message`.
fn verify(device: &DeviceRow, message: &str, signature: &str) -> Result<(), ProtocolError> {
    let refused = || ProtocolError::new(ErrorCode::Unauthorized, "The signature does not verify");
    let key = URL_SAFE_NO_PAD
        .decode(&device.public_key)
        .ok()
        .and_then(|bytes| VerifyingKey::from_sec1_bytes(&bytes).ok())
        .ok_or_else(refused)?;
    let bytes = URL_SAFE_NO_PAD
        .decode(signature.trim())
        .map_err(|_| refused())?;
    let signature = if bytes.len() == 64 {
        Signature::from_slice(&bytes).map_err(|_| refused())?
    } else {
        Signature::from_der(&bytes).map_err(|_| refused())?
    };
    key.verify(message.as_bytes(), &signature)
        .map_err(|_| refused())
}

/// The daemon's own endpoint key in its peer-to-peer address
/// (`iroh://<key>@<relay>`; a machine format of our own).
fn own_key(url: &str) -> Option<String> {
    let rest = url.split_once("://")?.1;
    endpoint_of(rest.split(['@', '/']).next()?)
}

/// Drop the oldest of `challenges` that `which` picks.
fn evict_oldest(
    challenges: &mut HashMap<String, PendingChallenge>,
    which: impl Fn(&PendingChallenge) -> bool,
) {
    if let Some(oldest) = challenges
        .iter()
        .filter(|(_, c)| which(c))
        .min_by_key(|(_, c)| c.created_ms)
        .map(|(id, _)| id.clone())
    {
        challenges.remove(&oldest);
    }
}

/// An endpoint key as sign-in names it: 64 lowercase hex digits.
fn endpoint_of(text: &str) -> Option<String> {
    let text = text.trim().to_ascii_lowercase();
    (text.len() == 64 && text.bytes().all(|b| b.is_ascii_hexdigit())).then_some(text)
}

pub struct Pairing {
    log: SqliteClientEventLog,
    /// Where confirmation cards go (the hub's approval queue).
    approvals: Option<mpsc::Sender<ApprovalRequest>>,
    /// What the offer link names as the gateway, read per offer.
    public_url: crate::PublicUrl,
    /// The daemon's peer-to-peer address (`iroh://…`), put in offer links
    /// beside `public_url` once remote access is up.
    remote_url: Mutex<Option<String>>,
    /// The web app on a site of its own, named in offers while there is a
    /// remote address.
    web_app: Mutex<Option<String>>,
    /// The VR room on a site of its own, named in offers while there is a
    /// remote address.
    vr_app: Mutex<Option<String>>,
    /// This daemon's bridge identity (`daemon_id`, 64 hex) while e-ink
    /// access is on: devices on the bridge sign in to `bridge:<id>`.
    bridge_id: Mutex<Option<String>>,
    /// The bridge connector while e-ink access is on: it pairs a device
    /// from the code the owner read off its screen.
    bridge_pairer: Mutex<Option<Arc<dyn BridgePairer>>>,
    /// Bumped on every revocation: the bridge connector closes a revoked
    /// reader's connection at once ([`Self::revocations_seen`]).
    revoked_epoch: tokio::sync::watch::Sender<u64>,
    fingerprint: String,
    access: Mutex<HashMap<String, Access>>,
    challenges: Mutex<HashMap<String, PendingChallenge>>,
    /// Socket sign-ins taken, by device and random value, each until it is
    /// too old to be taken anyway (its time plus the window). Kept in
    /// memory: after a restart [`Self::started_ms`] stands in for it.
    socket_sign_ins: Mutex<HashMap<(String, String), u64>>,
    /// When this gateway started: a socket sign-in made before it may have
    /// been taken by the run before, whose memory is gone.
    started_ms: u64,
    /// Per device, what revoking it cancels.
    revocations: Mutex<HashMap<String, CancellationToken>>,
    /// The message files whose links a revoked device may still hold:
    /// revoking one signs links with a new key ([`crate::files::FileStore::rotate_key`]).
    files: Mutex<Option<Arc<crate::files::FileStore>>>,
    /// The ceiling a watch gets unless the owner sets another.
    watch_ceiling: Risk,
    admission: Mutex<Admission>,
    /// Per device, when its refused unbound remote sign-in was last
    /// logged and how many came since: an old app retries every few
    /// seconds, and the log says so once an hour.
    unbound_logged: Mutex<HashMap<String, (u64, u64)>>,
    /// A device given more than it had: its open event sockets close (its
    /// tokens stay good), so it signs in again and hears its new standing.
    raised: tokio::sync::broadcast::Sender<String>,
    /// Devices whose next event socket gets a snapshot, not a resume: what
    /// was held back from it before the raise (shells, surfaces) is sent.
    refresh_owed: Mutex<HashSet<String>>,
    /// Offers made for a headset's code (`pair_headset`): the owner typed
    /// the code, so the offer approves its redeemer, a headset only.
    headset_offers: Mutex<HashSet<String>>,
    /// Sealed pairing links waiting for the headsets that showed the codes.
    pub(crate) headset_mail: crate::headset_code::Mailbox,
}

/// Whether `new` gives a device anything `old` did not: a scope, or a
/// higher risk ceiling (none is the highest).
fn widens(old: (&[Scope], Option<Risk>), new: (&[Scope], Option<Risk>)) -> bool {
    let more_scopes = new.0.iter().any(|scope| !old.0.contains(scope));
    let higher_ceiling = match (old.1, new.1) {
        (Some(_), None) => true,
        (Some(was), Some(now)) => now > was,
        (None, _) => false,
    };
    more_scopes || higher_ceiling
}

/// The refusal of a remote sign-in not bound to this daemon (an old app).
/// The daemon's own text: [`crate::server`] knows it by this constant and
/// leaves its logging to [`Pairing`], which logs it once an hour.
pub(crate) const UNBOUND_SIGN_IN: &str =
    "Update the app: signing in from another computer needs a sign-in bound to this daemon";

/// How often one device's refused unbound sign-in is logged.
const UNBOUND_LOG_EVERY_MS: u64 = 60 * 60 * 1000;

fn scopes_text(scopes: &[Scope]) -> String {
    scopes
        .iter()
        .filter_map(|scope| serde_json::to_value(scope).ok())
        .filter_map(|v| v.as_str().map(str::to_string))
        .collect::<Vec<_>>()
        .join(",")
}

fn scopes_of(text: &str) -> Vec<Scope> {
    text.split(',')
        .filter(|s| !s.is_empty())
        .filter_map(|s| serde_json::from_value(serde_json::Value::String(s.to_string())).ok())
        .filter(|s| *s != Scope::Unknown)
        .collect()
}

/// What a device gets when it asks for nothing in particular: everything,
/// but watching and controlling surfaces only on a phone or a computer. An
/// e-ink reader gets its fixed scopes (it pairs only over the bridge).
pub(crate) fn default_scopes(kind: Option<ClientKind>) -> Vec<Scope> {
    if kind == Some(ClientKind::Eink) {
        return EINK_SCOPES.to_vec();
    }
    if kind == Some(ClientKind::Headset) {
        return HEADSET_SCOPES.to_vec();
    }
    let gets_control = kind.is_some_and(|kind| {
        matches!(
            kind,
            ClientKind::Mobile | ClientKind::Desktop | ClientKind::Web | ClientKind::Tui
        )
    });
    ALL_SCOPES
        .iter()
        .copied()
        .filter(|scope| *scope != Scope::Control || gets_control)
        .collect()
}

fn kind_text(kind: ClientKind) -> String {
    serde_json::to_value(kind)
        .ok()
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_else(|| "unknown".into())
}

fn kind_of(text: &str) -> ClientKind {
    serde_json::from_value(serde_json::Value::String(text.to_string()))
        .unwrap_or(ClientKind::Unknown)
}

fn risk_text(risk: Risk) -> Option<String> {
    serde_json::to_value(risk)
        .ok()
        .and_then(|v| v.as_str().map(str::to_string))
}

fn risk_of(text: &str) -> Option<Risk> {
    serde_json::from_value(serde_json::Value::String(text.to_string())).ok()
}

fn state_of(status: &str) -> EnrollmentState {
    match status {
        "open" => EnrollmentState::Open,
        "pending" => EnrollmentState::Pending,
        "approved" => EnrollmentState::Approved,
        "denied" => EnrollmentState::Denied,
        "expired" => EnrollmentState::Expired,
        _ => EnrollmentState::Unknown,
    }
}

fn not_found(what: &str) -> ProtocolError {
    ProtocolError::new(ErrorCode::NotFound, what)
}

fn internal(error: impl std::fmt::Display) -> ProtocolError {
    warn!(%error, "Pairing failed");
    ProtocolError::new(
        ErrorCode::Internal,
        "The daemon could not complete the pairing step",
    )
}

/// A pairing code: eight letters, shown as `XXXX-XXXX`.
fn new_code() -> String {
    // Two random bytes per letter, so the modulo bias is negligible, taken
    // from positions that hold none of a UUID's fixed version/variant bits.
    const RANDOM_BYTES: [usize; 8] = [0, 1, 2, 3, 4, 5, 7, 9];
    let a = uuid::Uuid::new_v4().into_bytes();
    let b = uuid::Uuid::new_v4().into_bytes();
    let letters: String = RANDOM_BYTES
        .iter()
        .map(|&i| {
            let n = usize::from(a[i]) << 8 | usize::from(b[i]);
            CODE_ALPHABET[n % CODE_ALPHABET.len()] as char
        })
        .collect();
    format!("{}-{}", &letters[..4], &letters[4..])
}

/// The code as typed: case and dashes do not matter.
fn normalize_code(code: &str) -> String {
    code.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_uppercase())
        .collect()
}

pub(crate) fn percent(text: &str) -> String {
    text.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                (b as char).to_string()
            }
            _ => format!("%{b:02X}"),
        })
        .collect()
}

impl Pairing {
    /// A refused unbound sign-in of `device_id` at `now`: the tries to log
    /// (this one and those since the last logged), or `None` when one was
    /// logged within the hour.
    fn unbound_sign_in(&self, device_id: &str, now: u64) -> Option<u64> {
        let mut logged = self
            .unbound_logged
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let entry = logged.entry(device_id.to_string()).or_insert((0, 0));
        entry.1 += 1;
        if entry.0 != 0 && now.saturating_sub(entry.0) < UNBOUND_LOG_EVERY_MS {
            return None;
        }
        let tries = entry.1;
        *entry = (now, 0);
        Some(tries)
    }

    pub(crate) fn new(
        log: SqliteClientEventLog,
        approvals: Option<mpsc::Sender<ApprovalRequest>>,
        public_url: crate::PublicUrl,
        watch_ceiling: Risk,
        fingerprint: String,
    ) -> Self {
        // The fingerprint names this install ([`crate::token::install_fingerprint`]):
        // random, so no other daemon can give it back to a device.
        Self {
            log,
            approvals,
            public_url,
            remote_url: Mutex::default(),
            web_app: Mutex::default(),
            vr_app: Mutex::default(),
            bridge_id: Mutex::default(),
            bridge_pairer: Mutex::default(),
            revoked_epoch: tokio::sync::watch::Sender::new(0),
            fingerprint,
            access: Mutex::default(),
            challenges: Mutex::default(),
            socket_sign_ins: Mutex::default(),
            started_ms: now_ms(),
            revocations: Mutex::default(),
            files: Mutex::default(),
            watch_ceiling,
            admission: Mutex::default(),
            unbound_logged: Mutex::default(),
            raised: tokio::sync::broadcast::channel(64).0,
            refresh_owed: Mutex::default(),
            headset_offers: Mutex::default(),
            headset_mail: crate::headset_code::Mailbox::default(),
        }
    }

    /// Read who the peer-to-peer listener admits from the database: the
    /// endpoint keys of active devices, offers still open, and devices
    /// paired before keys were recorded.
    pub async fn load_admission(&self) -> Result<(), ProtocolError> {
        let now = now_ms();
        let known = self.log.active_device_endpoints().await.map_err(internal)?;
        let open_until = self.log.open_offers_until(now).await.map_err(internal)?;
        let since = self
            .log
            .endpoint_admission_since(now)
            .await
            .map_err(internal)?;
        // A browser never dials a peer-to-peer address, so it is never
        // waited for.
        let unrecorded = self
            .log
            .unrecorded_devices(since, &kind_text(ClientKind::Web))
            .await
            .map_err(internal)?;
        let grace_until = since.saturating_add(ms(UNRECORDED_GRACE));
        if !unrecorded.is_empty() {
            let names: Vec<&str> = unrecorded.iter().map(|(_, name)| name.as_str()).collect();
            if now < grace_until {
                warn!(
                    devices = %names.join(", "),
                    "Remote access admits any key until these devices sign in once with an \
                     updated app (or are revoked), for {} more hours at most",
                    (grace_until - now) / 3_600_000
                );
            } else {
                warn!(
                    devices = %names.join(", "),
                    "These devices never signed in with an updated app; remote access no \
                     longer admits them: sign each in once on this computer's network, or \
                     pair it again"
                );
            }
        }
        let mut admission = self.admission.lock().unwrap_or_else(|p| p.into_inner());
        admission.known = known.into_iter().collect();
        if !admission.offers_loaded {
            admission.offers_loaded = true;
            admission.open_until_ms = open_until.unwrap_or(0);
        }
        admission.unrecorded_until_ms = if unrecorded.is_empty() {
            0
        } else {
            grace_until
        };
        admission.prune(now);
        Ok(())
    }

    /// Whether the peer-to-peer listener lets endpoint key `endpoint`
    /// (hex) through its handshake. The gateway's sign-in still decides
    /// every request of a key let in.
    pub fn admits(&self, endpoint: &str) -> bool {
        self.admission
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .admits(endpoint, now_ms())
    }

    /// Any key until `until_ms` or until `offer_id` is redeemed: a device
    /// is about to pair from a key not known yet.
    fn admit_offer(&self, offer_id: &str, until_ms: u64) {
        let mut admission = self.admission.lock().unwrap_or_else(|p| p.into_inner());
        admission.prune(now_ms());
        admission.offers.insert(offer_id.to_string(), until_ms);
    }

    /// `offer_id` was redeemed: its door to any key closes.
    fn close_offer(&self, offer_id: &str) {
        self.admission
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .offers
            .remove(offer_id);
    }

    /// The endpoint key that redeemed `offer_id`. It stays let in until
    /// the offer expires, so a device approved meanwhile is never shut
    /// out while its key is being recorded (recording twice is a no-op).
    fn redeemer(&self, offer_id: &str) -> Option<String> {
        self.admission
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .redeemers
            .get(offer_id)
            .map(|(key, _)| key.clone())
    }

    /// A denied offer's redeemer is let in no longer.
    fn forget_redeemer(&self, offer_id: &str) {
        self.admission
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .redeemers
            .remove(offer_id);
    }

    /// The peer-to-peer transport saw `endpoint` (hex) redeem the offer
    /// `enrollment` answers: only that key is let in while the owner
    /// decides, and it becomes the device's once approved.
    pub(crate) async fn note_redeemer(&self, enrollment: &Enrollment, endpoint: &str) {
        let Some(endpoint) = endpoint_of(endpoint) else {
            return;
        };
        let Ok(Some(row)) = self.log.offer(&enrollment.offer_id).await else {
            return;
        };
        {
            let mut admission = self.admission.lock().unwrap_or_else(|p| p.into_inner());
            admission.prune(now_ms());
            admission
                .redeemers
                .insert(enrollment.offer_id.clone(), (endpoint, row.expires_at_ms));
        }
        // Approved already (a code shown here), or while this was noted.
        if let Ok(now) = self.enrollment(&enrollment.offer_id).await
            && let Some(device_id) = now.device_id
            && let Some(endpoint) = self.redeemer(&enrollment.offer_id)
        {
            self.record_endpoint(&device_id, &endpoint).await;
        }
    }

    /// Admit `endpoint` as `device_id`'s from now on.
    pub(crate) async fn record_endpoint(&self, device_id: &str, endpoint: &str) {
        let Some(endpoint) = endpoint_of(endpoint) else {
            return;
        };
        let known = self
            .admission
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .known
            .contains(&endpoint);
        if known {
            return;
        }
        if let Err(error) = self
            .log
            .add_device_endpoint(device_id, &endpoint, now_ms())
            .await
        {
            warn!(%error, "Could not record a device's endpoint key");
            return;
        }
        if let Err(error) = self.load_admission().await {
            warn!(error = %error.message, "Could not reload remote admission");
        }
    }

    /// Offer links from now on carry `url` (`iroh://…`) as `remote`: a
    /// device that can dial it pairs and signs in over it. `None` stops.
    pub fn set_remote_url(&self, url: Option<String>) {
        *self.remote_url.lock().unwrap_or_else(|p| p.into_inner()) = url;
    }

    /// The daemon's bridge identity while e-ink access is on (`None`: off,
    /// and no device signs in over the bridge).
    pub fn set_bridge_id(&self, daemon_id_hex: Option<String>) {
        *self.bridge_id.lock().unwrap_or_else(|p| p.into_inner()) = daemon_id_hex;
    }

    /// The bridge connector that pairs e-ink devices (`None`: e-ink access
    /// is off, and pairing one is refused).
    pub fn set_bridge_pairer(&self, pairer: Option<Arc<dyn BridgePairer>>) {
        *self.bridge_pairer.lock().unwrap_or_else(|p| p.into_inner()) = pairer;
    }

    /// Wakes on every revocation, so a bridge connection checks whether its
    /// device is still paired.
    pub fn revocations_seen(&self) -> tokio::sync::watch::Receiver<u64> {
        self.revoked_epoch.subscribe()
    }

    /// Device ids given more than they had, as each is raised.
    pub fn raises(&self) -> tokio::sync::broadcast::Receiver<String> {
        self.raised.subscribe()
    }

    /// Whether `device_id`'s next event socket owes it a snapshot (it was
    /// raised since its last one opened); taking it clears it.
    pub fn take_refresh(&self, device_id: &str) -> bool {
        self.refresh_owed
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(device_id)
    }

    /// Whether `device_id` was raised and has not reconnected since.
    pub fn refresh_owed(&self, device_id: &str) -> bool {
        self.refresh_owed
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .contains(device_id)
    }

    /// `device_id` may do more now: its open event sockets close without
    /// a refusal, and the one it opens next starts from a snapshot.
    fn note_raised(&self, device_id: &str) {
        self.refresh_owed
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(device_id.to_string());
        let _ = self.raised.send(device_id.to_string());
        info!(device_id, "A device may do more: its sockets reopen");
    }

    /// The live record of `device_id`'s standing: its scopes and ceiling.
    async fn standing(
        &self,
        device_id: &str,
    ) -> Result<Option<(Vec<Scope>, Option<Risk>)>, ProtocolError> {
        Ok(self
            .log
            .devices()
            .await
            .map_err(internal)?
            .into_iter()
            .find(|d| d.device_id == device_id && d.revoked_at_ms.is_none())
            .map(|d| {
                (
                    scopes_of(&d.scopes),
                    d.risk_ceiling.as_deref().and_then(risk_of),
                )
            }))
    }

    /// Whether e-ink access is on: a bridge connector is registered.
    pub fn eink_on(&self) -> bool {
        self.bridge_pairer
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .is_some()
    }

    /// Pair the e-ink device whose screen shows `code`: the owner read it
    /// there and sent it from a trusted device. Answers the new device's
    /// name once its handshake through the bridge completes.
    pub async fn pair_bridge_device(&self, code: &str) -> Result<String, ProtocolError> {
        let pairer = self
            .bridge_pairer
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        let Some(pairer) = pairer else {
            return Err(ProtocolError::new(
                ErrorCode::Conflict,
                "E-ink access is off: turn it on before pairing an e-ink device",
            ));
        };
        pairer.pair(code).await
    }

    /// Pair the headset whose screen shows `code` ([`crate::headset_code`]):
    /// the owner read it there and typed it on a device they already use.
    /// Opens an offer, leaves its link sealed for that headset in this
    /// gateway's mailbox and the VR site's, and answers the headset's name
    /// once it has redeemed the offer (approved at once: typing the code was
    /// the owner's word), or a refusal after [`HEADSET_CODE_WAIT`].
    pub async fn pair_headset(self: &Arc<Self>, code: &str) -> Result<String, ProtocolError> {
        let Some(code) = crate::headset_code::parse(code) else {
            return Err(ProtocolError::new(
                ErrorCode::Invalid,
                "That is not a headset code: type the twelve letters and digits the headset shows",
            ));
        };
        let offer = self.offer(None).await?;
        let link = serde_json::json!({
            "offer": offer.offer_id,
            "code": offer.code,
            "fp": offer.fingerprint,
            "remote": self.remote_url(),
        });
        let sealed = crate::headset_code::seal(&code, link.to_string().as_bytes());
        self.headset_offers
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(offer.offer_id.clone());
        let until = now_ms() + ms(HEADSET_CODE_WAIT);
        self.headset_mail
            .put(&code.nameplate, sealed.clone(), until);
        // The hosted page waits on its own site's mailbox.
        if let Some(site) = offer.vr_app.as_deref() {
            let url = format!("{}/api/pair/{}", site.trim_end_matches('/'), code.nameplate);
            let posted = reqwest::Client::new()
                .post(&url)
                .timeout(Duration::from_secs(10))
                .body(sealed)
                .send()
                .await
                .and_then(|r| r.error_for_status());
            if let Err(error) = posted {
                warn!(%error, "Could not leave a headset's pairing link on the VR site");
            }
        }
        let settled = self.wait_for_headset(&offer.offer_id, until).await;
        self.headset_mail.remove(&code.nameplate);
        self.headset_offers
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&offer.offer_id);
        settled
    }

    async fn wait_for_headset(&self, offer_id: &str, until: u64) -> Result<String, ProtocolError> {
        loop {
            let row = self
                .log
                .offer(offer_id)
                .await
                .map_err(internal)?
                .ok_or_else(|| not_found("No such offer"))?;
            match row.status.as_str() {
                "approved" => return Ok(row.device_name.unwrap_or_else(|| "VR headset".into())),
                "denied" => {
                    return Err(ProtocolError::new(
                        ErrorCode::Conflict,
                        "The pairing was refused",
                    ));
                }
                _ => {}
            }
            if now_ms() >= until {
                // Nobody redeemed it: no one else may now.
                let _ = self.log.decide_offer(offer_id, "denied", None).await;
                self.close_offer(offer_id);
                return Err(ProtocolError::new(
                    ErrorCode::Conflict,
                    "The headset did not pick up its code in time: check the code, keep the headset's page open, and try again",
                ));
            }
            tokio::time::sleep(Duration::from_millis(400)).await;
        }
    }

    /// The public keys (65-byte SEC1) of the active e-ink devices, for the
    /// bridge connector to find the one a handshake names.
    pub async fn active_bridge_keys(&self) -> Vec<Vec<u8>> {
        let Ok(rows) = self.log.devices().await else {
            return Vec::new();
        };
        rows.iter()
            .filter(|d| d.revoked_at_ms.is_none() && d.kind == crate::eink::EINK_KIND)
            .filter_map(|d| URL_SAFE_NO_PAD.decode(&d.public_key).ok())
            .collect()
    }

    /// Offers name `url` as the web app a phone with no app pairs at
    /// ([`PairingOffer::phone_link`]) while there is a remote address.
    pub fn set_web_app(&self, url: Option<String>) {
        *self.web_app.lock().unwrap_or_else(|p| p.into_inner()) =
            url.filter(|u| !u.trim().is_empty());
    }

    /// Offers name `url` as the VR room a headset pairs at
    /// ([`PairingOffer::headset_link`]) while there is a remote address.
    pub fn set_vr_app(&self, url: Option<String>) {
        *self.vr_app.lock().unwrap_or_else(|p| p.into_inner()) =
            url.filter(|u| !u.trim().is_empty());
    }

    /// This daemon's peer-to-peer key (64 lowercase hex digits), once
    /// remote access is up.
    pub(crate) fn own_remote_key(&self) -> Option<String> {
        self.remote_url().and_then(|url| own_key(&url))
    }

    fn remote_url(&self) -> Option<String> {
        self.remote_url
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    fn code_hash(offer_id: &str, code: &str) -> String {
        sha(&format!("{offer_id}:{}", normalize_code(code)))
    }

    /// A single-use offer; confirmed in `confirm_in_session` when given,
    /// else by the owner's decision call.
    pub async fn offer(
        &self,
        confirm_in_session: Option<String>,
    ) -> Result<PairingOffer, ProtocolError> {
        let offer_id = format!("of-{}", &random_hex()[..20]);
        let code = new_code();
        let now = now_ms();
        let expires_at_ms = now + ms(OFFER_TTL);
        self.admit_offer(&offer_id, expires_at_ms);
        self.log
            .create_offer(&PairingRow {
                offer_id: offer_id.clone(),
                code_hash: Self::code_hash(&offer_id, &code),
                origin_session: confirm_in_session,
                created_at_ms: now,
                expires_at_ms,
                attempts: 0,
                status: "open".into(),
                device_name: None,
                device_kind: None,
                public_key: None,
                scopes: None,
                device_id: None,
            })
            .await
            .map_err(internal)?;
        let public_url = self.public_url.get();
        let mut link = format!(
            "aidaemon-pair:?gateway={}&offer={offer_id}&code={code}&fp={}",
            percent(&public_url),
            self.fingerprint
        );
        let remote = self.remote_url();
        if let Some(remote) = &remote {
            link.push_str(&format!("&remote={}", percent(remote)));
        }
        // The web app and the VR room can only reach the daemon by key.
        let web_app = remote.as_ref().and(
            self.web_app
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .clone(),
        );
        let vr_app = remote.and(
            self.vr_app
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .clone(),
        );
        Ok(PairingOffer {
            offer_id,
            code,
            expires_at_ms,
            link,
            fingerprint: self.fingerprint.clone(),
            public_url: Some(public_url),
            web_app,
            vr_app,
        })
    }

    /// A device redeems an offer. The owner is then asked: on the chat the
    /// offer names, or, for a code shown on their own screen (the desktop
    /// app's QR code, `aidaemon pair`), on that screen, which settles it
    /// with [`Self::decide`]. Never paired at once: a code seen over a
    /// shoulder, on a shared screen or in a screenshot would pair a
    /// stranger with a shell. The device polls [`Self::enrollment`].
    /// One exception: an offer made for a headset's code
    /// ([`Self::pair_headset`]) pairs a headset at once, since the owner
    /// typed the code the headset shows, and pairs nothing else.
    pub async fn redeem(
        self: &std::sync::Arc<Self>,
        request: RedeemRequest,
    ) -> Result<Enrollment, ProtocolError> {
        let key = URL_SAFE_NO_PAD
            .decode(request.public_key.trim())
            .ok()
            .and_then(|bytes| VerifyingKey::from_sec1_bytes(&bytes).ok());
        if key.is_none() {
            return Err(ProtocolError::new(
                ErrorCode::Invalid,
                "public_key must be a P-256 SEC1 key, base64url",
            ));
        }
        let name: String = request.device_name.trim().chars().take(60).collect();
        if name.is_empty() {
            return Err(ProtocolError::new(ErrorCode::Invalid, "Name the device"));
        }
        // Only the bridge connector records an e-ink reader
        // (`add_bridge_device`): a device redeeming an offer may not claim
        // that kind (or the bridge's fixed authority that comes with it).
        if request.device_kind == ClientKind::Eink {
            return Err(ProtocolError::new(
                ErrorCode::Invalid,
                "An e-ink reader pairs over the bridge, not with an offer",
            ));
        }
        let for_headset = self
            .headset_offers
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .contains(&request.offer_id);
        // A headset's code pairs a headset, with a headset's reach, and
        // nothing else.
        if for_headset && request.device_kind != ClientKind::Headset {
            return Err(ProtocolError::new(
                ErrorCode::Invalid,
                "This offer pairs a headset only",
            ));
        }
        let scopes = if request.scopes.is_empty() {
            default_scopes(Some(request.device_kind))
        } else {
            // `terminal` is an e-ink reader's grant alone, given later.
            request
                .scopes
                .iter()
                .copied()
                .filter(|scope| *scope != Scope::Terminal)
                .collect()
        };
        // A headset gets at most its kind's scopes, whatever it asked for.
        let scopes: Vec<Scope> = if request.device_kind == ClientKind::Headset {
            scopes
                .into_iter()
                .filter(|scope| HEADSET_SCOPES.contains(scope))
                .collect()
        } else {
            scopes
        };
        let redeemed = self
            .log
            .redeem_offer(
                &request.offer_id,
                &Self::code_hash(&request.offer_id, &request.code),
                now_ms(),
                MAX_ATTEMPTS,
                &name,
                &kind_text(request.device_kind),
                request.public_key.trim(),
                &scopes_text(&scopes),
            )
            .await
            .map_err(internal)?;
        if !redeemed {
            return Err(ProtocolError::new(
                ErrorCode::Unauthorized,
                "That code does not match an open pairing offer",
            ));
        }
        self.close_offer(&request.offer_id);
        let row = self
            .log
            .offer(&request.offer_id)
            .await
            .map_err(internal)?
            .ok_or_else(|| not_found("No such offer"))?;
        // The owner typed the headset's code: that was their word.
        if for_headset {
            return self.decide(&request.offer_id, true).await;
        }
        if let Some(session) = row.origin_session.clone() {
            let pairing = self.clone();
            tokio::spawn(async move { pairing.confirm_in_chat(row, session).await });
        }
        self.enrollment(&request.offer_id).await
    }

    /// Ask the owner, on the chat the offer was made in, whether to pair.
    async fn confirm_in_chat(&self, row: PairingRow, session: String) {
        let Some(approvals) = self.approvals.clone() else {
            return;
        };
        let (response_tx, response_rx) = oneshot::channel();
        let name = row.device_name.clone().unwrap_or_default();
        let kind = row.device_kind.clone().unwrap_or_default();
        let scopes = scopes_of(row.scopes.as_deref().unwrap_or_default());
        let mut can = Vec::new();
        if scopes.contains(&Scope::Observe) {
            can.push("read your chats");
        }
        if scopes.contains(&Scope::Chat) {
            can.push("send messages and stop work");
        }
        if scopes.contains(&Scope::Approve) {
            can.push("answer approvals");
        }
        if scopes.contains(&Scope::Control) {
            can.push("watch and use the agent's browser");
        }
        let shell = if pairing_grants_shell(Some(kind_of(&kind)), &scopes) {
            " It will also be able to open a shell on this computer and run any command."
        } else {
            ""
        };
        let request = ApprovalRequest {
            command: format!(
                "Pair a new device: “{name}” ({kind}). It will be able to {}.{shell} Only allow \
                 it if you just started pairing it.",
                can.join(", ")
            ),
            session_id: session,
            risk_level: RiskLevel::High,
            warnings: Vec::new(),
            permission_mode: PermissionMode::Default,
            response_tx,
            kind: ApprovalKind::CommandOnce,
            card: None,
            expires_at_ms: Some(row.expires_at_ms),
        };
        let approve = if approvals.send(request).await.is_ok() {
            let wait = Duration::from_millis(row.expires_at_ms.saturating_sub(now_ms()));
            matches!(
                tokio::time::timeout(wait, response_rx).await,
                Ok(Ok(ApprovalResponse::AllowOnce
                    | ApprovalResponse::AllowSession
                    | ApprovalResponse::AllowAlways))
            )
        } else {
            false
        };
        if let Err(error) = self.decide(&row.offer_id, approve).await {
            warn!(?error, "Could not settle a pairing");
        }
    }

    /// Settle a pending pairing: approved pairs the device.
    pub async fn decide(&self, offer_id: &str, approve: bool) -> Result<Enrollment, ProtocolError> {
        let row = self
            .log
            .offer(offer_id)
            .await
            .map_err(internal)?
            .ok_or_else(|| not_found("No such offer"))?;
        if row.status != "pending" {
            return Err(ProtocolError::new(
                ErrorCode::Conflict,
                format!("This pairing is {}, not waiting for an answer", row.status),
            ));
        }
        if approve {
            let device_id = format!("dv-{}", &random_hex()[..20]);
            let kind = kind_of(row.device_kind.as_deref().unwrap_or_default());
            let ceiling = (kind == ClientKind::Watch).then_some(self.watch_ceiling);
            // The device exists before the offer reads approved, so a
            // client that sees approved can sign in at once.
            self.log
                .add_device(&DeviceRow {
                    device_id: device_id.clone(),
                    name: row.device_name.clone().unwrap_or_default(),
                    kind: kind_text(kind),
                    public_key: row.public_key.clone().unwrap_or_default(),
                    scopes: row.scopes.clone().unwrap_or_default(),
                    risk_ceiling: ceiling.map(|risk| {
                        serde_json::to_value(risk)
                            .ok()
                            .and_then(|v| v.as_str().map(str::to_string))
                            .unwrap_or_default()
                    }),
                    created_at_ms: now_ms(),
                    last_seen_ms: None,
                    revoked_at_ms: None,
                })
                .await
                .map_err(internal)?;
            if !self
                .log
                .decide_offer(offer_id, "approved", Some(&device_id))
                .await
                .map_err(internal)?
            {
                self.log
                    .revoke_device(&device_id, now_ms())
                    .await
                    .map_err(internal)?;
                return Err(ProtocolError::new(ErrorCode::Conflict, "Already settled"));
            }
            // The new device signs in next from the key that redeemed the
            // offer, when the peer-to-peer transport saw it; redeemed
            // anywhere else, it signs in there first.
            if let Some(endpoint) = self.redeemer(offer_id) {
                self.record_endpoint(&device_id, &endpoint).await;
            }
            info!(device_id, "Paired a client device");
        } else {
            self.forget_redeemer(offer_id);
            self.log
                .decide_offer(offer_id, "denied", None)
                .await
                .map_err(internal)?;
        }
        self.enrollment(offer_id).await
    }

    pub async fn enrollment(&self, offer_id: &str) -> Result<Enrollment, ProtocolError> {
        let row = self
            .log
            .offer(offer_id)
            .await
            .map_err(internal)?
            .ok_or_else(|| not_found("No such offer"))?;
        let mut state = state_of(&row.status);
        if matches!(state, EnrollmentState::Open | EnrollmentState::Pending)
            && row.expires_at_ms <= now_ms()
        {
            state = EnrollmentState::Expired;
        }
        Ok(Enrollment {
            offer_id: row.offer_id,
            state,
            device_id: row.device_id,
            device_name: row.device_name,
            device_kind: row.device_kind.as_deref().map(kind_of),
            scopes: scopes_of(row.scopes.as_deref().unwrap_or_default()),
            fingerprint: self.fingerprint.clone(),
        })
    }

    pub async fn challenge(
        &self,
        device_id: &str,
        endpoint: Option<&str>,
    ) -> Result<Challenge, ProtocolError> {
        let device = self.active_device(device_id).await?;
        let challenge_id = format!("ch-{}", &random_hex()[..20]);
        let nonce = random_hex();
        let expires_at_ms = now_ms() + ms(CHALLENGE_TTL);
        let mut challenges = self.challenges.lock().unwrap_or_else(|p| p.into_inner());
        let now = now_ms();
        challenges.retain(|_, c| c.expires_at_ms > now);
        // Per device too: one device (or anyone who learned its id) asking
        // over and over must not use up everyone's sign-ins. Its oldest
        // challenge makes way, so asking with someone else's id never
        // locks that device out: its own sign-in, the newest, still works.
        let own = challenges
            .values()
            .filter(|c| c.device_id == device.device_id)
            .count();
        if own >= MAX_OPEN_CHALLENGES_PER_DEVICE {
            evict_oldest(&mut challenges, |c| c.device_id == device.device_id);
        } else if challenges.len() >= MAX_OPEN_CHALLENGES {
            evict_oldest(&mut challenges, |_| true);
        }
        let named_endpoint = endpoint.map(str::trim).filter(|e| !e.is_empty());
        challenges.insert(
            challenge_id.clone(),
            PendingChallenge {
                device_id: device.device_id,
                nonce: nonce.clone(),
                expires_at_ms,
                endpoint: named_endpoint.and_then(endpoint_of),
                named_endpoint: named_endpoint.map(str::to_string),
                created_ms: now,
            },
        );
        Ok(Challenge {
            challenge_id,
            nonce,
            expires_at_ms,
        })
    }

    async fn active_device(&self, device_id: &str) -> Result<DeviceRow, ProtocolError> {
        match self.log.device(device_id).await.map_err(internal)? {
            Some(device) if device.revoked_at_ms.is_none() => Ok(device),
            _ => Err(ProtocolError::new(
                ErrorCode::Unauthorized,
                "This device is not paired (or was revoked)",
            )),
        }
    }

    /// Whether `audience` ([`sign_in_audience`]) names this daemon: its
    /// peer-to-peer key, an origin it is published at, or (`local`, for a
    /// request made on this computer, and only then) a loopback address: a
    /// loopback address names whatever listens there on the device's own
    /// computer, not this daemon.
    fn is_own_audience(&self, audience: &str, local: bool) -> bool {
        if let Some(key) = self.remote_url().and_then(|url| own_key(&url))
            && audience == format!("iroh:{key}")
        {
            return true;
        }
        // A device signing in over the bridge names this daemon's bridge
        // identity: `bridge:<daemon id>` (64 lowercase hex digits).
        if let Some(id) = self
            .bridge_id
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_deref()
            && audience.strip_prefix("bridge:") == Some(id)
        {
            return true;
        }
        if audience.starts_with("http") && is_loopback_url(audience) {
            return local;
        }
        let mut origins = self.public_url.endpoints.current();
        origins.push(self.public_url.fallback.clone());
        origins
            .iter()
            .filter_map(|origin| sign_in_audience(origin))
            .any(|origin| origin == audience)
    }

    /// Trade a signed challenge for an access token. `audience`: the daemon
    /// the signature names ([`challenge_message_v2`]); `None` is the older
    /// [`challenge_message`], bound to no daemon, taken only when `local`
    /// (the request came on this computer, not through a tunnel or a
    /// peer-to-peer transport), so a daemon that relays this one's
    /// challenge to a device never gets a signature it can use here.
    pub async fn open_session(
        &self,
        challenge_id: &str,
        signature: &str,
        audience: Option<&str>,
        local: bool,
    ) -> Result<AccessGrant, ProtocolError> {
        let challenge = self
            .challenges
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(challenge_id)
            .filter(|c| c.expires_at_ms > now_ms())
            .ok_or_else(|| {
                ProtocolError::new(ErrorCode::Unauthorized, "Unknown or expired challenge")
            })?;
        let device = self.active_device(&challenge.device_id).await?;
        let message = match audience.map(str::trim) {
            Some(audience) => {
                if !self.is_own_audience(audience, local) {
                    return Err(ProtocolError::new(
                        ErrorCode::Unauthorized,
                        "This sign-in was signed for another daemon",
                    ));
                }
                challenge_message_v2(
                    challenge_id,
                    &challenge.nonce,
                    audience,
                    challenge.named_endpoint.as_deref(),
                )
            }
            None if local => challenge_message(challenge_id, &challenge.nonce),
            None => {
                // Which device, so its owner can find it and update its app;
                // once an hour, with how many tries came since.
                if let Some(tries) = self.unbound_sign_in(&device.device_id, now_ms()) {
                    tracing::warn!(
                        device = %device.device_id,
                        name = %device.name,
                        tries,
                        "A device signs in remotely with an app too old to bind its sign-in"
                    );
                }
                return Err(ProtocolError::new(ErrorCode::Unauthorized, UNBOUND_SIGN_IN));
            }
        };
        verify(&device, &message, signature)?;
        let grant = self.grant(&device).await;
        if let Some(endpoint) = &challenge.endpoint {
            self.record_endpoint(&device.device_id, endpoint).await;
        }
        Ok(grant)
    }

    /// Sign a device in from the proof its socket upgrade carried, over a
    /// peer-to-peer transport whose handshake proved `endpoint` (hex): the
    /// same token a signed challenge gets, in one round trip. Refused
    /// unless the device is active and `endpoint` is one it signed in from
    /// before (so a first sign-in takes a challenge); the proof's time is
    /// within the window and not before this gateway started; it signs
    /// [`socket_sign_in_message`] for this daemon's own key and `endpoint`;
    /// and its random value was not taken before.
    pub async fn sign_in_socket(
        &self,
        proof: &SocketSignIn,
        endpoint: &str,
    ) -> Result<AccessGrant, ProtocolError> {
        let refused = |why: &str| ProtocolError::new(ErrorCode::Unauthorized, why);
        let endpoint =
            endpoint_of(endpoint).ok_or_else(|| refused("This transport names no endpoint key"))?;
        // Its own key, as its peer-to-peer address names it: without one
        // (remote access not up yet) there is nothing to bind the proof to.
        let daemon = self
            .remote_url()
            .and_then(|url| own_key(&url))
            .ok_or_else(|| refused("This daemon has no peer-to-peer address"))?;
        let nonce = proof.nonce.trim();
        if !(32..=64).contains(&nonce.len()) || !nonce.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(refused("The sign-in's random value is malformed"));
        }
        let now = now_ms();
        if proof.issued_at_ms.saturating_add(SOCKET_SIGN_IN_MAX_AGE_MS) < now
            || proof.issued_at_ms > now.saturating_add(SOCKET_SIGN_IN_MAX_AHEAD_MS)
            || proof.issued_at_ms < self.started_ms
        {
            return Err(refused(
                "The sign-in is not fresh; sign in with a challenge",
            ));
        }
        let device = self.active_device(&proof.device_id).await?;
        if !self
            .log
            .device_has_endpoint(&device.device_id, &endpoint)
            .await
            .map_err(internal)?
        {
            return Err(refused(
                "This endpoint key is not this device's yet; sign in with a challenge",
            ));
        }
        verify(
            &device,
            &socket_sign_in_message(
                &daemon,
                &endpoint,
                &device.device_id,
                proof.issued_at_ms,
                nonce,
            ),
            &proof.signature,
        )?;
        // Taken once: checked and recorded under one lock, after the
        // signature, so nobody without the device's key fills this memory.
        {
            let mut taken = self
                .socket_sign_ins
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            taken.retain(|_, until| *until > now);
            let slot = (device.device_id.clone(), nonce.to_ascii_lowercase());
            if taken.contains_key(&slot) {
                return Err(refused("This sign-in was used already"));
            }
            let own = taken.keys().filter(|(d, _)| *d == device.device_id).count();
            if own >= MAX_SOCKET_SIGN_INS_PER_DEVICE || taken.len() >= MAX_SOCKET_SIGN_INS {
                return Err(ProtocolError::new(
                    ErrorCode::RateLimited,
                    "Too many sign-ins at once; try again in a minute",
                ));
            }
            // Past this it is refused as stale anyway.
            let until = proof
                .issued_at_ms
                .saturating_add(SOCKET_SIGN_IN_MAX_AGE_MS)
                .max(now)
                .saturating_add(1);
            taken.insert(slot, until);
        }
        Ok(self.grant(&device).await)
    }

    /// `device` as a principal: its scopes and ceiling as recorded, and
    /// the token its revocation cancels.
    fn principal_of(&self, device: &DeviceRow) -> Principal {
        let scopes = scopes_of(&device.scopes);
        let eink = device.kind == crate::eink::EINK_KIND;
        let mut ceiling = device.risk_ceiling.as_deref().and_then(risk_of);
        // A reader always has a ceiling, and never above High: a Critical
        // card waits for a trusted device whatever its record says.
        if eink {
            ceiling = Some(ceiling.unwrap_or(Risk::Medium).min(Risk::High));
        }
        let revoked = self
            .revocations
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .entry(device.device_id.clone())
            .or_default()
            .clone();
        Principal {
            device_id: Some(device.device_id.clone()),
            device_name: Some(device.name.clone()),
            scopes,
            ceiling,
            eink,
            revoked,
        }
    }

    /// The SQLite store backing paired devices and gateway metadata.
    pub(crate) fn log(&self) -> &SqliteClientEventLog {
        &self.log
    }

    /// Current active principal for `device_id` from the persisted device
    /// record: `None` if unknown or revoked.
    pub(crate) async fn active_principal(&self, device_id: &str) -> Option<Principal> {
        match self.log.device(device_id).await {
            Ok(Some(device)) if device.revoked_at_ms.is_none() => Some(self.principal_of(&device)),
            Ok(_) => None,
            Err(error) => {
                warn!(%error, device_id, "Could not read a device record");
                None
            }
        }
    }

    /// The device that dials with endpoint key `endpoint` (hex) over the
    /// peer-to-peer transport, as recorded now: `None` unless an active
    /// device has that key on record (an open pairing admits any key to the
    /// gateway's sign-in, never here). For a protocol with no sign-in of
    /// its own (SSH over remote access): the handshake proved the key, and
    /// the key is derived from the device's own.
    pub async fn principal_for_endpoint(&self, endpoint: &str) -> Option<Principal> {
        let endpoint = endpoint_of(endpoint)?;
        match self.log.active_device_by_endpoint(&endpoint).await {
            Ok(device) => device.map(|device| self.principal_of(&device)),
            Err(error) => {
                warn!(%error, "Could not look a device up by its endpoint key");
                None
            }
        }
    }

    /// A new access token for `device`, with its scopes and ceiling.
    async fn grant(&self, device: &DeviceRow) -> AccessGrant {
        let principal = self.principal_of(device);
        let scopes = principal.scopes.clone();
        let ceiling = principal.ceiling;
        let token = format!("{ACCESS_PREFIX}{}", random_hex());
        let expires_at_ms = now_ms() + ms(ACCESS_TTL);
        {
            let mut access = self.access.lock().unwrap_or_else(|p| p.into_inner());
            let now = now_ms();
            access.retain(|_, a| a.expires_at_ms > now);
            access.insert(
                sha(&token),
                Access {
                    principal,
                    expires_at_ms,
                },
            );
        }
        let _ = self.log.touch_device(&device.device_id, now_ms()).await;
        AccessGrant {
            access_token: token,
            expires_at_ms,
            device_id: device.device_id.clone(),
            scopes,
            risk_ceiling: ceiling,
        }
    }

    /// The device behind an access token, while it is valid.
    pub fn principal(&self, token: &str) -> Option<Principal> {
        if !token.starts_with(ACCESS_PREFIX) {
            return None;
        }
        let access = self.access.lock().unwrap_or_else(|p| p.into_inner());
        let found = access.get(&sha(token))?;
        (found.expires_at_ms > now_ms() && !found.principal.revoked.is_cancelled())
            .then(|| found.principal.clone())
    }

    /// Pair a device over the bridge (an e-ink reader), after the owner
    /// approved it in a trusted app. Its authority is set here, whatever it
    /// asked for: the Full level (Observe, Chat and Approve, a High
    /// ceiling, the owner's choice of default), and the kind that limits it
    /// to the e-ink commands. The owner lowers it with
    /// [`Self::set_eink_access`].
    pub async fn add_bridge_device(
        &self,
        name: &str,
        public_key: &[u8],
    ) -> Result<String, ProtocolError> {
        let name: String = name.trim().chars().take(60).collect();
        if name.is_empty() {
            return Err(ProtocolError::new(ErrorCode::Invalid, "Name the device"));
        }
        let device_id = format!("dv-{}", &random_hex()[..20]);
        self.log
            .add_device(&DeviceRow {
                device_id: device_id.clone(),
                name,
                kind: crate::eink::EINK_KIND.to_string(),
                public_key: URL_SAFE_NO_PAD.encode(public_key),
                scopes: scopes_text(&EINK_SCOPES),
                risk_ceiling: risk_text(crate::eink::ceiling_for(EinkAccess::Full)),
                created_at_ms: now_ms(),
                last_seen_ms: None,
                revoked_at_ms: None,
            })
            .await
            .map_err(internal)?;
        info!(device_id, "Paired an e-ink device over the bridge");
        Ok(device_id)
    }

    /// Whether a paired device other than `device_id` may answer the
    /// approvals the gateway opens: an e-ink device never counts.
    pub async fn another_approver(&self, device_id: &str) -> bool {
        let Ok(rows) = self.log.devices().await else {
            return false;
        };
        rows.iter().any(|d| {
            d.revoked_at_ms.is_none()
                && d.device_id != device_id
                && d.kind != crate::eink::EINK_KIND
        })
    }

    pub async fn devices(&self) -> Result<Vec<DeviceInfo>, ProtocolError> {
        Ok(self
            .log
            .devices()
            .await
            .map_err(internal)?
            .into_iter()
            .map(|device| DeviceInfo {
                eink_access: (device.kind == crate::eink::EINK_KIND).then(|| {
                    crate::eink::level_of(
                        &scopes_of(&device.scopes),
                        device.risk_ceiling.as_deref().and_then(risk_of),
                    )
                }),
                scopes: scopes_of(&device.scopes),
                kind: kind_of(&device.kind),
                risk_ceiling: device.risk_ceiling.as_deref().and_then(risk_of),
                revoked: device.revoked_at_ms.is_some(),
                device_id: device.device_id,
                name: device.name,
                created_at_ms: device.created_at_ms,
                last_seen_ms: device.last_seen_ms,
            })
            .collect())
    }

    /// The access level of e-ink reader `device_id`: `None` when there is
    /// no such reader (not paired, revoked, or not an e-ink reader).
    pub async fn eink_access(&self, device_id: &str) -> Result<Option<EinkAccess>, ProtocolError> {
        Ok(self
            .log
            .devices()
            .await
            .map_err(internal)?
            .into_iter()
            .find(|d| {
                d.device_id == device_id
                    && d.revoked_at_ms.is_none()
                    && d.kind == crate::eink::EINK_KIND
            })
            .map(|d| {
                crate::eink::level_of(
                    &scopes_of(&d.scopes),
                    d.risk_ceiling.as_deref().and_then(risk_of),
                )
            }))
    }

    /// Set e-ink reader `device_id`'s access level (the caller checked who
    /// asks, and that a raise was approved). Its live access tokens change
    /// with it, so the next request it makes is judged at the new level;
    /// nothing is closed. `false`: no such reader.
    pub async fn set_eink_access(
        &self,
        device_id: &str,
        level: EinkAccess,
    ) -> Result<bool, ProtocolError> {
        let Some(scopes) = crate::eink::scopes_for(level) else {
            return Err(ProtocolError::new(
                ErrorCode::Invalid,
                "Unknown access level",
            ));
        };
        if self.eink_access(device_id).await?.is_none() {
            return Ok(false);
        }
        let before = self.standing(device_id).await?;
        let ceiling = crate::eink::ceiling_for(level);
        let changed = self
            .log
            .set_device_access(
                device_id,
                &scopes_text(&scopes),
                risk_text(ceiling).as_deref(),
            )
            .await
            .map_err(internal)?;
        if changed {
            for access in self
                .access
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .values_mut()
                .filter(|a| a.principal.device_id.as_deref() == Some(device_id))
            {
                access.principal.scopes = scopes.clone();
                access.principal.ceiling = Some(ceiling);
            }
            info!(device_id, ?level, "Set an e-ink device's access");
            if before.as_ref().is_some_and(|(scopes_was, ceiling_was)| {
                widens((scopes_was, *ceiling_was), (&scopes, Some(ceiling)))
            }) {
                self.note_raised(device_id);
            }
        }
        Ok(changed)
    }

    /// Change what a device may do. Its live access tokens change with it;
    /// taking a scope away does not wait for them to expire.
    pub async fn set_scopes(
        &self,
        device_id: &str,
        scopes: &[Scope],
    ) -> Result<bool, ProtocolError> {
        if self.eink_access(device_id).await?.is_some() {
            return Err(ProtocolError::new(
                ErrorCode::Conflict,
                "Change an e-ink device's access with its level",
            ));
        }
        // A headset never gets more than its kind's scopes.
        let headset = self
            .log
            .device(device_id)
            .await
            .map_err(internal)?
            .is_some_and(|d| kind_of(&d.kind) == ClientKind::Headset);
        let scopes: Vec<Scope> = scopes
            .iter()
            .copied()
            // `terminal` is an e-ink reader's grant alone.
            .filter(|scope| !matches!(scope, Scope::Unknown | Scope::Terminal))
            .filter(|scope| !headset || HEADSET_SCOPES.contains(scope))
            .collect();
        let before = self.standing(device_id).await?;
        let changed = self
            .log
            .set_device_scopes(device_id, &scopes_text(&scopes))
            .await
            .map_err(internal)?;
        if changed {
            let mut narrowed = false;
            for access in self
                .access
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .values_mut()
                .filter(|a| a.principal.device_id.as_deref() == Some(device_id))
            {
                narrowed |= access.principal.scopes.iter().any(|s| !scopes.contains(s));
                access.principal.scopes = scopes.clone();
            }
            // A scope taken away: sockets the device already has open (the
            // event stream, a live view it watches or controls) were let in
            // under the old scopes and check them only then, so they close
            // now. The device signs in again with what it still has.
            if narrowed {
                if let Some(token) = self
                    .revocations
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .remove(device_id)
                {
                    token.cancel();
                }
                self.access
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .retain(|_, a| a.principal.device_id.as_deref() != Some(device_id));
            } else if before.as_ref().is_some_and(|(scopes_was, ceiling)| {
                widens((scopes_was, *ceiling), (&scopes, *ceiling))
            }) {
                // Given more and nothing taken: its tokens stay good.
                self.note_raised(device_id);
            }
        }
        Ok(changed)
    }

    /// Whether `principal` may use `scope` now: a device's scopes as they
    /// are after any change since its socket opened.
    pub fn may_now(&self, principal: &Principal, scope: Scope) -> bool {
        let Some(device_id) = principal.device_id.as_deref() else {
            return principal.may(scope);
        };
        if principal.revoked.is_cancelled() {
            return false;
        }
        let access = self.access.lock().unwrap_or_else(|p| p.into_inner());
        access
            .values()
            .find(|a| a.principal.device_id.as_deref() == Some(device_id))
            .map_or_else(|| principal.may(scope), |a| a.principal.may(scope))
    }

    /// Whether `principal` may use a shell on this computer now: it may
    /// control and approve, with no risk ceiling. A device that may allow
    /// any command the agent asks to run may type one itself; one that may
    /// not, may not.
    pub fn may_shell_now(&self, principal: &Principal) -> bool {
        let may =
            |p: &Principal| p.may(Scope::Control) && p.may(Scope::Approve) && p.ceiling.is_none();
        let Some(device_id) = principal.device_id.as_deref() else {
            return may(principal);
        };
        if principal.revoked.is_cancelled() {
            return false;
        }
        let access = self.access.lock().unwrap_or_else(|p| p.into_inner());
        access
            .values()
            .find(|a| a.principal.device_id.as_deref() == Some(device_id))
            .map_or_else(|| may(principal), |a| may(&a.principal))
    }

    /// Whether `principal` may read the owner's terminals as text and type
    /// into them now (protocol 1.65): a device that may use a shell, or an
    /// e-ink reader at Full access the owner granted `terminal`. From the
    /// device's live record, as [`Self::may_shell_now`].
    pub fn may_use_terminals_now(&self, principal: &Principal) -> bool {
        if self.may_shell_now(principal) {
            return true;
        }
        let granted = |p: &Principal| {
            p.eink
                && p.may(Scope::Terminal)
                && crate::eink::level(p) == aidaemon_client_protocol::EinkAccess::Full
        };
        let Some(device_id) = principal.device_id.as_deref() else {
            return false;
        };
        if principal.revoked.is_cancelled() {
            return false;
        }
        let access = self.access.lock().unwrap_or_else(|p| p.into_inner());
        access
            .values()
            .find(|a| a.principal.device_id.as_deref() == Some(device_id))
            .map_or_else(|| granted(principal), |a| granted(&a.principal))
    }

    /// Let e-ink reader `device_id` use the owner's terminals, or stop it
    /// (the caller checked who asks). Only a reader at Full access may be
    /// allowed. Its live tokens change with it. `false`: no such reader.
    pub async fn set_eink_terminal(
        &self,
        device_id: &str,
        allowed: bool,
    ) -> Result<bool, ProtocolError> {
        let Some(level) = self.eink_access(device_id).await? else {
            return Ok(false);
        };
        if allowed && level != EinkAccess::Full {
            return Err(ProtocolError::new(
                ErrorCode::Conflict,
                "Give this e-ink device Full access first",
            ));
        }
        let Some(record) = self
            .log
            .devices()
            .await
            .map_err(internal)?
            .into_iter()
            .find(|d| d.device_id == device_id && d.revoked_at_ms.is_none())
        else {
            return Ok(false);
        };
        let had_terminal = scopes_of(&record.scopes).contains(&Scope::Terminal);
        let mut scopes: Vec<Scope> = scopes_of(&record.scopes)
            .into_iter()
            .filter(|s| *s != Scope::Terminal)
            .collect();
        if allowed {
            scopes.push(Scope::Terminal);
        }
        self.log
            .set_device_scopes(device_id, &scopes_text(&scopes))
            .await
            .map_err(internal)?;
        for access in self
            .access
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .values_mut()
            .filter(|a| a.principal.device_id.as_deref() == Some(device_id))
        {
            access.principal.scopes = scopes.clone();
        }
        info!(
            device_id,
            allowed, "Set whether an e-ink device may use terminals"
        );
        if allowed && !had_terminal {
            self.note_raised(device_id);
        }
        Ok(true)
    }

    /// The message files whose links revoking a device ends.
    pub fn set_files(&self, files: Arc<crate::files::FileStore>) {
        *self.files.lock().unwrap_or_else(|p| p.into_inner()) = Some(files);
    }

    /// Revoke a device: its tokens stop working, its sockets close now and
    /// the file links it may hold stop working.
    pub async fn revoke(&self, device_id: &str) -> Result<bool, ProtocolError> {
        let revoked = self
            .log
            .revoke_device(device_id, now_ms())
            .await
            .map_err(internal)?;
        if revoked {
            let files = self.files.lock().unwrap_or_else(|p| p.into_inner()).clone();
            if let Some(files) = files {
                // A failure leaves links working until they expire
                // (LINK_LIFETIME), not the device paired.
                if let Err(error) = files.rotate_key() {
                    warn!(%error, "Could not end the revoked device's file links");
                }
            }
        }
        if let Some(token) = self
            .revocations
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(device_id)
        {
            token.cancel();
        }
        self.access
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .retain(|_, a| a.principal.device_id.as_deref() != Some(device_id));
        if let Err(error) = self.load_admission().await {
            warn!(error = %error.message, "Could not reload remote admission");
        }
        self.revoked_epoch.send_modify(|epoch| *epoch += 1);
        Ok(revoked)
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn a_raise_is_a_new_scope_or_a_higher_ceiling() {
        let chat = [Scope::Observe, Scope::Chat];
        let full = [Scope::Observe, Scope::Chat, Scope::Control, Scope::Approve];
        assert!(super::widens((&chat, None), (&full, None)));
        assert!(!super::widens((&full, None), (&chat, None)));
        assert!(!super::widens((&full, None), (&full, None)));
        assert!(super::widens(
            (&full, Some(Risk::Medium)),
            (&full, Some(Risk::High))
        ));
        assert!(super::widens((&full, Some(Risk::High)), (&full, None)));
        assert!(!super::widens((&full, None), (&full, Some(Risk::High))));
    }

    use super::*;

    /// An old app retrying an unbound remote sign-in is logged once an
    /// hour per device, with the tries since; another device has its own.
    #[tokio::test]
    async fn an_old_apps_retries_are_logged_once_an_hour() {
        let pairing = pairing().await;
        let hour = super::UNBOUND_LOG_EVERY_MS;
        assert_eq!(pairing.unbound_sign_in("dv-a", 1_000), Some(1));
        for at in [3_000, 5_000, 7_000] {
            assert_eq!(pairing.unbound_sign_in("dv-a", at), None);
        }
        assert_eq!(pairing.unbound_sign_in("dv-b", 8_000), Some(1));
        assert_eq!(pairing.unbound_sign_in("dv-a", 1_000 + hour), Some(4));
        assert_eq!(pairing.unbound_sign_in("dv-a", 2_000 + hour), None);
    }

    /// The kind text recorded for a bridge device is the protocol's
    /// `ClientKind::Eink`, both ways, so it lists as what it is.
    #[test]
    fn the_eink_kind_is_the_protocols() {
        assert_eq!(kind_text(ClientKind::Eink), crate::eink::EINK_KIND);
        assert_eq!(kind_of(crate::eink::EINK_KIND), ClientKind::Eink);
        assert_eq!(default_scopes(Some(ClientKind::Eink)), EINK_SCOPES.to_vec());
    }

    /// A device redeeming an offer cannot claim to be an e-ink reader, and
    /// the refusal spends none of the offer's tries.
    #[tokio::test]
    async fn an_offer_never_pairs_an_eink_reader() {
        use p256::elliptic_curve::Generate as _;
        let pairing = std::sync::Arc::new(pairing().await);
        let offer = pairing.offer(None).await.unwrap();
        let key = p256::ecdsa::SigningKey::generate_from_rng(&mut rand::rng());
        let request = |kind| RedeemRequest {
            offer_id: offer.offer_id.clone(),
            code: offer.code.clone(),
            device_name: "Synthetic Kindle".into(),
            device_kind: kind,
            public_key: URL_SAFE_NO_PAD.encode(key.verifying_key().to_sec1_point(false).as_bytes()),
            scopes: Vec::new(),
        };
        let refused = pairing.redeem(request(ClientKind::Eink)).await.unwrap_err();
        assert_eq!(refused.code, ErrorCode::Invalid);
        let redeemed = pairing.redeem(request(ClientKind::Mobile)).await.unwrap();
        assert_eq!(redeemed.device_kind, Some(ClientKind::Mobile));
    }

    /// A reader pairs at Full; changing its level changes its live token's
    /// principal at once, and its kind's scopes cannot be changed directly.
    #[tokio::test]
    async fn a_reader_pairs_at_full_and_its_level_applies_live() {
        let pairing = pairing().await;
        let id = pairing
            .add_bridge_device("Synthetic Kindle", &[4u8; 65])
            .await
            .unwrap();
        assert_eq!(
            pairing.eink_access(&id).await.unwrap(),
            Some(EinkAccess::Full)
        );
        let row = pairing
            .log
            .devices()
            .await
            .unwrap()
            .into_iter()
            .find(|d| d.device_id == id)
            .unwrap();
        let grant = pairing.grant(&row).await;
        let live = pairing.principal(&grant.access_token).unwrap();
        assert!(live.eink);
        assert_eq!(live.ceiling, Some(Risk::High));
        assert!(
            pairing
                .set_eink_access(&id, EinkAccess::ViewOnly)
                .await
                .unwrap()
        );
        let live = pairing.principal(&grant.access_token).unwrap();
        assert_eq!(live.scopes, vec![Scope::Observe]);
        assert_eq!(crate::eink::level(&live), EinkAccess::ViewOnly);
        assert!(
            pairing
                .set_eink_access(&id, EinkAccess::Limited)
                .await
                .unwrap()
        );
        let live = pairing.principal(&grant.access_token).unwrap();
        assert_eq!(live.ceiling, Some(Risk::Medium));
        let listed = pairing.devices().await.unwrap();
        assert_eq!(listed[0].eink_access, Some(EinkAccess::Limited));
        assert!(
            pairing
                .set_scopes(&id, &[Scope::Observe, Scope::Control])
                .await
                .is_err()
        );
        // Not a reader: no level to set.
        pairing
            .log
            .add_device(&device("dv-phone", "mobile", 1))
            .await
            .unwrap();
        assert!(
            !pairing
                .set_eink_access("dv-phone", EinkAccess::Full)
                .await
                .unwrap()
        );
    }

    /// A reader may use the owner's terminals only once granted, only at
    /// Full access, and never a shell; changing its level takes the grant
    /// away.
    #[tokio::test]
    async fn a_reader_uses_terminals_only_when_granted_at_full() {
        let pairing = pairing().await;
        let id = pairing
            .add_bridge_device("Synthetic Kindle", &[4u8; 65])
            .await
            .unwrap();
        let row = pairing
            .log
            .devices()
            .await
            .unwrap()
            .into_iter()
            .find(|d| d.device_id == id)
            .unwrap();
        let grant = pairing.grant(&row).await;
        let live = || pairing.principal(&grant.access_token).unwrap();
        assert!(!pairing.may_use_terminals_now(&live()), "not by default");
        assert!(pairing.set_eink_terminal(&id, true).await.unwrap());
        assert!(pairing.may_use_terminals_now(&live()));
        assert!(!pairing.may_shell_now(&live()), "never a shell");
        assert!(
            pairing.devices().await.unwrap()[0]
                .scopes
                .contains(&Scope::Terminal)
        );
        // A new level is a new grant: the terminal one goes.
        assert!(
            pairing
                .set_eink_access(&id, EinkAccess::Limited)
                .await
                .unwrap()
        );
        assert!(!pairing.may_use_terminals_now(&live()));
        assert_eq!(
            pairing.set_eink_terminal(&id, true).await.unwrap_err().code,
            ErrorCode::Conflict
        );
        // Taking it away is always allowed.
        assert!(pairing.set_eink_terminal(&id, false).await.unwrap());
        assert!(
            !pairing
                .set_eink_terminal("dv-missing", false)
                .await
                .unwrap()
        );
    }

    /// Revoking a reader wakes the bridge connector's watch, and its key
    /// leaves the active ones, so its connection closes.
    #[tokio::test]
    async fn revoking_a_reader_wakes_its_bridge_connection() {
        let pairing = pairing().await;
        let id = pairing
            .add_bridge_device("Synthetic Kindle", &[4u8; 65])
            .await
            .unwrap();
        let mut seen = pairing.revocations_seen();
        assert_eq!(pairing.active_bridge_keys().await.len(), 1);
        assert!(pairing.revoke(&id).await.unwrap());
        assert!(seen.has_changed().unwrap());
        seen.mark_unchanged();
        assert!(pairing.active_bridge_keys().await.is_empty());
    }

    async fn pairing() -> Pairing {
        let pool = sqlx::sqlite::SqlitePoolOptions::new()
            .max_connections(1)
            .connect("sqlite::memory:")
            .await
            .unwrap();
        let log = SqliteClientEventLog::open(pool).await.unwrap();
        Pairing::new(
            log,
            None,
            crate::PublicUrl {
                endpoints: aidaemon_core::EndpointSource::fixed(Vec::new()),
                fallback: "http://127.0.0.1:8788".into(),
            },
            Risk::Low,
            "0123456789abcdef".into(),
        )
    }

    fn device(id: &str, kind: &str, created_at_ms: u64) -> DeviceRow {
        DeviceRow {
            device_id: id.into(),
            name: format!("Synthetic {id}"),
            kind: kind.into(),
            public_key: "unused".into(),
            scopes: "observe".into(),
            risk_ceiling: None,
            created_at_ms,
            last_seen_ms: None,
            revoked_at_ms: None,
        }
    }

    /// Every offer's door to any key shut, as when they expire.
    fn close_window(pairing: &Pairing) {
        let mut admission = pairing.admission.lock().unwrap_or_else(|p| p.into_inner());
        admission.open_until_ms = 0;
        admission.offers.clear();
    }

    const PHONE: &str = "11111111111111111111111111111111111111111111111111111111111111aa";
    const STRANGER: &str = "22222222222222222222222222222222222222222222222222222222222222bb";

    mod socket_sign_in {
        use super::*;
        use p256::ecdsa::SigningKey;
        use p256::ecdsa::signature::Signer as _;
        use p256::elliptic_curve::Generate as _;

        const DAEMON: &str = "33333333333333333333333333333333333333333333333333333333333333cc";
        const OTHER_DAEMON: &str =
            "44444444444444444444444444444444444444444444444444444444444444dd";

        struct Setup {
            pairing: Pairing,
            key: SigningKey,
        }

        /// A paired phone that signed in from PHONE once, at a daemon whose
        /// peer-to-peer address names DAEMON.
        async fn setup() -> Setup {
            let pairing = pairing().await;
            pairing.set_remote_url(Some(format!("iroh://{DAEMON}@relay.example.test")));
            let key = SigningKey::generate_from_rng(&mut rand::rng());
            let mut row = device("dv-phone", "web", now_ms());
            row.public_key =
                URL_SAFE_NO_PAD.encode(key.verifying_key().to_sec1_point(false).as_bytes());
            pairing.log.add_device(&row).await.unwrap();
            pairing.record_endpoint("dv-phone", PHONE).await;
            Setup { pairing, key }
        }

        fn nonce() -> String {
            random_hex()[..32].to_string()
        }

        fn signed(key: &SigningKey, message: &str) -> String {
            let signature: Signature = key.sign(message.as_bytes());
            URL_SAFE_NO_PAD.encode(signature.to_bytes())
        }

        /// A proof as the phone makes it: for `daemon`, from `endpoint`.
        fn proof(
            key: &SigningKey,
            daemon: &str,
            endpoint: &str,
            at: u64,
            nonce: &str,
        ) -> SocketSignIn {
            SocketSignIn {
                device_id: "dv-phone".into(),
                issued_at_ms: at,
                nonce: nonce.into(),
                signature: signed(
                    key,
                    &socket_sign_in_message(daemon, endpoint, "dv-phone", at, nonce),
                ),
            }
        }

        fn refused(result: Result<AccessGrant, ProtocolError>) -> ErrorCode {
            result.expect_err("refused").code
        }

        #[tokio::test]
        async fn a_fresh_proof_signs_in_once_and_its_token_works() {
            let s = setup().await;
            let good = proof(&s.key, DAEMON, PHONE, now_ms(), &nonce());
            let grant = s.pairing.sign_in_socket(&good, PHONE).await.unwrap();
            assert_eq!(grant.device_id, "dv-phone");
            assert!(s.pairing.principal(&grant.access_token).is_some());
            // The same proof again (a replay): refused.
            assert_eq!(
                refused(s.pairing.sign_in_socket(&good, PHONE).await),
                ErrorCode::Unauthorized
            );
            // The same random value in upper case is the same value.
            let mut shouted = good.clone();
            shouted.nonce = good.nonce.to_uppercase();
            shouted.signature = signed(
                &s.key,
                &socket_sign_in_message(
                    DAEMON,
                    PHONE,
                    "dv-phone",
                    good.issued_at_ms,
                    &shouted.nonce,
                ),
            );
            assert_eq!(
                refused(s.pairing.sign_in_socket(&shouted, PHONE).await),
                ErrorCode::Unauthorized
            );
            // A new one is fine.
            let next = proof(&s.key, DAEMON, PHONE, now_ms(), &nonce());
            assert!(s.pairing.sign_in_socket(&next, PHONE).await.is_ok());
        }

        #[tokio::test]
        async fn a_proof_is_good_only_at_this_daemon_and_from_its_own_endpoint() {
            let s = setup().await;
            // Made for another daemon.
            let elsewhere = proof(&s.key, OTHER_DAEMON, PHONE, now_ms(), &nonce());
            assert_eq!(
                refused(s.pairing.sign_in_socket(&elsewhere, PHONE).await),
                ErrorCode::Unauthorized
            );
            // Made for PHONE, sent from another endpoint (even a known one).
            s.pairing.record_endpoint("dv-phone", STRANGER).await;
            let lifted = proof(&s.key, DAEMON, PHONE, now_ms(), &nonce());
            assert_eq!(
                refused(s.pairing.sign_in_socket(&lifted, STRANGER).await),
                ErrorCode::Unauthorized
            );
            // And it was not used up by those refusals.
            assert!(s.pairing.sign_in_socket(&lifted, PHONE).await.is_ok());
        }

        #[tokio::test]
        async fn an_endpoint_the_device_never_signed_in_from_takes_a_challenge() {
            let s = setup().await;
            let new_endpoint = STRANGER;
            let first = proof(&s.key, DAEMON, new_endpoint, now_ms(), &nonce());
            assert_eq!(
                refused(s.pairing.sign_in_socket(&first, new_endpoint).await),
                ErrorCode::Unauthorized
            );
        }

        #[tokio::test]
        async fn a_stale_early_or_pre_start_proof_is_refused() {
            let s = setup().await;
            let now = now_ms();
            for at in [
                now - SOCKET_SIGN_IN_MAX_AGE_MS - 1_000,
                now + SOCKET_SIGN_IN_MAX_AHEAD_MS + 1_000,
                // Within the window, but before this gateway started: the
                // run before may have taken it.
                s.pairing.started_ms - 1,
            ] {
                let old = proof(&s.key, DAEMON, PHONE, at, &nonce());
                assert_eq!(
                    refused(s.pairing.sign_in_socket(&old, PHONE).await),
                    ErrorCode::Unauthorized,
                    "issued at {at} (now {now})"
                );
            }
        }

        /// A challenge sign-in names the daemon it was signed for: this
        /// daemon's own key passes; a signature for another daemon (one that
        /// relayed this daemon's challenge) does not, and an unbound one
        /// passes only from this computer.
        #[tokio::test]
        async fn a_challenge_signature_counts_only_at_the_daemon_it_names() {
            let s = setup().await;
            let sign = |challenge: &Challenge, audience: &str| {
                signed(
                    &s.key,
                    &challenge_message_v2(
                        &challenge.challenge_id,
                        &challenge.nonce,
                        audience,
                        Some(PHONE),
                    ),
                )
            };
            let own = format!("iroh:{DAEMON}");
            let c = s.pairing.challenge("dv-phone", Some(PHONE)).await.unwrap();
            assert!(
                s.pairing
                    .open_session(&c.challenge_id, &sign(&c, &own), Some(&own), false)
                    .await
                    .is_ok()
            );
            let other = format!("iroh:{OTHER_DAEMON}");
            let c = s.pairing.challenge("dv-phone", Some(PHONE)).await.unwrap();
            assert_eq!(
                refused(
                    s.pairing
                        .open_session(&c.challenge_id, &sign(&c, &other), Some(&other), false)
                        .await
                ),
                ErrorCode::Unauthorized
            );
            // Claiming this daemon over a signature for another fails too.
            let c = s.pairing.challenge("dv-phone", Some(PHONE)).await.unwrap();
            assert_eq!(
                refused(
                    s.pairing
                        .open_session(&c.challenge_id, &sign(&c, &other), Some(&own), false)
                        .await
                ),
                ErrorCode::Unauthorized
            );
            // A loopback address is this daemon only for a request made here.
            let local = "http://127.0.0.1:8788";
            let c = s.pairing.challenge("dv-phone", Some(PHONE)).await.unwrap();
            assert_eq!(
                refused(
                    s.pairing
                        .open_session(&c.challenge_id, &sign(&c, local), Some(local), false)
                        .await
                ),
                ErrorCode::Unauthorized
            );
            let c = s.pairing.challenge("dv-phone", Some(PHONE)).await.unwrap();
            assert!(
                s.pairing
                    .open_session(&c.challenge_id, &sign(&c, local), Some(local), true)
                    .await
                    .is_ok()
            );
            // The unbound message of older clients: from this computer only.
            let old = |c: &Challenge| signed(&s.key, &challenge_message(&c.challenge_id, &c.nonce));
            let c = s.pairing.challenge("dv-phone", None).await.unwrap();
            assert_eq!(
                refused(
                    s.pairing
                        .open_session(&c.challenge_id, &old(&c), None, false)
                        .await
                ),
                ErrorCode::Unauthorized
            );
            let c = s.pairing.challenge("dv-phone", None).await.unwrap();
            assert!(
                s.pairing
                    .open_session(&c.challenge_id, &old(&c), None, true)
                    .await
                    .is_ok()
            );
        }

        /// Asking for challenges in a device's name over and over never locks
        /// it out: the oldest makes way, the newest still signs in.
        #[tokio::test]
        async fn many_challenges_for_one_device_never_lock_it_out() {
            let s = setup().await;
            let first = s.pairing.challenge("dv-phone", None).await.unwrap();
            for _ in 0..(MAX_OPEN_CHALLENGES_PER_DEVICE * 3) {
                s.pairing.challenge("dv-phone", None).await.unwrap();
            }
            let last = s.pairing.challenge("dv-phone", None).await.unwrap();
            let own = format!("iroh:{DAEMON}");
            let sign = |c: &Challenge| {
                signed(
                    &s.key,
                    &challenge_message_v2(&c.challenge_id, &c.nonce, &own, None),
                )
            };
            assert!(
                s.pairing
                    .open_session(&last.challenge_id, &sign(&last), Some(&own), false)
                    .await
                    .is_ok()
            );
            assert_eq!(
                refused(
                    s.pairing
                        .open_session(&first.challenge_id, &sign(&first), Some(&own), false)
                        .await
                ),
                ErrorCode::Unauthorized
            );
        }

        #[tokio::test]
        async fn only_the_devices_key_signing_this_message_passes() {
            let s = setup().await;
            let now = now_ms();
            let n = nonce();
            // Another key.
            let stranger = SigningKey::generate_from_rng(&mut rand::rng());
            let forged = proof(&stranger, DAEMON, PHONE, now, &n);
            assert_eq!(
                refused(s.pairing.sign_in_socket(&forged, PHONE).await),
                ErrorCode::Unauthorized
            );
            // The device's key over a challenge message, not this one.
            let mut crossed = proof(&s.key, DAEMON, PHONE, now, &n);
            crossed.signature = signed(&s.key, &challenge_message("ch-1", &n));
            assert_eq!(
                refused(s.pairing.sign_in_socket(&crossed, PHONE).await),
                ErrorCode::Unauthorized
            );
            // A good signature with a field changed after signing.
            let mut moved = proof(&s.key, DAEMON, PHONE, now, &n);
            moved.issued_at_ms += 1;
            assert_eq!(
                refused(s.pairing.sign_in_socket(&moved, PHONE).await),
                ErrorCode::Unauthorized
            );
            // A malformed random value.
            for bad in ["short", &"z".repeat(32), &"a".repeat(65)] {
                let odd = proof(&s.key, DAEMON, PHONE, now, bad);
                assert_eq!(
                    refused(s.pairing.sign_in_socket(&odd, PHONE).await),
                    ErrorCode::Unauthorized
                );
            }
        }

        #[tokio::test]
        async fn a_revoked_device_or_a_daemon_without_an_address_refuses() {
            let s = setup().await;
            let good = proof(&s.key, DAEMON, PHONE, now_ms(), &nonce());
            s.pairing.set_remote_url(None);
            assert_eq!(
                refused(s.pairing.sign_in_socket(&good, PHONE).await),
                ErrorCode::Unauthorized
            );
            s.pairing
                .set_remote_url(Some(format!("iroh://{DAEMON}@relay.example.test")));
            s.pairing
                .log
                .revoke_device("dv-phone", now_ms())
                .await
                .unwrap();
            assert_eq!(
                refused(s.pairing.sign_in_socket(&good, PHONE).await),
                ErrorCode::Unauthorized
            );
        }

        #[tokio::test]
        async fn one_device_cannot_fill_the_memory_of_taken_proofs() {
            let s = setup().await;
            for _ in 0..MAX_SOCKET_SIGN_INS_PER_DEVICE {
                let p = proof(&s.key, DAEMON, PHONE, now_ms(), &nonce());
                s.pairing.sign_in_socket(&p, PHONE).await.unwrap();
            }
            let more = proof(&s.key, DAEMON, PHONE, now_ms(), &nonce());
            assert_eq!(
                refused(s.pairing.sign_in_socket(&more, PHONE).await),
                ErrorCode::RateLimited
            );
        }
    }

    #[tokio::test]
    async fn the_transport_admits_paired_endpoints_and_anyone_only_while_pairing() {
        let pairing = pairing().await;
        pairing.load_admission().await.unwrap();
        assert!(!pairing.admits(STRANGER), "nothing paired, nothing open");

        // An offer opens the door until it expires.
        let offer = pairing.offer(None).await.unwrap();
        assert!(pairing.admits(STRANGER));
        let open_until = pairing.admission.lock().unwrap().offers[&offer.offer_id];
        assert_eq!(open_until, offer.expires_at_ms);

        // A device's recorded endpoint is admitted; others are not.
        pairing
            .log
            .add_device(&device("dv-phone", "mobile", now_ms()))
            .await
            .unwrap();
        pairing
            .record_endpoint("dv-phone", &PHONE.to_uppercase())
            .await;
        // Reading the database again keeps the still-open offer open, and
        // does not reopen it once shut.
        assert!(pairing.admits(STRANGER));
        close_window(&pairing);
        pairing.load_admission().await.unwrap();
        assert!(pairing.admits(PHONE));
        assert!(!pairing.admits(STRANGER));
        // Not hex, or the wrong length: never recorded.
        pairing.record_endpoint("dv-phone", "not-an-endpoint").await;
        assert_eq!(pairing.admission.lock().unwrap().known.len(), 1);

        // Revoking the device closes its endpoint too.
        pairing.revoke("dv-phone").await.unwrap();
        close_window(&pairing);
        assert!(!pairing.admits(PHONE));
    }

    #[tokio::test]
    async fn revoking_a_device_ends_the_file_links_it_may_hold() {
        let pairing = pairing().await;
        let dir = tempfile::tempdir().unwrap();
        let files = Arc::new(
            crate::files::FileStore::open(dir.path().join("files"), dir.path().join("inbox"))
                .unwrap(),
        );
        pairing.set_files(files.clone());
        let path = dir.path().join("note.txt");
        std::fs::write(&path, b"synthetic").unwrap();
        let link = |files: &crate::files::FileStore| {
            let url = files
                .register(&path, "note.txt", "text/plain", 9)
                .unwrap()
                .url
                .unwrap();
            let mut it = url.trim_start_matches("/client/v1/files/").split('/');
            (
                it.next().unwrap().to_string(),
                it.next().unwrap().to_string(),
            )
        };
        let (id, held) = link(&files);
        pairing
            .log
            .add_device(&device("dv-phone", "mobile", now_ms()))
            .await
            .unwrap();

        // No such device: nothing revoked, links keep working.
        assert!(!pairing.revoke("dv-nobody").await.unwrap());
        assert!(files.signed(&id, &held).is_some());

        // The phone revoked: the link it held stops working; a device still
        // paired reads the file again at a new link.
        assert!(pairing.revoke("dv-phone").await.unwrap());
        assert!(files.signed(&id, &held).is_none());
        let (_, fresh) = link(&files);
        assert!(files.signed(&id, &fresh).is_some());
    }

    /// An offer redeemed over the peer-to-peer transport: the door to any
    /// key closes, the key that redeemed it alone waits, and approving
    /// makes it the device's; denying shuts it out.
    #[tokio::test]
    async fn a_headset_gets_at_most_watch_talk_and_approve() {
        use p256::ecdsa::SigningKey;
        use p256::elliptic_curve::Generate as _;
        let pairing = Arc::new(pairing().await);
        pairing.load_admission().await.unwrap();
        let key = SigningKey::generate_from_rng(&mut rand::rng());
        let offer = pairing.offer(None).await.unwrap();
        // It asks for everything, a live view included.
        pairing
            .redeem(RedeemRequest {
                offer_id: offer.offer_id.clone(),
                code: offer.code.clone(),
                device_name: "Synthetic Headset".into(),
                device_kind: ClientKind::Headset,
                public_key: URL_SAFE_NO_PAD
                    .encode(key.verifying_key().to_sec1_point(false).as_bytes()),
                scopes: ALL_SCOPES.to_vec(),
            })
            .await
            .unwrap();
        let device_id = pairing
            .decide(&offer.offer_id, true)
            .await
            .unwrap()
            .device_id
            .unwrap();
        let device = pairing.log.device(&device_id).await.unwrap().unwrap();
        assert_eq!(scopes_of(&device.scopes), HEADSET_SCOPES.to_vec());
        assert_eq!(device.risk_ceiling, None, "it approves with a pinch");
        // The owner cannot widen it past its kind either.
        pairing.set_scopes(&device_id, &ALL_SCOPES).await.unwrap();
        let device = pairing.log.device(&device_id).await.unwrap().unwrap();
        assert!(!scopes_of(&device.scopes).contains(&Scope::Control));
        // With nothing asked, it gets its kind's scopes.
        assert_eq!(default_scopes(Some(ClientKind::Headset)), HEADSET_SCOPES);
    }

    #[tokio::test]
    async fn redeeming_lets_in_only_the_redeemer_from_then_on() {
        use p256::ecdsa::SigningKey;
        use p256::elliptic_curve::Generate as _;
        let pairing = Arc::new(pairing().await);
        pairing.load_admission().await.unwrap();
        let key = SigningKey::generate_from_rng(&mut rand::rng());
        let redeem = |offer: &PairingOffer| RedeemRequest {
            offer_id: offer.offer_id.clone(),
            code: offer.code.clone(),
            device_name: "Synthetic Phone".into(),
            device_kind: ClientKind::Mobile,
            public_key: URL_SAFE_NO_PAD.encode(key.verifying_key().to_sec1_point(false).as_bytes()),
            scopes: Vec::new(),
        };

        let offer = pairing.offer(None).await.unwrap();
        assert!(pairing.admits(STRANGER), "open to redeem");
        let enrollment = pairing.redeem(redeem(&offer)).await.unwrap();
        assert!(!pairing.admits(STRANGER), "redeemed: closed to any key");
        pairing.note_redeemer(&enrollment, PHONE).await;
        assert!(pairing.admits(PHONE), "the redeemer waits for the owner");
        assert!(!pairing.admits(STRANGER));

        let approved = pairing.decide(&offer.offer_id, true).await.unwrap();
        let device_id = approved.device_id.unwrap();
        assert!(pairing.admits(PHONE));
        assert!(!pairing.admits(STRANGER), "no window after pairing");
        assert!(
            pairing
                .log
                .device_has_endpoint(&device_id, PHONE)
                .await
                .unwrap(),
            "approval recorded the redeemer as the device's key"
        );

        // Denied: the redeemer is let in no longer.
        let offer = pairing.offer(None).await.unwrap();
        let enrollment = pairing.redeem(redeem(&offer)).await.unwrap();
        pairing.note_redeemer(&enrollment, STRANGER).await;
        assert!(pairing.admits(STRANGER));
        pairing.decide(&offer.offer_id, false).await.unwrap();
        assert!(!pairing.admits(STRANGER));
    }

    /// Redeemed where the transport saw no key (this computer, its
    /// network): approving opens no door; the device signs in there first.
    #[tokio::test]
    async fn approving_an_offer_redeemed_elsewhere_opens_no_door() {
        use p256::ecdsa::SigningKey;
        use p256::elliptic_curve::Generate as _;
        let pairing = Arc::new(pairing().await);
        pairing.load_admission().await.unwrap();
        let key = SigningKey::generate_from_rng(&mut rand::rng());
        let offer = pairing.offer(None).await.unwrap();
        pairing
            .redeem(RedeemRequest {
                offer_id: offer.offer_id.clone(),
                code: offer.code.clone(),
                device_name: "Synthetic Laptop".into(),
                device_kind: ClientKind::Desktop,
                public_key: URL_SAFE_NO_PAD
                    .encode(key.verifying_key().to_sec1_point(false).as_bytes()),
                scopes: Vec::new(),
            })
            .await
            .unwrap();
        pairing.decide(&offer.offer_id, true).await.unwrap();
        assert!(!pairing.admits(STRANGER));
    }

    #[tokio::test]
    async fn devices_paired_before_endpoints_were_recorded_keep_the_door_open_until_seen() {
        let pairing = pairing().await;
        pairing
            .log
            .add_device(&device("dv-old-phone", "mobile", 1))
            .await
            .unwrap();
        // A browser never dials peer to peer: it is not waited for.
        pairing
            .log
            .add_device(&device("dv-old-browser", "web", 1))
            .await
            .unwrap();
        pairing.load_admission().await.unwrap();
        assert!(
            pairing.admits(STRANGER),
            "the old phone has not signed in yet"
        );
        // Only for the grace, counted from when recording began.
        let since = pairing.log.endpoint_admission_since(0).await.unwrap();
        let deadline = since + ms(UNRECORDED_GRACE);
        {
            let admission = pairing.admission.lock().unwrap();
            assert!(admission.admits(STRANGER, deadline - 1));
            assert!(
                !admission.admits(STRANGER, deadline),
                "past the grace the old phone must sign in on this network or pair again"
            );
        }
        pairing.record_endpoint("dv-old-phone", PHONE).await;
        assert!(pairing.admits(PHONE));
        assert!(!pairing.admits(STRANGER));

        // A device paired after recording began is never waited for.
        pairing
            .log
            .add_device(&device("dv-new", "mobile", now_ms() + 1))
            .await
            .unwrap();
        pairing.load_admission().await.unwrap();
        assert!(!pairing.admits(STRANGER));
    }

    #[test]
    fn codes_read_back_whatever_their_case_or_dashes() {
        let code = new_code();
        assert_eq!(code.len(), 9);
        assert_eq!(
            Pairing::code_hash("of-1", &code),
            Pairing::code_hash("of-1", &code.to_lowercase().replace('-', " "))
        );
        assert!(!code.contains('0') && !code.contains('O') && !code.contains('I'));
    }

    #[test]
    fn scopes_round_trip_as_text() {
        assert_eq!(scopes_of(&scopes_text(&ALL_SCOPES)), ALL_SCOPES.to_vec());
        assert_eq!(scopes_of("observe,bogus"), vec![Scope::Observe]);
    }
}

//! The two handshakes (SPEC §5 session, §6 pairing) as explicit state
//! machines for the daemon and, as a reference and for tests, the page.
//!
//! Two versions share the shapes below. v2 (what pages send now) adds a
//! hybrid ML-KEM-768 exchange next to the P-256 ECDH: the page sends a fresh
//! encapsulation key `K_k` in HELLO, the daemon answers with a ciphertext
//! `C_d`, both go into the transcript, and the KEM's shared secret joins the
//! ECDH secret in every key derivation. v1 (ECDH only) is still accepted
//! from pages cached before v2. The daemon answers in the version of the
//! HELLO it got ([`Hello::version`]).
//!
//! Daemon, session mode:
//! `parse_hello` → [`SessionHello::respond`] (after looking up
//! [`SessionHello::device_id`]) → send HELLO_REPLY → [`DaemonSession::finish`]
//! → send `promote` to the bridge → send [`DaemonChannel::ready_frame`].
//!
//! Daemon, pairing mode:
//! `parse_hello` → [`PairingHello::respond`] (with the owner's secret and
//! device key hash) → send HELLO_REPLY → [`DaemonPairing::finish`] → create
//! the device → send `promote` → send [`DaemonPaired::paired_control`]
//! sealed as DATA (the page sends no DATA before it opens `paired`).
//!
//! Every state consumes itself, so a step cannot run twice; every check of a
//! peer's bytes returns a typed [`Error`].

use hkdf::Hkdf;
use hmac::{Hmac, KeyInit, Mac};
use ml_kem::kem::{Decapsulate, KeyExport, TryKeyInit};
use ml_kem::{B32, DecapsulationKey768, EncapsulationKey768, Seed};
use p256::ecdh::diffie_hellman;
use p256::ecdsa::signature::{Signer, Verifier};
use p256::ecdsa::{Signature, SigningKey};
use p256::elliptic_curve::Generate;
use p256::{PublicKey, SecretKey};
use rand::Rng;
use rand::rand_core::UnwrapErr;
use rand::rngs::SysRng;
use sha2::Sha256;
use subtle::ConstantTimeEq;

use crate::error::{Error, Result};
use crate::frame::{self, FrameType, MAX_REQUEST, MAX_RESPONSE, Opener, Sealer, Version};
use crate::ids::{
    self, POINT_LEN, daemon_id, device_id, is_valid_secret, parse_ecdh_point, parse_point,
    point_bytes, sha256,
};
use crate::message;
use crate::wire::{Reader, lp_concat, put_lp};

/// The constant strings of one protocol version: the transcript label,
/// the signature prefixes and the HKDF infos (SPEC §5–7). v1 and v2 share
/// none, so keys and signatures of one can never serve the other.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Labels {
    /// `lp()`'d first in every transcript.
    pub protocol: &'static [u8],
    /// Signature prefix in session mode.
    pub session_sig: &'static [u8],
    /// Signature prefix in pairing mode.
    pub pairing_sig: &'static [u8],
    /// HKDF info for the daemon's pairing confirm key.
    pub confirm_daemon: &'static [u8],
    /// HKDF info for the device's pairing confirm key.
    pub confirm_device: &'static [u8],
    /// HKDF info for the daemon → page data key.
    pub key_d2p: &'static [u8],
    /// HKDF info for the page → daemon data key.
    pub key_p2d: &'static [u8],
}

/// v1's strings (legacy).
pub const LABELS_V1: Labels = Labels {
    protocol: b"aidaemon-bridge-v1",
    session_sig: b"aidaemon-bridge-hs-v1:",
    pairing_sig: b"aidaemon-bridge-pair-v1:",
    confirm_daemon: b"aidaemon-bridge-v1 confirm daemon",
    confirm_device: b"aidaemon-bridge-v1 confirm device",
    key_d2p: b"aidaemon-bridge-v1 key daemon to page",
    key_p2d: b"aidaemon-bridge-v1 key page to daemon",
};

/// v2's strings.
pub const LABELS_V2: Labels = Labels {
    protocol: b"aidaemon-bridge-v2",
    session_sig: b"aidaemon-bridge-hs-v2:",
    pairing_sig: b"aidaemon-bridge-pair-v2:",
    confirm_daemon: b"aidaemon-bridge-v2 confirm daemon",
    confirm_device: b"aidaemon-bridge-v2 confirm device",
    key_d2p: b"aidaemon-bridge-v2 key daemon to page",
    key_p2d: b"aidaemon-bridge-v2 key page to daemon",
};

/// The strings of `version`.
pub fn labels(version: Version) -> &'static Labels {
    match version {
        Version::V1 => &LABELS_V1,
        Version::V2 => &LABELS_V2,
    }
}

/// Session handshake (SPEC §5).
pub const MODE_SESSION: u8 = 1;
/// Pairing handshake (SPEC §6).
pub const MODE_PAIRING: u8 = 2;

/// Handshake nonce length.
pub const NONCE_LEN: usize = 32;
/// `pairing_id` length.
pub const PAIRING_ID_LEN: usize = 16;
/// Longest device name, in bytes.
pub const MAX_DEVICE_NAME: usize = 60;
/// Fewest leading bytes of `device_id` the owner's app may send. The spec
/// says only "the leading bytes from a typed code"; fewer than 4 bytes (32
/// bits) would let a guessed key pass, so they are refused.
pub const MIN_DEVICE_KEY_HASH: usize = 4;

/// ML-KEM-768 encapsulation key `K_k` length (v2).
pub const KEM_EK_LEN: usize = 1184;
/// ML-KEM-768 ciphertext `C_d` length (v2).
pub const KEM_CT_LEN: usize = 1088;
/// ML-KEM-768 decapsulation key seed `d ‖ z` length (the page's KEM key).
pub const KEM_SEED_LEN: usize = 64;
/// ML-KEM-768 encapsulation randomness `m` length (the daemon's).
pub const KEM_M_LEN: usize = 32;

/// Which side signs: hashed as `lp("daemon")` or `lp("device")`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    Daemon,
    Device,
}

impl Role {
    fn label(self) -> &'static [u8] {
        match self {
            Role::Daemon => b"daemon",
            Role::Device => b"device",
        }
    }
}

// ---------------------------------------------------------------------------
// ML-KEM-768 (v2).

/// A page's ML-KEM-768 key from its 64-byte seed `d ‖ z` (FIPS 203
/// `ML-KEM.KeyGen_internal`), and its encoded encapsulation key `K_k`.
pub fn kem_keypair(seed: &[u8; KEM_SEED_LEN]) -> (DecapsulationKey768, Vec<u8>) {
    let dk = DecapsulationKey768::from_seed(Seed::from(*seed));
    let k_k = dk.encapsulation_key().to_bytes().to_vec();
    debug_assert_eq!(k_k.len(), KEM_EK_LEN);
    (dk, k_k)
}

/// Parse `K_k`: exactly [`KEM_EK_LEN`] bytes passing FIPS 203's modulus
/// check, else [`Error::BadKemKey`].
pub fn parse_kem_key(k_k: &[u8]) -> Result<EncapsulationKey768> {
    EncapsulationKey768::new_from_slice(k_k).map_err(|_| Error::BadKemKey)
}

/// Encapsulate to `K_k` with the 32 bytes `m` (fresh random bytes; fixed
/// ones only in tests and vectors): `(C_d, ss_kem)`.
pub fn kem_encapsulate(ek: &EncapsulationKey768, m: &[u8; KEM_M_LEN]) -> (Vec<u8>, [u8; 32]) {
    let (ct, ss) = ek.encapsulate_deterministic(&B32::from(*m));
    let mut shared = [0u8; 32];
    shared.copy_from_slice(&ss);
    (ct.to_vec(), shared)
}

/// Decapsulate `C_d` ([`KEM_CT_LEN`] bytes, checked by the caller's
/// parser). A wrong ciphertext gives an unrelated secret (implicit
/// rejection), which then fails the transcript's signature or MAC.
pub fn kem_decapsulate(dk: &DecapsulationKey768, c_d: &[u8; KEM_CT_LEN]) -> [u8; 32] {
    let ss = dk
        .decapsulate_slice(c_d)
        .expect("ciphertext length is KEM_CT_LEN");
    let mut shared = [0u8; 32];
    shared.copy_from_slice(&ss);
    shared
}

// ---------------------------------------------------------------------------
// Transcripts, signatures and key derivation (shared by both sides).

/// The ML-KEM fields a v2 transcript carries; `None` is a v1 transcript.
#[derive(Debug, Clone, Copy)]
pub struct KemFields<'a> {
    /// The page's encapsulation key.
    pub k_k: &'a [u8],
    /// The daemon's ciphertext.
    pub c_d: &'a [u8],
}

fn version_for(kem: Option<KemFields<'_>>) -> Version {
    if kem.is_some() {
        Version::V2
    } else {
        Version::V1
    }
}

/// Session transcript `T` (SPEC §5): v1 without `kem`, v2 with it.
pub fn session_transcript(
    identity_pub: &[u8],
    device_pub: &[u8],
    e_k: &[u8],
    e_d: &[u8],
    n_k: &[u8],
    n_d: &[u8],
    kem: Option<KemFields<'_>>,
) -> Vec<u8> {
    let label = labels(version_for(kem)).protocol;
    match kem {
        None => lp_concat(&[
            label,
            &[MODE_SESSION],
            identity_pub,
            device_pub,
            e_k,
            e_d,
            n_k,
            n_d,
        ]),
        Some(kem) => lp_concat(&[
            label,
            &[MODE_SESSION],
            identity_pub,
            device_pub,
            e_k,
            kem.k_k,
            e_d,
            kem.c_d,
            n_k,
            n_d,
        ]),
    }
}

/// Pairing transcript `T` (SPEC §6): v1 without `kem`, v2 with it.
#[allow(clippy::too_many_arguments)]
pub fn pairing_transcript(
    device_pub: &[u8],
    device_name: &[u8],
    e_k: &[u8],
    n_k: &[u8],
    identity_pub: &[u8],
    e_d: &[u8],
    n_d: &[u8],
    pairing_id: &[u8],
    kem: Option<KemFields<'_>>,
) -> Vec<u8> {
    let label = labels(version_for(kem)).protocol;
    match kem {
        None => lp_concat(&[
            label,
            &[MODE_PAIRING],
            device_pub,
            device_name,
            e_k,
            n_k,
            identity_pub,
            e_d,
            n_d,
            pairing_id,
        ]),
        Some(kem) => lp_concat(&[
            label,
            &[MODE_PAIRING],
            device_pub,
            device_name,
            e_k,
            kem.k_k,
            n_k,
            identity_pub,
            e_d,
            kem.c_d,
            n_d,
            pairing_id,
        ]),
    }
}

/// The bytes a handshake signature covers: `prefix ‖ H(lp(role) ‖ T)`.
pub fn signed_message(prefix: &[u8], role: Role, transcript: &[u8]) -> Vec<u8> {
    let mut inner = Vec::with_capacity(4 + 6 + transcript.len());
    put_lp(&mut inner, role.label());
    inner.extend_from_slice(transcript);
    let mut out = Vec::with_capacity(prefix.len() + 32);
    out.extend_from_slice(prefix);
    out.extend_from_slice(&sha256(&inner));
    out
}

/// Sign with RFC 6979 (deterministic) ECDSA P-256/SHA-256, `r ‖ s`.
pub fn sign(key: &SigningKey, message: &[u8]) -> [u8; 64] {
    let signature: Signature = key.sign(message);
    signature.to_bytes().into()
}

/// Verify a 64-byte `r ‖ s` signature (high S accepted, SPEC §1).
pub fn verify(public: &[u8], message: &[u8], signature: &[u8]) -> Result<()> {
    let key = parse_point(public).ok_or(Error::BadPoint("signing key"))?;
    let signature = Signature::from_slice(signature).map_err(|_| Error::BadSignature)?;
    key.verify(message, &signature)
        .map_err(|_| Error::BadSignature)
}

/// The 32-byte ECDH shared secret (the X coordinate).
pub fn ecdh(secret: &SecretKey, peer: &PublicKey) -> [u8; 32] {
    let shared = diffie_hellman(secret.to_nonzero_scalar(), peer.as_affine());
    (*shared.raw_secret_bytes()).into()
}

/// The handshake's input key material (SPEC §5–7): `ECDH`, then `ss_kem`
/// in v2, then the pairing `secret` in pairing mode.
pub fn handshake_ikm(ecdh: &[u8; 32], kem_ss: Option<&[u8; 32]>, secret: Option<&[u8]>) -> Vec<u8> {
    let mut ikm = Vec::with_capacity(64 + secret.map_or(0, <[u8]>::len));
    ikm.extend_from_slice(ecdh);
    if let Some(ss) = kem_ss {
        ikm.extend_from_slice(ss);
    }
    if let Some(secret) = secret {
        ikm.extend_from_slice(secret);
    }
    ikm
}

fn expand(prk: &Hkdf<Sha256>, info: &[u8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    prk.expand(info, &mut out)
        .expect("32 bytes is a valid HKDF length");
    out
}

/// `HKDF-Extract(salt, ikm)` as a 32-byte PRK.
pub fn hkdf_extract(salt: &[u8], ikm: &[u8]) -> [u8; 32] {
    let (prk, _) = Hkdf::<Sha256>::extract(Some(salt), ikm);
    prk.into()
}

/// Both directions' data keys (SPEC §7) for a connection of `version`.
#[derive(Clone)]
pub struct DataKeys {
    pub version: Version,
    pub d2p: [u8; 32],
    pub p2d: [u8; 32],
}

impl DataKeys {
    /// Derive from a mode's `salt = H(T)` and `ikm`, with `version`'s infos.
    pub fn derive(version: Version, salt: &[u8; 32], ikm: &[u8]) -> Self {
        let prk = Hkdf::<Sha256>::new(Some(salt), ikm);
        let labels = labels(version);
        Self {
            version,
            d2p: expand(&prk, labels.key_d2p),
            p2d: expand(&prk, labels.key_p2d),
        }
    }

    /// The daemon's channel: seals daemon → page, opens page → daemon.
    pub fn daemon_channel(&self) -> (Sealer, Opener) {
        (
            Sealer::new(self.version, &self.d2p),
            Opener::new(self.version, &self.p2d, MAX_REQUEST),
        )
    }

    /// The page's channel: seals page → daemon, opens daemon → page.
    pub fn page_channel(&self) -> (Sealer, Opener) {
        (
            Sealer::new(self.version, &self.p2d),
            Opener::new(self.version, &self.d2p, MAX_RESPONSE),
        )
    }
}

/// The pairing confirm keys (SPEC §6).
#[derive(Clone)]
pub struct ConfirmKeys {
    pub daemon: [u8; 32],
    pub device: [u8; 32],
}

impl ConfirmKeys {
    /// Derive from `salt = H(T)` and the pairing `ikm`, with `version`'s
    /// infos.
    pub fn derive(version: Version, salt: &[u8; 32], ikm: &[u8]) -> Self {
        let prk = Hkdf::<Sha256>::new(Some(salt), ikm);
        let labels = labels(version);
        Self {
            daemon: expand(&prk, labels.confirm_daemon),
            device: expand(&prk, labels.confirm_device),
        }
    }
}

/// `HMAC-SHA-256(key, message)`.
pub fn hmac(key: &[u8; 32], message: &[u8]) -> [u8; 32] {
    let mut mac = <Hmac<Sha256> as KeyInit>::new_from_slice(key).expect("any key length");
    mac.update(message);
    mac.finalize().into_bytes().into()
}

fn check_mac(key: &[u8; 32], th: &[u8; 32], got: &[u8; 32]) -> Result<()> {
    let want = hmac(key, th);
    if bool::from(want.ct_eq(got)) {
        Ok(())
    } else {
        Err(Error::BadMac)
    }
}

fn check_device_name(name: &[u8]) -> Result<&str> {
    if name.is_empty() || name.len() > MAX_DEVICE_NAME {
        return Err(Error::BadDeviceName);
    }
    std::str::from_utf8(name).map_err(|_| Error::BadDeviceName)
}

fn point(bytes: [u8; POINT_LEN], field: &'static str) -> Result<PublicKey> {
    parse_ecdh_point(&bytes).ok_or(Error::BadPoint(field))
}

fn rng() -> UnwrapErr<SysRng> {
    UnwrapErr(SysRng)
}

/// A fresh ephemeral ECDH key.
pub fn random_ephemeral() -> SecretKey {
    SecretKey::generate_from_rng(&mut rng())
}

/// `N` random bytes from the OS.
pub fn random_bytes<const N: usize>() -> [u8; N] {
    let mut out = [0u8; N];
    rng().fill_bytes(&mut out);
    out
}

// ---------------------------------------------------------------------------
// HELLO parsing (daemon).

/// `K_k` as a HELLO carried it: the bytes (for the transcript) and the
/// parsed key (to encapsulate to).
struct HelloKem {
    k_k: Vec<u8>,
    ek: EncapsulationKey768,
}

impl HelloKem {
    fn read(r: &mut Reader<'_>) -> Result<Vec<u8>> {
        Ok(r.lp_fixed::<KEM_EK_LEN>("K_k")?.to_vec())
    }

    fn parse(k_k: Vec<u8>) -> Result<Self> {
        let ek = parse_kem_key(&k_k)?;
        Ok(Self { k_k, ek })
    }
}

/// The daemon's half of a v2 HELLO's KEM: `C_d` to send and `ss_kem`.
fn daemon_kem(kem: &Option<HelloKem>, m: &[u8; KEM_M_LEN]) -> Option<(Vec<u8>, [u8; 32])> {
    kem.as_ref().map(|kem| kem_encapsulate(&kem.ek, m))
}

/// A parsed HELLO; which mode the page asked for.
pub enum Hello {
    Session(SessionHello),
    Pairing(PairingHello),
}

impl Hello {
    /// The version the page greeted with; every later frame uses it.
    pub fn version(&self) -> Version {
        match self {
            Hello::Session(hello) => hello.version(),
            Hello::Pairing(hello) => hello.version(),
        }
    }
}

/// Parse a HELLO frame of either version ([`frame::MAX_HANDSHAKE_FRAME`]
/// limit, ABORT refused as [`Error::Aborted`]).
pub fn parse_hello(frame_bytes: &[u8]) -> Result<Hello> {
    let version = frame::version_of(frame_bytes);
    let body = frame::decode_handshake(frame_bytes, version, FrameType::Hello)?;
    let v2 = version == Version::V2;
    let mut r = Reader::new(body);
    let [mode] = r.lp_fixed::<1>("mode")?;
    match mode {
        MODE_SESSION => {
            let e_k = r.lp_fixed::<POINT_LEN>("E_k")?;
            let k_k = if v2 {
                Some(HelloKem::read(&mut r)?)
            } else {
                None
            };
            let n_k = r.lp_fixed::<NONCE_LEN>("N_k")?;
            let device_id = r.lp_fixed::<32>("device_id")?;
            r.finish()?;
            let e_k_key = point(e_k, "E_k")?;
            let kem = k_k.map(HelloKem::parse).transpose()?;
            Ok(Hello::Session(SessionHello {
                e_k,
                e_k_key,
                kem,
                n_k,
                device_id,
            }))
        }
        MODE_PAIRING => {
            let e_k = r.lp_fixed::<POINT_LEN>("E_k")?;
            let k_k = if v2 {
                Some(HelloKem::read(&mut r)?)
            } else {
                None
            };
            let n_k = r.lp_fixed::<NONCE_LEN>("N_k")?;
            let device_pub = r.lp_fixed::<POINT_LEN>("device_pub")?;
            let name = r.lp()?;
            r.finish()?;
            let e_k_key = point(e_k, "E_k")?;
            let kem = k_k.map(HelloKem::parse).transpose()?;
            parse_point(&device_pub).ok_or(Error::BadPoint("device_pub"))?;
            let device_name = check_device_name(name)?.to_owned();
            Ok(Hello::Pairing(PairingHello {
                e_k,
                e_k_key,
                kem,
                n_k,
                device_pub,
                device_name,
            }))
        }
        other => Err(Error::WrongMode(other)),
    }
}

/// Parse a HELLO that must be session mode (a `/v1/connect` connection).
pub fn parse_session_hello(frame_bytes: &[u8]) -> Result<SessionHello> {
    match parse_hello(frame_bytes)? {
        Hello::Session(hello) => Ok(hello),
        Hello::Pairing(_) => Err(Error::WrongMode(MODE_PAIRING)),
    }
}

/// Parse a HELLO that must be pairing mode (a joined nameplate).
pub fn parse_pairing_hello(frame_bytes: &[u8]) -> Result<PairingHello> {
    match parse_hello(frame_bytes)? {
        Hello::Pairing(hello) => Ok(hello),
        Hello::Session(_) => Err(Error::WrongMode(MODE_SESSION)),
    }
}

// ---------------------------------------------------------------------------
// Session mode, daemon side.

/// A session HELLO; look up [`device_id`](Self::device_id), then respond.
pub struct SessionHello {
    e_k: [u8; POINT_LEN],
    e_k_key: PublicKey,
    kem: Option<HelloKem>,
    n_k: [u8; NONCE_LEN],
    device_id: [u8; 32],
}

impl SessionHello {
    /// The device the page claims to be; look it up (refuse unknown or
    /// revoked) and pass its key to [`respond`](Self::respond).
    pub fn device_id(&self) -> &[u8; 32] {
        &self.device_id
    }

    /// The version the page greeted with.
    pub fn version(&self) -> Version {
        if self.kem.is_some() {
            Version::V2
        } else {
            Version::V1
        }
    }

    /// Answer with HELLO_REPLY. `device_pub` is the key on record for
    /// [`device_id`](Self::device_id), or `None` when the device is unknown
    /// or revoked (refused with [`Error::UnknownDevice`]).
    pub fn respond(
        self,
        identity_key: &SigningKey,
        device_pub: Option<&[u8]>,
    ) -> Result<(DaemonSession, Vec<u8>)> {
        self.respond_with(
            identity_key,
            device_pub,
            random_ephemeral(),
            random_bytes::<KEM_M_LEN>(),
            random_bytes::<NONCE_LEN>(),
        )
    }

    /// [`respond`](Self::respond) with given randomness (`kem_m` is unused
    /// for a v1 HELLO). Only for tests and test vectors: reusing an
    /// ephemeral key, KEM randomness or nonce breaks the protocol.
    pub fn respond_with(
        self,
        identity_key: &SigningKey,
        device_pub: Option<&[u8]>,
        ephemeral: SecretKey,
        kem_m: [u8; KEM_M_LEN],
        n_d: [u8; NONCE_LEN],
    ) -> Result<(DaemonSession, Vec<u8>)> {
        let version = self.version();
        let device_pub = device_pub.ok_or(Error::UnknownDevice)?;
        let device_pub: [u8; POINT_LEN] = device_pub
            .try_into()
            .map_err(|_| Error::BadPoint("device_pub"))?;
        parse_point(&device_pub).ok_or(Error::BadPoint("device_pub"))?;
        if device_id(&device_pub) != self.device_id {
            return Err(Error::DeviceIdMismatch);
        }
        let identity_pub = ids::verifying_key_bytes(identity_key.verifying_key());
        let e_d = point_bytes(&ephemeral.public_key());
        let kem_out = daemon_kem(&self.kem, &kem_m);
        let kem_fields = self
            .kem
            .as_ref()
            .zip(kem_out.as_ref())
            .map(|(h, (c_d, _))| KemFields { k_k: &h.k_k, c_d });
        let transcript = session_transcript(
            &identity_pub,
            &device_pub,
            &self.e_k,
            &e_d,
            &self.n_k,
            &n_d,
            kem_fields,
        );
        let sig_d = sign(
            identity_key,
            &signed_message(labels(version).session_sig, Role::Daemon, &transcript),
        );
        let body = match &kem_out {
            None => lp_concat(&[&e_d, &n_d, &sig_d]),
            Some((c_d, _)) => lp_concat(&[&e_d, c_d, &n_d, &sig_d]),
        };
        let reply = frame::handshake_frame(version, FrameType::HelloReply, &body);
        let ikm = handshake_ikm(
            &ecdh(&ephemeral, &self.e_k_key),
            kem_out.as_ref().map(|(_, ss)| ss),
            None,
        );
        Ok((
            DaemonSession {
                version,
                device_pub,
                device_id: self.device_id,
                transcript,
                ikm,
            },
            reply,
        ))
    }
}

/// Daemon, session mode: HELLO_REPLY sent, waiting for FINISH.
pub struct DaemonSession {
    version: Version,
    device_pub: [u8; POINT_LEN],
    device_id: [u8; 32],
    transcript: Vec<u8>,
    ikm: Vec<u8>,
}

impl DaemonSession {
    /// The device this handshake is for.
    pub fn device_id(&self) -> &[u8; 32] {
        &self.device_id
    }

    /// The connection's version.
    pub fn version(&self) -> Version {
        self.version
    }

    /// Check FINISH (`sig_k` by the device key); then the channel is open.
    pub fn finish(self, finish_frame: &[u8]) -> Result<DaemonChannel> {
        let body = frame::decode_handshake(finish_frame, self.version, FrameType::Finish)?;
        let mut r = Reader::new(body);
        let sig_k = r.lp_fixed::<64>("sig_k")?;
        r.finish()?;
        verify(
            &self.device_pub,
            &signed_message(
                labels(self.version).session_sig,
                Role::Device,
                &self.transcript,
            ),
            &sig_k,
        )?;
        let th = sha256(&self.transcript);
        let keys = DataKeys::derive(self.version, &th, &self.ikm);
        let (sealer, opener) = keys.daemon_channel();
        Ok(DaemonChannel {
            version: self.version,
            sealer,
            opener,
            device_id: self.device_id,
            device_pub: self.device_pub,
            transcript_hash: th,
        })
    }
}

/// The exact JSON of the session `ready` control message (SPEC §5).
pub const READY_JSON: &[u8] = br#"{"type":"ready"}"#;

/// The daemon's end of an established connection.
pub struct DaemonChannel {
    /// The connection's version (every frame carries it).
    pub version: Version,
    /// Seals daemon → page DATA.
    pub sealer: Sealer,
    /// Opens page → daemon DATA (16 MiB reassembly).
    pub opener: Opener,
    pub device_id: [u8; 32],
    pub device_pub: [u8; POINT_LEN],
    /// `H(T)`.
    pub transcript_hash: [u8; 32],
}

impl DaemonChannel {
    /// The sealed `ready` control message. In session mode the daemon sends
    /// `promote` to the bridge and then this frame, before anything else.
    pub fn ready_frame(&mut self) -> Result<Vec<u8>> {
        self.sealer
            .seal_fragment(&message::encode_control(READY_JSON), true)
    }
}

// ---------------------------------------------------------------------------
// Pairing mode, daemon side.

/// A pairing HELLO; respond with the owner's secret and device key hash.
pub struct PairingHello {
    e_k: [u8; POINT_LEN],
    e_k_key: PublicKey,
    kem: Option<HelloKem>,
    n_k: [u8; NONCE_LEN],
    device_pub: [u8; POINT_LEN],
    device_name: String,
}

impl PairingHello {
    /// The page's device key.
    pub fn device_pub(&self) -> &[u8; POINT_LEN] {
        &self.device_pub
    }

    /// The device's name (1–60 bytes of UTF-8).
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// The version the page greeted with.
    pub fn version(&self) -> Version {
        if self.kem.is_some() {
            Version::V2
        } else {
            Version::V1
        }
    }

    /// Answer with HELLO_REPLY. `secret` is the 13-character code the
    /// owner's app sent, `device_key_hash` the leading 4–32 bytes of
    /// `device_id` it sent; a mismatch is [`Error::DeviceKeyHashMismatch`].
    pub fn respond(
        self,
        identity_key: &SigningKey,
        secret: &[u8],
        device_key_hash: &[u8],
    ) -> Result<(DaemonPairing, Vec<u8>)> {
        self.respond_with(
            identity_key,
            secret,
            device_key_hash,
            random_ephemeral(),
            random_bytes::<KEM_M_LEN>(),
            random_bytes::<NONCE_LEN>(),
            random_bytes::<PAIRING_ID_LEN>(),
        )
    }

    /// [`respond`](Self::respond) with given randomness (`kem_m` is unused
    /// for a v1 HELLO). Only for tests and test vectors.
    #[allow(clippy::too_many_arguments)]
    pub fn respond_with(
        self,
        identity_key: &SigningKey,
        secret: &[u8],
        device_key_hash: &[u8],
        ephemeral: SecretKey,
        kem_m: [u8; KEM_M_LEN],
        n_d: [u8; NONCE_LEN],
        pairing_id: [u8; PAIRING_ID_LEN],
    ) -> Result<(DaemonPairing, Vec<u8>)> {
        let version = self.version();
        if !is_valid_secret(secret) {
            return Err(Error::BadSecret);
        }
        if device_key_hash.len() < MIN_DEVICE_KEY_HASH || device_key_hash.len() > 32 {
            return Err(Error::BadDeviceKeyHash);
        }
        let id = device_id(&self.device_pub);
        if !bool::from(id[..device_key_hash.len()].ct_eq(device_key_hash)) {
            return Err(Error::DeviceKeyHashMismatch);
        }
        let identity_pub = ids::verifying_key_bytes(identity_key.verifying_key());
        let e_d = point_bytes(&ephemeral.public_key());
        let kem_out = daemon_kem(&self.kem, &kem_m);
        let kem_fields = self
            .kem
            .as_ref()
            .zip(kem_out.as_ref())
            .map(|(h, (c_d, _))| KemFields { k_k: &h.k_k, c_d });
        let transcript = pairing_transcript(
            &self.device_pub,
            self.device_name.as_bytes(),
            &self.e_k,
            &self.n_k,
            &identity_pub,
            &e_d,
            &n_d,
            &pairing_id,
            kem_fields,
        );
        let th = sha256(&transcript);
        let ikm = handshake_ikm(
            &ecdh(&ephemeral, &self.e_k_key),
            kem_out.as_ref().map(|(_, ss)| ss),
            Some(secret),
        );
        let confirm = ConfirmKeys::derive(version, &th, &ikm);
        let mac_d = hmac(&confirm.daemon, &th);
        let sig_d = sign(
            identity_key,
            &signed_message(labels(version).pairing_sig, Role::Daemon, &transcript),
        );
        let body = match &kem_out {
            None => lp_concat(&[&e_d, &n_d, &identity_pub, &pairing_id, &mac_d, &sig_d]),
            Some((c_d, _)) => {
                lp_concat(&[&e_d, c_d, &n_d, &identity_pub, &pairing_id, &mac_d, &sig_d])
            }
        };
        let reply = frame::handshake_frame(version, FrameType::HelloReply, &body);
        Ok((
            DaemonPairing {
                version,
                device_pub: self.device_pub,
                device_id: id,
                device_name: self.device_name,
                identity_pub,
                pairing_id,
                transcript,
                th,
                confirm_device: confirm.device,
                ikm,
            },
            reply,
        ))
    }
}

/// Daemon, pairing mode: HELLO_REPLY sent, waiting for FINISH.
pub struct DaemonPairing {
    version: Version,
    device_pub: [u8; POINT_LEN],
    device_id: [u8; 32],
    device_name: String,
    identity_pub: [u8; POINT_LEN],
    pairing_id: [u8; PAIRING_ID_LEN],
    transcript: Vec<u8>,
    th: [u8; 32],
    confirm_device: [u8; 32],
    ikm: Vec<u8>,
}

impl DaemonPairing {
    /// The connection's version.
    pub fn version(&self) -> Version {
        self.version
    }

    /// Check FINISH: `mac_k` (constant time), then `sig_k`. On success the
    /// caller creates the device and sends [`DaemonPaired::paired_control`].
    pub fn finish(self, finish_frame: &[u8]) -> Result<DaemonPaired> {
        let body = frame::decode_handshake(finish_frame, self.version, FrameType::Finish)?;
        let mut r = Reader::new(body);
        let mac_k = r.lp_fixed::<32>("mac_k")?;
        let sig_k = r.lp_fixed::<64>("sig_k")?;
        r.finish()?;
        check_mac(&self.confirm_device, &self.th, &mac_k)?;
        verify(
            &self.device_pub,
            &signed_message(
                labels(self.version).pairing_sig,
                Role::Device,
                &self.transcript,
            ),
            &sig_k,
        )?;
        let keys = DataKeys::derive(self.version, &self.th, &self.ikm);
        let (sealer, opener) = keys.daemon_channel();
        Ok(DaemonPaired {
            channel: DaemonChannel {
                version: self.version,
                sealer,
                opener,
                device_id: self.device_id,
                device_pub: self.device_pub,
                transcript_hash: self.th,
            },
            device_name: self.device_name,
            pairing_id: self.pairing_id,
            daemon_id: daemon_id(&self.identity_pub),
        })
    }
}

/// A completed pairing on the daemon.
pub struct DaemonPaired {
    pub channel: DaemonChannel,
    pub device_name: String,
    pub pairing_id: [u8; PAIRING_ID_LEN],
    /// `daemon_id` of the identity key that signed.
    pub daemon_id: [u8; 32],
}

impl DaemonPaired {
    /// The control message (SPEC §6, §8) to seal and send once the device
    /// is created: `{"type":"paired","daemon_id":…,"route_id":…,"device":…}`,
    /// where `device` is the id the daemon gave the device (`dv-…`), which
    /// the page names when it signs in.
    pub fn paired_control(&self, route_id: &[u8; 32], device: &str) -> Vec<u8> {
        message::encode_control(&paired_json(&self.daemon_id, route_id, device))
    }
}

/// The exact JSON of the `paired` control message: keys in this order,
/// lowercase hex, no whitespace.
pub fn paired_json(daemon_id: &[u8; 32], route_id: &[u8; 32], device: &str) -> Vec<u8> {
    debug_assert!(is_device_ref(device));
    format!(
        "{{\"type\":\"paired\",\"daemon_id\":\"{}\",\"route_id\":\"{}\",\"device\":\"{}\"}}",
        hex::encode(daemon_id),
        hex::encode(route_id),
        device
    )
    .into_bytes()
}

/// A daemon's id for a device as `paired` carries it: `dv-` and 1–40
/// lowercase hex digits.
pub fn is_device_ref(device: &str) -> bool {
    device.strip_prefix("dv-").is_some_and(|hex| {
        (1..=40).contains(&hex.len()) && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    })
}

// ---------------------------------------------------------------------------
// Page side (reference implementation; the real page is js/bridge-proto.js).

/// The page's ML-KEM key for one connection (v2).
struct PageKem {
    dk: DecapsulationKey768,
    k_k: Vec<u8>,
}

impl PageKem {
    fn from_seed(seed: Option<[u8; KEM_SEED_LEN]>) -> Option<Self> {
        seed.map(|seed| {
            let (dk, k_k) = kem_keypair(&seed);
            Self { dk, k_k }
        })
    }

    fn random(version: Version) -> Option<[u8; KEM_SEED_LEN]> {
        (version == Version::V2).then(random_bytes::<KEM_SEED_LEN>)
    }
}

/// Read `C_d` from a v2 reply (nothing from a v1 one) and decapsulate it:
/// `(C_d, ss_kem)`.
fn page_kem(
    kem: &Option<PageKem>,
    r: &mut Reader<'_>,
) -> Result<Option<([u8; KEM_CT_LEN], [u8; 32])>> {
    let Some(kem) = kem else {
        return Ok(None);
    };
    let c_d = r.lp_fixed::<KEM_CT_LEN>("C_d")?;
    let ss = kem_decapsulate(&kem.dk, &c_d);
    Ok(Some((c_d, ss)))
}

fn page_fields<'a>(
    kem: &'a Option<PageKem>,
    got: &'a Option<([u8; KEM_CT_LEN], [u8; 32])>,
) -> Option<KemFields<'a>> {
    kem.as_ref()
        .zip(got.as_ref())
        .map(|(k, (c_d, _))| KemFields { k_k: &k.k_k, c_d })
}

/// The page's end of an established connection.
pub struct PageChannel {
    /// The connection's version.
    pub version: Version,
    /// Seals page → daemon DATA.
    pub sealer: Sealer,
    /// Opens daemon → page DATA (4 MiB reassembly).
    pub opener: Opener,
    /// `H(T)`.
    pub transcript_hash: [u8; 32],
}

/// Page, session mode: HELLO sent, waiting for HELLO_REPLY.
pub struct PageSession {
    device_key: SigningKey,
    device_pub: [u8; POINT_LEN],
    identity_pub: [u8; POINT_LEN],
    ephemeral: SecretKey,
    kem: Option<PageKem>,
    e_k: [u8; POINT_LEN],
    n_k: [u8; NONCE_LEN],
}

impl PageSession {
    /// Start a session of `version` with the pinned `identity_pub`;
    /// returns HELLO. Pages speak [`Version::V2`]; v1 is here for tests.
    pub fn start(
        version: Version,
        device_key: &SigningKey,
        identity_pub: &[u8],
    ) -> Result<(Self, Vec<u8>)> {
        Self::start_with(
            device_key,
            identity_pub,
            random_ephemeral(),
            PageKem::random(version),
            random_bytes::<NONCE_LEN>(),
        )
    }

    /// [`start`](Self::start) with given randomness (tests and vectors):
    /// a `kem_seed` speaks v2, `None` speaks v1.
    pub fn start_with(
        device_key: &SigningKey,
        identity_pub: &[u8],
        ephemeral: SecretKey,
        kem_seed: Option<[u8; KEM_SEED_LEN]>,
        n_k: [u8; NONCE_LEN],
    ) -> Result<(Self, Vec<u8>)> {
        let identity_pub: [u8; POINT_LEN] = identity_pub
            .try_into()
            .map_err(|_| Error::BadPoint("identity_pub"))?;
        parse_point(&identity_pub).ok_or(Error::BadPoint("identity_pub"))?;
        let device_pub = ids::verifying_key_bytes(device_key.verifying_key());
        let e_k = point_bytes(&ephemeral.public_key());
        let kem = PageKem::from_seed(kem_seed);
        let id = device_id(&device_pub);
        let (version, body) = match &kem {
            None => (Version::V1, lp_concat(&[&[MODE_SESSION], &e_k, &n_k, &id])),
            Some(kem) => (
                Version::V2,
                lp_concat(&[&[MODE_SESSION], &e_k, &kem.k_k, &n_k, &id]),
            ),
        };
        let hello = frame::handshake_frame(version, FrameType::Hello, &body);
        Ok((
            Self {
                device_key: device_key.clone(),
                device_pub,
                identity_pub,
                ephemeral,
                kem,
                e_k,
                n_k,
            },
            hello,
        ))
    }

    fn version(&self) -> Version {
        if self.kem.is_some() {
            Version::V2
        } else {
            Version::V1
        }
    }

    /// Check HELLO_REPLY (`sig_d` by the pinned identity key); returns the
    /// state waiting for `ready` and FINISH to send. The page sends no DATA
    /// until [`PageSessionAwaitReady::on_ready`] succeeds (SPEC §5).
    pub fn on_reply(self, reply_frame: &[u8]) -> Result<(PageSessionAwaitReady, Vec<u8>)> {
        let version = self.version();
        let labels = labels(version);
        let body = frame::decode_handshake(reply_frame, version, FrameType::HelloReply)?;
        let mut r = Reader::new(body);
        let e_d = r.lp_fixed::<POINT_LEN>("E_d")?;
        let got = page_kem(&self.kem, &mut r)?;
        let n_d = r.lp_fixed::<NONCE_LEN>("N_d")?;
        let sig_d = r.lp_fixed::<64>("sig_d")?;
        r.finish()?;
        let e_d_key = point(e_d, "E_d")?;
        let transcript = session_transcript(
            &self.identity_pub,
            &self.device_pub,
            &self.e_k,
            &e_d,
            &self.n_k,
            &n_d,
            page_fields(&self.kem, &got),
        );
        verify(
            &self.identity_pub,
            &signed_message(labels.session_sig, Role::Daemon, &transcript),
            &sig_d,
        )?;
        let sig_k = sign(
            &self.device_key,
            &signed_message(labels.session_sig, Role::Device, &transcript),
        );
        let finish = frame::handshake_frame(version, FrameType::Finish, &lp_concat(&[&sig_k]));
        let th = sha256(&transcript);
        let ikm = handshake_ikm(
            &ecdh(&self.ephemeral, &e_d_key),
            got.as_ref().map(|(_, ss)| ss),
            None,
        );
        let keys = DataKeys::derive(version, &th, &ikm);
        let (sealer, opener) = keys.page_channel();
        Ok((
            PageSessionAwaitReady {
                channel: PageChannel {
                    version,
                    sealer,
                    opener,
                    transcript_hash: th,
                },
            },
            finish,
        ))
    }
}

/// Page, session mode: FINISH sent, waiting for the daemon's `ready`.
pub struct PageSessionAwaitReady {
    channel: PageChannel,
}

impl PageSessionAwaitReady {
    /// Open the first daemon DATA frame, which must be the complete
    /// `ready` control message (exactly [`READY_JSON`]); then the page may
    /// send DATA.
    pub fn on_ready(mut self, data_frame: &[u8]) -> Result<PageChannel> {
        let Some(message) = self.channel.opener.open(data_frame)? else {
            return Err(Error::BadMessage("ready must be one frame"));
        };
        match message::decode_from_daemon(&message)? {
            message::DaemonMessage::Control(json) if json == READY_JSON => Ok(self.channel),
            _ => Err(Error::BadMessage("expected ready control")),
        }
    }
}

/// Page, pairing mode: HELLO sent, waiting for HELLO_REPLY.
pub struct PagePairing {
    device_key: SigningKey,
    device_pub: [u8; POINT_LEN],
    device_name: String,
    secret: Vec<u8>,
    ephemeral: SecretKey,
    kem: Option<PageKem>,
    e_k: [u8; POINT_LEN],
    n_k: [u8; NONCE_LEN],
}

/// A pairing the page has confirmed; it still waits for the `paired`
/// control message before storing anything (SPEC §6).
pub struct PagePaired {
    pub channel: PageChannel,
    pub identity_pub: [u8; POINT_LEN],
    pub daemon_id: [u8; 32],
    pub pairing_id: [u8; PAIRING_ID_LEN],
}

impl PagePairing {
    /// Start pairing in `version`; returns HELLO. Pages pair in
    /// [`Version::V2`] only; v1 is here for tests.
    pub fn start(
        version: Version,
        device_key: &SigningKey,
        device_name: &str,
        secret: &[u8],
    ) -> Result<(Self, Vec<u8>)> {
        Self::start_with(
            device_key,
            device_name,
            secret,
            random_ephemeral(),
            PageKem::random(version),
            random_bytes::<NONCE_LEN>(),
        )
    }

    /// [`start`](Self::start) with given randomness (tests and vectors):
    /// a `kem_seed` speaks v2, `None` speaks v1.
    pub fn start_with(
        device_key: &SigningKey,
        device_name: &str,
        secret: &[u8],
        ephemeral: SecretKey,
        kem_seed: Option<[u8; KEM_SEED_LEN]>,
        n_k: [u8; NONCE_LEN],
    ) -> Result<(Self, Vec<u8>)> {
        check_device_name(device_name.as_bytes())?;
        if !is_valid_secret(secret) {
            return Err(Error::BadSecret);
        }
        let device_pub = ids::verifying_key_bytes(device_key.verifying_key());
        let e_k = point_bytes(&ephemeral.public_key());
        let kem = PageKem::from_seed(kem_seed);
        let name = device_name.as_bytes();
        let (version, body) = match &kem {
            None => (
                Version::V1,
                lp_concat(&[&[MODE_PAIRING], &e_k, &n_k, &device_pub, name]),
            ),
            Some(kem) => (
                Version::V2,
                lp_concat(&[&[MODE_PAIRING], &e_k, &kem.k_k, &n_k, &device_pub, name]),
            ),
        };
        let hello = frame::handshake_frame(version, FrameType::Hello, &body);
        Ok((
            Self {
                device_key: device_key.clone(),
                device_pub,
                device_name: device_name.to_owned(),
                secret: secret.to_vec(),
                ephemeral,
                kem,
                e_k,
                n_k,
            },
            hello,
        ))
    }

    fn version(&self) -> Version {
        if self.kem.is_some() {
            Version::V2
        } else {
            Version::V1
        }
    }

    /// Check HELLO_REPLY (`mac_d` in constant time, then `sig_d`); returns
    /// the confirmed pairing and FINISH to send.
    pub fn on_reply(self, reply_frame: &[u8]) -> Result<(PagePaired, Vec<u8>)> {
        let version = self.version();
        let labels = labels(version);
        let body = frame::decode_handshake(reply_frame, version, FrameType::HelloReply)?;
        let mut r = Reader::new(body);
        let e_d = r.lp_fixed::<POINT_LEN>("E_d")?;
        let got = page_kem(&self.kem, &mut r)?;
        let n_d = r.lp_fixed::<NONCE_LEN>("N_d")?;
        let identity_pub = r.lp_fixed::<POINT_LEN>("identity_pub")?;
        let pairing_id = r.lp_fixed::<PAIRING_ID_LEN>("pairing_id")?;
        let mac_d = r.lp_fixed::<32>("mac_d")?;
        let sig_d = r.lp_fixed::<64>("sig_d")?;
        r.finish()?;
        let e_d_key = point(e_d, "E_d")?;
        parse_point(&identity_pub).ok_or(Error::BadPoint("identity_pub"))?;
        let transcript = pairing_transcript(
            &self.device_pub,
            self.device_name.as_bytes(),
            &self.e_k,
            &self.n_k,
            &identity_pub,
            &e_d,
            &n_d,
            &pairing_id,
            page_fields(&self.kem, &got),
        );
        let th = sha256(&transcript);
        let ikm = handshake_ikm(
            &ecdh(&self.ephemeral, &e_d_key),
            got.as_ref().map(|(_, ss)| ss),
            Some(&self.secret),
        );
        let confirm = ConfirmKeys::derive(version, &th, &ikm);
        check_mac(&confirm.daemon, &th, &mac_d)?;
        verify(
            &identity_pub,
            &signed_message(labels.pairing_sig, Role::Daemon, &transcript),
            &sig_d,
        )?;
        let mac_k = hmac(&confirm.device, &th);
        let sig_k = sign(
            &self.device_key,
            &signed_message(labels.pairing_sig, Role::Device, &transcript),
        );
        let finish =
            frame::handshake_frame(version, FrameType::Finish, &lp_concat(&[&mac_k, &sig_k]));
        let keys = DataKeys::derive(version, &th, &ikm);
        let (sealer, opener) = keys.page_channel();
        Ok((
            PagePaired {
                channel: PageChannel {
                    version,
                    sealer,
                    opener,
                    transcript_hash: th,
                },
                identity_pub,
                daemon_id: daemon_id(&identity_pub),
                pairing_id,
            },
            finish,
        ))
    }
}

#[cfg(test)]
mod tests;

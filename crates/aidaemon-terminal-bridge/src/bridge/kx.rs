//! Key agreement for a relayed terminal session (the Telegram Mini App ↔
//! this daemon, through the terminal broker, which only forwards bytes).
//!
//! v1 (legacy, kept for Mini App pages loaded before v2): one AES-256-GCM key
//! for both directions from ECDH(daemon's long-term key, client's fresh
//! key). Anyone who later learns the long-term key can read every recorded
//! v1 session, and a future quantum computer can read them all.
//!
//! v2: the client sends a fresh P-256 point `E_c` and a fresh ML-KEM-768
//! encapsulation key `K_c`; the daemon answers with a fresh point `E_d`, the
//! ML-KEM ciphertext `C` and a confirmation value.
//!
//! ```text
//! T       = "aidaemon-terminal-v2" ‖ lp(session_id) ‖ lp(S_d) ‖ lp(E_c) ‖ lp(K_c) ‖ lp(E_d) ‖ lp(C)
//! ikm     = ECDH(e_d, E_c) ‖ ECDH(s_d, E_c) ‖ ML-KEM shared secret
//! keys    = HKDF-SHA-256(salt = SHA-256(T), ikm), expanded with
//!           "aidaemon-terminal-v2 client to daemon" / "… daemon to client" /
//!           "… confirm" (32 bytes each)
//! ```
//!
//! `ECDH(e_d, E_c)` gives forward secrecy, `ECDH(s_d, E_c)` proves the
//! answer comes from the key whose fingerprint the client pinned (only its
//! holder can produce the confirmation), and the ML-KEM secret keeps a
//! recorded session sealed against a quantum computer. Each direction has its
//! own key, so the broker cannot reflect a frame back to its sender.

use super::*;
use ml_kem::kem::TryKeyInit;
use ml_kem::{B32, EncapsulationKey768};

const V2_LABEL: &[u8] = b"aidaemon-terminal-v2";
const V2_CLIENT_TO_DAEMON: &[u8] = b"aidaemon-terminal-v2 client to daemon";
const V2_DAEMON_TO_CLIENT: &[u8] = b"aidaemon-terminal-v2 daemon to client";
const V2_CONFIRM: &[u8] = b"aidaemon-terminal-v2 confirm";
/// An uncompressed SEC1 P-256 point, as WebCrypto exports it.
const POINT_LEN: usize = 65;
const KEM_EK_LEN: usize = 1184;

/// A session's two AEAD keys, seen from the daemon.
pub(crate) struct RelayCiphers {
    /// Daemon → client.
    pub(crate) send: Aes256Gcm,
    /// Client → daemon.
    pub(crate) recv: Aes256Gcm,
}

/// What a v2 client hello yields: the keys and the fields of the reply.
pub(crate) struct V2Answer {
    pub(crate) ciphers: RelayCiphers,
    pub(crate) daemon_eph: Vec<u8>,
    pub(crate) kem_ct: Vec<u8>,
    pub(crate) confirm: [u8; 32],
}

/// A client hello, keyed: the session's ciphers and the v2 reply fields,
/// if the client spoke v2.
pub(crate) struct KeyedHello {
    pub(crate) ciphers: RelayCiphers,
    v2: Option<V2Reply>,
}

struct V2Reply {
    daemon_eph: Vec<u8>,
    kem_ct: Vec<u8>,
    confirm: [u8; 32],
}

impl KeyedHello {
    /// The plaintext `e2ee_server_ready` frame for this hello.
    pub(crate) fn server_ready(&self, relay_session_id: &str, fingerprint: &str) -> Value {
        let mut ready = json!({
            "type": "e2ee_server_ready",
            "session_id": relay_session_id,
            "fingerprint": fingerprint,
        });
        if let Some(v2) = &self.v2 {
            ready["kx"] = json!(2);
            ready["daemon_eph"] = json!(b64_encode(&v2.daemon_eph));
            ready["kem_ct"] = json!(b64_encode(&v2.kem_ct));
            ready["confirm"] = json!(b64_encode(&v2.confirm));
        }
        ready
    }
}

/// Keys a client hello: v2 when it says `"kx": 2` (and then both of its v2
/// fields must be valid), the legacy v1 otherwise.
pub(crate) fn key_client_hello(
    daemon_static: &SecretKey,
    frame: &Value,
    relay_session_id: &str,
    client_pub_b64: &str,
) -> anyhow::Result<KeyedHello> {
    // `kx` is a schema field of the hello (machine format).
    if frame.get("kx").and_then(Value::as_u64) != Some(2) {
        return Ok(KeyedHello {
            ciphers: derive_v1(daemon_static, relay_session_id, client_pub_b64)?,
            v2: None,
        });
    }
    let client_kem_ek = frame
        .get("client_kem_ek")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow::anyhow!("v2 client hello without client_kem_ek"))?;
    let answer = answer_v2(
        daemon_static,
        relay_session_id,
        &b64_decode(client_pub_b64)?,
        &b64_decode(client_kem_ek)?,
    )?;
    Ok(KeyedHello {
        ciphers: answer.ciphers,
        v2: Some(V2Reply {
            daemon_eph: answer.daemon_eph,
            kem_ct: answer.kem_ct,
            confirm: answer.confirm,
        }),
    })
}

/// v1: one key for both directions (see the module docs).
pub(crate) fn derive_v1(
    daemon_private_key: &SecretKey,
    relay_session_id: &str,
    client_pub_b64: &str,
) -> anyhow::Result<RelayCiphers> {
    let client_pub_raw = b64_decode(client_pub_b64)?;
    let client_pub = PublicKey::from_sec1_bytes(&client_pub_raw)?;
    let shared = diffie_hellman(
        daemon_private_key.to_nonzero_scalar(),
        client_pub.as_affine(),
    );
    let salt = Sha256::digest(relay_session_id.as_bytes());
    #[allow(deprecated)]
    let hk = Hkdf::<Sha256>::new(Some(&salt), shared.raw_secret_bytes().as_slice());
    let mut key = [0u8; 32];
    hk.expand(KEY_INFO, &mut key)
        .map_err(|_| anyhow::anyhow!("HKDF key expansion failed"))?;
    let cipher = Aes256Gcm::new_from_slice(&key)
        .map_err(|_| anyhow::anyhow!("failed to build AES-256-GCM cipher"))?;
    Ok(RelayCiphers {
        send: cipher.clone(),
        recv: cipher,
    })
}

/// v2 with fresh randomness: the daemon's ephemeral key and the ML-KEM
/// message.
pub(crate) fn answer_v2(
    daemon_static: &SecretKey,
    relay_session_id: &str,
    client_pub: &[u8],
    client_kem_ek: &[u8],
) -> anyhow::Result<V2Answer> {
    let ephemeral = SecretKey::generate_from_rng(&mut UnwrapErr(SysRng));
    let mut kem_m = [0u8; 32];
    UnwrapErr(SysRng).fill_bytes(&mut kem_m);
    answer_v2_with(
        daemon_static,
        &ephemeral,
        &kem_m,
        relay_session_id,
        client_pub,
        client_kem_ek,
    )
}

/// v2 from given randomness (tests and vectors pin it).
pub(crate) fn answer_v2_with(
    daemon_static: &SecretKey,
    ephemeral: &SecretKey,
    kem_m: &[u8; 32],
    relay_session_id: &str,
    client_pub: &[u8],
    client_kem_ek: &[u8],
) -> anyhow::Result<V2Answer> {
    let secrets = v2_secrets(
        daemon_static,
        ephemeral,
        kem_m,
        relay_session_id,
        client_pub,
        client_kem_ek,
    )?;
    let cipher = |key: &[u8; 32]| {
        Aes256Gcm::new_from_slice(key)
            .map_err(|_| anyhow::anyhow!("failed to build AES-256-GCM cipher"))
    };
    Ok(V2Answer {
        ciphers: RelayCiphers {
            send: cipher(&secrets.daemon_to_client)?,
            recv: cipher(&secrets.client_to_daemon)?,
        },
        daemon_eph: secrets.daemon_eph.clone(),
        kem_ct: secrets.kem_ct.clone(),
        confirm: secrets.confirm,
    })
}

/// The raw v2 outputs; the keys are wiped when this drops.
pub(crate) struct V2Secrets {
    pub(crate) client_to_daemon: [u8; 32],
    pub(crate) daemon_to_client: [u8; 32],
    pub(crate) confirm: [u8; 32],
    pub(crate) daemon_eph: Vec<u8>,
    pub(crate) kem_ct: Vec<u8>,
}

impl Drop for V2Secrets {
    fn drop(&mut self) {
        self.client_to_daemon.fill(0);
        self.daemon_to_client.fill(0);
    }
}

pub(crate) fn v2_secrets(
    daemon_static: &SecretKey,
    ephemeral: &SecretKey,
    kem_m: &[u8; 32],
    relay_session_id: &str,
    client_pub: &[u8],
    client_kem_ek: &[u8],
) -> anyhow::Result<V2Secrets> {
    anyhow::ensure!(
        client_pub.len() == POINT_LEN && client_pub[0] == 0x04,
        "client key is not an uncompressed P-256 point"
    );
    anyhow::ensure!(
        client_kem_ek.len() == KEM_EK_LEN,
        "client ML-KEM key has the wrong length"
    );
    let client_point = PublicKey::from_sec1_bytes(client_pub)
        .map_err(|_| anyhow::anyhow!("client key is not on P-256"))?;
    // FIPS 203's modulus check happens here.
    let ek = EncapsulationKey768::new_from_slice(client_kem_ek)
        .map_err(|_| anyhow::anyhow!("client ML-KEM key is malformed"))?;
    // Encaps with a uniformly random message `m` is FIPS 203 ML-KEM.Encaps
    // itself; taking `m` as an argument lets the vectors pin it.
    let (kem_ct, kem_ss) = ek.encapsulate_deterministic(&B32::from(*kem_m));

    let dh_eph = diffie_hellman(ephemeral.to_nonzero_scalar(), client_point.as_affine());
    let dh_static = diffie_hellman(daemon_static.to_nonzero_scalar(), client_point.as_affine());

    let static_pub = daemon_static.public_key().to_sec1_point(false);
    let eph_pub = ephemeral.public_key().to_sec1_point(false);
    let mut transcript = V2_LABEL.to_vec();
    for part in [
        relay_session_id.as_bytes(),
        static_pub.as_bytes(),
        client_pub,
        client_kem_ek,
        eph_pub.as_bytes(),
        kem_ct.as_slice(),
    ] {
        put_lp(&mut transcript, part);
    }
    let salt = Sha256::digest(&transcript);

    let mut ikm = Vec::with_capacity(96);
    #[allow(deprecated)]
    ikm.extend_from_slice(dh_eph.raw_secret_bytes().as_slice());
    #[allow(deprecated)]
    ikm.extend_from_slice(dh_static.raw_secret_bytes().as_slice());
    ikm.extend_from_slice(kem_ss.as_slice());
    let hk = Hkdf::<Sha256>::new(Some(&salt), &ikm);
    ikm.fill(0);
    let expand = |info: &[u8]| -> anyhow::Result<[u8; 32]> {
        let mut out = [0u8; 32];
        hk.expand(info, &mut out)
            .map_err(|_| anyhow::anyhow!("HKDF key expansion failed"))?;
        Ok(out)
    };
    Ok(V2Secrets {
        client_to_daemon: expand(V2_CLIENT_TO_DAEMON)?,
        daemon_to_client: expand(V2_DAEMON_TO_CLIENT)?,
        confirm: expand(V2_CONFIRM)?,
        daemon_eph: eph_pub.as_bytes().to_vec(),
        kem_ct: kem_ct.to_vec(),
    })
}

/// `lp(x)`: 4-byte big-endian length, then `x`.
pub(crate) fn put_lp(out: &mut Vec<u8>, part: &[u8]) {
    out.extend_from_slice(&(part.len() as u32).to_be_bytes());
    out.extend_from_slice(part);
}

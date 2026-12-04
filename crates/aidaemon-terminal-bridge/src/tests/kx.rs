//! The relay channel's v2 key agreement (`bridge::kx`), checked against a
//! client written from the module docs, and the vector the Mini App's
//! JavaScript reproduces (`vectors/kx-v2.golden`; regenerate with
//! `UPDATE_KX_VECTOR=1`).

use super::*;
use crate::bridge::kx::{self, put_lp};
use ml_kem::kem::{Decapsulate, KeyExport};
use ml_kem::{Ciphertext, DecapsulationKey768, MlKem768, Seed};

const SESSION: &str = "relay-session-v2";

fn scalar(byte: u8) -> SecretKey {
    SecretKey::from_slice(&[byte; 32]).expect("valid scalar")
}

fn kem_key() -> DecapsulationKey768 {
    let seed: [u8; 64] = std::array::from_fn(|i| i as u8);
    DecapsulationKey768::from_seed(Seed::from(seed))
}

fn kem_m() -> [u8; 32] {
    std::array::from_fn(|i| 64 + i as u8)
}

fn raw(key: &SecretKey) -> Vec<u8> {
    key.public_key().to_sec1_point(false).as_bytes().to_vec()
}

/// The client's side, from the module docs: `[c2d, d2c, confirm]`.
fn client_side(
    client: &SecretKey,
    dk: &DecapsulationKey768,
    daemon_static_pub: &[u8],
    daemon_eph: &[u8],
    kem_ct: &[u8],
) -> [[u8; 32]; 3] {
    let ek = dk.encapsulation_key().to_bytes();
    let ct = Ciphertext::<MlKem768>::try_from(kem_ct).expect("ciphertext length");
    let ss = dk.decapsulate(&ct);
    let eph = PublicKey::from_sec1_bytes(daemon_eph).expect("daemon point");
    let stat = PublicKey::from_sec1_bytes(daemon_static_pub).expect("static point");
    let dh_eph = diffie_hellman(client.to_nonzero_scalar(), eph.as_affine());
    let dh_static = diffie_hellman(client.to_nonzero_scalar(), stat.as_affine());

    let mut t = b"aidaemon-terminal-v2".to_vec();
    for part in [
        SESSION.as_bytes(),
        daemon_static_pub,
        &raw(client),
        ek.as_slice(),
        daemon_eph,
        kem_ct,
    ] {
        put_lp(&mut t, part);
    }
    let mut ikm = Vec::new();
    #[allow(deprecated)]
    ikm.extend_from_slice(dh_eph.raw_secret_bytes().as_slice());
    #[allow(deprecated)]
    ikm.extend_from_slice(dh_static.raw_secret_bytes().as_slice());
    ikm.extend_from_slice(ss.as_slice());
    let hk = Hkdf::<Sha256>::new(Some(&Sha256::digest(&t)), &ikm);
    let out = |info: &[u8]| {
        let mut key = [0u8; 32];
        hk.expand(info, &mut key).expect("expand");
        key
    };
    [
        out(b"aidaemon-terminal-v2 client to daemon"),
        out(b"aidaemon-terminal-v2 daemon to client"),
        out(b"aidaemon-terminal-v2 confirm"),
    ]
}

fn seal(cipher: &Aes256Gcm, aad: &[u8], msg: &[u8]) -> Vec<u8> {
    cipher
        .encrypt(Nonce::from_slice(&[9u8; 12]), Payload { msg, aad })
        .expect("encrypt")
}

fn open(cipher: &Aes256Gcm, aad: &[u8], ct: &[u8]) -> Option<Vec<u8>> {
    cipher
        .decrypt(Nonce::from_slice(&[9u8; 12]), Payload { msg: ct, aad })
        .ok()
}

#[test]
fn v2_client_and_daemon_agree_on_both_keys() {
    let (daemon, client, dk) = (scalar(1), scalar(2), kem_key());
    let ek = dk.encapsulation_key().to_bytes();
    let answer = kx::answer_v2(&daemon, SESSION, &raw(&client), ek.as_slice()).expect("answer");
    let [c2d, d2c, confirm] = client_side(
        &client,
        &dk,
        &raw(&daemon),
        &answer.daemon_eph,
        &answer.kem_ct,
    );
    assert_eq!(confirm, answer.confirm);

    let client_send = Aes256Gcm::new_from_slice(&c2d).unwrap();
    let client_recv = Aes256Gcm::new_from_slice(&d2c).unwrap();
    let aad = b"relay-session-v2:1";
    let up = seal(&client_send, aad, b"stdin");
    assert_eq!(
        open(&answer.ciphers.recv, aad, &up).as_deref(),
        Some(&b"stdin"[..])
    );
    let down = seal(&answer.ciphers.send, aad, b"stdout");
    assert_eq!(
        open(&client_recv, aad, &down).as_deref(),
        Some(&b"stdout"[..])
    );
    // Per-direction keys: a frame bounced back to its sender does not open.
    assert!(open(&answer.ciphers.recv, aad, &down).is_none());
    assert!(open(&client_recv, aad, &up).is_none());
}

#[test]
fn v2_answers_are_fresh_per_hello() {
    let (daemon, client, dk) = (scalar(1), scalar(2), kem_key());
    let ek = dk.encapsulation_key().to_bytes();
    let a = kx::answer_v2(&daemon, SESSION, &raw(&client), ek.as_slice()).unwrap();
    let b = kx::answer_v2(&daemon, SESSION, &raw(&client), ek.as_slice()).unwrap();
    assert_ne!(a.daemon_eph, b.daemon_eph);
    assert_ne!(a.kem_ct, b.kem_ct);
    assert_ne!(a.confirm, b.confirm);
}

#[test]
fn v2_needs_the_long_term_key_the_client_pinned() {
    // A relay answering with its own keys cannot produce the client's
    // confirmation: the static DH binds the pinned key.
    let (daemon, impostor, client, dk) = (scalar(1), scalar(5), scalar(2), kem_key());
    let ek = dk.encapsulation_key().to_bytes();
    let answer = kx::answer_v2(&impostor, SESSION, &raw(&client), ek.as_slice()).unwrap();
    let [_, _, confirm] = client_side(
        &client,
        &dk,
        &raw(&daemon),
        &answer.daemon_eph,
        &answer.kem_ct,
    );
    assert_ne!(confirm, answer.confirm);
}

#[test]
fn v2_tampered_fields_break_the_confirmation() {
    let (daemon, client, dk) = (scalar(1), scalar(2), kem_key());
    let ek = dk.encapsulation_key().to_bytes();
    let answer = kx::answer_v2(&daemon, SESSION, &raw(&client), ek.as_slice()).unwrap();
    let mut ct = answer.kem_ct.clone();
    ct[100] ^= 1;
    let [_, _, confirm] = client_side(&client, &dk, &raw(&daemon), &answer.daemon_eph, &ct);
    assert_ne!(confirm, answer.confirm);
}

#[test]
fn v2_refuses_malformed_client_keys() {
    let (daemon, client, dk) = (scalar(1), scalar(2), kem_key());
    let ek = dk.encapsulation_key().to_bytes().to_vec();
    assert!(kx::answer_v2(&daemon, SESSION, &raw(&client), &ek[..1183]).is_err());
    // A coefficient at or above q fails FIPS 203's modulus check.
    let mut bad = ek.clone();
    bad[0] = 0xff;
    bad[1] |= 0x0f;
    assert!(kx::answer_v2(&daemon, SESSION, &raw(&client), &bad).is_err());
    let compressed = client.public_key().to_sec1_point(true).as_bytes().to_vec();
    assert!(kx::answer_v2(&daemon, SESSION, &compressed, &ek).is_err());
}

#[test]
fn hello_without_kx_stays_on_v1_and_v2_hello_needs_its_kem_key() {
    let (daemon, client) = (scalar(1), scalar(2));
    let client_pub = b64_encode(&raw(&client));
    let v1 = kx::key_client_hello(&daemon, &json!({}), SESSION, &client_pub).unwrap();
    let ready = v1.server_ready(SESSION, "fp");
    assert!(ready.get("kx").is_none());
    assert!(kx::key_client_hello(&daemon, &json!({"kx": 2}), SESSION, &client_pub).is_err());

    let ek = kem_key().encapsulation_key().to_bytes();
    let v2 = kx::key_client_hello(
        &daemon,
        &json!({"kx": 2, "client_kem_ek": b64_encode(ek.as_slice())}),
        SESSION,
        &client_pub,
    )
    .unwrap();
    let ready = v2.server_ready(SESSION, "fp");
    assert_eq!(ready["kx"], json!(2));
    for field in ["daemon_eph", "kem_ct", "confirm"] {
        assert!(
            ready[field].as_str().is_some_and(|v| !v.is_empty()),
            "{field}"
        );
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn v2_vector_matches_golden() {
    let (daemon, client, eph, dk) = (scalar(1), scalar(2), scalar(3), kem_key());
    let ek = dk.encapsulation_key().to_bytes();
    let s = kx::v2_secrets(
        &daemon,
        &eph,
        &kem_m(),
        SESSION,
        &raw(&client),
        ek.as_slice(),
    )
    .unwrap();
    let [c2d, d2c, confirm] = client_side(&client, &dk, &raw(&daemon), &s.daemon_eph, &s.kem_ct);
    assert_eq!(
        (c2d, d2c, confirm),
        (s.client_to_daemon, s.daemon_to_client, s.confirm)
    );

    let seed: [u8; 64] = std::array::from_fn(|i| i as u8);
    let vector = json!({
        "about": "aidaemon terminal relay key agreement v2 (crates/aidaemon-terminal-bridge/src/bridge/kx.rs). The Mini App's client must reproduce confirm and both keys from these inputs.",
        "session_id": SESSION,
        "daemon_static_pub": hex(&raw(&daemon)),
        "client_d": hex(&client.to_bytes()),
        "client_pub": hex(&raw(&client)),
        "kem_seed": hex(&seed),
        "kem_m": hex(&kem_m()),
        "daemon_eph": hex(&s.daemon_eph),
        "kem_ct": hex(&s.kem_ct),
        "confirm": hex(&s.confirm),
        "client_to_daemon": hex(&s.client_to_daemon),
        "daemon_to_client": hex(&s.daemon_to_client),
    });
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("vectors/kx-v2.golden");
    let text = serde_json::to_string_pretty(&vector).unwrap() + "\n";
    if std::env::var_os("UPDATE_KX_VECTOR").is_some() {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, &text).unwrap();
    }
    assert_eq!(std::fs::read_to_string(&path).expect("golden"), text);
}

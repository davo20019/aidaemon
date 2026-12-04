//! Test vectors (SPEC §9). This test recomputes `vectors/v1.golden` and
//! `vectors/v2.golden` from fixed inputs and fails if a file differs, so the
//! vectors cannot drift from the code. Regenerate on purpose with
//! `UPDATE_BRIDGE_VECTORS=1 cargo test -p aidaemon-bridge-proto --test vectors`.
//! It also checks `vectors/mlkem768.golden`, the ML-KEM interop vector the
//! page's bundle reproduces.

use aidaemon_bridge_proto::frame::{self, FrameType, Sealer, Version};
use aidaemon_bridge_proto::handshake::{
    self, ConfirmKeys, DataKeys, KEM_CT_LEN, KEM_SEED_LEN, KemFields, PagePairing, PageSession,
    Role, ecdh, handshake_ikm, hkdf_extract, hmac, kem_decapsulate, kem_encapsulate, kem_keypair,
    labels, paired_json, pairing_transcript, parse_kem_key, parse_pairing_hello,
    parse_session_hello, session_transcript, signed_message,
};
use aidaemon_bridge_proto::ids::{
    daemon_id, device_id, parse_ecdh_point, point_bytes, route_id, sha256, verifying_key_bytes,
};
use aidaemon_bridge_proto::login::{login_message, sign_login, verify_login};
use aidaemon_bridge_proto::message::{Request, Response, encode_control};
use p256::ecdsa::{Signature, SigningKey};
use p256::{NonZeroScalar, SecretKey};
use serde_json::{Map, Value, json};

const SECRET: &str = "7K3M9QXR2TVW4";
const NAMEPLATE: &str = "4F7Q";
const DEVICE_NAME: &str = "Mia\u{2019}s Kindle";

/// Fixed inputs for one version's vectors: every scalar, nonce and KEM
/// seed is SHA-256 of `"aidaemon-bridge-v<N> test vector <label>"`.
struct Seeds(Version);

impl Seeds {
    fn seed(&self, label: &str) -> [u8; 32] {
        sha256(format!("aidaemon-bridge-v{} test vector {label}", self.0.byte()).as_bytes())
    }

    fn signing(&self, label: &str) -> ([u8; 32], SigningKey) {
        let d = self.seed(label);
        (d, SigningKey::from_slice(&d).expect("scalar in range"))
    }

    fn ephemeral(&self, label: &str) -> ([u8; 32], SecretKey) {
        let d = self.seed(label);
        (d, SecretKey::from_slice(&d).expect("scalar in range"))
    }

    /// A 64-byte ML-KEM seed `d ‖ z` (v2 only).
    fn kem_seed(&self, label: &str) -> Option<[u8; KEM_SEED_LEN]> {
        (self.0 == Version::V2).then(|| {
            let mut out = [0u8; KEM_SEED_LEN];
            out[..32].copy_from_slice(&self.seed(&format!("{label} d")));
            out[32..].copy_from_slice(&self.seed(&format!("{label} z")));
            out
        })
    }
}

fn h(bytes: impl AsRef<[u8]>) -> Value {
    Value::String(hex::encode(bytes))
}

fn high_s(sig: &[u8]) -> [u8; 64] {
    let sig = Signature::from_slice(sig).unwrap();
    let (r, s) = sig.split_scalars();
    let neg: NonZeroScalar = -s;
    Signature::from_scalars(r.to_bytes(), neg.to_bytes())
        .unwrap()
        .to_bytes()
        .into()
}

fn lp_fields(frame_bytes: &[u8]) -> Vec<Vec<u8>> {
    let mut body = &frame_bytes[frame::HEADER_LEN..];
    let mut out = Vec::new();
    while !body.is_empty() {
        let len = u32::from_be_bytes(body[..4].try_into().unwrap()) as usize;
        out.push(body[4..4 + len].to_vec());
        body = &body[4 + len..];
    }
    out
}

fn data(
    direction: &str,
    counter: u64,
    final_fragment: bool,
    plaintext: &[u8],
    frame: &[u8],
) -> Value {
    json!({
        "direction": direction,
        "counter": counter,
        "final": final_fragment,
        "plaintext": h(plaintext),
        "frame": h(frame),
    })
}

fn request() -> Request {
    Request {
        request_id: 0x0102_0304,
        method: "POST".into(),
        path_and_query: "/client/v1/sessions/synthetic-1/messages?wait=1".into(),
        headers: vec![
            ("authorization".into(), "Bearer synthetic-token".into()),
            ("content-type".into(), "application/json".into()),
            ("x-aidaemon-request-id".into(), "req-1".into()),
        ],
        body: br#"{"text":"hello from the e-ink reader"}"#.to_vec(),
    }
}

fn response() -> Response {
    Response {
        request_id: 0x0102_0304,
        status: 201,
        headers: vec![("content-type".into(), "application/json".into())],
        body: br#"{"ok":true}"#.to_vec(),
    }
}

fn request_json(r: &Request) -> Value {
    json!({
        "request_id": r.request_id,
        "method": r.method,
        "path_and_query": r.path_and_query,
        "headers": r.headers.iter().map(|(n, v)| json!([n, v])).collect::<Vec<_>>(),
        "body": h(&r.body),
        "encoded": h(r.encode().unwrap()),
    })
}

fn response_json(r: &Response) -> Value {
    json!({
        "request_id": r.request_id,
        "status": r.status,
        "headers": r.headers.iter().map(|(n, v)| json!([n, v])).collect::<Vec<_>>(),
        "body": h(&r.body),
        "encoded": h(r.encode().unwrap()),
    })
}

/// The KEM fields of a v2 vector: the seed and `K_k`, `m` and `C_d`, and
/// `ss_kem` as both sides compute it.
struct KemVector {
    seed: [u8; KEM_SEED_LEN],
    k_k: Vec<u8>,
    m: [u8; 32],
    c_d: Vec<u8>,
    ss: [u8; 32],
}

impl KemVector {
    fn new(seeds: &Seeds, who: &str, hello: &[u8], reply: &[u8]) -> Option<Self> {
        let seed = seeds.kem_seed(&format!("{who} page kem seed"))?;
        let m = seeds.seed(&format!("{who} daemon kem m"));
        let (dk, k_k) = kem_keypair(&seed);
        // K_k is HELLO's third field, C_d HELLO_REPLY's second.
        assert_eq!(lp_fields(hello)[2], k_k);
        let (c_d, ss) = kem_encapsulate(&parse_kem_key(&k_k).unwrap(), &m);
        assert_eq!(lp_fields(reply)[1], c_d);
        let ct: [u8; KEM_CT_LEN] = c_d.clone().try_into().unwrap();
        assert_eq!(kem_decapsulate(&dk, &ct), ss);
        Some(Self {
            seed,
            k_k,
            m,
            c_d,
            ss,
        })
    }

    fn fields(&self) -> KemFields<'_> {
        KemFields {
            k_k: &self.k_k,
            c_d: &self.c_d,
        }
    }

    fn insert(&self, into: &mut Value) {
        let map = into.as_object_mut().unwrap();
        map.insert("kem_seed".into(), h(self.seed));
        map.insert("K_k".into(), h(&self.k_k));
        map.insert("kem_m".into(), h(self.m));
        map.insert("C_d".into(), h(&self.c_d));
        map.insert("ss_kem".into(), h(self.ss));
    }
}

fn build(version: Version) -> Value {
    let v2 = version == Version::V2;
    let seeds = Seeds(version);
    let l = labels(version);
    let (identity_d, identity) = seeds.signing("identity key");
    let (device_d, device) = seeds.signing("device key");
    let (login_d, login) = seeds.signing("login key");
    let identity_pub = verifying_key_bytes(identity.verifying_key());
    let device_pub = verifying_key_bytes(device.verifying_key());
    let login_pub = verifying_key_bytes(login.verifying_key());
    let ids = json!({
        "daemon_id": h(daemon_id(&identity_pub)),
        "device_id": h(device_id(&device_pub)),
        "route_id": h(route_id(&login_pub)),
    });

    let login_nonce = seeds.seed("login nonce");
    let login_sig = sign_login(&login, &login_nonce);
    assert!(verify_login(&login_pub, &login_nonce, &login_sig));

    let req = request();
    let resp = response();
    let req_bytes = req.encode().unwrap();
    let resp_bytes = resp.encode().unwrap();

    // ---- Session (mode 1).
    let (sk_d, sk) = seeds.ephemeral("session page ephemeral");
    let (sd_d, sd) = seeds.ephemeral("session daemon ephemeral");
    let n_k: [u8; 32] = seeds.seed("session page nonce");
    let n_d: [u8; 32] = seeds.seed("session daemon nonce");
    let session_m = seeds.seed("session daemon kem m");
    let e_k = point_bytes(&sk.public_key());
    let e_d = point_bytes(&sd.public_key());
    let (page, hello) = PageSession::start_with(
        &device,
        &identity_pub,
        sk.clone(),
        seeds.kem_seed("session page kem seed"),
        n_k,
    )
    .unwrap();
    let (daemon, reply) = parse_session_hello(&hello)
        .unwrap()
        .respond_with(&identity, Some(&device_pub), sd.clone(), session_m, n_d)
        .unwrap();
    assert_eq!(hello[0], version.byte());
    assert_eq!(reply[0], version.byte());
    let kem = KemVector::new(&seeds, "session", &hello, &reply);
    let (await_ready, finish) = page.on_reply(&reply).unwrap();
    let mut daemon_ch = daemon.finish(&finish).unwrap();
    let ready_message = encode_control(handshake::READY_JSON);
    let ready = daemon_ch.ready_frame().unwrap();
    let mut page_ch = await_ready.on_ready(&ready).unwrap();
    let t = session_transcript(
        &identity_pub,
        &device_pub,
        &e_k,
        &e_d,
        &n_k,
        &n_d,
        kem.as_ref().map(KemVector::fields),
    );
    let th = sha256(&t);
    assert_eq!(th, daemon_ch.transcript_hash);
    let shared = ecdh(&sk, &parse_ecdh_point(&e_d).unwrap());
    assert_eq!(shared, ecdh(&sd, &parse_ecdh_point(&e_k).unwrap()));
    let ikm = handshake_ikm(&shared, kem.as_ref().map(|k| &k.ss), None);
    let keys = DataKeys::derive(version, &th, &ikm);
    let m_d = signed_message(l.session_sig, Role::Daemon, &t);
    let m_k = signed_message(l.session_sig, Role::Device, &t);
    let sig_d = lp_fields(&reply).last().unwrap().clone();
    let sig_k = lp_fields(&finish)[0].clone();
    assert_eq!(sig_d, handshake::sign(&identity, &m_d));
    let high = high_s(&sig_d);
    handshake::verify(&identity_pub, &m_d, &high).unwrap();

    let p2d = page_ch.sealer.seal_fragment(&req_bytes, true).unwrap();
    assert_eq!(daemon_ch.opener.open(&p2d).unwrap().unwrap(), req_bytes);
    let d2p = daemon_ch.sealer.seal_fragment(&resp_bytes, true).unwrap();
    assert_eq!(page_ch.opener.open(&d2p).unwrap().unwrap(), resp_bytes);
    // Two fragments of one response at counters 2 and 3.
    let (a, b) = resp_bytes.split_at(7);
    let frag1 = daemon_ch.sealer.seal_fragment(a, false).unwrap();
    let frag2 = daemon_ch.sealer.seal_fragment(b, true).unwrap();
    assert_eq!(page_ch.opener.open(&frag1).unwrap(), None);
    assert_eq!(page_ch.opener.open(&frag2).unwrap().unwrap(), resp_bytes);

    let mut session = json!({
        "page_ephemeral_private": h(sk_d),
        "E_k": h(e_k),
        "daemon_ephemeral_private": h(sd_d),
        "E_d": h(e_d),
        "N_k": h(n_k),
        "N_d": h(n_d),
        "hello": h(&hello),
        "transcript": h(&t),
        "transcript_hash": h(th),
        "daemon_signed_message": h(&m_d),
        "device_signed_message": h(&m_k),
        "sig_d": h(&sig_d),
        "sig_d_high_s": h(high),
        "sig_k": h(&sig_k),
        "hello_reply": h(&reply),
        "finish": h(&finish),
        "ecdh": h(shared),
        "prk": h(hkdf_extract(&th, &ikm)),
        "key_d2p": h(keys.d2p),
        "key_p2d": h(keys.p2d),
        "ready_json": std::str::from_utf8(handshake::READY_JSON).unwrap(),
        "data": [
            data("d2p", 0, true, &ready_message, &ready),
            data("p2d", 0, true, &req_bytes, &p2d),
            data("d2p", 1, true, &resp_bytes, &d2p),
            data("d2p", 2, false, a, &frag1),
            data("d2p", 3, true, b, &frag2),
        ],
    });
    if let Some(kem) = &kem {
        kem.insert(&mut session);
        session
            .as_object_mut()
            .unwrap()
            .insert("ikm".into(), h(&ikm));
    }

    // ---- Pairing (mode 2).
    let (pk_d, pk) = seeds.ephemeral("pairing page ephemeral");
    let (pd_d, pd) = seeds.ephemeral("pairing daemon ephemeral");
    let pn_k: [u8; 32] = seeds.seed("pairing page nonce");
    let pn_d: [u8; 32] = seeds.seed("pairing daemon nonce");
    let pairing_m = seeds.seed("pairing daemon kem m");
    let pairing_id: [u8; 16] = seeds.seed("pairing id")[..16].try_into().unwrap();
    let pe_k = point_bytes(&pk.public_key());
    let pe_d = point_bytes(&pd.public_key());
    let device_key_hash = &device_id(&device_pub)[..8];
    let (ppage, phello) = PagePairing::start_with(
        &device,
        DEVICE_NAME,
        SECRET.as_bytes(),
        pk.clone(),
        seeds.kem_seed("pairing page kem seed"),
        pn_k,
    )
    .unwrap();
    let (pdaemon, preply) = parse_pairing_hello(&phello)
        .unwrap()
        .respond_with(
            &identity,
            SECRET.as_bytes(),
            device_key_hash,
            pd.clone(),
            pairing_m,
            pn_d,
            pairing_id,
        )
        .unwrap();
    let pkem = KemVector::new(&seeds, "pairing", &phello, &preply);
    let (mut ppaired, pfinish) = ppage.on_reply(&preply).unwrap();
    let mut dpaired = pdaemon.finish(&pfinish).unwrap();
    let pt = pairing_transcript(
        &device_pub,
        DEVICE_NAME.as_bytes(),
        &pe_k,
        &pn_k,
        &identity_pub,
        &pe_d,
        &pn_d,
        &pairing_id,
        pkem.as_ref().map(KemVector::fields),
    );
    let pth = sha256(&pt);
    assert_eq!(pth, dpaired.channel.transcript_hash);
    let pshared = ecdh(&pk, &parse_ecdh_point(&pe_d).unwrap());
    let pikm = handshake_ikm(
        &pshared,
        pkem.as_ref().map(|k| &k.ss),
        Some(SECRET.as_bytes()),
    );
    let confirm = ConfirmKeys::derive(version, &pth, &pikm);
    let pkeys = DataKeys::derive(version, &pth, &pikm);
    let mac_d = hmac(&confirm.daemon, &pth);
    let mac_k = hmac(&confirm.device, &pth);
    let pm_d = signed_message(l.pairing_sig, Role::Daemon, &pt);
    let pm_k = signed_message(l.pairing_sig, Role::Device, &pt);
    let reply_fields = lp_fields(&preply);
    let n = reply_fields.len();
    assert_eq!(reply_fields[n - 2], mac_d);
    let finish_fields = lp_fields(&pfinish);
    assert_eq!(finish_fields[0], mac_k);
    let psig_d = reply_fields[n - 1].clone();
    let psig_k = finish_fields[1].clone();
    let route = route_id(&login_pub);
    let control_json = paired_json(&daemon_id(&identity_pub), &route, "dv-0123456789abcdef0123");
    let control = dpaired.paired_control(&route, "dv-0123456789abcdef0123");
    assert_eq!(control, encode_control(&control_json));
    let pd2p = dpaired
        .channel
        .sealer
        .seal_fragment(&control, true)
        .unwrap();
    assert_eq!(
        ppaired.channel.opener.open(&pd2p).unwrap().unwrap(),
        control
    );
    let pp2d = ppaired
        .channel
        .sealer
        .seal_fragment(&req_bytes, true)
        .unwrap();
    assert_eq!(
        dpaired.channel.opener.open(&pp2d).unwrap().unwrap(),
        req_bytes
    );

    let mut pairing = json!({
        "secret": SECRET,
        "nameplate": NAMEPLATE,
        "device_name": DEVICE_NAME,
        "device_name_utf8": h(DEVICE_NAME.as_bytes()),
        "device_key_hash": h(device_key_hash),
        "pairing_id": h(pairing_id),
        "page_ephemeral_private": h(pk_d),
        "E_k": h(pe_k),
        "daemon_ephemeral_private": h(pd_d),
        "E_d": h(pe_d),
        "N_k": h(pn_k),
        "N_d": h(pn_d),
        "hello": h(&phello),
        "transcript": h(&pt),
        "transcript_hash": h(pth),
        "ecdh": h(pshared),
        "ikm": h(&pikm),
        "prk": h(hkdf_extract(&pth, &pikm)),
        "confirm_daemon": h(confirm.daemon),
        "confirm_device": h(confirm.device),
        "mac_d": h(mac_d),
        "mac_k": h(mac_k),
        "daemon_signed_message": h(&pm_d),
        "device_signed_message": h(&pm_k),
        "sig_d": h(&psig_d),
        "sig_k": h(&psig_k),
        "hello_reply": h(&preply),
        "finish": h(&pfinish),
        "key_d2p": h(pkeys.d2p),
        "key_p2d": h(pkeys.p2d),
        "paired_json": String::from_utf8(control_json.clone()).unwrap(),
        "data": [
            data("d2p", 0, true, &control, &pd2p),
            data("p2d", 0, true, &req_bytes, &pp2d),
        ],
    });
    if let Some(kem) = &pkem {
        kem.insert(&mut pairing);
    }

    let keys_json = json!({
        "identity_private": h(identity_d),
        "identity_pub": h(identity_pub),
        "device_private": h(device_d),
        "device_pub": h(device_pub),
        "login_private": h(login_d),
        "login_pub": h(login_pub),
    });
    if v2 {
        return json!({
            "spec": "aidaemon bridge protocol v2 (SPEC.md)",
            "notes": [
                "All byte strings are lowercase hex. Private scalars, nonces and the ML-KEM inputs are SHA-256 of 'aidaemon-bridge-v2 test vector <label>'; kem_seed (d || z, 64 bytes) is the hashes of '<mode> page kem seed d' and '<mode> page kem seed z', kem_m the hash of '<mode> daemon kem m'.",
                "The page's ML-KEM-768 key is keygen(kem_seed) (FIPS 203 ML-KEM.KeyGen_internal(d, z)); K_k is its encapsulation key. C_d and ss_kem are encapsulate(K_k, kem_m) (ML-KEM.Encaps_internal), and decapsulate(C_d) gives ss_kem back.",
                "Session ikm = ecdh || ss_kem; pairing ikm = ecdh || ss_kem || secret.",
                "Signatures are Rust's deterministic RFC 6979 ECDSA P-256/SHA-256 (r || s); WebCrypto signatures are randomized, so JavaScript verifies these instead of reproducing them. sig_d_high_s is sig_d with s replaced by n - s and must also verify.",
                "hello, transcript, ecdh, K_k, C_d, ss_kem, prk, keys, MACs and DATA frames are fully deterministic.",
                "device_key_hash is the leading 8 bytes of device_id, as a typed code would give.",
                "session.data[0] is the daemon's ready control (d2p counter 0); the page sends no DATA before opening it.",
                "abort is the ABORT frame of a v2 connection. Identifiers, the bridge login and the message codec are v1's (see v1.golden)."
            ],
            "keys": keys_json,
            "ids": ids,
            "abort": h(frame::abort(version)),
            "session": session,
            "pairing": pairing,
        });
    }
    json!({
        "spec": "aidaemon bridge protocol v1 (SPEC.md)",
        "notes": [
            "All byte strings are lowercase hex. Private scalars are SHA-256 of 'aidaemon-bridge-v1 test vector <label>'.",
            "Signatures are Rust's deterministic RFC 6979 ECDSA P-256/SHA-256 (r || s); WebCrypto signatures are randomized, so JavaScript verifies these instead of reproducing them. sig_d_high_s is sig_d with s replaced by n - s and must also verify.",
            "hello, transcript, ecdh, prk, keys, MACs and DATA frames are fully deterministic.",
            "device_key_hash is the leading 8 bytes of device_id, as a typed code would give.",
            "session.data[0] is the daemon's ready control (d2p counter 0); the page sends no DATA before opening it.",
            "abort is the ABORT frame."
        ],
        "keys": keys_json,
        "ids": ids,
        "login": {
            "nonce": h(login_nonce),
            "message": h(login_message(&login_nonce)),
            "sig": h(login_sig),
        },
        "abort": h(frame::abort(version)),
        "session": session,
        "pairing": pairing,
        "messages": {
            "request": request_json(&req),
            "response": response_json(&resp),
            "control": {
                "json": String::from_utf8(control_json.clone()).unwrap(),
                "encoded": h(encode_control(&control_json)),
            },
        },
    })
}

fn check_file(name: &str, built: &Value) {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("vectors")
        .join(name);
    if std::env::var_os("UPDATE_BRIDGE_VECTORS").is_some() {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut text = serde_json::to_string_pretty(built).unwrap();
        text.push('\n');
        std::fs::write(&path, text).unwrap();
        return;
    }
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|_| panic!("vectors/{name} missing; run with UPDATE_BRIDGE_VECTORS=1"));
    let on_disk: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(&on_disk, built, "vectors/{name} is stale");
}

#[test]
fn vectors_match_file() {
    check_file("v1.golden", &build(Version::V1));
}

#[test]
fn v2_vectors_match_file() {
    check_file("v2.golden", &build(Version::V2));
}

#[test]
fn file_frames_decode() {
    // The vector frames obey the frame rules (a cheap cross-check).
    for version in [Version::V1, Version::V2] {
        let v = build(version);
        for mode in ["session", "pairing"] {
            for (field, kind) in [
                ("hello", FrameType::Hello),
                ("hello_reply", FrameType::HelloReply),
                ("finish", FrameType::Finish),
            ] {
                let bytes = hex::decode(v[mode][field].as_str().unwrap()).unwrap();
                frame::decode_handshake(&bytes, version, kind).unwrap();
            }
        }
        let key: [u8; 32] = hex::decode(v["session"]["key_p2d"].as_str().unwrap())
            .unwrap()
            .try_into()
            .unwrap();
        let mut s = Sealer::new(version, &key);
        let pt = hex::decode(v["session"]["data"][1]["plaintext"].as_str().unwrap()).unwrap();
        assert_eq!(
            h(s.seal_fragment(&pt, true).unwrap()),
            v["session"]["data"][1]["frame"]
        );
    }
}

#[test]
fn mlkem_golden_matches() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("vectors/mlkem768.golden");
    let v: Map<String, Value> =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let get = |k: &str| hex::decode(v[k].as_str().unwrap()).unwrap();
    let seed: [u8; KEM_SEED_LEN] = get("seed").try_into().unwrap();
    let m: [u8; 32] = get("m").try_into().unwrap();
    let (dk, ek) = kem_keypair(&seed);
    assert_eq!(sha256(&ek).to_vec(), get("ek_sha256"));
    let (ct, ss) = kem_encapsulate(&parse_kem_key(&ek).unwrap(), &m);
    assert_eq!(sha256(&ct).to_vec(), get("ct_sha256"));
    assert_eq!(ss.to_vec(), get("shared_secret"));
    let ct: [u8; KEM_CT_LEN] = ct.try_into().unwrap();
    assert_eq!(kem_decapsulate(&dk, &ct), ss);
}

#[test]
fn webcrypto_signature_verifies_in_rust() {
    // Made once by Node's WebCrypto (randomized ECDSA, P1363 r || s) with
    // the v1 vector device key over session.device_signed_message.
    const WEBCRYPTO_SIG_K: &str = "199aa0769b4c134fb6b0afc0fd7ee736e3ecb7e7304eed033c20fe43a0eec67aabf09bd955f86107a200db24f214e551c2f9bcbee4485e5e347bd0fcb674c7ce";
    let v = build(Version::V1);
    let device_pub = hex::decode(v["keys"]["device_pub"].as_str().unwrap()).unwrap();
    let message = hex::decode(v["session"]["device_signed_message"].as_str().unwrap()).unwrap();
    let sig = hex::decode(WEBCRYPTO_SIG_K).unwrap();
    handshake::verify(&device_pub, &message, &sig).unwrap();
    let mut bad = sig.clone();
    bad[10] ^= 1;
    assert!(handshake::verify(&device_pub, &message, &bad).is_err());
}

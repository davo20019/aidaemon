use super::*;
use crate::ids::route_id;
use crate::message::{DaemonMessage, Request, Response, decode_from_daemon};
use p256::NonZeroScalar;

const V1: Version = Version::V1;
const V2: Version = Version::V2;
const BOTH: [Version; 2] = [V1, V2];

const SECRET: &[u8] = b"7K3M9QXR2TVW4";
const NAME: &str = "Synthetic Kindle";

fn key(seed: u8) -> SigningKey {
    let mut bytes = [0u8; 32];
    bytes[31] = seed;
    bytes[0] = 0x11;
    SigningKey::from_slice(&bytes).unwrap()
}

fn eph(seed: u8) -> SecretKey {
    let mut bytes = [0u8; 32];
    bytes[31] = seed;
    bytes[0] = 0x22;
    SecretKey::from_slice(&bytes).unwrap()
}

fn pub_bytes(k: &SigningKey) -> [u8; 65] {
    ids::verifying_key_bytes(k.verifying_key())
}

fn err<T>(r: Result<T>) -> Error {
    match r {
        Ok(_) => panic!("expected an error"),
        Err(e) => e,
    }
}

/// A handshake frame's body.
fn body_of(frame_bytes: &[u8]) -> Vec<u8> {
    frame_bytes[frame::HEADER_LEN..].to_vec()
}

/// A frame's `lp` fields.
fn fields_of(frame_bytes: &[u8]) -> Vec<Vec<u8>> {
    let mut r = Reader::new(&frame_bytes[frame::HEADER_LEN..]);
    let mut out = Vec::new();
    while let Ok(f) = r.lp() {
        out.push(f.to_vec());
    }
    out
}

fn hframe(version: Version, kind: FrameType, fields: &[&[u8]]) -> Vec<u8> {
    frame::handshake_frame(version, kind, &lp_concat(fields))
}

fn kem_key(seed: u8) -> Vec<u8> {
    kem_keypair(&[seed; KEM_SEED_LEN]).1
}

fn session_parts(version: Version) -> (SigningKey, SigningKey, PageSession, Vec<u8>) {
    let identity = key(1);
    let device = key(2);
    let (page, hello) = PageSession::start(version, &device, &pub_bytes(&identity)).unwrap();
    (identity, device, page, hello)
}

fn exchange(daemon: &mut DaemonChannel, page: &mut PageChannel) {
    let req = Request {
        request_id: 1,
        method: "GET".into(),
        path_and_query: "/client/v1/state".into(),
        headers: vec![("authorization".into(), "Bearer synthetic".into())],
        body: vec![],
    };
    for f in page.sealer.seal_message(&req.encode().unwrap()).unwrap() {
        assert_eq!(f[0], page.version.byte());
        if let Some(m) = daemon.opener.open(&f).unwrap() {
            assert_eq!(Request::decode(&m).unwrap(), req);
        }
    }
    let resp = Response {
        request_id: 1,
        status: 200,
        headers: vec![("content-type".into(), "application/json".into())],
        body: vec![b'x'; 200_000],
    };
    let frames = daemon.sealer.seal_message(&resp.encode().unwrap()).unwrap();
    assert_eq!(frames.len(), 4);
    let mut got = None;
    for f in frames {
        assert_eq!(f[0], daemon.version.byte());
        got = page.opener.open(&f).unwrap();
    }
    assert_eq!(
        decode_from_daemon(&got.unwrap()).unwrap(),
        DaemonMessage::Response(resp)
    );
}

#[test]
fn session_round_trip() {
    for version in BOTH {
        let (identity, device, page, hello) = session_parts(version);
        assert_eq!(hello[0], version.byte());
        assert!(hello.len() <= frame::MAX_HANDSHAKE_FRAME);
        let hello = parse_session_hello(&hello).unwrap();
        assert_eq!(hello.version(), version);
        assert_eq!(hello.device_id(), &device_id(&pub_bytes(&device)));
        let (daemon, reply) = hello.respond(&identity, Some(&pub_bytes(&device))).unwrap();
        assert_eq!(reply[0], version.byte());
        assert_eq!(daemon.version(), version);
        let (await_ready, finish) = page.on_reply(&reply).unwrap();
        assert_eq!(finish[0], version.byte());
        let mut daemon_ch = daemon.finish(&finish).unwrap();
        let ready = daemon_ch.ready_frame().unwrap();
        let mut page_ch = await_ready.on_ready(&ready).unwrap();
        assert_eq!(daemon_ch.transcript_hash, page_ch.transcript_hash);
        assert_eq!(daemon_ch.device_pub, pub_bytes(&device));
        assert_eq!(page_ch.version, version);
        exchange(&mut daemon_ch, &mut page_ch);
    }
}

#[test]
fn pairing_round_trip() {
    for version in BOTH {
        let identity = key(1);
        let device = key(2);
        let (page, hello) = PagePairing::start(version, &device, NAME, SECRET).unwrap();
        assert!(hello.len() <= frame::MAX_HANDSHAKE_FRAME);
        let hello = parse_pairing_hello(&hello).unwrap();
        assert_eq!(hello.version(), version);
        assert_eq!(hello.device_name(), NAME);
        let full_hash = device_id(hello.device_pub());
        let (daemon, reply) = hello.respond(&identity, SECRET, &full_hash[..5]).unwrap();
        assert_eq!(reply[0], version.byte());
        let (mut paired_page, finish) = page.on_reply(&reply).unwrap();
        let mut paired = daemon.finish(&finish).unwrap();
        assert_eq!(paired.device_name, NAME);
        assert_eq!(paired.pairing_id, paired_page.pairing_id);
        assert_eq!(paired.daemon_id, daemon_id(&pub_bytes(&identity)));
        assert_eq!(paired_page.identity_pub, pub_bytes(&identity));
        let route = route_id(&pub_bytes(&key(3)));
        let control = paired.paired_control(&route, "dv-0123456789abcdef0123");
        let frames = paired.channel.sealer.seal_message(&control).unwrap();
        let msg = paired_page
            .channel
            .opener
            .open(&frames[0])
            .unwrap()
            .unwrap();
        let DaemonMessage::Control(json) = decode_from_daemon(&msg).unwrap() else {
            panic!("not control");
        };
        assert_eq!(
            json,
            paired_json(&paired_page.daemon_id, &route, "dv-0123456789abcdef0123")
        );
        exchange(&mut paired.channel, &mut paired_page.channel);
    }
}

#[test]
fn largest_v2_hello_fits_the_handshake_limit() {
    let name = "a".repeat(MAX_DEVICE_NAME);
    let (_, hello) = PagePairing::start(V2, &key(2), &name, SECRET).unwrap();
    assert_eq!(hello.len(), 1442);
    assert!(hello.len() <= frame::MAX_HANDSHAKE_FRAME);
    let (page, hello) = PagePairing::start(V2, &key(2), &name, SECRET).unwrap();
    let h = parse_pairing_hello(&hello).unwrap();
    let hash = device_id(h.device_pub());
    let (_, reply) = h.respond(&key(1), SECRET, &hash).unwrap();
    assert_eq!(reply.len(), 1401);
    let (_, finish) = page.on_reply(&reply).unwrap();
    assert!(finish.len() < 200);
}

#[test]
fn hello_refusals() {
    let (_, _, _, hello) = session_parts(V2);
    // Wrong mode for the connection kind.
    assert_eq!(
        err(parse_pairing_hello(&hello)),
        Error::WrongMode(MODE_SESSION)
    );
    let (_, phello) = PagePairing::start(V2, &key(2), NAME, SECRET).unwrap();
    assert_eq!(
        err(parse_session_hello(&phello)),
        Error::WrongMode(MODE_PAIRING)
    );
    // Unknown mode byte.
    let mut b = body_of(&hello);
    b[4] = 3;
    let f = frame::handshake_frame(V2, FrameType::Hello, &b);
    assert_eq!(err(parse_hello(&f)), Error::WrongMode(3));
    // Trailing bytes.
    let mut b = body_of(&hello);
    b.push(0);
    let f = frame::handshake_frame(V2, FrameType::Hello, &b);
    assert_eq!(err(parse_hello(&f)), Error::TrailingBytes);
    // Truncated.
    let b = body_of(&hello);
    let f = frame::handshake_frame(V2, FrameType::Hello, &b[..b.len() - 1]);
    assert_eq!(err(parse_hello(&f)), Error::Short);
    // Wrong type, ABORT, flags, version.
    let f = frame::handshake_frame(V2, FrameType::Finish, &body_of(&hello));
    assert_eq!(err(parse_hello(&f)), Error::UnexpectedFrame(0x03));
    assert_eq!(err(parse_hello(&frame::abort(V2))), Error::Aborted);
    assert_eq!(err(parse_hello(&frame::abort(V1))), Error::Aborted);
    let mut f = hello.clone();
    f[2] = 1;
    assert_eq!(err(parse_hello(&f)), Error::Flags(1));
    for bad in [0u8, 3, 0xff] {
        let mut f = hello.clone();
        f[0] = bad;
        assert_eq!(err(parse_hello(&f)), Error::Version(bad));
    }
    // A v2 body under a v1 header (and the reverse) does not parse: the
    // header decides the layout, and nothing is guessed.
    let mut f = hello.clone();
    f[0] = 1;
    assert_eq!(
        err(parse_hello(&f)),
        Error::FieldLength {
            field: "N_k",
            len: KEM_EK_LEN
        }
    );
    let (_, _, _, hello1) = session_parts(V1);
    let mut f = hello1.clone();
    f[0] = 2;
    assert_eq!(
        err(parse_hello(&f)),
        Error::FieldLength {
            field: "K_k",
            len: NONCE_LEN
        }
    );
    // Oversize.
    let f = frame::handshake_frame(V2, FrameType::Hello, &[0u8; frame::MAX_HANDSHAKE_FRAME]);
    assert!(matches!(err(parse_hello(&f)), Error::FrameTooLarge { .. }));
}

fn session_hello_with(version: Version, e_k: &[u8], k_k: &[u8]) -> Vec<u8> {
    match version {
        V1 => hframe(
            V1,
            FrameType::Hello,
            &[&[MODE_SESSION], e_k, &[0u8; 32], &[0u8; 32]],
        ),
        V2 => hframe(
            V2,
            FrameType::Hello,
            &[&[MODE_SESSION], e_k, k_k, &[0u8; 32], &[0u8; 32]],
        ),
    }
}

#[test]
fn point_refusals() {
    let good = point_bytes(&eph(5).public_key());
    let k_k = kem_key(1);
    for version in BOTH {
        // Compressed point (33 bytes).
        use p256::elliptic_curve::sec1::ToSec1Point;
        let compressed = eph(5).public_key().to_sec1_point(true);
        let f = session_hello_with(version, compressed.as_bytes(), &k_k);
        assert_eq!(
            err(parse_hello(&f)),
            Error::FieldLength {
                field: "E_k",
                len: 33
            }
        );
        // 65 bytes but a compressed/hybrid tag.
        let mut tagged = good;
        tagged[0] = 0x06;
        assert_eq!(
            err(parse_hello(&session_hello_with(version, &tagged, &k_k))),
            Error::BadPoint("E_k")
        );
        // Off the curve.
        let mut off = good;
        off[64] ^= 1;
        assert_eq!(
            err(parse_hello(&session_hello_with(version, &off, &k_k))),
            Error::BadPoint("E_k")
        );
        // Good point parses.
        assert!(parse_hello(&session_hello_with(version, &good, &k_k)).is_ok());
    }
}

#[test]
fn kem_key_refusals() {
    let good = point_bytes(&eph(5).public_key());
    let k_k = kem_key(1);
    // Wrong lengths.
    for len in [0, KEM_EK_LEN - 1, KEM_EK_LEN + 1, KEM_CT_LEN] {
        let f = session_hello_with(V2, &good, &vec![0u8; len]);
        assert_eq!(
            err(parse_hello(&f)),
            Error::FieldLength { field: "K_k", len }
        );
    }
    // A coefficient of q or more (two 0xff bytes make 0xfff) fails the
    // FIPS 203 modulus check.
    let mut bad = k_k.clone();
    bad[0] = 0xff;
    bad[1] = 0xff;
    let f = session_hello_with(V2, &good, &bad);
    assert_eq!(err(parse_hello(&f)), Error::BadKemKey);
    // The same in a pairing HELLO.
    let f = hframe(
        V2,
        FrameType::Hello,
        &[
            &[MODE_PAIRING],
            &good,
            &bad,
            &[0; 32],
            &pub_bytes(&key(2)),
            NAME.as_bytes(),
        ],
    );
    assert_eq!(err(parse_hello(&f)), Error::BadKemKey);
    // All zero is a valid (if useless) key: the check is the modulus only.
    assert!(parse_hello(&session_hello_with(V2, &good, &[0u8; KEM_EK_LEN])).is_ok());
    assert!(parse_hello(&session_hello_with(V2, &good, &k_k)).is_ok());
}

#[test]
fn kem_round_trip() {
    let (dk, k_k) = kem_keypair(&[7; KEM_SEED_LEN]);
    assert_eq!(k_k.len(), KEM_EK_LEN);
    let ek = parse_kem_key(&k_k).unwrap();
    let (c_d, ss) = kem_encapsulate(&ek, &[9; KEM_M_LEN]);
    assert_eq!(c_d.len(), KEM_CT_LEN);
    let c_d: [u8; KEM_CT_LEN] = c_d.try_into().unwrap();
    assert_eq!(kem_decapsulate(&dk, &c_d), ss);
    // Implicit rejection: a flipped ciphertext gives another secret.
    let mut bad = c_d;
    bad[100] ^= 1;
    assert_ne!(kem_decapsulate(&dk, &bad), ss);
}

#[test]
fn session_daemon_refusals() {
    for version in BOTH {
        let (identity, device, _, hello) = session_parts(version);
        let h = parse_session_hello(&hello).unwrap();
        assert_eq!(err(h.respond(&identity, None)), Error::UnknownDevice);
        let h = parse_session_hello(&hello).unwrap();
        assert_eq!(
            err(h.respond(&identity, Some(&pub_bytes(&key(9))))),
            Error::DeviceIdMismatch
        );
        let h = parse_session_hello(&hello).unwrap();
        assert_eq!(
            err(h.respond(&identity, Some(&pub_bytes(&device)[..64]))),
            Error::BadPoint("device_pub")
        );
    }
}

fn session_reply(version: Version) -> (PageSession, Vec<u8>) {
    let (identity, device, page, hello) = session_parts(version);
    let (_, reply) = parse_session_hello(&hello)
        .unwrap()
        .respond(&identity, Some(&pub_bytes(&device)))
        .unwrap();
    (page, reply)
}

#[test]
fn session_page_refusals() {
    for version in BOTH {
        // Wrong identity pinned: the daemon's signature fails.
        let identity = key(1);
        let device = key(2);
        let (page, hello) = PageSession::start(version, &device, &pub_bytes(&key(7))).unwrap();
        let (_, reply) = parse_session_hello(&hello)
            .unwrap()
            .respond(&identity, Some(&pub_bytes(&device)))
            .unwrap();
        assert_eq!(err(page.on_reply(&reply)), Error::BadSignature);

        // Any flipped byte in the reply is refused (v2: every 13th, the
        // reply is 1276 bytes).
        let step = if version == V2 { 13 } else { 1 };
        let len = session_reply(version).1.len();
        for i in (0..len).step_by(step) {
            let (page, reply) = session_reply(version);
            let mut bad = reply.clone();
            bad[i] ^= 0x80;
            assert!(page.on_reply(&bad).is_err(), "{version:?} byte {i}");
        }

        // Trailing bytes on the reply.
        let (page, reply) = session_reply(version);
        let mut b = body_of(&reply);
        b.extend_from_slice(&[0, 0, 0, 0]);
        let f = frame::handshake_frame(version, FrameType::HelloReply, &b);
        assert_eq!(err(page.on_reply(&f)), Error::TrailingBytes);

        // Pinned identity must be an uncompressed point.
        assert_eq!(
            err(PageSession::start(version, &device, &[4u8; 65])),
            Error::BadPoint("identity_pub")
        );
    }
    // A reply in the other version is refused by its first byte.
    let (page, reply) = session_reply(V1);
    let (page2, _) = session_reply(V2);
    assert_eq!(err(page2.on_reply(&reply)), Error::Version(1));
    let (_, reply2) = session_reply(V2);
    assert_eq!(err(page.on_reply(&reply2)), Error::Version(2));
    // An old daemon's answer to a v2 HELLO: a v1 ABORT.
    let (page, _) = session_reply(V2);
    assert_eq!(err(page.on_reply(&frame::abort(V1))), Error::Version(1));
    let (page, _) = session_reply(V2);
    assert_eq!(err(page.on_reply(&frame::abort(V2))), Error::Aborted);
}

#[test]
fn session_kem_tampering_refused() {
    let identity = key(1);
    let device = key(2);
    // A relay swaps K_k for its own key: the daemon signs a transcript with
    // the relay's key, which the page's transcript (its own K_k) does not
    // match.
    let (page, hello) = PageSession::start(V2, &device, &pub_bytes(&identity)).unwrap();
    let f = fields_of(&hello);
    let theirs = kem_key(0x55);
    let swapped = hframe(V2, FrameType::Hello, &[&f[0], &f[1], &theirs, &f[3], &f[4]]);
    let (_, reply) = parse_session_hello(&swapped)
        .unwrap()
        .respond(&identity, Some(&pub_bytes(&device)))
        .unwrap();
    assert_eq!(err(page.on_reply(&reply)), Error::BadSignature);
    // Every flipped byte of K_k in transit fails (at the daemon's modulus
    // check or at the page's signature check).
    for i in (0..KEM_EK_LEN).step_by(37).chain([KEM_EK_LEN - 1]) {
        let (page, hello) = PageSession::start(V2, &device, &pub_bytes(&identity)).unwrap();
        let mut f = fields_of(&hello);
        f[2][i] ^= 0x80;
        let tampered = hframe(V2, FrameType::Hello, &[&f[0], &f[1], &f[2], &f[3], &f[4]]);
        let refused = parse_session_hello(&tampered)
            .and_then(|h| h.respond(&identity, Some(&pub_bytes(&device))))
            .and_then(|(_, reply)| page.on_reply(&reply).map(|_| ()));
        assert!(refused.is_err(), "K_k byte {i}");
    }
    // Every flipped byte of C_d fails the page's signature check (and would
    // give another ss_kem anyway).
    for i in (0..KEM_CT_LEN).step_by(41).chain([KEM_CT_LEN - 1]) {
        let (page, reply) = session_reply(V2);
        let mut f = fields_of(&reply);
        f[1][i] ^= 0x01;
        let tampered = hframe(V2, FrameType::HelloReply, &[&f[0], &f[1], &f[2], &f[3]]);
        assert_eq!(
            err(page.on_reply(&tampered)),
            Error::BadSignature,
            "C_d byte {i}"
        );
    }
    // C_d of the wrong length.
    let (page, reply) = session_reply(V2);
    let f = fields_of(&reply);
    let short = hframe(
        V2,
        FrameType::HelloReply,
        &[&f[0], &f[1][1..], &f[2], &f[3]],
    );
    assert_eq!(
        err(page.on_reply(&short)),
        Error::FieldLength {
            field: "C_d",
            len: KEM_CT_LEN - 1
        }
    );
    // A v1-shaped reply under a v2 header.
    let (page, reply) = session_reply(V2);
    let f = fields_of(&reply);
    let v1_shape = hframe(V2, FrameType::HelloReply, &[&f[0], &f[2], &f[3]]);
    assert_eq!(
        err(page.on_reply(&v1_shape)),
        Error::FieldLength {
            field: "C_d",
            len: NONCE_LEN
        }
    );
}

fn session_to_finish(version: Version) -> (DaemonSession, Vec<u8>, Vec<u8>, SigningKey) {
    let (identity, device, page, hello) = session_parts(version);
    let (daemon, reply) = parse_session_hello(&hello)
        .unwrap()
        .respond(&identity, Some(&pub_bytes(&device)))
        .unwrap();
    let (_, finish) = page.on_reply(&reply).unwrap();
    (daemon, finish, reply, device)
}

#[test]
fn session_finish_refusals() {
    for version in BOTH {
        let l = labels(version);
        // Tampered signature.
        let (daemon, finish, _, _) = session_to_finish(version);
        let mut bad = finish.clone();
        let last = bad.len() - 1;
        bad[last] ^= 1;
        assert_eq!(err(daemon.finish(&bad)), Error::BadSignature);
        // Signature over the right transcript with the pairing prefix.
        let (daemon, _, _, device) = session_to_finish(version);
        let wrong_prefix = sign(
            &device,
            &signed_message(l.pairing_sig, Role::Device, &daemon.transcript),
        );
        let f = hframe(version, FrameType::Finish, &[&wrong_prefix]);
        assert_eq!(err(daemon.finish(&f)), Error::BadSignature);
        // Signature with the other version's prefix.
        let (daemon, _, _, device) = session_to_finish(version);
        let other = if version == V1 { V2 } else { V1 };
        let wrong_version = sign(
            &device,
            &signed_message(labels(other).session_sig, Role::Device, &daemon.transcript),
        );
        let f = hframe(version, FrameType::Finish, &[&wrong_version]);
        assert_eq!(err(daemon.finish(&f)), Error::BadSignature);
        // Signature with the daemon role label (a reflected sig_d).
        let (daemon, _, _, device) = session_to_finish(version);
        let wrong_role = sign(
            &device,
            &signed_message(l.session_sig, Role::Daemon, &daemon.transcript),
        );
        let f = hframe(version, FrameType::Finish, &[&wrong_role]);
        assert_eq!(err(daemon.finish(&f)), Error::BadSignature);
        // Reflecting HELLO_REPLY's frame as FINISH.
        let (daemon, _, reply, _) = session_to_finish(version);
        assert_eq!(err(daemon.finish(&reply)), Error::UnexpectedFrame(0x02));
        // FINISH in the other version.
        let (daemon, finish, _, _) = session_to_finish(version);
        let mut f = finish.clone();
        f[0] = other.byte();
        assert_eq!(err(daemon.finish(&f)), Error::Version(other.byte()));
        // Trailing bytes.
        let (daemon, finish, _, _) = session_to_finish(version);
        let mut b = body_of(&finish);
        b.push(0);
        let f = frame::handshake_frame(version, FrameType::Finish, &b);
        assert_eq!(err(daemon.finish(&f)), Error::TrailingBytes);
        // Short signature field.
        let (daemon, _, _, _) = session_to_finish(version);
        let f = hframe(version, FrameType::Finish, &[&[0u8; 63]]);
        assert_eq!(
            err(daemon.finish(&f)),
            Error::FieldLength {
                field: "sig_k",
                len: 63
            }
        );
        // ABORT.
        let (daemon, _, _, _) = session_to_finish(version);
        assert_eq!(err(daemon.finish(&frame::abort(version))), Error::Aborted);
    }
}

#[test]
fn ready_refusals() {
    let setup = || {
        let (identity, device, page, hello) = session_parts(V2);
        let (daemon, reply) = parse_session_hello(&hello)
            .unwrap()
            .respond(&identity, Some(&pub_bytes(&device)))
            .unwrap();
        let (await_ready, finish) = page.on_reply(&reply).unwrap();
        (await_ready, daemon.finish(&finish).unwrap())
    };
    // A response instead of ready.
    let (w, mut d) = setup();
    let resp = Response {
        request_id: 1,
        status: 200,
        headers: vec![],
        body: vec![],
    };
    let f = d
        .sealer
        .seal_fragment(&resp.encode().unwrap(), true)
        .unwrap();
    assert_eq!(
        err(w.on_ready(&f)),
        Error::BadMessage("expected ready control")
    );
    // Other control JSON.
    let (w, mut d) = setup();
    let f = d
        .sealer
        .seal_fragment(&message::encode_control(br#"{"type":"ready","x":1}"#), true)
        .unwrap();
    assert_eq!(
        err(w.on_ready(&f)),
        Error::BadMessage("expected ready control")
    );
    // A non-final fragment.
    let (w, mut d) = setup();
    let f = d
        .sealer
        .seal_fragment(&message::encode_control(READY_JSON), false)
        .unwrap();
    assert_eq!(
        err(w.on_ready(&f)),
        Error::BadMessage("ready must be one frame")
    );
    // A second handshake frame instead.
    let (w, _) = setup();
    let f = frame::handshake_frame(V2, FrameType::HelloReply, b"");
    assert_eq!(err(w.on_ready(&f)), Error::UnexpectedFrame(0x02));
    // Ready at the wrong counter.
    let (w, mut d) = setup();
    let _ = d.ready_frame().unwrap();
    let f = d.ready_frame().unwrap();
    assert_eq!(
        err(w.on_ready(&f)),
        Error::Counter {
            expected: 0,
            got: 1
        }
    );
    // A v1 DATA frame on a v2 connection is refused by its first byte.
    let (w, _) = setup();
    let keys_v1 = DataKeys {
        version: V1,
        d2p: [0; 32],
        p2d: [0; 32],
    };
    let mut s = keys_v1.daemon_channel().0;
    let f = s
        .seal_fragment(&message::encode_control(READY_JSON), true)
        .unwrap();
    assert_eq!(err(w.on_ready(&f)), Error::Version(1));
}

#[test]
fn high_s_signature_accepted() {
    for version in BOTH {
        let (daemon, _, _, device) = session_to_finish(version);
        let msg = signed_message(
            labels(version).session_sig,
            Role::Device,
            &daemon.transcript,
        );
        let sig: Signature = device.sign(&msg);
        let (r, s) = sig.split_scalars();
        let high_s: NonZeroScalar = -s;
        let high = Signature::from_scalars(r.to_bytes(), high_s.to_bytes()).unwrap();
        let high_bytes: [u8; 64] = high.to_bytes().into();
        assert_ne!(high_bytes, <[u8; 64]>::from(sig.to_bytes()));
        let f = hframe(version, FrameType::Finish, &[&high_bytes]);
        assert!(daemon.finish(&f).is_ok());
    }
}

fn pairing_reply(
    version: Version,
    secret_daemon: &[u8],
    hash_len: usize,
) -> (PagePairing, Result<(DaemonPairing, Vec<u8>)>) {
    let (page, hello) = PagePairing::start(version, &key(2), NAME, SECRET).unwrap();
    let h = parse_pairing_hello(&hello).unwrap();
    let hash = device_id(h.device_pub());
    (page, h.respond(&key(1), secret_daemon, &hash[..hash_len]))
}

fn pairing_hello_fields(version: Version, e_k: &[u8], device_pub: &[u8], name: &[u8]) -> Vec<u8> {
    let k_k = kem_key(3);
    match version {
        V1 => hframe(
            V1,
            FrameType::Hello,
            &[&[MODE_PAIRING], e_k, &[0; 32], device_pub, name],
        ),
        V2 => hframe(
            V2,
            FrameType::Hello,
            &[&[MODE_PAIRING], e_k, &k_k, &[0; 32], device_pub, name],
        ),
    }
}

#[test]
fn pairing_daemon_refusals() {
    for version in BOTH {
        assert_eq!(
            err(pairing_reply(version, b"7K3M9QXR2TVW", 32).1),
            Error::BadSecret
        );
        assert_eq!(
            err(pairing_reply(version, b"7k3m9qxr2tvw4", 32).1),
            Error::BadSecret
        );
        assert_eq!(
            err(pairing_reply(version, b"7K3M9QXR2TVWU", 32).1),
            Error::BadSecret
        );
        assert_eq!(
            err(pairing_reply(version, SECRET, 3).1),
            Error::BadDeviceKeyHash
        );
        assert!(pairing_reply(version, SECRET, 4).1.is_ok());
        // Hash of another device.
        let (_, hello) = PagePairing::start(version, &key(2), NAME, SECRET).unwrap();
        let h = parse_pairing_hello(&hello).unwrap();
        let other = device_id(&pub_bytes(&key(8)));
        assert_eq!(
            err(h.respond(&key(1), SECRET, &other[..8])),
            Error::DeviceKeyHashMismatch
        );
        // device_pub must be a point.
        let e_k = point_bytes(&eph(1).public_key());
        let f = pairing_hello_fields(version, &e_k, &[4u8; 65], NAME.as_bytes());
        assert_eq!(err(parse_hello(&f)), Error::BadPoint("device_pub"));
        // Device names.
        let dp = pub_bytes(&key(2));
        for name in [&b""[..], &[b'a'; 61][..], &[0xC3][..]] {
            let f = pairing_hello_fields(version, &e_k, &dp, name);
            assert_eq!(err(parse_hello(&f)), Error::BadDeviceName);
        }
        let f = pairing_hello_fields(version, &e_k, &dp, &[b'a'; 60]);
        assert!(parse_hello(&f).is_ok());
        assert_eq!(
            err(PagePairing::start(version, &key(2), "", SECRET)),
            Error::BadDeviceName
        );
        assert_eq!(
            err(PagePairing::start(version, &key(2), NAME, b"short")),
            Error::BadSecret
        );
    }
}

/// Rebuild a pairing reply with field `i` replaced.
fn with_field(version: Version, reply: &[u8], i: usize, value: &[u8]) -> Vec<u8> {
    let mut f = fields_of(reply);
    f[i] = value.to_vec();
    let refs: Vec<&[u8]> = f.iter().map(Vec::as_slice).collect();
    hframe(version, FrameType::HelloReply, &refs)
}

#[test]
fn pairing_page_refusals() {
    for version in BOTH {
        let l = labels(version);
        // sig_d is the last field; mac_d the one before.
        let n = if version == V2 { 7 } else { 6 };
        // Daemon used a different secret: the page's MAC check fails.
        let (page, r) = pairing_reply(version, b"7K3M9QXR2TVW5", 32);
        let (_, reply) = r.unwrap();
        assert_eq!(err(page.on_reply(&reply)), Error::BadMac);
        // Every flipped byte is refused (v2: every 11th).
        let step = if version == V2 { 11 } else { 1 };
        let len = pairing_reply(version, SECRET, 32).1.unwrap().1.len();
        for i in (0..len).step_by(step) {
            let (page, r) = pairing_reply(version, SECRET, 32);
            let (_, reply) = r.unwrap();
            let mut bad = reply.clone();
            bad[i] ^= 0x80;
            assert!(page.on_reply(&bad).is_err(), "{version:?} byte {i}");
        }
        // Valid MAC but sig_d by a different key than identity_pub claims.
        let (page, r) = pairing_reply(version, SECRET, 32);
        let (daemon, reply) = r.unwrap();
        let forged = sign(
            &key(9),
            &signed_message(l.pairing_sig, Role::Daemon, &daemon.transcript),
        );
        let f = with_field(version, &reply, n - 1, &forged);
        assert_eq!(err(page.on_reply(&f)), Error::BadSignature);
        // Session prefix instead of pairing prefix.
        let (page, r) = pairing_reply(version, SECRET, 32);
        let (daemon, reply) = r.unwrap();
        let wrong = sign(
            &key(1),
            &signed_message(l.session_sig, Role::Daemon, &daemon.transcript),
        );
        let f = with_field(version, &reply, n - 1, &wrong);
        assert_eq!(err(page.on_reply(&f)), Error::BadSignature);
    }
    // v2: a flipped C_d byte changes the transcript (and ss_kem), so the
    // MAC, checked first, fails.
    for i in [0, 500, KEM_CT_LEN - 1] {
        let (page, r) = pairing_reply(V2, SECRET, 32);
        let (_, reply) = r.unwrap();
        let mut c_d = fields_of(&reply)[1].clone();
        c_d[i] ^= 0x01;
        let f = with_field(V2, &reply, 1, &c_d);
        assert_eq!(err(page.on_reply(&f)), Error::BadMac, "C_d byte {i}");
    }
    // v2: a relay that swaps K_k in the HELLO.
    let (page, hello) = PagePairing::start(V2, &key(2), NAME, SECRET).unwrap();
    let mut f = fields_of(&hello);
    f[2] = kem_key(0x66);
    let refs: Vec<&[u8]> = f.iter().map(Vec::as_slice).collect();
    let swapped = hframe(V2, FrameType::Hello, &refs);
    let h = parse_pairing_hello(&swapped).unwrap();
    let hash = device_id(h.device_pub());
    let (_, reply) = h.respond(&key(1), SECRET, &hash).unwrap();
    assert_eq!(err(page.on_reply(&reply)), Error::BadMac);
}

#[test]
fn pairing_finish_refusals() {
    for version in BOTH {
        let run = || {
            let (page, r) = pairing_reply(version, SECRET, 32);
            let (daemon, reply) = r.unwrap();
            let (_, finish) = page.on_reply(&reply).unwrap();
            (daemon, finish)
        };
        // Tampered MAC.
        let (daemon, finish) = run();
        let mut bad = finish.clone();
        bad[frame::HEADER_LEN + 4] ^= 1;
        assert_eq!(err(daemon.finish(&bad)), Error::BadMac);
        // Tampered signature.
        let (daemon, finish) = run();
        let mut bad = finish.clone();
        let last = bad.len() - 1;
        bad[last] ^= 1;
        assert_eq!(err(daemon.finish(&bad)), Error::BadSignature);
        // Reflected mac_d instead of mac_k.
        let (daemon, finish) = run();
        let mac_d = hmac(
            &ConfirmKeys::derive(version, &daemon.th, &daemon.ikm).daemon,
            &daemon.th,
        );
        let sig_k = fields_of(&finish)[1].clone();
        let f = hframe(version, FrameType::Finish, &[&mac_d, &sig_k]);
        assert_eq!(err(daemon.finish(&f)), Error::BadMac);
        // Missing MAC (a session FINISH).
        let (daemon, finish) = run();
        let sig_k = fields_of(&finish)[1].clone();
        let f = hframe(version, FrameType::Finish, &[&sig_k]);
        assert!(daemon.finish(&f).is_err());
        // Trailing.
        let (daemon, finish) = run();
        let mut b = body_of(&finish);
        b.push(9);
        let f = frame::handshake_frame(version, FrameType::Finish, &b);
        assert_eq!(err(daemon.finish(&f)), Error::TrailingBytes);
    }
}

#[test]
fn modes_and_versions_do_not_cross() {
    // Session keys and pairing keys from the same ECDH differ (secret in
    // the ikm, different transcripts); v1 and v2 keys from the same inputs
    // differ (other infos, and v2's ikm carries ss_kem).
    let th = [1u8; 32];
    let shared = [2u8; 32];
    let ss = [3u8; 32];
    let a = DataKeys::derive(V1, &th, &handshake_ikm(&shared, None, None));
    let b = DataKeys::derive(V1, &th, &handshake_ikm(&shared, None, Some(SECRET)));
    assert_ne!(a.d2p, b.d2p);
    assert_ne!(a.d2p, a.p2d);
    let c = DataKeys::derive(V2, &th, &handshake_ikm(&shared, None, None));
    assert_ne!(a.d2p, c.d2p);
    let d = DataKeys::derive(V2, &th, &handshake_ikm(&shared, Some(&ss), None));
    assert_ne!(c.d2p, d.d2p);
    let ikm = handshake_ikm(&shared, Some(&ss), Some(SECRET));
    assert_eq!(ikm.len(), 64 + SECRET.len());
    assert_eq!(&ikm[32..64], &ss);
    assert_eq!(&ikm[64..], SECRET);
    assert_ne!(
        ConfirmKeys::derive(V1, &th, &ikm).daemon,
        ConfirmKeys::derive(V2, &th, &ikm).daemon
    );
    // No v1 string is a v2 string.
    let v1 = [
        LABELS_V1.protocol,
        LABELS_V1.session_sig,
        LABELS_V1.pairing_sig,
        LABELS_V1.confirm_daemon,
        LABELS_V1.confirm_device,
        LABELS_V1.key_d2p,
        LABELS_V1.key_p2d,
    ];
    let v2 = [
        LABELS_V2.protocol,
        LABELS_V2.session_sig,
        LABELS_V2.pairing_sig,
        LABELS_V2.confirm_daemon,
        LABELS_V2.confirm_device,
        LABELS_V2.key_d2p,
        LABELS_V2.key_p2d,
    ];
    for x in v1 {
        assert!(!v2.contains(&x));
    }
}

#[test]
fn deterministic_with_fixed_randomness() {
    let identity = key(1);
    let device = key(2);
    for kem_seed in [None, Some([5u8; KEM_SEED_LEN])] {
        let run = || {
            let (page, hello) =
                PageSession::start_with(&device, &pub_bytes(&identity), eph(1), kem_seed, [3; 32])
                    .unwrap();
            let (_, reply) = parse_session_hello(&hello)
                .unwrap()
                .respond_with(
                    &identity,
                    Some(&pub_bytes(&device)),
                    eph(2),
                    [6; 32],
                    [4; 32],
                )
                .unwrap();
            let (_, finish) = page.on_reply(&reply).unwrap();
            (hello, reply, finish)
        };
        assert_eq!(run(), run());
    }
}

//! Pairing a headset by the code it shows (protocol 1.92), as a TV pairs:
//! the headset shows twelve letters and digits, the owner types them in
//! the app they already use (`Command::PairHeadset`), and the headset is
//! paired; nothing to open or scan in the headset.
//!
//! The code is a nameplate (4 Crockford Base32 characters: which mailbox)
//! and a secret (8: 40 bits, never sent anywhere). The daemon opens a
//! pairing offer and seals its link (offer, offer code, fingerprint,
//! remote address) with AES-256-GCM under a key stretched from the secret
//! (PBKDF2-HMAC-SHA256, [`ROUNDS`] rounds, salted with the nameplate), and
//! leaves the sealed link in a mailbox under the nameplate: its own
//! ([`Mailbox`], `GET /client/v1/headset-pair/{nameplate}`, for a page the
//! gateway serves) and the VR site's (`POST <vr_app>/api/pair/{nameplate}`,
//! for the hosted page). The headset, waiting on its mailbox, opens the
//! link and redeems the offer as a pairing link would. The owner typing the
//! code is their approval: the offer approves its redeemer, and only as a
//! headset (watch, chat, approve).
//!
//! A mailbox learns a nameplate and a sealed box. Opening one offline takes
//! 2^40 guesses of [`ROUNDS`] HMACs each, against an offer that lives ten
//! minutes and closes to every other key once the headset redeems it.

use std::collections::HashMap;
use std::sync::Mutex;

use aes_gcm::aead::{Aead, Payload};
use aes_gcm::{Aes256Gcm, KeyInit};
use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;

/// PBKDF2 rounds: the page derives the same key with WebCrypto.
pub const ROUNDS: u32 = 100_000;
/// The salt's prefix, before the nameplate.
pub const SALT: &str = "aidaemon-headset-pair-v1:";
const NAMEPLATE_LEN: usize = 4;
const SECRET_LEN: usize = 8;
/// Crockford Base32 (no I, L, O, U).
const ALPHABET: &str = "0123456789ABCDEFGHJKMNPQRSTVWXYZ";

/// A headset's code as the owner typed it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeadsetCode {
    pub nameplate: String,
    pub secret: String,
}

/// Read a code as typed: spaces and dashes ignored, any case, the letters
/// Crockford reads as digits (I and L as 1, O as 0) read so. `None` if it
/// is not twelve such characters.
pub fn parse(text: &str) -> Option<HeadsetCode> {
    let mut normalized = String::new();
    for c in text.chars() {
        if c.is_whitespace() || c == '-' {
            continue;
        }
        let c = match c.to_ascii_uppercase() {
            'I' | 'L' => '1',
            'O' => '0',
            c => c,
        };
        if !ALPHABET.contains(c) {
            return None;
        }
        normalized.push(c);
    }
    if normalized.len() != NAMEPLATE_LEN + SECRET_LEN {
        return None;
    }
    let (nameplate, secret) = normalized.split_at(NAMEPLATE_LEN);
    Some(HeadsetCode {
        nameplate: nameplate.to_string(),
        secret: secret.to_string(),
    })
}

fn cipher(code: &HeadsetCode) -> Aes256Gcm {
    let mut key = [0u8; 32];
    let salt = format!("{SALT}{}", code.nameplate);
    pbkdf2::pbkdf2_hmac::<sha2::Sha256>(code.secret.as_bytes(), salt.as_bytes(), ROUNDS, &mut key);
    Aes256Gcm::new_from_slice(&key).expect("32-byte key")
}

/// Seal `plain` for the headset showing `code`: base64url of a random
/// 12-byte nonce then the ciphertext, the nameplate as associated data.
pub fn seal(code: &HeadsetCode, plain: &[u8]) -> String {
    let mut nonce = [0u8; 12];
    nonce.copy_from_slice(&uuid::Uuid::new_v4().as_bytes()[..12]);
    let sealed = cipher(code)
        .encrypt(
            &nonce.into(),
            Payload {
                msg: plain,
                aad: code.nameplate.as_bytes(),
            },
        )
        .expect("sealing cannot fail");
    let mut out = nonce.to_vec();
    out.extend_from_slice(&sealed);
    URL_SAFE_NO_PAD.encode(out)
}

/// Open what [`seal`] made, as the headset does; `None` if it was not
/// sealed for this code.
pub fn open(code: &HeadsetCode, sealed: &str) -> Option<Vec<u8>> {
    let bytes = URL_SAFE_NO_PAD.decode(sealed.trim()).ok()?;
    if bytes.len() < 12 + 16 {
        return None;
    }
    let (nonce, body) = bytes.split_at(12);
    let nonce: [u8; 12] = nonce.try_into().ok()?;
    cipher(code)
        .decrypt(
            &nonce.into(),
            Payload {
                msg: body,
                aad: code.nameplate.as_bytes(),
            },
        )
        .ok()
}

/// Whether `text` could be a nameplate (what a mailbox is asked by).
pub fn is_nameplate(text: &str) -> bool {
    text.len() == NAMEPLATE_LEN && text.chars().all(|c| ALPHABET.contains(c))
}

/// Sealed links waiting for their headsets, by nameplate, until they expire.
#[derive(Default)]
pub struct Mailbox {
    boxes: Mutex<HashMap<String, (String, u64)>>,
}

impl Mailbox {
    pub fn put(&self, nameplate: &str, sealed: String, until_ms: u64) {
        self.boxes
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(nameplate.to_string(), (sealed, until_ms));
    }

    /// The sealed link for `nameplate`, while it has not expired.
    pub fn get(&self, nameplate: &str, now_ms: u64) -> Option<String> {
        let mut boxes = self.boxes.lock().unwrap_or_else(|p| p.into_inner());
        boxes.retain(|_, (_, until)| *until > now_ms);
        boxes.get(nameplate).map(|(sealed, _)| sealed.clone())
    }

    pub fn remove(&self, nameplate: &str) {
        self.boxes
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(nameplate);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_code_reads_as_typed() {
        let code = parse("k7q2 9f4m-xw3t").unwrap();
        assert_eq!(code.nameplate, "K7Q2");
        assert_eq!(code.secret, "9F4MXW3T");
        // Crockford's look-alikes read as digits.
        assert_eq!(parse("ILO0 0000 0000").unwrap().nameplate, "1100");
        assert!(parse("K7Q2 9F4M XW3").is_none(), "eleven characters");
        assert!(
            parse("K7Q2 9F4M XW3TU").is_none(),
            "U is not in the alphabet"
        );
    }

    #[test]
    fn only_its_code_opens_a_box() {
        let code = parse("K7Q29F4MXW3T").unwrap();
        let sealed = seal(&code, b"{\"offer\":\"of-1\"}");
        assert_eq!(open(&code, &sealed).unwrap(), b"{\"offer\":\"of-1\"}");
        let other = parse("K7Q29F4MXW3V").unwrap();
        assert!(open(&other, &sealed).is_none(), "another secret");
        let moved = parse("K7Q39F4MXW3T").unwrap();
        assert!(open(&moved, &sealed).is_none(), "another nameplate");
    }

    #[test]
    fn a_mailbox_forgets_what_expired() {
        let mailbox = Mailbox::default();
        mailbox.put("K7Q2", "sealed".into(), 1_000);
        assert_eq!(mailbox.get("K7Q2", 999).as_deref(), Some("sealed"));
        assert!(mailbox.get("K7Q2", 1_000).is_none());
    }
}

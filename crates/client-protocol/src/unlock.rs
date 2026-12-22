//! What a phone signs to let the Mac unlock for one task (locked use).
//!
//! The Mac's root guard makes the message; the daemon only carries it to the
//! phone and the signature back. The daemon is not trusted with it, so a
//! phone shows what [`UnlockMessage::read`] finds in the bytes it is about to
//! sign and nothing the daemon says beside them.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// First in every message, with its NUL: no other signature of a device
/// passes for an unlock. `macos/locked-use/protocol.h` has the same layout.
const PREFIX: &[u8] = b"aidaemon-unlock-v1\0";
const MAC_ID_LEN: usize = 16;
const NONCE_LEN: usize = 32;
/// The longest text the guard takes, in bytes.
pub const UNLOCK_TEXT_MAX: usize = 2048;

/// What a phone answers to a card about unlocking. Bytes are base64url.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum UnlockAnswer {
    /// The key it made: an uncompressed P-256 point (65 bytes). It counts
    /// only once the owner typed its code on the Mac.
    Key { public_key: String },
    /// Its passkey's answer (WebAuthn) to the SHA-256 of the message.
    Signature {
        authenticator_data: String,
        client_data: String,
        /// In DER.
        signature: String,
    },
}

/// What the owner approves: the text inside the message, as JSON.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UnlockText {
    /// The task, in words the owner reads.
    pub task: String,
    /// The apps it may use, by name.
    pub apps: Vec<String>,
}

impl UnlockText {
    /// `text` as one line a phone shows: without the characters it refuses,
    /// and cut after `most` characters.
    pub fn showable(text: &str, most: usize) -> String {
        let plain: String = text
            .chars()
            .map(|c| if c.is_whitespace() { ' ' } else { c })
            .filter(|c| !is_deceptive(*c))
            .collect();
        let plain = plain.split_whitespace().collect::<Vec<_>>().join(" ");
        if plain.chars().count() <= most {
            return plain;
        }
        let cut: String = plain.chars().take(most.saturating_sub(1)).collect();
        format!("{}…", cut.trim_end())
    }

    /// The text to hand the guard; `None` when a phone would refuse it.
    pub fn to_text(&self) -> Option<String> {
        let text = serde_json::to_string(self).ok()?;
        (self.is_showable() && text.len() <= UNLOCK_TEXT_MAX).then_some(text)
    }

    /// Whether a screen can show all of it as it is: nothing empty, and no
    /// character that hides, reorders or breaks the text around it.
    fn is_showable(&self) -> bool {
        let plain = |text: &String| !text.trim().is_empty() && !text.chars().any(is_deceptive);
        plain(&self.task) && !self.apps.is_empty() && self.apps.iter().all(plain)
    }
}

/// Control characters, invisible ones and the ones that change the reading
/// direction.
fn is_deceptive(c: char) -> bool {
    c.is_control()
        || matches!(c,
            '\u{ad}' | '\u{34f}' | '\u{61c}' | '\u{115f}' | '\u{1160}' | '\u{180e}'
            | '\u{200b}'..='\u{200f}' | '\u{2028}'..='\u{202e}' | '\u{2060}'..='\u{206f}'
            | '\u{3164}' | '\u{feff}' | '\u{ffa0}' | '\u{e0000}'..='\u{e007f}')
}

/// A guard's message, read from the bytes to sign.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnlockMessage {
    /// The Mac's id, made when the phone was enrolled there.
    pub mac_id: [u8; MAC_ID_LEN],
    pub text: UnlockText,
}

impl UnlockMessage {
    /// Reads `bytes`; `None` for anything but a whole, showable message,
    /// which a phone must not sign.
    pub fn read(bytes: &[u8]) -> Option<Self> {
        let (mac_id, rest) = bytes.strip_prefix(PREFIX)?.split_first_chunk()?;
        let (_nonce, rest) = rest.split_first_chunk::<NONCE_LEN>()?;
        let (len, text) = rest.split_first_chunk()?;
        if usize::from(u16::from_be_bytes(*len)) != text.len() || text.len() > UNLOCK_TEXT_MAX {
            return None;
        }
        let text: UnlockText = serde_json::from_slice(text).ok()?;
        text.is_showable().then_some(Self {
            mac_id: *mac_id,
            text,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Made by the guard itself (`guard request`), in hex.
    const FROM_GUARD: &str = "61696461656d6f6e2d756e6c6f636b2d7631008b4a24ff15a5fef9d85a59f621ac14f31bf561e401be714bc5d360c54a29ba595c623dda7af55cda0977b07cc0946a3c003e7b227461736b223a224164642032333920616e642031333920696e2043616c63756c61746f72222c2261707073223a5b2243616c63756c61746f72225d7d";

    fn from_guard() -> Vec<u8> {
        (0..FROM_GUARD.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&FROM_GUARD[i..i + 2], 16).unwrap())
            .collect()
    }

    fn with_text(text: &str) -> Vec<u8> {
        let mut bytes = from_guard()[..PREFIX.len() + MAC_ID_LEN + NONCE_LEN].to_vec();
        bytes.extend(u16::try_from(text.len()).unwrap().to_be_bytes());
        bytes.extend(text.as_bytes());
        bytes
    }

    #[test]
    fn reads_what_the_guard_makes() {
        let bytes = from_guard();
        let message = UnlockMessage::read(&bytes).unwrap();
        assert_eq!(message.mac_id, bytes[19..35]);
        assert_eq!(message.text.task, "Add 239 and 139 in Calculator");
        assert_eq!(message.text.apps, ["Calculator"]);
        // The daemon's side writes the text the same way.
        assert_eq!(with_text(&message.text.to_text().unwrap()), bytes);
    }

    #[test]
    fn any_words_become_a_line_a_phone_shows() {
        let task = UnlockText::showable("Add\n 239\u{202e} and\t139 ", 400);
        assert_eq!(task, "Add 239 and 139");
        assert_eq!(UnlockText::showable("Open the Notes app", 9), "Open the…");
        let apps = vec!["Notes".into()];
        assert!(UnlockText { task, apps }.to_text().is_some());
    }

    #[test]
    fn refuses_a_message_that_is_not_whole() {
        let bytes = from_guard();
        for end in 0..bytes.len() {
            assert_eq!(UnlockMessage::read(&bytes[..end]), None, "{end} bytes");
        }
        assert_eq!(UnlockMessage::read(&[&bytes[..], b" "].concat()), None);
        let mut other = bytes;
        other[0] ^= 1;
        assert_eq!(UnlockMessage::read(&other), None);
    }

    #[test]
    fn refuses_text_a_screen_would_not_show_in_full() {
        for text in [
            r#"{"task":"Open Notes","apps":["Notes"],"also":"Mail"}"#,
            r#"{"task":"Open Notes","apps":[]}"#,
            r#"{"task":" ","apps":["Notes"]}"#,
            r#"{"task":"Open Notes\n\n\nand Mail","apps":["Notes"]}"#,
            r#"{"task":"Open \u202eNotes","apps":["Notes"]}"#,
            r#"{"task":"Open Notes","apps":["Not\u200bes"]}"#,
            r#"{"task":"Open Notes","task":"Open Mail","apps":["Notes"]}"#,
            "Open Notes",
        ] {
            assert_eq!(UnlockMessage::read(&with_text(text)), None, "{text}");
        }
        let long = UnlockText {
            task: "x".repeat(UNLOCK_TEXT_MAX),
            apps: vec!["Notes".into()],
        };
        assert_eq!(long.to_text(), None);
    }
}

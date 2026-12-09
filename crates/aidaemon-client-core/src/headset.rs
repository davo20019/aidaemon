//! Pairing a VR headset by the code it shows (protocol 1.92): the owner
//! types the twelve letters and digits from the headset's screen here, the
//! daemon leaves the headset its pairing link sealed with that code and
//! pairs it once it has picked it up (`Command::PairHeadset`).

use aidaemon_client_protocol::{Command, CommandResult, ServerFrame};

/// Where pairing a headset from this app stands.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum HeadsetPairing {
    #[default]
    Idle,
    /// Sent: the daemon waits for the headset to pick up its link (up to
    /// two minutes).
    Pairing,
    /// Paired, under the name the headset gave.
    Paired(String),
    /// Refused or failed: why, as the daemon said it.
    Failed(String),
}

/// Crockford Base32, as the headset draws its code.
const ALPHABET: &str = "0123456789ABCDEFGHJKMNPQRSTVWXYZ";

/// A code as typed (spaces, dashes, any case; I and L read as 1, O as 0),
/// grouped as the headset shows it (`K7Q2 9F4M XW3T`); `None` if it is not
/// twelve such characters.
pub fn normalize_code(text: &str) -> Option<String> {
    let mut code = String::new();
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
        code.push(c);
    }
    (code.len() == 12).then(|| format!("{} {} {}", &code[..4], &code[4..8], &code[8..]))
}

impl crate::client::Client {
    /// Pair the headset whose screen shows `code`. False, with the reason
    /// in [`Self::headset_pairing`], when it is not a code; false too while
    /// a pairing is under way.
    pub fn pair_headset(&mut self, code: &str) -> bool {
        if self.headset_pairing == HeadsetPairing::Pairing {
            return false;
        }
        let Some(code) = normalize_code(code) else {
            self.headset_pairing = HeadsetPairing::Failed(
                "That is not the code your headset shows: it has 12 letters and digits.".into(),
            );
            return false;
        };
        self.headset_pairing = HeadsetPairing::Pairing;
        self.headset_pair_request = Some(self.send(Command::PairHeadset { code }));
        true
    }

    /// Forget how the last pairing ended (the screen closed). A pairing
    /// under way keeps going: its answer still arrives.
    pub fn clear_headset_pairing(&mut self) {
        if self.headset_pairing != HeadsetPairing::Pairing {
            self.headset_pairing = HeadsetPairing::Idle;
        }
    }

    /// The answer to [`Self::pair_headset`], if `frame` is it.
    pub(crate) fn headset_answer(&mut self, frame: &ServerFrame) -> bool {
        let Some(asked) = self.headset_pair_request.as_deref() else {
            return false;
        };
        match frame {
            ServerFrame::Ack {
                request_id, result, ..
            } if request_id == asked => {
                self.headset_pair_request = None;
                self.headset_pairing = match result {
                    CommandResult::HeadsetPaired { name } => HeadsetPairing::Paired(name.clone()),
                    _ => HeadsetPairing::Failed("The daemon answered something else.".into()),
                };
                self.refresh_devices();
                true
            }
            ServerFrame::Error {
                request_id: Some(request_id),
                error,
            } if request_id == asked => {
                self.headset_pair_request = None;
                self.headset_pairing = HeadsetPairing::Failed(error.message.clone());
                true
            }
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_code_is_read_as_typed_and_grouped() {
        assert_eq!(
            normalize_code("k7q2-9f4m-xw3t").as_deref(),
            Some("K7Q2 9F4M XW3T")
        );
        assert_eq!(
            normalize_code("IL00 0000 000O").as_deref(),
            Some("1100 0000 0000")
        );
        assert!(normalize_code("K7Q2 9F4M").is_none());
        assert!(normalize_code("K7Q2 9F4M XW3U").is_none());
    }

    #[test]
    fn the_daemons_answer_settles_the_pairing() {
        let mut client = crate::client::Client::default();
        assert!(!client.pair_headset("nope"));
        assert!(matches!(client.headset_pairing, HeadsetPairing::Failed(_)));
        assert!(client.pair_headset("K7Q2 9F4M XW3T"));
        assert!(!client.pair_headset("K7Q2 9F4M XW3T"), "one at a time");
        let asked = client.headset_pair_request.clone().unwrap();
        assert!(client.headset_answer(&ServerFrame::Ack {
            request_id: asked,
            result: CommandResult::HeadsetPaired {
                name: "Synthetic Quest".into()
            },
        }));
        assert_eq!(
            client.headset_pairing,
            HeadsetPairing::Paired("Synthetic Quest".into())
        );
    }
}

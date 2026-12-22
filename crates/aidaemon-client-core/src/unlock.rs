//! Reading what an unlock card asks the owner to sign.

use aidaemon_client_protocol::unlock::UnlockMessage;
use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;

/// The guard's message inside a card's `message` (base64url); `None` for
/// anything a phone must not sign.
pub fn read_message(message: &str) -> Option<UnlockMessage> {
    UnlockMessage::read(&URL_SAFE_NO_PAD.decode(message).ok()?)
}

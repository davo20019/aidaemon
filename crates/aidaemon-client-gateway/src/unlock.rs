//! The daemon's side of unlocking the Mac from the owner's phone.
//!
//! The root guard (`macos/locked-use`) makes the message for one unlock and
//! judges the phone's answer to it. The daemon only carries both, so nothing
//! here decides anything: a yes the guard did not give opens nothing.

use std::path::PathBuf;
use std::time::Duration;

use aidaemon_client_protocol::unlock::UnlockAnswer;
pub use aidaemon_client_protocol::unlock::{UnlockMessage, UnlockText};
use async_trait::async_trait;
use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;

/// How long a card for one unlock waits: as long as the guard keeps the
/// message (`REQUEST_MS` in `guard.c`).
pub const REQUEST_LASTS: Duration = Duration::from_secs(600);

/// Why the guard gave no yes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardError {
    /// It answered no.
    Refused,
    /// It did not answer, or not as a guard does.
    Unreachable,
}

/// The guard, as the daemon reaches it.
#[async_trait]
pub trait UnlockGuard: Send + Sync {
    /// Whether this Mac can be unlocked from a phone: everything is
    /// installed and a phone's key is enrolled.
    async fn ready(&self) -> bool;
    /// The message a phone signs to allow one unlock for `text`. It replaces
    /// whatever the guard was waiting for.
    async fn request(&self, text: &str) -> Result<Vec<u8>, GuardError>;
    /// Hand over a passkey's answer (`protocol.h`): `Ok` allows one unlock
    /// within seconds.
    async fn approve(&self, answer: &[u8]) -> Result<(), GuardError>;
    /// Forget what waits, asked or allowed.
    async fn revoke(&self);
}

/// The bytes of a phone's key, when it is an uncompressed P-256 point.
pub fn key_bytes(public_key: &str) -> Option<Vec<u8>> {
    URL_SAFE_NO_PAD
        .decode(public_key)
        .ok()
        .filter(|key| key.len() == 65 && key[0] == 4)
}

/// The code the phone and the Mac both show for a key: 64 bits of its hash,
/// too many to search for another key with the same one (`key_code` in
/// `guard.c`).
pub fn key_code(key: &[u8]) -> String {
    use sha2::Digest;
    let hash = hex::encode(&sha2::Sha256::digest(key)[..8]);
    [&hash[..4], &hash[4..8], &hash[8..12], &hash[12..]].join("-")
}

/// A signature as the guard reads it: the authenticator data and the client
/// data, each after its length (2 bytes, big-endian), then the signature.
pub(crate) fn proof_bytes(answer: &UnlockAnswer) -> Option<Vec<u8>> {
    let UnlockAnswer::Signature {
        authenticator_data,
        client_data,
        signature,
    } = answer;
    let mut proof = Vec::new();
    for part in [authenticator_data, client_data] {
        let part = URL_SAFE_NO_PAD.decode(part).ok()?;
        proof.extend(u16::try_from(part.len()).ok()?.to_be_bytes());
        proof.extend(part);
    }
    proof.extend(URL_SAFE_NO_PAD.decode(signature).ok()?);
    Some(proof)
}

/// The guard installed on this Mac, over its local socket.
pub struct SocketGuard {
    socket: PathBuf,
    /// Written by the guard when a phone is enrolled. Only its presence can
    /// be read from here.
    enrollment: PathBuf,
    cover: PathBuf,
    /// The user a real guard runs as.
    uid: u32,
}

impl SocketGuard {
    /// Where `macos/locked-use/setup.sh` installs it.
    pub fn installed() -> Self {
        Self {
            socket: "/var/run/ai.aidaemon.unlock-guard.sock".into(),
            enrollment: "/Library/Application Support/AIDaemonUnlock/phone".into(),
            cover: COVER.into(),
            uid: 0,
        }
    }

    #[cfg(unix)]
    async fn ask(
        &self,
        ask: u8,
        body: Option<&[u8]>,
    ) -> Result<tokio::net::UnixStream, GuardError> {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let talk = async {
            let mut stream = tokio::net::UnixStream::connect(&self.socket).await?;
            // Another program's socket at this path is no guard.
            if stream.peer_cred()?.uid() != self.uid {
                return Err(std::io::ErrorKind::PermissionDenied.into());
            }
            let mut sent = vec![ask];
            if let Some(body) = body {
                let len =
                    u16::try_from(body.len()).map_err(|_| std::io::ErrorKind::InvalidInput)?;
                sent.extend(len.to_be_bytes());
                sent.extend(body);
            }
            stream.write_all(&sent).await?;
            let yes = stream.read_u8().await? == b'Y';
            std::io::Result::Ok((yes, stream))
        };
        match tokio::time::timeout(ANSWERS_WITHIN, talk).await {
            Ok(Ok((true, stream))) => Ok(stream),
            Ok(Ok((false, _))) => Err(GuardError::Refused),
            Ok(Err(error)) => {
                tracing::warn!(%error, "The unlock guard could not be asked");
                Err(GuardError::Unreachable)
            }
            Err(_) => Err(GuardError::Unreachable),
        }
    }
}

/// The cover, which only root can replace.
pub const COVER: &str = "/Library/PrivilegedHelperTools/aidaemon-cover";
#[cfg(unix)]
const ANSWERS_WITHIN: Duration = Duration::from_secs(2);

#[cfg(unix)]
#[async_trait]
impl UnlockGuard for SocketGuard {
    async fn ready(&self) -> bool {
        [&self.socket, &self.cover, &self.enrollment]
            .iter()
            .all(|path| path.exists())
    }

    async fn request(&self, text: &str) -> Result<Vec<u8>, GuardError> {
        use tokio::io::AsyncReadExt;
        let mut stream = self.ask(b'Q', Some(text.as_bytes())).await?;
        let read = async {
            let len = stream.read_u16().await?;
            let mut message = vec![0; usize::from(len)];
            stream.read_exact(&mut message).await?;
            std::io::Result::Ok(message)
        };
        match tokio::time::timeout(ANSWERS_WITHIN, read).await {
            Ok(Ok(message)) => Ok(message),
            _ => Err(GuardError::Unreachable),
        }
    }

    async fn approve(&self, answer: &[u8]) -> Result<(), GuardError> {
        self.ask(b'A', Some(answer)).await.map(drop)
    }

    async fn revoke(&self) {
        let _ = self.ask(b'R', None).await;
    }
}

/// Only a Mac has a guard.
#[cfg(not(unix))]
#[async_trait]
impl UnlockGuard for SocketGuard {
    async fn ready(&self) -> bool {
        false
    }
    async fn request(&self, _: &str) -> Result<Vec<u8>, GuardError> {
        Err(GuardError::Unreachable)
    }
    async fn approve(&self, _: &[u8]) -> Result<(), GuardError> {
        Err(GuardError::Unreachable)
    }
    async fn revoke(&self) {}
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[tokio::test]
    async fn asks_the_guard_as_protocol_h_has_it_and_only_the_real_one() {
        let dir = tempfile::tempdir().unwrap();
        let path = |name: &str| dir.path().join(name);
        let listener = tokio::net::UnixListener::bind(path("s")).unwrap();
        let own = std::os::unix::fs::MetadataExt::uid(&std::fs::metadata(dir.path()).unwrap());
        let mut guard = SocketGuard {
            socket: path("s"),
            enrollment: path("phone"),
            cover: path("cover"),
            uid: own,
        };
        let served = tokio::spawn(async move {
            let mut heard = Vec::new();
            // The answers to a request, an approval and a revocation.
            for (len, answer) in [(7, &b"Y\0\x03msg"[..]), (6, b"N"), (1, b"Y")] {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut asked = vec![0; len];
                stream.read_exact(&mut asked).await.unwrap();
                stream.write_all(answer).await.unwrap();
                heard.push(asked);
            }
            (heard, listener)
        });
        assert_eq!(guard.request("text").await.unwrap(), b"msg");
        assert_eq!(guard.approve(b"sig").await, Err(GuardError::Refused));
        guard.revoke().await;
        let (heard, _listener) = served.await.unwrap();
        assert_eq!(heard, [&b"Q\0\x04text"[..], b"A\0\x03sig", b"R"]);

        assert!(!guard.ready().await);
        std::fs::write(path("cover"), "").unwrap();
        assert!(!guard.ready().await, "no phone yet");
        std::fs::write(path("phone"), "").unwrap();
        assert!(guard.ready().await);

        // A socket of another user is not the guard.
        guard.uid += 1;
        assert_eq!(guard.request("text").await, Err(GuardError::Unreachable));
    }

    #[test]
    fn a_signature_is_laid_out_as_the_guard_reads_it() {
        let part = |bytes: &[u8]| URL_SAFE_NO_PAD.encode(bytes);
        let answer = UnlockAnswer::Signature {
            authenticator_data: part(b"auth"),
            client_data: part(b"data!"),
            signature: part(b"der"),
        };
        assert_eq!(proof_bytes(&answer).unwrap(), b"\0\x04auth\0\x05data!der");
        assert_eq!(key_bytes(&part(&[4; 65])).unwrap().len(), 65);
        assert_eq!(key_bytes(&part(&[4; 64])), None);
        // As `printf '\004%.0s' $(seq 65) | shasum -a 256` has it.
        assert_eq!(key_code(&[4; 65]), "9bda-95bd-a1ef-8f1b");
    }
}

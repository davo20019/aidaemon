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

/// Whether this Mac can be unlocked from a phone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardStatus {
    /// The guard or the cover is not installed.
    NotInstalled,
    /// Installed, and no phone may approve yet.
    NoPhone,
    Ready,
}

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
    async fn status(&self) -> GuardStatus;
    /// The message a phone signs to allow one unlock for `text`. It replaces
    /// whatever the guard was waiting for.
    async fn request(&self, text: &str) -> Result<Vec<u8>, GuardError>;
    /// Hand over a passkey's answer (`protocol.h`): `Ok` allows one unlock
    /// within seconds.
    async fn approve(&self, answer: &[u8]) -> Result<(), GuardError>;
    /// Forget what waits, asked or allowed.
    async fn revoke(&self);
    /// Keep a phone's key where the owner's enroll command reads it. It
    /// counts for nothing until the owner typed its code to the guard.
    async fn keep_phone_key(&self, key: &[u8]) -> std::io::Result<()>;
}

/// The bytes of a phone's key, when it is an uncompressed P-256 point.
pub(crate) fn key_bytes(public_key: &str) -> Option<Vec<u8>> {
    URL_SAFE_NO_PAD
        .decode(public_key)
        .ok()
        .filter(|key| key.len() == 65 && key[0] == 4)
}

/// A signature as the guard reads it: the authenticator data and the client
/// data, each after its length (2 bytes, big-endian), then the signature.
pub(crate) fn proof_bytes(answer: &UnlockAnswer) -> Option<Vec<u8>> {
    let UnlockAnswer::Signature {
        authenticator_data,
        client_data,
        signature,
    } = answer
    else {
        return None;
    };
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
    phone_key: PathBuf,
    /// The user a real guard runs as.
    uid: u32,
}

impl SocketGuard {
    /// Where `macos/locked-use` installs it. `None` without a home folder.
    pub fn installed() -> Option<Self> {
        Some(Self {
            socket: "/var/run/ai.aidaemon.unlock-guard.sock".into(),
            enrollment: "/Library/Application Support/AIDaemonUnlock/phone".into(),
            cover: COVER.into(),
            phone_key: dirs::home_dir()?.join(".aidaemon").join("unlock-phone-key"),
            uid: 0,
        })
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
    async fn status(&self) -> GuardStatus {
        if !self.socket.exists() || !self.cover.exists() {
            GuardStatus::NotInstalled
        } else if !self.enrollment.exists() {
            GuardStatus::NoPhone
        } else {
            GuardStatus::Ready
        }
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

    async fn keep_phone_key(&self, key: &[u8]) -> std::io::Result<()> {
        if let Some(dir) = self.phone_key.parent() {
            tokio::fs::create_dir_all(dir).await?;
        }
        tokio::fs::write(&self.phone_key, hex::encode(key)).await
    }
}

/// Only a Mac has a guard.
#[cfg(not(unix))]
#[async_trait]
impl UnlockGuard for SocketGuard {
    async fn status(&self) -> GuardStatus {
        GuardStatus::NotInstalled
    }
    async fn request(&self, _: &str) -> Result<Vec<u8>, GuardError> {
        Err(GuardError::Unreachable)
    }
    async fn approve(&self, _: &[u8]) -> Result<(), GuardError> {
        Err(GuardError::Unreachable)
    }
    async fn revoke(&self) {}
    async fn keep_phone_key(&self, _: &[u8]) -> std::io::Result<()> {
        Err(std::io::ErrorKind::Unsupported.into())
    }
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
            phone_key: path("home").join("key"),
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

        assert_eq!(guard.status().await, GuardStatus::NotInstalled);
        std::fs::write(path("cover"), "").unwrap();
        assert_eq!(guard.status().await, GuardStatus::NoPhone);
        std::fs::write(path("phone"), "").unwrap();
        assert_eq!(guard.status().await, GuardStatus::Ready);
        guard.keep_phone_key(&[4, 255]).await.unwrap();
        assert_eq!(
            std::fs::read_to_string(&guard.phone_key).unwrap(),
            "04ff",
            "as the enroll command takes it"
        );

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
    }
}

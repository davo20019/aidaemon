//! A native client: where the gateway is, the owner's local token, the key
//! kept after pairing with a daemon elsewhere, and (on a computer that may
//! run the daemon itself: the desktops, the terminal) starting it here.
//! A phone never runs the daemon; it only pairs.

use std::path::PathBuf;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use aidaemon_client_protocol::ClientKind;

use crate::keystore::KeyStore;
use crate::link::Auth;
use crate::signin::{PairRequest, PairingLink};

const DEFAULT_URL: &str = "ws://127.0.0.1:8788/client/v1/ws";

/// Where the gateway is: `AIDAEMON_GATEWAY_URL` (a socket or HTTP URL),
/// else the local default.
pub fn gateway_url() -> String {
    std::env::var("AIDAEMON_GATEWAY_URL")
        .ok()
        .filter(|url| !url.trim().is_empty())
        .map(|url| {
            if url.starts_with("http") {
                crate::machine::socket_url(&url)
            } else {
                url
            }
        })
        .unwrap_or_else(|| DEFAULT_URL.to_owned())
}

/// The owner's local token: from `aidaemon app` / `aidaemon tui`
/// (`AIDAEMON_CLIENT_TOKEN`), else the saved copy (`aidaemon client-token`,
/// or `AIDAEMON_CLIENT_TOKEN_FILE`).
pub fn local_token() -> Option<String> {
    if let Some(token) = std::env::var("AIDAEMON_CLIENT_TOKEN")
        .ok()
        .map(|t| t.trim().to_owned())
        .filter(|t| !t.is_empty())
    {
        return Some(token);
    }
    let path = std::env::var_os("AIDAEMON_CLIENT_TOKEN_FILE")
        .map(PathBuf::from)
        .or_else(|| daemon_home().map(|home| home.join("client-token")))?;
    std::fs::read_to_string(path)
        .ok()
        .map(|t| t.trim().to_owned())
        .filter(|t| !t.is_empty())
}

/// The local daemon's folder, where it keeps the owner's copy of the client
/// token: `AIDAEMON_HOME`, else `~/.aidaemon` (as
/// `aidaemon_secrets::daemon_home`, which this crate cannot depend on: it
/// also builds for the web).
fn daemon_home() -> Option<PathBuf> {
    match std::env::var_os("AIDAEMON_HOME").filter(|v| !v.is_empty()) {
        Some(explicit) => Some(PathBuf::from(explicit)),
        None => dirs::home_dir().map(|home| home.join(".aidaemon")),
    }
}

/// Set by an app with a data directory of its own (a phone's sandbox).
static DATA_DIR: OnceLock<PathBuf> = OnceLock::new();

/// Keep this client's files in `dir` instead of `~/.aidaemon`: a phone app
/// has no home folder of its own, only its data directory. Set once, before
/// [`sign_in`]; a later call is ignored.
pub fn set_data_dir(dir: PathBuf) {
    let _ = DATA_DIR.set(dir);
}

/// Where this client keeps its files: [`set_data_dir`]'s, else
/// `~/.aidaemon`. (iOS keeps the key in the keychain, not here.)
fn data_dir() -> Option<PathBuf> {
    DATA_DIR
        .get()
        .cloned()
        .or_else(|| dirs::home_dir().map(|home| home.join(".aidaemon")))
}

/// The keychain item of the iOS app's key.
#[cfg(target_os = "ios")]
const KEYCHAIN_SERVICE: &str = "ai.aidaemon.app";

/// Where the app keeps its key once paired with a daemon elsewhere: the
/// keychain on iOS, else an owner-only file in the data directory (on
/// Android the app's private storage, which no other app can read).
pub fn device_store() -> Option<Arc<dyn KeyStore>> {
    #[cfg(target_os = "ios")]
    return Some(Arc::new(crate::keystore::KeychainKeyStore::new(
        KEYCHAIN_SERVICE,
        "device",
    )));
    #[cfg(not(target_os = "ios"))]
    data_dir().map(|dir| {
        Arc::new(crate::keystore::FileKeyStore::new(
            dir.join("app-device.json"),
        )) as Arc<dyn KeyStore>
    })
}

/// Whether this device is paired with a daemon elsewhere.
pub fn is_paired() -> bool {
    device_store().is_some_and(|keys| matches!(keys.load(), Ok(Some(_))))
}

/// Forget this device's pairing (the daemon refused its key, or the owner
/// unpaired it). The error is for the owner.
pub fn unpair() -> Result<(), String> {
    match device_store() {
        Some(keys) => keys.clear().map_err(|e| e.to_string()),
        None => Ok(()),
    }
}

/// How to sign in from here: the local token with the gateway's URL, else
/// the paired key with its daemon's. `None`: nothing to sign in to yet.
pub fn sign_in() -> Option<(String, Auth)> {
    if let Some(token) = local_token() {
        return Some((gateway_url(), Auth::LocalToken(token)));
    }
    let keys = device_store()?;
    let device = keys.load().ok()??;
    Some((
        crate::machine::socket_url(&device.gateway),
        Auth::Device(keys),
    ))
}

/// The HTTP base that reaches the gateway at `url` (a socket or HTTP URL)
/// for what the client loads by URL itself (pictures and files, live views,
/// shells, screen sharing): the gateway's own, or for a daemon reached over
/// iroh (`iroh://…`) the local bridge's
/// ([`crate::bridge`]), started here. The error is for the owner.
pub async fn reachable_base(url: &str, auth: &Auth) -> Result<String, String> {
    #[cfg(feature = "remote")]
    if crate::remote::is_remote(url) {
        let Auth::Device(keys) = auth else {
            return Err("the local token is for the daemon's own machine; pair this device".into());
        };
        let device = keys
            .load()
            .map_err(|e| e.to_string())?
            .ok_or("This device is not paired: pair it first")?;
        let dialer = crate::remote::Dialer::for_device(&device).map_err(|e| e.to_string())?;
        return crate::bridge::base(url, &dialer)
            .await
            .map_err(|e| e.to_string());
    }
    let _ = auth;
    Ok(crate::machine::http_base(url))
}

/// How this client reaches the daemon at `url` now, for the owner to see:
/// for a peer-to-peer address, whether its connection goes direct or
/// through a relay at this moment.
pub async fn transport(url: &str, auth: &Auth) -> crate::machine::Transport {
    #[cfg(feature = "remote")]
    use crate::machine::Transport;
    let kind = crate::machine::transport_of(url);
    #[cfg(feature = "remote")]
    if kind == Transport::PeerToPeer
        && let Auth::Device(keys) = auth
        && let Ok(Some(device)) = keys.load()
        && let Ok(dialer) = crate::remote::Dialer::for_device(&device)
    {
        return match crate::remote::path(url, &dialer).await {
            Some(aidaemon_remote::PathKind::Direct) => Transport::Direct,
            Some(aidaemon_remote::PathKind::Relay) => Transport::Relay,
            None => Transport::PeerToPeer,
        };
    }
    let _ = auth;
    kind
}

/// How long a copy kept for another app stays before it is cleared.
const KEPT_FOR: Duration = Duration::from_secs(24 * 60 * 60);

/// A local copy of the file at `url` (a message's file through the
/// gateway, or the local bridge), named `name`, for another app to open (a
/// phone's viewer or share sheet). It is read whole here, so it still opens
/// once this app is in the background and no longer serves the bridge.
/// Copies older than a day are cleared on each call. The error is for the
/// owner.
pub async fn keep_copy(url: &str, name: &str) -> Result<PathBuf, String> {
    let dir = data_dir()
        .ok_or("No folder to keep the file in")?
        .join("opened");
    std::fs::create_dir_all(&dir).map_err(|e| format!("Could not keep the file: {e}"))?;
    if let Ok(entries) = std::fs::read_dir(&dir) {
        for entry in entries.flatten() {
            let old = entry
                .metadata()
                .and_then(|m| m.modified())
                .ok()
                .and_then(|at| at.elapsed().ok())
                .is_some_and(|age| age > KEPT_FOR);
            if old {
                let _ = std::fs::remove_file(entry.path());
            }
        }
    }
    let response = crate::tls::http_client()
        .get(url)
        .send()
        .await
        .map_err(|e| format!("Could not get the file: {e}"))?;
    if !response.status().is_success() {
        return Err(format!(
            "Could not get the file (HTTP {})",
            response.status()
        ));
    }
    let bytes = response
        .bytes()
        .await
        .map_err(|e| format!("Could not get the file: {e}"))?;
    let path = dir.join(file_name(name));
    std::fs::write(&path, &bytes).map_err(|e| format!("Could not keep the file: {e}"))?;
    Ok(path)
}

/// `name` as one file name: no folders, nothing hidden, never empty.
fn file_name(name: &str) -> String {
    let base = name.rsplit(['/', '\\']).next().unwrap_or(name);
    let cleaned: String = base
        .chars()
        .map(|c| if c.is_control() || c == ':' { '_' } else { c })
        .collect();
    let cleaned = cleaned.trim().trim_start_matches('.').to_string();
    if cleaned.is_empty() {
        "file".into()
    } else {
        cleaned
    }
}

/// Pair with a daemon elsewhere from its pairing `link` and keep the key;
/// then [`sign_in`] finds it. The error is for the owner.
pub async fn pair_from_link(link: &str, name: &str, kind: ClientKind) -> Result<(), String> {
    let link = PairingLink::parse(link).ok_or_else(|| {
        "That is not a pairing link. Paste the whole link the daemon printed.".to_string()
    })?;
    // A daemon that offers remote access is paired (and later reached)
    // over it: its `gateway` is often loopback, which only its own machine
    // can reach.
    #[cfg(feature = "remote")]
    let gateway = link.remote.clone().unwrap_or(link.gateway);
    #[cfg(not(feature = "remote"))]
    let gateway = link.gateway;
    let request = PairRequest {
        gateway,
        offer_id: link.offer_id,
        code: link.code,
        device_name: if name.trim().is_empty() {
            default_device_name(kind).into()
        } else {
            name.trim().into()
        },
        device_kind: kind,
        fingerprint: link.fingerprint,
    };
    let poll = Duration::from_millis(500);
    #[cfg(feature = "remote")]
    let paired = if crate::remote::is_remote(&request.gateway) {
        // Dialed from the endpoint key this device signs in from later:
        // the daemon admits only the key that redeemed the offer.
        let key = crate::signin::DeviceKey::generate();
        let dialer = crate::remote::Dialer::for_key(&key).map_err(|e| e.to_string())?;
        let http =
            crate::remote::RemoteHttp::new(&request.gateway, dialer).map_err(|e| e.to_string())?;
        crate::signin::pair_with_key(&http, &request, key, poll).await
    } else {
        crate::signin::pair(&crate::tls::http_client(), &request, poll).await
    };
    #[cfg(not(feature = "remote"))]
    let paired = crate::signin::pair(&crate::tls::http_client(), &request, poll).await;
    let device = paired.map_err(|e| e.to_string())?;
    let keys = device_store().ok_or("No folder to keep the key in")?;
    keys.save(&device).map_err(|e| e.to_string())
}

/// The name a device pairs under when the owner gives none.
pub fn default_device_name(kind: ClientKind) -> &'static str {
    match kind {
        ClientKind::Mobile => "Phone",
        ClientKind::Tui => "Terminal",
        ClientKind::Web => "Browser",
        _ => "Desktop",
    }
}

/// The owner's side of pairing a device from this computer, signed in with
/// the local token: make an offer (its `link` is what a QR code shows),
/// watch it, and approve or deny the device that redeemed it. The errors
/// are for the owner.
pub mod owner_pairing {
    use aidaemon_client_protocol::{Enrollment, OfferRequest, PairingDecision, PairingOffer};

    use crate::signin::{HttpReply, read};

    async fn call<T: serde::de::DeserializeOwned>(
        method: reqwest::Method,
        path: &str,
        body: Option<String>,
    ) -> Result<T, String> {
        let token =
            super::local_token().ok_or("Pair devices from the computer AIDaemon runs on.")?;
        let url = format!("{}{path}", crate::machine::http_base(&super::gateway_url()));
        let mut request = crate::tls::http_client()
            .request(method, url)
            .bearer_auth(token);
        if let Some(body) = body {
            request = request
                .header("content-type", "application/json")
                .body(body);
        }
        let response = request
            .send()
            .await
            .map_err(|e| format!("Could not reach AIDaemon: {e}"))?;
        let status = response.status().as_u16();
        let body = response.text().await.map_err(|e| e.to_string())?;
        read(HttpReply { status, body }).map_err(|e| e.to_string())
    }

    /// A new offer, confirmed here (not in a chat).
    pub async fn offer() -> Result<PairingOffer, String> {
        let body = serde_json::to_string(&OfferRequest::default()).map_err(|e| e.to_string())?;
        call(
            reqwest::Method::POST,
            "/client/v1/pairing/offers",
            Some(body),
        )
        .await
    }

    /// Where the offer stands.
    pub async fn status(offer_id: &str) -> Result<Enrollment, String> {
        call(
            reqwest::Method::GET,
            &format!("/client/v1/pairing/offers/{offer_id}"),
            None,
        )
        .await
    }

    /// Approve or deny the device waiting on the offer.
    pub async fn decide(offer_id: &str, approve: bool) -> Result<Enrollment, String> {
        let body =
            serde_json::to_string(&PairingDecision { approve }).map_err(|e| e.to_string())?;
        call(
            reqwest::Method::POST,
            &format!("/client/v1/pairing/offers/{offer_id}/decision"),
            Some(body),
        )
        .await
    }

    /// Whether a device elsewhere can reach `gateway` (an offer's
    /// `public_url`): not when it is this computer's loopback address.
    pub fn reachable_elsewhere(gateway: &str) -> bool {
        let host = crate::machine::http_base(gateway);
        let host = host.split_once("://").map_or(host.as_str(), |(_, h)| h);
        let host = host.rsplit_once(':').map_or(host, |(h, port)| {
            if port.chars().all(|c| c.is_ascii_digit()) {
                h
            } else {
                host
            }
        });
        !matches!(host, "127.0.0.1" | "localhost" | "[::1]" | "0.0.0.0" | "")
    }
}

/// The `aidaemon` binary: beside this app (the bundled download), else on
/// `PATH`.
pub fn daemon_binary() -> Option<PathBuf> {
    let name = if cfg!(windows) {
        "aidaemon.exe"
    } else {
        "aidaemon"
    };
    let beside = std::env::current_exe().ok().and_then(|exe| {
        let dir = exe.parent()?.to_path_buf();
        // The macOS download carries it as a helper app; elsewhere it sits
        // beside this one.
        [
            dir.join("../Helpers/AIDaemon Daemon.app/Contents/MacOS")
                .join(name),
            dir.join(name),
        ]
        .into_iter()
        .find(|p| p.is_file())
    });
    beside.or_else(|| {
        std::env::var_os("PATH").and_then(|paths| {
            std::env::split_paths(&paths)
                .map(|dir| dir.join(name))
                .find(|path| path.is_file())
        })
    })
}

/// Run the daemon on this computer: install it to start at login (no
/// administrator rights) and wait for its token. The error is for the
/// owner.
pub async fn install_daemon() -> Result<(), String> {
    // Run from the disk image, the daemon would vanish when it is ejected.
    if cfg!(target_os = "macos")
        && std::env::current_exe()
            .ok()
            .is_some_and(|exe| exe.starts_with("/Volumes"))
    {
        return Err("Drag AIDaemon to Applications first, then open it from there.".to_string());
    }
    let binary = daemon_binary().ok_or_else(|| {
        "The aidaemon program is not beside this app. Reinstall the app, or install AIDaemon \
         with the install script."
            .to_string()
    })?;
    let output = std::process::Command::new(binary)
        .args(["service", "install"])
        .output()
        .map_err(|e| format!("Could not start AIDaemon: {e}"))?;
    if !output.status.success() {
        return Err(String::from_utf8_lossy(&output.stderr).trim().to_owned());
    }
    // The daemon mints the app's token as it starts.
    for _ in 0..120 {
        if local_token().is_some() {
            return Ok(());
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    let why = if cfg!(target_os = "macos") {
        "Its log is in ~/Library/Logs/aidaemon."
    } else if cfg!(target_os = "windows") {
        "Run `aidaemon` in a terminal to see why it stops."
    } else {
        "See why with `journalctl --user -u aidaemon`."
    };
    Err(format!("AIDaemon did not start within a minute. {why}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_device_without_a_name_pairs_under_its_kind() {
        assert_eq!(default_device_name(ClientKind::Mobile), "Phone");
        assert_eq!(default_device_name(ClientKind::Desktop), "Desktop");
        assert_eq!(default_device_name(ClientKind::Tui), "Terminal");
    }

    #[test]
    fn a_loopback_gateway_is_not_reachable_from_a_phone() {
        use owner_pairing::reachable_elsewhere;
        assert!(!reachable_elsewhere("http://127.0.0.1:8788"));
        assert!(!reachable_elsewhere("http://localhost:8788/"));
        assert!(!reachable_elsewhere("http://[::1]:8788"));
        assert!(reachable_elsewhere("https://daemon.example.invalid"));
        assert!(reachable_elsewhere("http://100.64.0.7:8788"));
    }
}

#[cfg(test)]
mod file_name_tests {
    use super::file_name;

    #[test]
    fn a_kept_copy_is_named_inside_its_folder() {
        assert_eq!(file_name("report.pdf"), "report.pdf");
        assert_eq!(file_name("../../etc/passwd"), "passwd");
        assert_eq!(file_name("a\\b\\c.pdf"), "c.pdf");
        assert_eq!(file_name(".hidden"), "hidden");
        assert_eq!(file_name(""), "file");
        assert_eq!(file_name(".."), "file");
    }
}

#[cfg(test)]
mod keep_copy_tests {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    /// A server answering every request with `reply`, at the returned URL.
    async fn serve(reply: &'static str) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move {
            while let Ok((mut tcp, _)) = listener.accept().await {
                let mut request = [0u8; 1024];
                let _ = tcp.read(&mut request).await;
                let _ = tcp.write_all(reply.as_bytes()).await;
            }
        });
        url
    }

    #[tokio::test]
    async fn a_copy_is_kept_for_another_app_under_its_own_name() {
        let dir = tempfile::tempdir().unwrap();
        super::set_data_dir(dir.path().to_path_buf());
        let ok =
            serve("HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nhello").await;
        let path = super::keep_copy(&format!("{ok}/client/v1/files/f/s/r.pdf"), "../report.pdf")
            .await
            .unwrap();
        assert_eq!(path, dir.path().join("opened").join("report.pdf"));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "hello");

        let missing =
            serve("HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").await;
        let error = super::keep_copy(&format!("{missing}/x"), "x.pdf")
            .await
            .unwrap_err();
        assert!(error.contains("404"), "{error}");
    }
}

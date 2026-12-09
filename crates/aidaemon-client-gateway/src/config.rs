//! The gateway's settings (`[client_gateway]` in the daemon's config).

use std::net::IpAddr;

use aidaemon_client_protocol::Risk;
use serde::Deserialize;

/// How the Client Gateway runs. Off by default.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClientGatewayConfig {
    #[serde(default)]
    pub enabled: bool,
    /// The address to listen on. Only loopback is served: a remote client
    /// reaches the gateway through a TLS tunnel to this address.
    #[serde(default = "default_bind")]
    pub bind: String,
    #[serde(default = "default_port")]
    pub port: u16,
    /// Where the local access token's hash is kept (`aidaemon client-token`
    /// writes it). Empty: the daemon's default path.
    #[serde(default)]
    pub token_file: Option<String>,
    /// Events older than this are dropped from the resume log; a client
    /// further behind gets a snapshot.
    #[serde(default = "default_retention_days")]
    pub retention_days: u64,
    /// The most events the resume log keeps.
    #[serde(default = "default_max_events")]
    pub max_events: u64,
    /// The highest risk a watch may approve; above it a watch may only deny.
    #[serde(default = "default_watch_risk_ceiling")]
    pub watch_risk_ceiling: Risk,
    /// The address paired devices reach the gateway at (an owner tunnel's
    /// HTTPS URL), put in pairing links. Empty: the loopback address.
    #[serde(default)]
    pub public_url: Option<String>,
    /// A directory holding the nsh app's published web build (`nsh package
    /// --target web` in `clients/app`), served at `/client/v1/next/` from
    /// the gateway's own origin. Empty: not served.
    #[serde(default)]
    pub app_dir: Option<String>,
    /// Remote access over iroh (`[client_gateway.remote]`): the owner's
    /// apps reach this gateway from anywhere by the daemon's key, with no
    /// tunnel. On whenever the gateway is.
    #[serde(default)]
    pub remote: RemoteAccessConfig,
    /// E-ink access (`[client_gateway.eink]`): a browser that cannot run the
    /// app (an e-ink reader) reaches this daemon through a bridge, end to
    /// end encrypted. Off unless a bridge is named.
    #[serde(default)]
    pub eink: EinkAccessConfig,
}

/// `[client_gateway.eink]`: e-ink access through a bridge.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EinkAccessConfig {
    /// The bridge to dial out to, e.g. `wss://bridge.aidaemon.ai/v1/daemon`
    /// (or your own `aidaemon-bridge`). Empty: e-ink access is off, the
    /// daemon keeps no bridge connection and pairs no e-ink device.
    #[serde(default)]
    pub bridge_url: Option<String>,
}

/// `[client_gateway.remote]`: serve the gateway over iroh too.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RemoteAccessConfig {
    /// On by default: the daemon keeps a connection to its home relay
    /// (which sees its address, never its traffic). `false` turns it off.
    #[serde(default = "default_remote_enabled")]
    pub enabled: bool,
    /// Relay URLs (your own `iroh-relay`). Empty: the aidaemon project's
    /// relays (`relay.aidaemon.ai`).
    #[serde(default)]
    pub relays: Vec<String>,
    /// The web app on a site of its own, where a phone with no app pairs
    /// from a QR code and reaches this daemon by key: the project's
    /// (`https://app.aidaemon.ai`) unless you host the web build yourself.
    /// Empty: pairing links open the app only.
    #[serde(default = "default_web_app")]
    pub web_app: String,
    /// The VR room on a site of its own, where a headset pairs from a link
    /// and reaches this daemon by key: the project's
    /// (`https://vr.aidaemon.ai`) unless you host the VR build yourself.
    /// Empty: no headset pairing link.
    #[serde(default = "default_vr_app")]
    pub vr_app: String,
    /// SSH over remote access (`[client_gateway.remote.ssh]`): off unless
    /// turned on.
    #[serde(default)]
    pub ssh: SshAccessConfig,
}

/// `[client_gateway.remote.ssh]`: SSH to this computer over remote access,
/// for paired devices that may use a shell (as the app's terminals ask).
/// `ssh-proxy` on the device is the `ProxyCommand`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SshAccessConfig {
    /// Through to this computer's own SSH server (`sshd`), which signs the
    /// user in as it always does: every SSH tool works (scp, rsync, port
    /// forwarding, editors' remote modes). Needs `sshd` running.
    #[serde(default)]
    pub system: bool,
    /// Where that server listens: a loopback address.
    #[serde(default = "default_sshd")]
    pub sshd: String,
    /// Into the owner's terminals: the daemon's own SSH server, which
    /// serves only those (the ones the apps show, kept across restarts).
    /// No `sshd` needed; the paired device is the sign-in.
    #[serde(default)]
    pub terminals: bool,
}

fn default_sshd() -> String {
    "127.0.0.1:22".to_string()
}

impl Default for SshAccessConfig {
    fn default() -> Self {
        Self {
            system: false,
            sshd: default_sshd(),
            terminals: false,
        }
    }
}

impl SshAccessConfig {
    /// `sshd`, refused unless it is a loopback address: the pipe reaches
    /// this computer's own server, never another machine on its network.
    pub fn sshd_addr(&self) -> anyhow::Result<std::net::SocketAddr> {
        let addr: std::net::SocketAddr = self.sshd.trim().parse().map_err(|_| {
            anyhow::anyhow!("client_gateway.remote.ssh.sshd must be an address like 127.0.0.1:22")
        })?;
        anyhow::ensure!(
            addr.ip().is_loopback(),
            "client_gateway.remote.ssh.sshd must be a loopback address: SSH over remote access \
             reaches this computer's own server"
        );
        Ok(addr)
    }
}

/// The project's hosted web app.
pub const AIDAEMON_WEB_APP: &str = "https://app.aidaemon.ai";

fn default_web_app() -> String {
    AIDAEMON_WEB_APP.to_string()
}

/// The project's hosted VR room.
pub const AIDAEMON_VR_APP: &str = "https://vr.aidaemon.ai";

fn default_vr_app() -> String {
    AIDAEMON_VR_APP.to_string()
}

fn default_remote_enabled() -> bool {
    true
}

impl Default for RemoteAccessConfig {
    fn default() -> Self {
        Self {
            enabled: default_remote_enabled(),
            relays: Vec::new(),
            web_app: default_web_app(),
            vr_app: default_vr_app(),
            ssh: SshAccessConfig::default(),
        }
    }
}

fn default_bind() -> String {
    "127.0.0.1".to_string()
}
fn default_port() -> u16 {
    8788
}
fn default_retention_days() -> u64 {
    7
}
fn default_max_events() -> u64 {
    100_000
}
fn default_watch_risk_ceiling() -> Risk {
    Risk::Medium
}

impl Default for ClientGatewayConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            bind: default_bind(),
            port: default_port(),
            token_file: None,
            retention_days: default_retention_days(),
            max_events: default_max_events(),
            watch_risk_ceiling: default_watch_risk_ceiling(),
            public_url: None,
            app_dir: None,
            remote: RemoteAccessConfig::default(),
            eink: EinkAccessConfig::default(),
        }
    }
}

impl ClientGatewayConfig {
    /// Where devices reach the gateway: `public_url`, else the bind address.
    pub fn public_url(&self) -> String {
        match self.public_url.as_deref().map(str::trim) {
            Some(url) if !url.is_empty() => url.trim_end_matches('/').to_string(),
            _ => match self.bind.parse::<IpAddr>() {
                Ok(IpAddr::V6(ip)) => format!("http://[{ip}]:{}", self.port),
                _ => format!("http://{}:{}", self.bind, self.port),
            },
        }
    }

    /// The path of the web client pairing links open: the nsh app when its
    /// build is served (`app_dir`), else the page saying it is not installed.
    pub fn web_app_path(&self) -> &'static str {
        match self.app_dir.as_deref().map(str::trim) {
            Some(dir) if !dir.is_empty() => "/client/v1/next/",
            _ => "/client/v1/app",
        }
    }

    /// The address to bind, refused unless it is loopback: this gateway
    /// does not serve TLS, and a client token can approve a shell command.
    pub fn bind_addr(&self) -> anyhow::Result<std::net::SocketAddr> {
        let ip: IpAddr = self
            .bind
            .parse()
            .map_err(|_| anyhow::anyhow!("client_gateway.bind must be an IP address"))?;
        anyhow::ensure!(
            ip.is_loopback(),
            "client_gateway.bind must be loopback: the gateway does not serve TLS, so reach \
             it remotely through a TLS tunnel (Tailscale, Cloudflare Tunnel) to a loopback bind"
        );
        Ok(std::net::SocketAddr::new(ip, self.port))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remote_access_is_on_unless_turned_off() {
        let on: ClientGatewayConfig = serde_json::from_str(r#"{"enabled": true}"#).unwrap();
        assert!(on.remote.enabled);
        assert!(on.remote.relays.is_empty());
        assert_eq!(on.remote.web_app, AIDAEMON_WEB_APP);
        assert_eq!(on.remote.vr_app, AIDAEMON_VR_APP);
        assert!(ClientGatewayConfig::default().remote.enabled);
        let off: ClientGatewayConfig =
            serde_json::from_str(r#"{"enabled": true, "remote": {"enabled": false}}"#).unwrap();
        assert!(!off.remote.enabled);
    }

    #[test]
    fn ssh_is_off_by_default_and_reaches_only_loopback() {
        let config: ClientGatewayConfig = serde_json::from_str("{}").unwrap();
        assert!(!config.remote.ssh.system && !config.remote.ssh.terminals);
        assert!(config.remote.ssh.sshd_addr().unwrap().ip().is_loopback());
        let on: ClientGatewayConfig = serde_json::from_str(
            r#"{"remote": {"ssh": {"system": true, "terminals": true, "sshd": "[::1]:2222"}}}"#,
        )
        .unwrap();
        assert!(on.remote.ssh.system && on.remote.ssh.terminals);
        assert_eq!(on.remote.ssh.sshd_addr().unwrap().port(), 2222);
        let lan = SshAccessConfig {
            sshd: "192.168.1.20:22".into(),
            ..SshAccessConfig::default()
        };
        assert!(lan.sshd_addr().is_err());
    }

    #[test]
    fn off_and_loopback_by_default() {
        let config: ClientGatewayConfig = serde_json::from_str("{}").unwrap();
        assert!(!config.enabled);
        assert!(config.bind_addr().unwrap().ip().is_loopback());
        assert_eq!(config.watch_risk_ceiling, Risk::Medium);
    }

    #[test]
    fn a_non_loopback_bind_is_refused() {
        let config = ClientGatewayConfig {
            bind: "0.0.0.0".into(),
            ..ClientGatewayConfig::default()
        };
        assert!(config.bind_addr().unwrap_err().to_string().contains("TLS"));
        let lan = ClientGatewayConfig {
            bind: "192.168.1.20".into(),
            ..ClientGatewayConfig::default()
        };
        assert!(lan.bind_addr().is_err());
        let v6 = ClientGatewayConfig {
            bind: "::1".into(),
            ..ClientGatewayConfig::default()
        };
        assert!(v6.bind_addr().is_ok());
    }
}

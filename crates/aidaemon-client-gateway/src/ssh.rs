//! SSH over remote access (`[client_gateway.remote.ssh]`), for a paired
//! device that may use a shell: the same devices the app's terminals let
//! in (scope `control` and `approve`, no risk ceiling, never an e-ink
//! reader).
//!
//! Two services, each on a byte stream the transport hands over with the
//! peer's endpoint key:
//!
//! - [`tunnel`]: a pipe to this computer's own SSH server (`sshd`), which
//!   signs the user in as it always does. Every SSH tool works through it.
//! - [`SshServer::serve`]: the daemon's own SSH server, which serves the
//!   owner's terminals and nothing else (no exec of arbitrary commands, no
//!   file transfer, no forwarding). A session attaches to a terminal the
//!   apps show; leaving it (closing the connection, `~.`) leaves the
//!   terminal running, and `exit` ends it. The transport's proof of the
//!   paired device's key is the sign-in, so the client offers no keys.
//!
//! The device is looked up on each new stream and its revocation ends the
//! session. Nothing here logs what is typed or what a terminal writes.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use aidaemon_shells::{ShellChange, ShellError, ShellId, ShellInfo, ShellOutput, TerminalSpec};
use anyhow::Context as _;
use russh::keys::ssh_key::LineEnding;
use russh::keys::ssh_key::private::Ed25519Keypair;
use russh::keys::{PrivateKey, PublicKey};
use russh::server::{Auth, Handle, Msg, Session};
use russh::{Channel, ChannelId, MethodKind, MethodSet};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::sync::{broadcast, mpsc};
use tracing::{debug, info, warn};

use crate::ClientGateway;
use crate::pairing::Principal;
use crate::shells::{ShellDesk, output_batch};

/// The size a terminal opens at when the client asked for no pty size.
const DEFAULT_SIZE: (u16, u16) = (80, 24);
/// The most output one SSH data message carries.
const MAX_OUTPUT_MESSAGE: usize = 32 * 1024;

/// The paired device behind endpoint key `endpoint` (hex), when it may use
/// a shell now.
async fn shell_principal(gateway: &ClientGateway, endpoint: &str) -> Option<Principal> {
    let principal = gateway.pairing().principal_for_endpoint(endpoint).await?;
    (!principal.eink && gateway.pairing().may_shell_now(&principal)).then_some(principal)
}

fn device_label(principal: &Principal) -> &str {
    principal.device_id.as_deref().unwrap_or("local")
}

/// Pipe `stream` to this computer's SSH server at `sshd` (a loopback
/// address), for the device behind `endpoint` (hex) when it may use a
/// shell. Ends with either side, when the device is revoked, or when
/// `until` completes (the owner turned SSH off).
pub async fn tunnel<S>(
    gateway: Arc<ClientGateway>,
    endpoint: String,
    mut stream: S,
    sshd: std::net::SocketAddr,
    until: impl std::future::Future<Output = ()> + Send,
) where
    S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    let Some(principal) = shell_principal(&gateway, &endpoint).await else {
        debug!("SSH refused: the device may not use a shell");
        return;
    };
    let mut server = match tokio::net::TcpStream::connect(sshd).await {
        Ok(server) => server,
        Err(error) => {
            warn!(%sshd, %error, "SSH over remote access: this computer's SSH server is not answering (is Remote Login / sshd on?)");
            return;
        }
    };
    info!(
        device = device_label(&principal),
        "SSH connection through to sshd"
    );
    tokio::select! {
        () = principal.revoked.cancelled() => {
            info!(device = device_label(&principal), "SSH connection ended: the device was revoked");
        }
        () = until => {
            info!(device = device_label(&principal), "SSH connection ended: SSH was turned off");
        }
        piped = tokio::io::copy_bidirectional(&mut stream, &mut server) => {
            if let Err(error) = piped {
                debug!(%error, "SSH pipe ended with an error");
            }
        }
    }
}

/// The daemon's own SSH server: its host key and settings.
pub struct SshServer {
    config: Arc<russh::server::Config>,
    public: PublicKey,
}

impl std::fmt::Debug for SshServer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SshServer").finish_non_exhaustive()
    }
}

impl SshServer {
    /// The server with the host key kept at `path` (OpenSSH format,
    /// owner-only), made on first use. The key is how SSH clients know
    /// this daemon: a new one makes them warn.
    pub fn load_or_create(path: &Path) -> anyhow::Result<Self> {
        let key = load_or_create_host_key(path)?;
        Ok(Self::with_key(key))
    }

    fn with_key(key: PrivateKey) -> Self {
        let public = key.public_key().clone();
        let config = russh::server::Config {
            server_id: russh::SshId::Standard("SSH-2.0-aidaemon".into()),
            // The transport proved the paired device's key: no SSH
            // sign-in on top.
            methods: MethodSet::from(&[MethodKind::None][..]),
            keys: vec![key],
            // Sessions end when the client or the connection goes, never
            // on a clock; the transport notices a lost peer.
            inactivity_timeout: None,
            ..Default::default()
        };
        Self {
            config: Arc::new(config),
            public,
        }
    }

    /// The host key as a `known_hosts` entry's key part
    /// (`ssh-ed25519 AAAA…`).
    pub fn host_key(&self) -> String {
        self.public.to_openssh().unwrap_or_default()
    }

    /// Serve one SSH connection on `stream` for the device behind
    /// `endpoint` (hex), when it may use a shell and shells are on. Ends
    /// when the client leaves, the device is revoked, or `until` completes
    /// (the owner turned the terminals off).
    pub async fn serve<S>(
        &self,
        gateway: Arc<ClientGateway>,
        endpoint: String,
        stream: S,
        until: impl std::future::Future<Output = ()> + Send,
    ) where
        S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
    {
        let Some(desk) = gateway.shell_desk().filter(|desk| desk.enabled()) else {
            debug!("SSH terminals refused: shells are off");
            return;
        };
        let Some(principal) = shell_principal(&gateway, &endpoint).await else {
            debug!("SSH terminals refused: the device may not use a shell");
            return;
        };
        info!(
            device = device_label(&principal),
            "SSH connection to the terminals"
        );
        let revoked = principal.revoked.clone();
        let handler = Terminals {
            desk,
            principal,
            channel: None,
            size: DEFAULT_SIZE,
            pty: false,
            input: None,
        };
        let running = match russh::server::run_stream(self.config.clone(), stream, handler).await {
            Ok(running) => running,
            Err(error) => {
                debug!(%error, "SSH handshake failed");
                return;
            }
        };
        let handle = running.handle();
        tokio::select! {
            ended = running => {
                if let Err(error) = ended {
                    debug!(%error, "SSH connection ended with an error");
                }
            }
            () = revoked.cancelled() => {
                let _ = handle
                    .disconnect(
                        russh::Disconnect::ByApplication,
                        "This device was revoked".into(),
                        String::new(),
                    )
                    .await;
            }
            () = until => {
                let _ = handle
                    .disconnect(
                        russh::Disconnect::ByApplication,
                        "SSH to the terminals was turned off".into(),
                        String::new(),
                    )
                    .await;
            }
        }
    }
}

fn load_or_create_host_key(path: &Path) -> anyhow::Result<PrivateKey> {
    match std::fs::read_to_string(path) {
        Ok(text) => {
            keep_owner_only(path)?;
            PrivateKey::from_openssh(text.trim())
                .with_context(|| format!("{} holds no SSH host key", path.display()))
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            let mut seed = [0u8; 32];
            getrandom::fill(&mut seed)
                .map_err(|e| anyhow::anyhow!("no randomness for the SSH host key: {e}"))?;
            let key = PrivateKey::from(Ed25519Keypair::from_seed(&seed));
            let text = key
                .to_openssh(LineEnding::LF)
                .context("could not encode the SSH host key")?;
            write_owner_only(path, text.as_str()).with_context(|| {
                format!("could not save the SSH host key at {}", path.display())
            })?;
            Ok(key)
        }
        Err(error) => Err(error)
            .with_context(|| format!("could not read the SSH host key at {}", path.display())),
    }
}

/// Narrow a host key file others can read back to owner-only: whoever
/// reads it can answer as this daemon's SSH server.
fn keep_owner_only(path: &Path) -> anyhow::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(path)?.permissions().mode();
        if mode & 0o077 != 0 {
            warn!(path = %path.display(), "The SSH host key was readable by others; narrowed to owner-only");
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
        }
    }
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

/// Write `contents` to `path` owner-only, through a unique sibling renamed
/// into place.
fn write_owner_only(path: &Path, contents: &str) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "file".to_string());
    let tmp: PathBuf = path.with_file_name(format!(
        ".{name}.{}.{}.tmp",
        std::process::id(),
        uuid::Uuid::new_v4().simple()
    ));
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let written = (|| {
        use std::io::Write;
        let mut file = options.open(&tmp)?;
        file.write_all(contents.as_bytes())?;
        file.sync_all()?;
        std::fs::rename(&tmp, path)
    })();
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written
}

/// What the client typed or did, for the session's task.
enum Input {
    Data(Vec<u8>),
    Resize(u16, u16),
    /// The client closed its side: the session leaves the terminal.
    Eof,
}

/// What a session asked for.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Request {
    /// A shell: pick a running terminal, or open one when none runs.
    Pick,
    /// `new`: a new terminal.
    New,
    /// `attach <n|id>`: the terminal numbered `n` in `list`, or by id.
    Attach(String),
    /// `list`: the running terminals, then the session ends.
    List,
}

fn parse_request(command: &[u8]) -> Result<Request, String> {
    let command = String::from_utf8_lossy(command);
    // Exact command words of this server's own small command set.
    let mut words = command.split_whitespace();
    match (words.next(), words.next(), words.next()) {
        (None, _, _) => Ok(Request::Pick),
        (Some("new"), None, _) => Ok(Request::New),
        (Some("list"), None, _) => Ok(Request::List),
        (Some("attach"), Some(which), None) => Ok(Request::Attach(which.to_string())),
        _ => Err(format!(
            "This server opens terminals only. Commands: new, list, attach <number or id> \
             (you sent `{}`)",
            command.trim()
        )),
    }
}

/// One SSH connection to the terminals.
struct Terminals {
    desk: Arc<ShellDesk>,
    principal: Principal,
    channel: Option<ChannelId>,
    size: (u16, u16),
    pty: bool,
    input: Option<mpsc::UnboundedSender<Input>>,
}

fn cells(cols: u32, rows: u32) -> (u16, u16) {
    let clamp = |v: u32, lo: u16, hi: u16, default: u16| {
        if v == 0 {
            default
        } else {
            u16::try_from(v).unwrap_or(hi).clamp(lo, hi)
        }
    };
    (
        clamp(cols, 2, 1000, DEFAULT_SIZE.0),
        clamp(rows, 1, 500, DEFAULT_SIZE.1),
    )
}

impl Terminals {
    fn start(&mut self, channel: ChannelId, request: Request, session: &mut Session) {
        if self.input.is_some() {
            let _ = session.channel_failure(channel);
            return;
        }
        let (tx, rx) = mpsc::unbounded_channel();
        self.input = Some(tx);
        let _ = session.channel_success(channel);
        let screen = Screen {
            desk: self.desk.clone(),
            principal: self.principal.clone(),
            out: Out {
                handle: session.handle(),
                channel,
            },
            size: self.size,
            pty: self.pty,
            input: rx,
        };
        tokio::spawn(screen.run(request));
    }
}

impl russh::server::Handler for Terminals {
    type Error = russh::Error;

    async fn auth_none(&mut self, _user: &str) -> Result<Auth, Self::Error> {
        Ok(Auth::Accept)
    }

    async fn channel_open_session(
        &mut self,
        channel: Channel<Msg>,
        reply: russh::server::ChannelOpenHandle,
        _session: &mut Session,
    ) -> Result<(), Self::Error> {
        // One terminal per connection.
        if self.channel.is_some() {
            reply
                .reject(russh::ChannelOpenFailure::AdministrativelyProhibited)
                .await;
            return Ok(());
        }
        self.channel = Some(channel.id());
        reply.accept().await;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    async fn pty_request(
        &mut self,
        channel: ChannelId,
        _term: &str,
        col_width: u32,
        row_height: u32,
        _pix_width: u32,
        _pix_height: u32,
        _modes: &[(russh::Pty, u32)],
        session: &mut Session,
    ) -> Result<(), Self::Error> {
        self.size = cells(col_width, row_height);
        self.pty = true;
        let _ = session.channel_success(channel);
        Ok(())
    }

    async fn window_change_request(
        &mut self,
        _channel: ChannelId,
        col_width: u32,
        row_height: u32,
        _pix_width: u32,
        _pix_height: u32,
        _session: &mut Session,
    ) -> Result<(), Self::Error> {
        self.size = cells(col_width, row_height);
        if let Some(input) = &self.input {
            let _ = input.send(Input::Resize(self.size.0, self.size.1));
        }
        Ok(())
    }

    async fn shell_request(
        &mut self,
        channel: ChannelId,
        session: &mut Session,
    ) -> Result<(), Self::Error> {
        self.start(channel, Request::Pick, session);
        Ok(())
    }

    async fn exec_request(
        &mut self,
        channel: ChannelId,
        data: &[u8],
        session: &mut Session,
    ) -> Result<(), Self::Error> {
        match parse_request(data) {
            Ok(request) => self.start(channel, request, session),
            Err(why) => {
                let _ = session.channel_success(channel);
                let _ = session.extended_data(channel, 1, format!("{why}\r\n").into_bytes());
                let _ = session.exit_status_request(channel, 2);
                let _ = session.close(channel);
            }
        }
        Ok(())
    }

    async fn subsystem_request(
        &mut self,
        channel: ChannelId,
        _name: &str,
        session: &mut Session,
    ) -> Result<(), Self::Error> {
        // No sftp here: file transfer goes through `sshd`
        // (`[client_gateway.remote.ssh] system = true`).
        let _ = session.channel_failure(channel);
        Ok(())
    }

    async fn data(
        &mut self,
        _channel: ChannelId,
        data: &[u8],
        _session: &mut Session,
    ) -> Result<(), Self::Error> {
        if let Some(input) = &self.input {
            let _ = input.send(Input::Data(data.to_vec()));
        }
        Ok(())
    }

    async fn channel_eof(
        &mut self,
        _channel: ChannelId,
        _session: &mut Session,
    ) -> Result<(), Self::Error> {
        if let Some(input) = &self.input {
            let _ = input.send(Input::Eof);
        }
        Ok(())
    }

    async fn channel_close(
        &mut self,
        _channel: ChannelId,
        _session: &mut Session,
    ) -> Result<(), Self::Error> {
        if let Some(input) = self.input.take() {
            let _ = input.send(Input::Eof);
        }
        Ok(())
    }
}

/// Where a session's output goes.
struct Out {
    handle: Handle,
    channel: ChannelId,
}

impl Out {
    async fn write(&self, data: Vec<u8>) -> bool {
        self.handle.data(self.channel, data).await.is_ok()
    }

    async fn finish(&self, exit_status: u32) {
        let _ = self
            .handle
            .exit_status_request(self.channel, exit_status)
            .await;
        let _ = self.handle.eof(self.channel).await;
        let _ = self.handle.close(self.channel).await;
    }
}

/// Typed bytes as text for the terminal, keeping a character split across
/// two messages until its end arrives.
#[derive(Default)]
struct Utf8Input {
    pending: Vec<u8>,
}

impl Utf8Input {
    fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        match std::str::from_utf8(&self.pending) {
            Ok(text) => {
                let text = text.to_string();
                self.pending.clear();
                text
            }
            Err(error) => {
                let valid = error.valid_up_to();
                // An incomplete character at the end waits; anything
                // invalid becomes U+FFFD as a terminal would show it.
                let keep = match error.error_len() {
                    None => self.pending.split_off(valid),
                    Some(_) => Vec::new(),
                };
                let text = String::from_utf8_lossy(&self.pending).into_owned();
                self.pending = keep;
                text
            }
        }
    }
}

/// One session's terminal: choosing it, then showing it and typing into it.
struct Screen {
    desk: Arc<ShellDesk>,
    principal: Principal,
    out: Out,
    size: (u16, u16),
    pty: bool,
    input: mpsc::UnboundedReceiver<Input>,
}

/// The owner's running terminals, the newest first, as `list` numbers
/// them.
fn running_terminals(desk: &ShellDesk) -> Vec<ShellInfo> {
    let mut all: Vec<ShellInfo> = desk
        .registry()
        .list()
        .into_iter()
        .filter(|info| info.standalone() && info.running())
        .collect();
    all.sort_by_key(|info| std::cmp::Reverse(info.started_ms));
    all
}

fn describe(number: usize, info: &ShellInfo) -> String {
    let home = dirs::home_dir();
    let folder = match home
        .as_deref()
        .and_then(|h| info.folder.strip_prefix(h).ok())
    {
        Some(rest) if rest.as_os_str().is_empty() => "~".to_string(),
        Some(rest) => format!("~/{}", rest.display()),
        None => info.folder.display().to_string(),
    };
    let what = info
        .program
        .as_deref()
        .filter(|p| !p.is_empty())
        .or(Some(info.title.as_str()).filter(|t| !t.is_empty()))
        .unwrap_or("shell");
    format!("{number:>3}) {folder}  {what}  [{}]", info.id)
}

impl Screen {
    async fn run(mut self, request: Request) {
        let status = match self.choose(request).await {
            Ok(Some(id)) => self.show(&id).await,
            Ok(None) => 0,
            Err(why) => {
                let _ = self
                    .out
                    .handle
                    .extended_data(self.out.channel, 1, format!("{why}\r\n").into_bytes())
                    .await;
                1
            }
        };
        self.out.finish(status).await;
    }

    async fn say(&self, text: &str) {
        let _ = self
            .out
            .write(text.replace('\n', "\r\n").into_bytes())
            .await;
    }

    /// The terminal the session shows; `None`: nothing to show (`list`, or
    /// the user left the picker).
    async fn choose(&mut self, request: Request) -> Result<Option<ShellId>, String> {
        match request {
            Request::List => {
                let terminals = running_terminals(&self.desk);
                if terminals.is_empty() {
                    self.say("No terminals are running. `new` opens one.\n")
                        .await;
                }
                for (i, info) in terminals.iter().enumerate() {
                    self.say(&format!("{}\n", describe(i + 1, info))).await;
                }
                Ok(None)
            }
            Request::New => self.open_new().map(Some),
            Request::Attach(which) => {
                self.need_pty()?;
                self.find(&which).map(Some)
            }
            Request::Pick => {
                self.need_pty()?;
                let terminals = running_terminals(&self.desk);
                if terminals.is_empty() {
                    return self.open_new().map(Some);
                }
                self.pick(&terminals).await
            }
        }
    }

    fn need_pty(&self) -> Result<(), String> {
        if self.pty {
            Ok(())
        } else {
            Err("A terminal needs a pty: run ssh with -t".to_string())
        }
    }

    fn open_new(&self) -> Result<ShellId, String> {
        self.need_pty()?;
        let folder = dirs::home_dir().ok_or("No home folder to open a terminal in")?;
        let info = self
            .desk
            .registry()
            .open_terminal(TerminalSpec {
                folder,
                shell: None,
                launch: None,
                cols: self.size.0,
                rows: self.size.1,
            })
            .map_err(|error| match error {
                ShellError::TooMany => {
                    "Too many terminals are open: end one (type exit in it) first".to_string()
                }
                other => format!("Could not open a terminal: {other}"),
            })?;
        info!(
            shell = %info.id,
            device = device_label(&self.principal),
            "Terminal opened over SSH"
        );
        Ok(info.id)
    }

    fn find(&self, which: &str) -> Result<ShellId, String> {
        let terminals = running_terminals(&self.desk);
        let found = match which.parse::<usize>() {
            Ok(n) if n >= 1 => terminals.get(n - 1),
            _ => terminals.iter().find(|info| info.id.as_str() == which),
        };
        found
            .map(|info| info.id.clone())
            .ok_or_else(|| format!("No running terminal `{which}`: `list` shows them"))
    }

    /// Ask which terminal to show, reading a line from the keyboard.
    async fn pick(&mut self, terminals: &[ShellInfo]) -> Result<Option<ShellId>, String> {
        let mut menu = String::from("Terminals on this computer:\n");
        for (i, info) in terminals.iter().enumerate() {
            menu.push_str(&describe(i + 1, info));
            menu.push('\n');
        }
        menu.push_str("  n) a new terminal\n");
        loop {
            self.say(&menu).await;
            self.say("Which one? [1] ").await;
            let Some(line) = self.read_line().await else {
                self.say("\n").await;
                return Ok(None);
            };
            let answer = line.trim();
            if answer.is_empty() {
                return Ok(Some(terminals[0].id.clone()));
            }
            if answer.eq_ignore_ascii_case("n") {
                return self.open_new().map(Some);
            }
            match answer.parse::<usize>() {
                Ok(n) if (1..=terminals.len()).contains(&n) => {
                    return Ok(Some(terminals[n - 1].id.clone()));
                }
                _ => self.say("Type a number from the list, or n.\n").await,
            }
        }
    }

    /// A line typed in raw mode, echoed; `None` on Ctrl-C, Ctrl-D or the
    /// client leaving.
    async fn read_line(&mut self) -> Option<String> {
        let mut line = String::new();
        let mut text = Utf8Input::default();
        while let Some(input) = self.input.recv().await {
            match input {
                Input::Data(bytes) => {
                    for ch in text.push(&bytes).chars() {
                        match ch {
                            '\r' | '\n' => {
                                self.say("\n").await;
                                return Some(line);
                            }
                            '\u{3}' | '\u{4}' => return None,
                            '\u{7f}' | '\u{8}' => {
                                if line.pop().is_some() {
                                    self.say("\u{8} \u{8}").await;
                                }
                            }
                            ch if !ch.is_control() && line.len() < 64 => {
                                line.push(ch);
                                self.say(&ch.to_string()).await;
                            }
                            _ => {}
                        }
                    }
                }
                Input::Resize(cols, rows) => self.size = (cols, rows),
                Input::Eof => return None,
            }
        }
        None
    }

    /// Show terminal `id` until the client leaves or the terminal ends.
    /// Returns the exit status for the client: the terminal's exit code
    /// once it ended, else 0.
    async fn show(&mut self, id: &ShellId) -> u32 {
        let desk = self.desk.clone();
        let me = desk.next_screen();
        // Attaching sizes the terminal to this screen, as an app does.
        let desk_for_size = desk.clone();
        let id_for_size = id.clone();
        let size = self.size;
        let _ =
            tokio::task::spawn_blocking(move || desk_for_size.hold_size(&id_for_size, me, size))
                .await;
        let status = self.pump(&desk, id, me).await;
        // However it ended, this screen no longer shows the terminal.
        let desk_for_leave = desk.clone();
        let id_for_leave = id.clone();
        let _ = tokio::task::spawn_blocking(move || desk_for_leave.leave(&id_for_leave, me)).await;
        status
    }

    async fn pump(&mut self, desk: &Arc<ShellDesk>, id: &ShellId, me: u64) -> u32 {
        let registry = desk.registry().clone();
        let mut handed = desk.handed();
        let mut changes = registry.subscribe();
        let mut text = Utf8Input::default();
        // The first attach replays the scrollback; later ones (a resize,
        // the size coming back, falling behind) redraw the screen only, so
        // the client's own scrollback stays.
        let mut first = true;
        'attach: loop {
            let attached = if std::mem::take(&mut first) {
                registry.attach(id)
            } else {
                registry.redraw(id)
            };
            let Ok(mut attached) = attached else {
                return 0;
            };
            if !attached.backlog.is_empty()
                && !self
                    .out
                    .write(std::mem::take(&mut attached.backlog).into_bytes())
                    .await
            {
                return 0;
            }
            if let Some(info) = registry.get(id).filter(|i| !i.running()) {
                return info.exit_code.unwrap_or(0);
            }
            loop {
                tokio::select! {
                    out = attached.output.recv() => match output_batch(out, &mut attached.output, MAX_OUTPUT_MESSAGE) {
                        Ok(ShellOutput::Data(data)) => {
                            if !self.out.write(data.as_bytes().to_vec()).await {
                                return 0;
                            }
                        }
                        Ok(ShellOutput::Resync | ShellOutput::Resized { .. })
                        | Err(broadcast::error::RecvError::Lagged(_)) => continue 'attach,
                        Err(broadcast::error::RecvError::Closed) => return 0,
                    },
                    back = handed.recv() => match back {
                        // The size came back to this screen: draw it again.
                        Ok((shell, screen)) if screen == me && shell == id.as_str() => {
                            continue 'attach;
                        }
                        Ok(_) | Err(broadcast::error::RecvError::Lagged(_)) => {}
                        Err(broadcast::error::RecvError::Closed) => return 0,
                    },
                    change = changes.recv() => match change {
                        Ok(ShellChange::Updated(info)) if info.id == *id && !info.running() => {
                            return info.exit_code.unwrap_or(0);
                        }
                        Ok(ShellChange::Closed { id: gone, .. }) if gone == *id => return 0,
                        Ok(_) | Err(broadcast::error::RecvError::Lagged(_)) => {}
                        Err(broadcast::error::RecvError::Closed) => return 0,
                    },
                    input = self.input.recv() => match input {
                        Some(Input::Data(bytes)) => {
                            // The screen typed on takes the size: what the
                            // program draws next fits the screen in use.
                            let taken = if !desk.holds_size(id, me) {
                                let desk_for_size = desk.clone();
                                let id_for_size = id.clone();
                                let size = self.size;
                                tokio::task::spawn_blocking(move || {
                                    desk_for_size.hold_size(&id_for_size, me, size)
                                })
                                .await
                                .unwrap_or(false)
                            } else {
                                false
                            };
                            let typed = text.push(&bytes);
                            if !typed.is_empty() {
                                let registry_for_write = registry.clone();
                                let id_for_write = id.clone();
                                if let Ok(Err(error)) = tokio::task::spawn_blocking(move || {
                                    registry_for_write.write(&id_for_write, &typed)
                                })
                                .await
                                {
                                    debug!(%error, "Typing into a terminal over SSH failed");
                                }
                            }
                            if taken {
                                continue 'attach;
                            }
                        }
                        Some(Input::Resize(cols, rows)) => {
                            self.size = (cols, rows);
                            desk.seen(id, me, self.size, false);
                            if desk.holds_size(id, me) {
                                let desk_for_size = desk.clone();
                                let id_for_size = id.clone();
                                let size = self.size;
                                if tokio::task::spawn_blocking(move || {
                                    desk_for_size.hold_size(&id_for_size, me, size)
                                })
                                .await
                                .unwrap_or(false)
                                {
                                    continue 'attach;
                                }
                            }
                        }
                        // The client left; the terminal keeps running.
                        Some(Input::Eof) | None => return 0,
                    },
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_are_the_servers_own_words_only() {
        assert_eq!(parse_request(b""), Ok(Request::Pick));
        assert_eq!(parse_request(b"  new "), Ok(Request::New));
        assert_eq!(parse_request(b"list"), Ok(Request::List));
        assert_eq!(
            parse_request(b"attach 2"),
            Ok(Request::Attach("2".to_string()))
        );
        assert!(parse_request(b"rm -rf /").is_err());
        assert!(parse_request(b"attach").is_err());
        assert!(parse_request(b"new now").is_err());
    }

    #[test]
    fn a_character_split_across_messages_waits_for_its_end() {
        let mut input = Utf8Input::default();
        let bytes = "é!".as_bytes();
        assert_eq!(input.push(&bytes[..1]), "");
        assert_eq!(input.push(&bytes[1..]), "é!");
        assert_eq!(input.push(b"\xff a"), "\u{fffd} a");
    }

    #[test]
    fn sizes_are_clamped_and_zero_means_the_default() {
        assert_eq!(cells(0, 0), DEFAULT_SIZE);
        assert_eq!(cells(120, 40), (120, 40));
        assert_eq!(cells(1, 100_000), (2, 500));
    }

    #[test]
    fn the_host_key_is_made_once_and_kept_owner_only() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nested").join("ssh-host-key");
        let first = SshServer::load_or_create(&path).unwrap();
        let again = SshServer::load_or_create(&path).unwrap();
        assert_eq!(first.host_key(), again.host_key());
        assert!(first.host_key().starts_with("ssh-ed25519 "));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }
        std::fs::write(&path, "not a key").unwrap();
        assert!(SshServer::load_or_create(&path).is_err());
    }
}

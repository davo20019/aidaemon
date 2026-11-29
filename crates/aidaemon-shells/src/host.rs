//! The terminal host: a process of its own that owns the shells, so they
//! outlive the daemon. A daemon restart (an update, a crash) closes its
//! side of every pseudo-terminal it holds, and the system hangs up on the
//! shell and what runs in it; the host holds them instead, as tmux's
//! server does, and the daemon reconnects to it.
//!
//! The host runs a [`ShellRegistry`] of its own (the same code: spawning,
//! reading, the screen's emulator) and serves it on a Unix socket that only
//! the owner can open. The daemon's registry, made with
//! [`ShellRegistry::hosted`], mirrors it: each shell's info and screen,
//! fed by what the host sends (each shell's snapshot when the daemon
//! connects or opens it, then its output and changes); typing, resizing and
//! closing go to the host. So what reads a shell (an app attaching, the
//! agent's screen) works as it did, and after a restart the new daemon
//! picks every shell up where it was.
//!
//! The wire is JSON, one message a line. The socket's name carries the
//! wire's version, [`PROTOCOL`](crate::host::PROTOCOL); a daemon that
//! speaks another starts a host of its own, and the old one ends once its
//! shells have. The host ends when it has no shell and no daemon.

use std::io::{BufRead, BufReader};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::sync::Weak;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use super::*;

/// The version of the host's wire; part of its socket's name.
pub const PROTOCOL: u32 = 1;

/// How long an open waits for the host's answer.
const OPEN_WAIT: Duration = Duration::from_secs(15);

/// How long a daemon waits for a host it started to listen.
const START_WAIT: Duration = Duration::from_secs(10);

/// How often an idle host looks whether it may end.
const IDLE_CHECK: Duration = Duration::from_secs(5);

/// The socket a host of this [`PROTOCOL`] listens on, in `dir`.
pub fn socket_in(dir: &Path) -> PathBuf {
    dir.join(format!("term-host-{PROTOCOL}.sock"))
}

/// What a daemon sends the host.
#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "t", rename_all = "snake_case")]
enum ToHost {
    Open {
        req: u64,
        session_id: String,
        shell: Option<String>,
        launch: Option<Launch>,
        folder: PathBuf,
        cols: u16,
        rows: u16,
        /// The terminal bridge's: within `max_shells`, whatever `enabled`.
        bridge: bool,
    },
    Write {
        id: ShellId,
        data: String,
    },
    Resize {
        id: ShellId,
        cols: u16,
        rows: u16,
    },
    Close {
        id: ShellId,
    },
}

/// What the host sends a daemon.
#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "t", rename_all = "snake_case")]
enum FromHost {
    Hello {
        protocol: u32,
    },
    /// A shell, and what it shows now: on connecting, on opening, and
    /// again when the daemon fell behind its output.
    Shell {
        info: ShellInfo,
        snapshot: String,
    },
    Opened {
        req: u64,
        id: ShellId,
    },
    Failed {
        req: u64,
        error: ShellError,
    },
    Out {
        id: ShellId,
        data: String,
    },
    Info {
        info: ShellInfo,
    },
    Gone {
        id: ShellId,
    },
}

fn send_line(stream: &Mutex<UnixStream>, message: &impl Serialize) -> std::io::Result<()> {
    let mut line = serde_json::to_string(message).map_err(std::io::Error::other)?;
    line.push('\n');
    let mut stream = lock(stream);
    stream.write_all(line.as_bytes())?;
    stream.flush()
}

// ----- The host ---------------------------------------------------------

/// Run the host: serve a registry of `config` on `socket` until it has no
/// shell and no daemon. `socket`'s folder is made the owner's alone.
pub fn serve(socket: &Path, config: ShellsConfig) -> std::io::Result<()> {
    run(socket, config, true)
}

/// [`serve`]; `end_when_idle`: end the process once it has no shell and
/// no daemon (tests run a host in theirs).
pub(crate) fn run(socket: &Path, config: ShellsConfig, end_when_idle: bool) -> std::io::Result<()> {
    if let Some(dir) = socket.parent() {
        std::fs::create_dir_all(dir)?;
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))?;
    }
    // A socket left by a host that is gone; a live one answers.
    if UnixStream::connect(socket).is_ok() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::AddrInUse,
            "a terminal host is running already",
        ));
    }
    let _ = std::fs::remove_file(socket);
    let listener = UnixListener::bind(socket)?;
    std::fs::set_permissions(socket, std::fs::Permissions::from_mode(0o600))?;
    info!(socket = %socket.display(), "Terminal host listening");

    let registry = ShellRegistry::new(config);
    let connected = Arc::new(AtomicUsize::new(0));
    if end_when_idle {
        let (registry, connected) = (registry.clone(), connected.clone());
        let socket = socket.to_path_buf();
        std::thread::Builder::new()
            .name("aidaemon-term-host-idle".into())
            .spawn(move || {
                loop {
                    std::thread::sleep(IDLE_CHECK);
                    if connected.load(Ordering::SeqCst) == 0 && registry.list().is_empty() {
                        info!("Terminal host: no shell and no daemon, ending");
                        let _ = std::fs::remove_file(&socket);
                        std::process::exit(0);
                    }
                }
            })?;
    }
    // One daemon at a time: a new one (after a restart) replaces the last.
    let mut current: Option<UnixStream> = None;
    for stream in listener.incoming() {
        let stream = match stream {
            Ok(stream) => stream,
            Err(error) => {
                warn!(%error, "Terminal host: accepting a daemon failed");
                continue;
            }
        };
        if let Some(old) = current.take() {
            let _ = old.shutdown(std::net::Shutdown::Both);
        }
        current = stream.try_clone().ok();
        let (registry, connected) = (registry.clone(), connected.clone());
        connected.fetch_add(1, Ordering::SeqCst);
        std::thread::Builder::new()
            .name("aidaemon-term-host-daemon".into())
            .spawn(move || {
                if let Err(error) = serve_daemon(&registry, stream) {
                    debug!(%error, "Terminal host: a daemon went");
                }
                connected.fetch_sub(1, Ordering::SeqCst);
            })?;
    }
    Ok(())
}

/// One daemon: every shell as it is, then their output and changes, while
/// it sends what to do.
fn serve_daemon(registry: &ShellRegistry, stream: UnixStream) -> std::io::Result<()> {
    let reader = BufReader::new(stream.try_clone()?);
    let out = Arc::new(Mutex::new(stream));
    send_line(&out, &FromHost::Hello { protocol: PROTOCOL })?;
    // Changes from now on, then each shell: none is missed, one may come
    // twice (harmless: the daemon applies an info as it is).
    let mut changes = registry.subscribe();
    for info in registry.list() {
        forward(registry, &out, info)?;
    }
    {
        let out = out.clone();
        std::thread::Builder::new()
            .name("aidaemon-term-host-changes".into())
            .spawn(move || {
                loop {
                    let message = match changes.blocking_recv() {
                        Ok(ShellChange::Updated(info)) => FromHost::Info { info },
                        Ok(ShellChange::Closed { id, .. }) => FromHost::Gone { id },
                        Err(broadcast::error::RecvError::Lagged(_)) => continue,
                        Err(broadcast::error::RecvError::Closed) => return,
                    };
                    if send_line(&out, &message).is_err() {
                        return;
                    }
                }
            })?;
    }
    for line in reader.lines() {
        let line = line?;
        let Ok(message) = serde_json::from_str::<ToHost>(&line) else {
            warn!("Terminal host: a message it does not read");
            continue;
        };
        match message {
            ToHost::Open {
                req,
                session_id,
                shell,
                launch,
                folder,
                cols,
                rows,
                bridge,
            } => {
                let opened = if session_id.is_empty() {
                    let spec = TerminalSpec {
                        folder,
                        shell,
                        launch,
                        cols,
                        rows,
                    };
                    if bridge {
                        registry.open_bridge_terminal(spec)
                    } else {
                        registry.open_terminal(spec)
                    }
                } else {
                    registry.open(&session_id, &folder, cols, rows)
                };
                let answer = match opened {
                    Ok(info) => {
                        let id = info.id.clone();
                        forward(registry, &out, info)?;
                        FromHost::Opened { req, id }
                    }
                    Err(error) => FromHost::Failed { req, error },
                };
                send_line(&out, &answer)?;
            }
            ToHost::Write { id, data } => {
                if let Err(error) = registry.write(&id, &data) {
                    debug!(%error, "Terminal host: typing into a shell failed");
                }
            }
            ToHost::Resize { id, cols, rows } => {
                let _ = registry.resize(&id, cols, rows);
            }
            ToHost::Close { id } => {
                let _ = registry.close(&id);
            }
        }
    }
    Ok(())
}

/// Send shell `info` as it is now, then its output as it comes, until it
/// goes or the daemon does. A daemon that falls behind gets it as it is
/// again.
fn forward(
    registry: &ShellRegistry,
    out: &Arc<Mutex<UnixStream>>,
    info: ShellInfo,
) -> std::io::Result<()> {
    let Ok(attached) = registry.attach(&info.id) else {
        return Ok(());
    };
    let id = info.id.clone();
    send_line(
        out,
        &FromHost::Shell {
            info,
            snapshot: attached.backlog,
        },
    )?;
    let (registry, out) = (registry.clone(), out.clone());
    let mut output = attached.output;
    std::thread::Builder::new()
        .name("aidaemon-term-host-output".into())
        .spawn(move || {
            loop {
                match output.blocking_recv() {
                    Ok(data) => {
                        let message = FromHost::Out {
                            id: id.clone(),
                            data: data.to_string(),
                        };
                        if send_line(&out, &message).is_err() {
                            return;
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => {
                        let Some(info) = registry.get(&id) else {
                            return;
                        };
                        let _ = forward(&registry, &out, info);
                        return;
                    }
                    Err(broadcast::error::RecvError::Closed) => return,
                }
            }
        })?;
    Ok(())
}

// ----- The daemon's side --------------------------------------------------

/// How a daemon starts a host: its program and arguments (the daemon's own
/// executable in its host mode).
#[derive(Debug, Clone)]
pub struct HostStart {
    pub program: PathBuf,
    pub args: Vec<String>,
    /// Where the host writes its log.
    pub log: Option<PathBuf>,
}

/// A daemon registry's host: where it listens, how to start it, and the
/// connection once there is one.
pub(crate) struct Hosting {
    socket: PathBuf,
    start: Option<HostStart>,
    link: Mutex<Option<Arc<Link>>>,
}

impl Hosting {
    pub(crate) fn new(socket: PathBuf, start: Option<HostStart>) -> Self {
        Self {
            socket,
            start,
            link: Mutex::new(None),
        }
    }

    /// The connection, made if there is a host to connect to; `start`: and
    /// a host started when there is none.
    fn link(&self, inner: &Arc<Inner>, start: bool) -> Result<Arc<Link>, ShellError> {
        let mut held = lock(&self.link);
        if let Some(link) = held.as_ref().filter(|l| l.alive.load(Ordering::SeqCst)) {
            return Ok(link.clone());
        }
        let link = match Link::connect(&self.socket, inner) {
            Ok(link) => link,
            Err(error) if !start => {
                return Err(ShellError::Failed(format!(
                    "No terminal host to connect to: {error}"
                )));
            }
            Err(_) => {
                self.start_host()?;
                let until = std::time::Instant::now() + START_WAIT;
                loop {
                    match Link::connect(&self.socket, inner) {
                        Ok(link) => break link,
                        Err(_) if std::time::Instant::now() < until => {
                            std::thread::sleep(Duration::from_millis(50));
                        }
                        Err(error) => {
                            return Err(ShellError::Failed(format!(
                                "The terminal host did not start: {error}"
                            )));
                        }
                    }
                }
            }
        };
        *held = Some(link.clone());
        Ok(link)
    }

    /// Start a host in a session of its own, so the daemon's end (and
    /// whatever ends the daemon's process group) leaves it running.
    fn start_host(&self) -> Result<(), ShellError> {
        use std::os::unix::process::CommandExt;
        let Some(start) = &self.start else {
            return Err(ShellError::Failed("No terminal host is running".into()));
        };
        let failed = |e: std::io::Error| {
            warn!(error = %e, "Starting the terminal host failed");
            ShellError::Failed(format!("Could not start the terminal host: {e}"))
        };
        let mut command = std::process::Command::new(&start.program);
        command
            .args(&start.args)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null());
        match start.log.as_ref().and_then(|log| {
            use std::os::unix::fs::OpenOptionsExt;
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .mode(0o600)
                .open(log)
                .ok()
        }) {
            Some(log) => command.stderr(log),
            None => command.stderr(std::process::Stdio::null()),
        };
        // SAFETY: `setsid` is async-signal-safe; it only detaches the child
        // from the daemon's session and process group.
        unsafe {
            command.pre_exec(|| {
                if libc::setsid() == -1 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
        let mut child = command.spawn().map_err(failed)?;
        info!(pid = child.id(), "Terminal host started");
        // Reaped if it ends while the daemon runs.
        let _ = std::thread::Builder::new()
            .name("aidaemon-term-host-wait".into())
            .spawn(move || {
                let _ = child.wait();
            });
        Ok(())
    }

    /// Open a shell in the host (started if none runs): its info once the
    /// mirror has it.
    pub(crate) fn open(
        &self,
        inner: &Arc<Inner>,
        open: HostedOpen<'_>,
    ) -> Result<ShellInfo, ShellError> {
        let link = self.link(inner, true)?;
        let req = link.next.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = std::sync::mpsc::channel();
        lock(&link.pending).insert(req, tx);
        let sent = link.send(&ToHost::Open {
            req,
            session_id: open.session_id.to_string(),
            shell: open.shell.map(str::to_owned),
            launch: open.launch,
            folder: open.folder.to_path_buf(),
            cols: open.cols,
            rows: open.rows,
            bridge: open.bridge,
        });
        if let Err(error) = sent {
            lock(&link.pending).remove(&req);
            return Err(error);
        }
        let id = match rx.recv_timeout(OPEN_WAIT) {
            Ok(answer) => answer?,
            Err(_) => {
                lock(&link.pending).remove(&req);
                return Err(ShellError::Failed(
                    "The terminal host did not answer".into(),
                ));
            }
        };
        lock(&inner.shells)
            .get(&id)
            .map(|shell| lock(&shell.info).clone())
            .ok_or(ShellError::NotFound)
    }

    /// Pick up the shells of a host that runs (after a restart), if one
    /// does; none is started.
    pub(crate) fn adopt(&self, inner: &Arc<Inner>) {
        match self.link(inner, false) {
            Ok(_) => info!("Terminal host: connected, its shells picked up"),
            Err(error) => debug!(%error, "Terminal host: none running yet"),
        }
    }
}

/// A shell for the host to open.
pub(crate) struct HostedOpen<'a> {
    /// Its conversation; empty for a terminal of its own.
    pub session_id: &'a str,
    /// The shell program; `None`: the owner's login shell.
    pub shell: Option<&'a str>,
    pub launch: Option<Launch>,
    pub folder: &'a Path,
    pub cols: u16,
    pub rows: u16,
    /// The terminal bridge's: within `max_shells`, whatever `enabled`.
    pub bridge: bool,
}

/// A daemon's connection to the host.
pub(crate) struct Link {
    out: Mutex<UnixStream>,
    pending: Mutex<HashMap<u64, std::sync::mpsc::Sender<Result<ShellId, ShellError>>>>,
    next: AtomicU64,
    alive: AtomicBool,
}

impl Link {
    fn connect(socket: &Path, inner: &Arc<Inner>) -> std::io::Result<Arc<Self>> {
        let stream = UnixStream::connect(socket)?;
        let mut reader = BufReader::new(stream.try_clone()?);
        let mut first = String::new();
        stream.set_read_timeout(Some(START_WAIT))?;
        reader.read_line(&mut first)?;
        stream.set_read_timeout(None)?;
        match serde_json::from_str::<FromHost>(&first) {
            Ok(FromHost::Hello { protocol }) if protocol == PROTOCOL => {}
            _ => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "the terminal host speaks another protocol",
                ));
            }
        }
        let link = Arc::new(Self {
            out: Mutex::new(stream),
            pending: Mutex::new(HashMap::new()),
            next: AtomicU64::new(1),
            alive: AtomicBool::new(true),
        });
        let (weak_link, weak_inner) = (Arc::downgrade(&link), Arc::downgrade(inner));
        std::thread::Builder::new()
            .name("aidaemon-term-host-link".into())
            .spawn(move || read_host(reader, weak_link, weak_inner))?;
        Ok(link)
    }

    pub(crate) fn send_to_host(&self, message: &ToHostMessage) -> Result<(), ShellError> {
        self.send(&message.0)
    }

    fn send(&self, message: &ToHost) -> Result<(), ShellError> {
        if !self.alive.load(Ordering::SeqCst) {
            return Err(ShellError::Failed("The terminal host is gone".into()));
        }
        send_line(&self.out, message)
            .map_err(|e| ShellError::Failed(format!("Could not reach the terminal host: {e}")))
    }
}

impl Drop for Link {
    fn drop(&mut self) {
        // Its reader holds a clone of the socket: shut both down so the host
        // sees the daemon go.
        let _ = lock(&self.out).shutdown(std::net::Shutdown::Both);
    }
}

/// A message for the host about one shell: what [`Pty::Hosted`] sends.
pub(crate) struct ToHostMessage(ToHost);

impl ToHostMessage {
    pub(crate) fn write(id: &ShellId, data: &str) -> Self {
        Self(ToHost::Write {
            id: id.clone(),
            data: data.to_string(),
        })
    }

    pub(crate) fn resize(id: &ShellId, cols: u16, rows: u16) -> Self {
        Self(ToHost::Resize {
            id: id.clone(),
            cols,
            rows,
        })
    }

    pub(crate) fn close(id: &ShellId) -> Self {
        Self(ToHost::Close { id: id.clone() })
    }
}

/// What the host sends, into the daemon's mirror, until the connection goes.
fn read_host(reader: BufReader<UnixStream>, link: Weak<Link>, inner: Weak<Inner>) {
    for line in reader.lines() {
        let Ok(line) = line else { break };
        let (Some(link), Some(inner)) = (link.upgrade(), inner.upgrade()) else {
            return;
        };
        let Ok(message) = serde_json::from_str::<FromHost>(&line) else {
            warn!("A message from the terminal host the daemon does not read");
            continue;
        };
        match message {
            FromHost::Hello { .. } => {}
            FromHost::Shell { info, snapshot } => mirror_shell(&inner, &link, info, &snapshot),
            FromHost::Opened { req, id } => {
                if let Some(tx) = lock(&link.pending).remove(&req) {
                    let _ = tx.send(Ok(id));
                }
            }
            FromHost::Failed { req, error } => {
                if let Some(tx) = lock(&link.pending).remove(&req) {
                    let _ = tx.send(Err(error));
                }
            }
            FromHost::Out { id, data } => {
                let Some(shell) = lock(&inner.shells).get(&id).cloned() else {
                    continue;
                };
                shell.wrote(&data, &inner.changes);
            }
            FromHost::Info { info } => {
                let Some(shell) = lock(&inner.shells).get(&info.id).cloned() else {
                    continue;
                };
                let mut mine = lock(&shell.info);
                let changed = (mine.exit_code, &mine.title, mine.cols, mine.rows)
                    != (info.exit_code, &info.title, info.cols, info.rows);
                mine.exit_code = info.exit_code;
                mine.title = info.title.clone();
                mine.cols = info.cols;
                mine.rows = info.rows;
                if changed {
                    let _ = inner.changes.send(ShellChange::Updated(mine.clone()));
                }
            }
            FromHost::Gone { id } => {
                if let Some(shell) = lock(&inner.shells).remove(&id) {
                    let session_id = lock(&shell.info).session_id.clone();
                    let _ = inner.changes.send(ShellChange::Closed { id, session_id });
                }
            }
        }
    }
    // The host is gone (it crashed, or was stopped): its shells with it.
    let Some(link) = link.upgrade() else { return };
    link.alive.store(false, Ordering::SeqCst);
    for (_, tx) in lock(&link.pending).drain() {
        let _ = tx.send(Err(ShellError::Failed("The terminal host is gone".into())));
    }
    let Some(inner) = inner.upgrade() else { return };
    let shells: Vec<Arc<Shell>> = lock(&inner.shells).values().cloned().collect();
    for shell in shells {
        let ended = {
            let mut info = lock(&shell.info);
            if !shell.is_hosted() || !info.running() {
                continue;
            }
            info.exit_code = Some(1);
            info.clone()
        };
        warn!(shell = %ended.id, "Terminal host gone: its shell ended");
        let _ = inner.changes.send(ShellChange::Updated(ended));
    }
}

/// A shell the host has, as the daemon's mirror holds it: new, or brought
/// back to what the host shows (the daemon fell behind).
fn mirror_shell(inner: &Arc<Inner>, link: &Arc<Link>, info: ShellInfo, snapshot: &str) {
    let existing = lock(&inner.shells).get(&info.id).cloned();
    if let Some(shell) = existing {
        // A fresh start for whoever is attached: reset, then as it is.
        let mut output = lock(&shell.output);
        output
            .parser
            .set_size(nonzero(info.rows), nonzero(info.cols));
        output.write(&format!("\x1bc{snapshot}"));
        *lock(&shell.info) = info;
        return;
    }
    let (tx, _) = broadcast::channel(1024);
    let mut parser = vt100::Parser::new_with_callbacks(
        nonzero(info.rows),
        nonzero(info.cols),
        inner.config.scrollback_lines,
        TitleWatch::default(),
    );
    parser.process(snapshot.as_bytes());
    let shell = Arc::new(Shell {
        info: Mutex::new(info.clone()),
        output: Mutex::new(Output { parser, tx }),
        pty: Pty::Hosted(link.clone()),
    });
    lock(&inner.shells).insert(info.id.clone(), shell);
    let _ = inner.changes.send(ShellChange::Updated(info));
}

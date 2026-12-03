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

use std::collections::HashSet;
use std::io::{BufRead, BufReader};
use std::os::fd::AsRawFd;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::sync::Weak;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, SyncSender};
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
    Hello {
        protocol: u32,
        capabilities: Vec<String>,
        #[serde(default)]
        owner: Option<String>,
        #[serde(default)]
        resume: bool,
    },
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
        #[serde(default)]
        capabilities: Vec<String>,
    },
    /// A shell, and what it shows now: on connecting, on opening, and
    /// again when the daemon fell behind its output.
    Shell {
        info: ShellInfo,
        snapshot: String,
    },
    Synced {
        ids: Vec<ShellId>,
    },
    Replaced,
    Resized {
        id: ShellId,
        cols: u16,
        rows: u16,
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

const CAPABILITIES: &[&str] = &["admission", "sync", "replace", "resize", "resume"];
const MAX_LINE: usize = 4 * 1024 * 1024;
const ADMISSION_WAIT: Duration = Duration::from_secs(2);

fn capabilities() -> Vec<String> {
    CAPABILITIES.iter().map(|s| (*s).to_owned()).collect()
}

/// Other protocol sockets are left untouched: their shells may still be live.
pub fn stranded_sockets(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            // Machine-format socket filename, not prose.
            path.file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|name| {
                    name.starts_with("term-host-")
                        && name.ends_with(".sock")
                        && path != &socket_in(dir)
                })
        })
        .collect()
}

fn singleton(socket: &Path) -> std::io::Result<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .mode(0o600)
        .open(socket.with_extension("lock"))?;
    // SAFETY: the descriptor remains open for the host's entire lifetime.
    if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::AddrInUse,
            "a terminal host holds the lock",
        ));
    }
    Ok(file)
}

fn read_message<T: serde::de::DeserializeOwned>(
    reader: &mut BufReader<UnixStream>,
) -> std::io::Result<Option<T>> {
    read_message_until(reader, None)
}

fn read_message_until<T: serde::de::DeserializeOwned>(
    reader: &mut BufReader<UnixStream>,
    deadline: Option<std::time::Instant>,
) -> std::io::Result<Option<T>> {
    let mut line = Vec::new();
    loop {
        if let Some(deadline) = deadline {
            let remaining = deadline
                .checked_duration_since(std::time::Instant::now())
                .filter(|d| !d.is_zero())
                .ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::TimedOut,
                        "terminal host admission deadline",
                    )
                })?;
            reader.get_ref().set_read_timeout(Some(remaining))?;
        }
        let available = reader.fill_buf()?;
        if available.is_empty() {
            if line.is_empty() {
                return Ok(None);
            }
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "incomplete terminal host message",
            ));
        }
        let take = available
            .iter()
            .position(|b| *b == b'\n')
            .map_or(available.len(), |n| n + 1);
        if line.len() + take > MAX_LINE {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "terminal host message exceeds limit",
            ));
        }
        line.extend_from_slice(&available[..take]);
        reader.consume(take);
        if line.last() == Some(&b'\n') {
            return serde_json::from_slice(&line)
                .map(Some)
                .map_err(std::io::Error::other);
        }
    }
}

struct Connection {
    socket: UnixStream,
    cancelled: AtomicBool,
    control: SyncSender<Control>,
    extensions: bool,
    owner: Option<String>,
    replaced: AtomicBool,
}
impl Connection {
    fn stop(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        let _ = self.socket.shutdown(std::net::Shutdown::Both);
    }
}
struct StopConnection(Arc<Connection>);
impl Drop for StopConnection {
    fn drop(&mut self) {
        self.0.stop();
    }
}
enum Control {
    Opened { req: u64, info: ShellInfo },
    Failed { req: u64, error: ShellError },
}

fn host_is_idle(
    registry: &ShellRegistry,
    current: &Mutex<Option<Arc<Connection>>>,
    admitting: &AtomicUsize,
) -> bool {
    let held = lock(current);
    admitting.load(Ordering::SeqCst) == 0
        && held
            .as_ref()
            .is_none_or(|c| c.cancelled.load(Ordering::SeqCst))
        && !registry.list().iter().any(ShellInfo::running)
}

/// Hold the singleton lock before touching the socket; validate candidates off
/// the accept loop, and replace the owner only after successful admission.
pub(crate) fn run(socket: &Path, config: ShellsConfig, end_when_idle: bool) -> std::io::Result<()> {
    run_with_registry(socket, ShellRegistry::new(config), end_when_idle)
}

pub(crate) fn run_with_registry(
    socket: &Path,
    registry: ShellRegistry,
    end_when_idle: bool,
) -> std::io::Result<()> {
    if let Some(dir) = socket.parent() {
        std::fs::create_dir_all(dir)?;
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))?;
    }
    let _singleton = singleton(socket)?;
    // Legacy hosts do not hold the lock. Preserve their socket if it answers;
    // only the legacy rollout needs this connection probe.
    if UnixStream::connect(socket).is_ok() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::AddrInUse,
            "a terminal host is running already",
        ));
    }
    let _ = std::fs::remove_file(socket);
    let listener = UnixListener::bind(socket)?;
    std::fs::set_permissions(socket, std::fs::Permissions::from_mode(0o600))?;
    let current: Arc<Mutex<Option<Arc<Connection>>>> = Arc::new(Mutex::new(None));
    let admitting = Arc::new(AtomicUsize::new(0));
    if end_when_idle {
        let (registry, current, admitting) = (registry.clone(), current.clone(), admitting.clone());
        let socket = socket.to_path_buf();
        std::thread::Builder::new()
            .name("aidaemon-term-host-idle".into())
            .spawn(move || {
                loop {
                    std::thread::sleep(IDLE_CHECK);
                    if host_is_idle(&registry, &current, &admitting) {
                        let _ = std::fs::remove_file(&socket);
                        std::process::exit(0);
                    }
                }
            })?;
    }
    for stream in listener.incoming() {
        let stream = stream?;
        // Bound candidate threads as well as their input and lifetime.
        if admitting.fetch_add(1, Ordering::SeqCst) >= 16 {
            admitting.fetch_sub(1, Ordering::SeqCst);
            continue;
        }
        let (registry, current, admitting) = (registry.clone(), current.clone(), admitting.clone());
        std::thread::Builder::new()
            .name("aidaemon-term-host-daemon".into())
            .spawn(move || {
                let result = admit(&registry, stream, &current, &admitting);
                if let Err(error) = result {
                    debug!(%error, "Terminal host: daemon disconnected");
                }
            })?;
    }
    Ok(())
}

fn admit(
    registry: &ShellRegistry,
    stream: UnixStream,
    current: &Mutex<Option<Arc<Connection>>>,
    admitting: &AtomicUsize,
) -> std::io::Result<()> {
    struct Admission<'a>(&'a AtomicUsize);
    impl Drop for Admission<'_> {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::SeqCst);
        }
    }
    let admission = Admission(admitting);
    stream.set_read_timeout(Some(ADMISSION_WAIT))?;
    stream.set_write_timeout(Some(ADMISSION_WAIT))?;
    let mut reader = BufReader::new(stream.try_clone()?);
    send_line(
        &Mutex::new(stream.try_clone()?),
        &FromHost::Hello {
            protocol: PROTOCOL,
            capabilities: capabilities(),
        },
    )?;
    let first = read_message_until::<ToHost>(
        &mut reader,
        Some(std::time::Instant::now() + ADMISSION_WAIT),
    )?;
    let extensions = matches!(&first, Some(ToHost::Hello { protocol, capabilities, .. }) if *protocol == PROTOCOL && CAPABILITIES.iter().all(|cap| capabilities.iter().any(|s| s == cap)));
    if matches!(&first, None | Some(ToHost::Hello { .. })) && !extensions {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "invalid terminal host admission",
        ));
    }
    // Legacy clients can still enter by sending their first real request.
    // Passive probes and incomplete handshakes never replace the owner.
    stream.set_read_timeout(None)?;
    let (owner, resume) = match &first {
        Some(ToHost::Hello { owner, resume, .. }) => (owner.clone(), *resume),
        _ => (None, false),
    };
    let (tx, rx) = mpsc::sync_channel(128);
    let connection = Arc::new(Connection {
        socket: stream.try_clone()?,
        cancelled: AtomicBool::new(false),
        control: tx,
        extensions,
        owner: owner.clone(),
        replaced: AtomicBool::new(false),
    });
    {
        let mut held = lock(current);
        if resume
            && held
                .as_ref()
                .is_some_and(|old| old.owner != owner && !old.cancelled.load(Ordering::SeqCst))
        {
            send_line(&Mutex::new(stream.try_clone()?), &FromHost::Replaced)?;
            return Ok(());
        }
        if let Some(old) = held.replace(connection.clone()) {
            if old.extensions {
                old.replaced.store(true, Ordering::SeqCst);
                // Wake its request reader; its writer sends the replacement notice.
                let _ = old.socket.shutdown(std::net::Shutdown::Read);
            } else {
                old.stop();
            }
        }
    }
    drop(admission);
    let (writer_registry, writer_connection) = (registry.clone(), connection.clone());
    std::thread::Builder::new()
        .name("aidaemon-term-host-writer".into())
        .spawn(move || {
            let _guard = StopConnection(writer_connection.clone());
            if let Err(error) = host_writer(&writer_registry, &writer_connection, stream, rx) {
                debug!(%error, "Terminal host writer ended");
            }
        })?;
    let mut next = if extensions { None } else { first };
    loop {
        let message = match next.take() {
            Some(message) => message,
            None => match read_message(&mut reader) {
                Ok(Some(message)) => message,
                _ => break,
            },
        };
        {
            let held = lock(current);
            if !held.as_ref().is_some_and(|c| Arc::ptr_eq(c, &connection)) {
                break;
            }
        }
        if connection.cancelled.load(Ordering::SeqCst) {
            break;
        }
        match message {
            ToHost::Hello { .. } => break,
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
                    Ok(info) => Control::Opened { req, info },
                    Err(error) => Control::Failed { req, error },
                };
                // Never let a saturated connection hold admission or commands forever.
                if connection.control.try_send(answer).is_err() {
                    connection.stop();
                    break;
                }
            }
            ToHost::Write { id, data } => {
                let _ = registry.write(&id, &data);
            }
            ToHost::Resize { id, cols, rows } => {
                let _ = registry.resize(&id, cols, rows);
            }
            ToHost::Close { id } => {
                let _ = registry.close(&id);
            }
        }
    }
    // A replacement owns shutdown so its notice is not truncated.
    if lock(current)
        .as_ref()
        .is_some_and(|c| Arc::ptr_eq(c, &connection))
    {
        connection.stop();
    }
    Ok(())
}

struct Forwarded {
    id: ShellId,
    output: broadcast::Receiver<ShellOutput>,
}
fn snapshot(
    registry: &ShellRegistry,
    out: &Mutex<UnixStream>,
    info: ShellInfo,
) -> std::io::Result<Option<Forwarded>> {
    let Some(shell) = lock(&registry.inner.shells).get(&info.id).cloned() else {
        return Ok(None);
    };
    let (info, snapshot, receiver) = {
        let mut output = lock(&shell.output);
        (
            lock(&shell.info).clone(),
            output.snapshot(),
            output.tx.subscribe(),
        )
    };
    let id = info.id.clone();
    send_line(out, &FromHost::Shell { info, snapshot })?;
    Ok(Some(Forwarded {
        id,
        output: receiver,
    }))
}
fn inventory(
    registry: &ShellRegistry,
    out: &Mutex<UnixStream>,
    extensions: bool,
) -> std::io::Result<Vec<Forwarded>> {
    let mut forwards = Vec::new();
    for info in registry.list() {
        if let Some(forward) = snapshot(registry, out, info)? {
            forwards.push(forward);
        }
    }
    if extensions {
        send_line(
            out,
            &FromHost::Synced {
                ids: forwards.iter().map(|f| f.id.clone()).collect(),
            },
        )?;
    }
    Ok(forwards)
}

/// One writer owns the socket. Control has bounded priority, and each shell
/// gets a bounded turn. No output queues or per-shell forwarding threads can
/// accumulate behind a slow daemon; broadcast lag becomes a fresh snapshot.
fn host_writer(
    registry: &ShellRegistry,
    connection: &Connection,
    stream: UnixStream,
    control: mpsc::Receiver<Control>,
) -> std::io::Result<()> {
    let out = Mutex::new(stream);
    let mut changes = registry.subscribe();
    let mut forwards = inventory(registry, &out, connection.extensions)?;
    while !connection.cancelled.load(Ordering::SeqCst) {
        if connection.replaced.load(Ordering::SeqCst) {
            send_line(&out, &FromHost::Replaced)?;
            return Ok(());
        }
        let mut did_work = false;
        for _ in 0..16 {
            match control.try_recv() {
                Ok(Control::Failed { req, error }) => {
                    did_work = true;
                    send_line(&out, &FromHost::Failed { req, error })?;
                }
                Ok(Control::Opened { req, info }) => {
                    did_work = true;
                    let id = info.id.clone();
                    forwards.retain(|f| f.id != id);
                    if let Some(forward) = snapshot(registry, &out, info)? {
                        forwards.push(forward);
                    }
                    send_line(&out, &FromHost::Opened { req, id })?;
                }
                Err(_) => break,
            }
        }
        for _ in 0..16 {
            match changes.try_recv() {
                Ok(ShellChange::Updated(info)) => {
                    did_work = true;
                    send_line(&out, &FromHost::Info { info })?;
                }
                Ok(ShellChange::Closed { id, .. }) => {
                    did_work = true;
                    forwards.retain(|f| f.id != id);
                    send_line(&out, &FromHost::Gone { id })?;
                }
                Err(broadcast::error::TryRecvError::Lagged(_)) => {
                    did_work = true;
                    changes = registry.subscribe();
                    forwards = inventory(registry, &out, connection.extensions)?;
                    break;
                }
                Err(_) => break,
            }
        }
        const MAX_OUT_BATCH: usize = 64 * 1024;
        for forward in &mut forwards {
            let id = forward.id.clone();
            let mut batch = String::new();
            let flush_batch = |batch: &mut String| -> std::io::Result<()> {
                if !batch.is_empty() {
                    let data = std::mem::take(batch);
                    send_line(
                        &out,
                        &FromHost::Out {
                            id: id.clone(),
                            data,
                        },
                    )?;
                }
                Ok(())
            };
            for _ in 0..16 {
                match forward.output.try_recv() {
                    Ok(ShellOutput::Data(data)) => {
                        did_work = true;
                        batch.push_str(&data);
                        if batch.len() >= MAX_OUT_BATCH {
                            break;
                        }
                    }
                    Ok(ShellOutput::Resized { cols, rows }) if connection.extensions => {
                        did_work = true;
                        flush_batch(&mut batch)?;
                        send_line(
                            &out,
                            &FromHost::Resized {
                                id: forward.id.clone(),
                                cols,
                                rows,
                            },
                        )?;
                    }
                    Ok(ShellOutput::Resized { .. } | ShellOutput::Resync)
                    | Err(broadcast::error::TryRecvError::Lagged(_)) => {
                        did_work = true;
                        batch.clear();
                        if let Some(info) = registry.get(&forward.id)
                            && let Some(fresh) = snapshot(registry, &out, info)?
                        {
                            *forward = fresh;
                        }
                        break;
                    }
                    Err(_) => break,
                }
            }
            flush_batch(&mut batch)?;
        }
        if !did_work {
            std::thread::sleep(Duration::from_millis(5));
        }
    }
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
    epoch: Mutex<u64>,
    replaced: AtomicBool,
    owner: String,
    connected: AtomicBool,
    #[cfg(test)]
    reconnect_wait: Mutex<Duration>,
}

impl Hosting {
    pub(crate) fn new(socket: PathBuf, start: Option<HostStart>) -> Self {
        if let Some(dir) = socket.parent() {
            for stranded in stranded_sockets(dir) {
                warn!(socket = %stranded.display(), "Terminal host from another protocol remains available to a compatible daemon");
            }
        }
        Self {
            socket,
            start,
            link: Mutex::new(None),
            epoch: Mutex::new(0),
            replaced: AtomicBool::new(false),
            owner: uuid::Uuid::new_v4().to_string(),
            connected: AtomicBool::new(false),
            #[cfg(test)]
            reconnect_wait: Mutex::new(START_WAIT),
        }
    }

    fn reconnect_timeout(&self) -> Duration {
        #[cfg(test)]
        {
            *lock(&self.reconnect_wait)
        }
        #[cfg(not(test))]
        {
            START_WAIT
        }
    }

    #[cfg(test)]
    pub(crate) fn set_reconnect_timeout(&self, wait: Duration) {
        *lock(&self.reconnect_wait) = wait;
    }

    #[cfg(test)]
    pub(crate) fn force_disconnect(&self) {
        if let Some(link) = lock(&self.link).clone() {
            link.disconnect();
        }
    }

    /// The connection, made if there is a host to connect to; `start`: and
    /// a host started when there is none.
    pub(crate) fn link(&self, inner: &Arc<Inner>, start: bool) -> Result<Arc<Link>, ShellError> {
        if self.replaced.load(Ordering::SeqCst) {
            return Err(ShellError::Failed(
                "Another daemon owns the terminal host".into(),
            ));
        }
        let mut held = lock(&self.link);
        if let Some(link) = held.as_ref().filter(|l| l.alive.load(Ordering::SeqCst)) {
            return Ok(link.clone());
        }
        let link = match Link::connect(&self.socket, inner, self) {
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
                    match Link::connect(&self.socket, inner, self) {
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
    inner: Weak<Inner>,
    epoch: u64,
    extensions: bool,
}

impl Link {
    fn connect(socket: &Path, inner: &Arc<Inner>, hosting: &Hosting) -> std::io::Result<Arc<Self>> {
        let stream = UnixStream::connect(socket)?;
        stream.set_read_timeout(Some(START_WAIT))?;
        stream.set_write_timeout(Some(ADMISSION_WAIT))?;
        let mut reader = BufReader::new(stream.try_clone()?);
        let deadline = Some(std::time::Instant::now() + START_WAIT);
        let extensions = match read_message_until::<FromHost>(&mut reader, deadline)? {
            Some(FromHost::Hello {
                protocol,
                capabilities,
            }) if protocol == PROTOCOL => CAPABILITIES
                .iter()
                .all(|cap| capabilities.iter().any(|s| s == cap)),
            _ => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "the terminal host speaks another protocol",
                ));
            }
        };
        let out = Mutex::new(stream);
        if extensions {
            send_line(
                &out,
                &ToHost::Hello {
                    protocol: PROTOCOL,
                    capabilities: capabilities(),
                    owner: Some(hosting.owner.clone()),
                    resume: hosting.connected.load(Ordering::SeqCst),
                },
            )?;
        }
        // Stage the complete initial inventory before publishing an epoch.
        // Failed/partial handshakes cannot mutate the current mirror.
        let mut inventory = Vec::new();
        let mut present = None;
        if extensions {
            loop {
                match read_message_until::<FromHost>(&mut reader, deadline)? {
                    Some(FromHost::Shell { info, snapshot }) => inventory.push((info, snapshot)),
                    Some(FromHost::Replaced) => {
                        hosting.replaced.store(true, Ordering::SeqCst);
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::PermissionDenied,
                            "another daemon owns the terminal host",
                        ));
                    }
                    Some(FromHost::Synced { ids }) => {
                        present = Some(ids);
                        break;
                    }
                    _ => {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            "terminal host did not complete synchronization",
                        ));
                    }
                }
            }
        }
        lock(&out).set_read_timeout(None)?;
        let mut epoch = lock(&hosting.epoch);
        *epoch = epoch.wrapping_add(1);
        let link = Arc::new(Self {
            out,
            pending: Mutex::new(HashMap::new()),
            next: AtomicU64::new(1),
            alive: AtomicBool::new(true),
            inner: Arc::downgrade(inner),
            epoch: *epoch,
            extensions,
        });
        for (info, snapshot) in inventory {
            mirror_shell(inner, &link, info, &snapshot);
        }
        if let Some(ids) = present {
            reconcile(inner, ids);
        }
        hosting.connected.store(true, Ordering::SeqCst);
        drop(epoch);
        let (weak_link, weak_inner) = (Arc::downgrade(&link), Arc::downgrade(inner));
        std::thread::Builder::new()
            .name("aidaemon-term-host-link".into())
            .spawn(move || read_host(reader, weak_link, weak_inner))?;
        Ok(link)
    }

    pub(crate) fn send_to_host(&self, message: &ToHostMessage) -> Result<(), ShellError> {
        if self.alive.load(Ordering::SeqCst) {
            return self.send(&message.0);
        }
        let inner = self.inner.upgrade().ok_or(ShellError::NotFound)?;
        let hosting = inner.hosting.as_ref().ok_or(ShellError::NotFound)?;
        let link = hosting.link(&inner, false)?;
        let id = match &message.0 {
            ToHost::Write { id, .. } | ToHost::Resize { id, .. } | ToHost::Close { id } => id,
            _ => return Err(ShellError::NotFound),
        };
        if !lock(&inner.shells).contains_key(id) {
            return Err(ShellError::NotFound);
        }
        // Only retry calls that never reached send(). A failed write may have
        // been partially delivered and must never be replayed automatically.
        link.send(&message.0)
    }

    fn disconnect(&self) {
        self.alive.store(false, Ordering::SeqCst);
        let _ = lock(&self.out).shutdown(std::net::Shutdown::Both);
    }

    fn send(&self, message: &ToHost) -> Result<(), ShellError> {
        if !self.alive.load(Ordering::SeqCst) {
            return Err(ShellError::Failed(
                "The terminal host is disconnected".into(),
            ));
        }
        match send_line(&self.out, message) {
            Ok(()) => Ok(()),
            Err(error) => {
                self.disconnect();
                Err(ShellError::Failed(format!(
                    "Could not reach the terminal host: {error}"
                )))
            }
        }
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
fn read_host(mut reader: BufReader<UnixStream>, weak_link: Weak<Link>, weak_inner: Weak<Inner>) {
    let mut replaced = false;
    while let Ok(Some(message)) = read_message(&mut reader) {
        let (Some(link), Some(inner)) = (weak_link.upgrade(), weak_inner.upgrade()) else {
            return;
        };
        let Some(hosting) = inner.hosting.as_ref() else {
            return;
        };
        // Every mutation, including reconciliation, is atomic with epoch
        // publication. An old reader can never modify a newer mirror.
        let epoch = lock(&hosting.epoch);
        if *epoch != link.epoch {
            break;
        }
        match message {
            FromHost::Hello { .. } => {}
            FromHost::Replaced => {
                hosting.replaced.store(true, Ordering::SeqCst);
                replaced = true;
                break;
            }
            FromHost::Synced { ids } => reconcile(&inner, ids),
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
                if let Some(shell) = lock(&inner.shells).get(&id).cloned() {
                    shell.wrote(&data, &inner.changes);
                }
            }
            FromHost::Resized { id, cols, rows } => {
                if let Some(shell) = lock(&inner.shells).get(&id).cloned() {
                    let mut output = lock(&shell.output);
                    output.parser.set_size(nonzero(rows), nonzero(cols));
                    let mut info = lock(&shell.info);
                    info.cols = cols;
                    info.rows = rows;
                    let _ = output.tx.send(ShellOutput::Resized { cols, rows });
                    let _ = inner.changes.send(ShellChange::Updated(info.clone()));
                }
            }
            FromHost::Info { info } => {
                if let Some(shell) = lock(&inner.shells).get(&info.id).cloned() {
                    if !link.extensions {
                        let mut output = lock(&shell.output);
                        let mut mine = lock(&shell.info);
                        let resized = (mine.cols, mine.rows) != (info.cols, info.rows);
                        let changed = resized
                            || (mine.exit_code, &mine.title) != (info.exit_code, &info.title);
                        if resized {
                            output
                                .parser
                                .set_size(nonzero(info.rows), nonzero(info.cols));
                            mine.cols = info.cols;
                            mine.rows = info.rows;
                            let _ = output.tx.send(ShellOutput::Resized {
                                cols: info.cols,
                                rows: info.rows,
                            });
                        }
                        mine.exit_code = info.exit_code;
                        mine.title = info.title;
                        mine.last_output_ms = info.last_output_ms;
                        if changed {
                            let _ = inner.changes.send(ShellChange::Updated(mine.clone()));
                        }
                    } else {
                        let mut mine = lock(&shell.info);
                        // Size is carried in the ordered output stream; metadata
                        // must not resize the parser ahead of preceding output.
                        let changed =
                            (mine.exit_code, &mine.title) != (info.exit_code, &info.title);
                        mine.exit_code = info.exit_code;
                        mine.title = info.title;
                        mine.last_output_ms = info.last_output_ms;
                        if changed {
                            let _ = inner.changes.send(ShellChange::Updated(mine.clone()));
                        }
                    }
                }
            }
            FromHost::Gone { id } => forget_shell(&inner, &id),
        }
    }
    let Some(link) = weak_link.upgrade() else {
        return;
    };
    link.disconnect();
    for (_, tx) in lock(&link.pending).drain() {
        let _ = tx.send(Err(ShellError::Failed(
            "The terminal host is disconnected".into(),
        )));
    }
    // Transport EOF is not an exit receipt. Try reconnecting to the existing
    // host, never start a new host or reclaim an explicitly replaced owner.
    if replaced {
        return;
    }
    let epoch = link.epoch;
    drop(link);
    let wait = weak_inner
        .upgrade()
        .and_then(|inner| inner.hosting.as_ref().map(Hosting::reconnect_timeout))
        .unwrap_or(START_WAIT);
    let _ = std::thread::Builder::new()
        .name("aidaemon-term-host-reconnect".into())
        .spawn(move || {
            let until = std::time::Instant::now() + wait;
            loop {
                let Some(inner) = weak_inner.upgrade() else {
                    return;
                };
                let Some(hosting) = inner.hosting.as_ref() else {
                    return;
                };
                if *lock(&hosting.epoch) != epoch || hosting.replaced.load(Ordering::SeqCst) {
                    return;
                }
                if hosting.link(&inner, false).is_ok() {
                    return;
                }
                if std::time::Instant::now() >= until {
                    let held = lock(&hosting.epoch);
                    if *held != epoch {
                        return;
                    }
                    // Bounded recovery failed. Preserve the last screen, but stop
                    // presenting unreachable shells as running indefinitely.
                    for shell in lock(&inner.shells).values() {
                        if shell.is_hosted() {
                            let mut info = lock(&shell.info);
                            if info.running() {
                                info.exit_code = Some(1);
                                let _ = inner.changes.send(ShellChange::Updated(info.clone()));
                            }
                        }
                    }
                    return;
                }
                drop(inner);
                std::thread::sleep(Duration::from_millis(100));
            }
        });
}

fn reconcile(inner: &Inner, ids: Vec<ShellId>) {
    let ids: HashSet<_> = ids.into_iter().collect();
    let missing: Vec<_> = lock(&inner.shells)
        .iter()
        .filter(|(id, shell)| shell.is_hosted() && !ids.contains(*id))
        .map(|(id, _)| id.clone())
        .collect();
    for id in missing {
        forget_shell(inner, &id);
    }
}

fn forget_shell(inner: &Inner, id: &ShellId) {
    if let Some(shell) = lock(&inner.shells).remove(id) {
        let session_id = lock(&shell.info).session_id.clone();
        let _ = inner.changes.send(ShellChange::Closed {
            id: id.clone(),
            session_id,
        });
    }
}

/// Preserve existing subscriptions and replace the parser, not merely its
/// visible screen: parser state and scrollback may have diverged after lag.
fn mirror_shell(inner: &Arc<Inner>, link: &Arc<Link>, info: ShellInfo, snapshot: &str) {
    let parser = vt100::Parser::new_with_callbacks(
        nonzero(info.rows),
        nonzero(info.cols),
        inner.config.scrollback_lines,
        TitleWatch::default(),
    );
    let (tx, _) = broadcast::channel(1024);
    let mut fresh = Output {
        parser,
        tx,
        saved_primary: None,
        alt_prefix: Vec::new(),
    };
    fresh.write(snapshot);
    let existing = lock(&inner.shells).get(&info.id).cloned();
    if let Some(shell) = existing {
        let mut output = lock(&shell.output);
        fresh.tx = output.tx.clone();
        *output = fresh;
        *lock(&shell.info) = info.clone();
        if let Pty::Hosted(held) = &shell.pty {
            *lock(held) = link.clone();
        }
        let _ = output.tx.send(ShellOutput::Resync);
    } else {
        let shell = Arc::new(Shell {
            info: Mutex::new(info.clone()),
            output: Mutex::new(fresh),
            pty: Pty::Hosted(Mutex::new(link.clone())),
        });
        lock(&inner.shells).insert(info.id.clone(), shell);
    }
    let _ = inner.changes.send(ShellChange::Updated(info));
}

#[cfg(test)]
mod host_tests {
    use super::*;

    #[test]
    fn host_is_idle_ignores_ended_shells_and_respects_active_connections() {
        let folder = tempfile::tempdir().unwrap();
        let registry = ShellRegistry::new(ShellsConfig::default());
        let current: Mutex<Option<Arc<Connection>>> = Mutex::new(None);
        let admitting = AtomicUsize::new(0);

        // Empty registry with no daemon is idle.
        assert!(host_is_idle(&registry, &current, &admitting));

        // Admitting candidate blocks idle exit.
        admitting.store(1, Ordering::SeqCst);
        assert!(!host_is_idle(&registry, &current, &admitting));
        admitting.store(0, Ordering::SeqCst);

        // A running shell blocks idle exit.
        let info = registry
            .open_terminal(TerminalSpec {
                folder: folder.path().to_path_buf(),
                shell: Some("/bin/sh".into()),
                launch: Some(Launch {
                    program: "sh".into(),
                    line: "exit 0".into(),
                    env: Vec::new(),
                }),
                cols: 80,
                rows: 24,
            })
            .unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while registry.get(&info.id).is_some_and(|shell| shell.running()) {
            assert!(std::time::Instant::now() < deadline, "shell never exited");
            std::thread::sleep(Duration::from_millis(20));
        }

        // Ended shell remains listed in the registry, yet host_is_idle must be true.
        assert!(!registry.list().is_empty());
        assert!(host_is_idle(&registry, &current, &admitting));

        // An active (non-cancelled) daemon connection still prevents idle exit.
        let (left, _right) = UnixStream::pair().unwrap();
        let (tx, _rx) = mpsc::sync_channel(1);
        let conn = Arc::new(Connection {
            socket: left,
            cancelled: AtomicBool::new(false),
            control: tx,
            extensions: true,
            owner: None,
            replaced: AtomicBool::new(false),
        });
        *lock(&current) = Some(conn.clone());
        assert!(!host_is_idle(&registry, &current, &admitting));

        // Once the daemon disconnects (cancelled), idle exit is allowed again.
        conn.stop();
        assert!(host_is_idle(&registry, &current, &admitting));
    }

    #[test]
    fn same_registry_reconnects_swaps_link_resyncs_and_reconciles_missing_shells() {
        let dir = tempfile::tempdir().unwrap();
        let socket = dir.path().join("term-host-1.sock");
        let folder = tempfile::tempdir().unwrap();
        let host_registry = ShellRegistry::new(ShellsConfig::default());
        let serve_socket = socket.clone();
        let serve_registry = host_registry.clone();
        std::thread::spawn(move || {
            let _ = run_with_registry(&serve_socket, serve_registry, false);
        });
        let until = std::time::Instant::now() + Duration::from_secs(10);
        while !socket.exists() {
            assert!(std::time::Instant::now() < until);
            std::thread::sleep(Duration::from_millis(20));
        }

        let daemon = ShellRegistry::hosted(ShellsConfig::default(), socket, None);
        let keep = daemon
            .open_terminal(TerminalSpec {
                folder: folder.path().to_path_buf(),
                shell: Some("/bin/sh".into()),
                launch: None,
                cols: 80,
                rows: 24,
            })
            .unwrap();
        let gone = daemon
            .open_terminal(TerminalSpec {
                folder: folder.path().to_path_buf(),
                shell: Some("/bin/sh".into()),
                launch: None,
                cols: 80,
                rows: 24,
            })
            .unwrap();

        let mut sub = daemon.attach(&keep.id).unwrap();
        let mut changes = daemon.subscribe();

        // Simulate an unexpected transport drop while `gone` closes on the host.
        host_registry.close(&gone.id).unwrap();
        daemon.inner.hosting.as_ref().unwrap().force_disconnect();

        // The same registry must auto-reconnect, reconcile `gone` away via Synced,
        // emit Resync on `keep`, and swap `keep`'s Link so typing still works.
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        let mut saw_resync = false;
        let mut saw_closed_gone = false;
        while std::time::Instant::now() < deadline {
            while let Ok(ev) = sub.output.try_recv() {
                if ev == ShellOutput::Resync {
                    saw_resync = true;
                }
            }
            while let Ok(ch) = changes.try_recv() {
                if matches!(ch, ShellChange::Closed { id, .. } if id == gone.id) {
                    saw_closed_gone = true;
                }
            }
            if saw_resync && daemon.get(&gone.id).is_none() {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(saw_resync, "surviving subscriber should receive Resync");
        assert!(
            daemon.get(&gone.id).is_none() && saw_closed_gone,
            "missing shell should be reconciled via Synced"
        );
        daemon.write(&keep.id, "echo after-reconnect\n").unwrap();
        let wait_until = std::time::Instant::now() + Duration::from_secs(10);
        loop {
            let screen = daemon.screen(&keep.id, 50).unwrap();
            if screen
                .above
                .iter()
                .chain(&screen.screen)
                .any(|line| line.contains("after-reconnect"))
            {
                break;
            }
            assert!(
                std::time::Instant::now() < wait_until,
                "swapped Link never delivered post-reconnect output"
            );
            std::thread::sleep(Duration::from_millis(20));
        }
        daemon.close(&keep.id).unwrap();
    }

    #[test]
    fn host_crash_marks_running_shells_ended_after_recovery_window() {
        let dir = tempfile::tempdir().unwrap();
        let socket = dir.path().join("term-host-1.sock");
        let listener = UnixListener::bind(&socket).unwrap();
        let shell_id = ShellId::from_string("sh_synthetic_crash");
        let server_id = shell_id.clone();
        let server_socket = socket.clone();
        let (drop_tx, drop_rx) = mpsc::channel::<()>();
        let server = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let out = Mutex::new(stream);
            send_line(
                &out,
                &FromHost::Hello {
                    protocol: PROTOCOL,
                    capabilities: capabilities(),
                },
            )
            .unwrap();
            let _hello: Option<ToHost> = read_message(&mut reader).unwrap();
            let info = ShellInfo {
                id: server_id.clone(),
                session_id: String::new(),
                program: None,
                folder: PathBuf::from("/tmp"),
                title: String::new(),
                cols: 80,
                rows: 24,
                exit_code: None,
                started_ms: 1,
                last_output_ms: 1,
            };
            send_line(
                &out,
                &FromHost::Shell {
                    info,
                    snapshot: "hello".into(),
                },
            )
            .unwrap();
            send_line(
                &out,
                &FromHost::Synced {
                    ids: vec![server_id],
                },
            )
            .unwrap();
            let _ = drop_rx.recv();
            // Simulate host crash: drop socket and remove listener path.
            drop(out);
            drop(reader);
            drop(listener);
            let _ = std::fs::remove_file(&server_socket);
        });

        let daemon = ShellRegistry::hosted(ShellsConfig::default(), socket, None);
        daemon
            .inner
            .hosting
            .as_ref()
            .unwrap()
            .set_reconnect_timeout(Duration::from_millis(250));
        assert!(daemon.get(&shell_id).is_some_and(|i| i.running()));

        let mut changes = daemon.subscribe();
        drop_tx.send(()).unwrap();
        server.join().unwrap();

        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        let mut saw_exit = false;
        while std::time::Instant::now() < deadline {
            while let Ok(change) = changes.try_recv() {
                if matches!(change, ShellChange::Updated(info) if info.id == shell_id && !info.running())
                {
                    saw_exit = true;
                }
            }
            if saw_exit
                && daemon
                    .get(&shell_id)
                    .is_some_and(|i| i.exit_code == Some(1))
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(saw_exit, "host crash should mark running shells ended");
        assert_eq!(daemon.get(&shell_id).unwrap().exit_code, Some(1));
    }

    #[test]
    fn host_change_stream_lag_recovers_full_inventory_and_closed_shells() {
        let dir = tempfile::tempdir().unwrap();
        let socket = dir.path().join("term-host-1.sock");
        let folder = tempfile::tempdir().unwrap();
        let host_registry = ShellRegistry::new(ShellsConfig::default());
        let serve_socket = socket.clone();
        let serve_registry = host_registry.clone();
        std::thread::spawn(move || {
            let _ = run_with_registry(&serve_socket, serve_registry, false);
        });
        let until = std::time::Instant::now() + Duration::from_secs(10);
        while !socket.exists() {
            assert!(std::time::Instant::now() < until);
            std::thread::sleep(Duration::from_millis(20));
        }

        let daemon = ShellRegistry::hosted(ShellsConfig::default(), socket, None);
        let kept = daemon
            .open_terminal(TerminalSpec {
                folder: folder.path().to_path_buf(),
                shell: Some("/bin/sh".into()),
                launch: None,
                cols: 80,
                rows: 24,
            })
            .unwrap();
        let closed = daemon
            .open_terminal(TerminalSpec {
                folder: folder.path().to_path_buf(),
                shell: Some("/bin/sh".into()),
                launch: None,
                cols: 80,
                rows: 24,
            })
            .unwrap();

        // Flood >256 ShellChange events on the host broadcast channel (capacity 256)
        // so host_writer's `changes` receiver lags, then close `closed`.
        let mut fake = host_registry.get(&kept.id).unwrap();
        for i in 0..400u32 {
            fake.title = format!("title-{i}");
            let _ = host_registry
                .inner
                .changes
                .send(ShellChange::Updated(fake.clone()));
        }
        host_registry.close(&closed.id).unwrap();

        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while std::time::Instant::now() < deadline {
            if daemon.get(&closed.id).is_none() && daemon.get(&kept.id).is_some() {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(
            daemon.get(&closed.id).is_none(),
            "change-stream lag recovery must drop closed shell"
        );
        assert!(
            daemon.get(&kept.id).is_some(),
            "change-stream lag recovery must preserve running shell"
        );
        daemon.close(&kept.id).unwrap();
    }
}

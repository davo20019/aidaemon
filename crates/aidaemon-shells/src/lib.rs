//! Conversation shells: one pseudo-terminal per conversation, started in
//! that conversation's folder and kept running while the owner looks at
//! another one. Also the owner's own terminals: as many as they open, each
//! in a folder they chose, tied to no conversation (an empty
//! `session_id`), running their login shell or a program started in it.
//!
//! The owner's apps attach to a shell (its output so far, then what it
//! writes as it writes it) and type into it; the agent reads its screen and
//! may type into it once the owner allows. The [`ShellRegistry`] owns every
//! shell; it knows nothing about the client gateway, its wire format or the
//! agent's tools.
//!
//! Invariants:
//! - At most one running shell per conversation; opening it again attaches
//!   to the one that runs. Opening a terminal always starts a new one.
//! - A shell starts with a clean environment (the owner's login settings,
//!   never the daemon's variables or secrets).
//! - A shell ends when the owner closes it, its program exits or its
//!   conversation goes; never on a clock.
//! - A program a terminal starts is typed into the login shell (as the
//!   owner would type it), so it finds what their shell finds and the
//!   terminal stays a shell once it quits.

// Feature unification only (cargo-hakari); keeps the unused-dependency lint quiet.
use workspace_hack as _;

use std::collections::{HashMap, VecDeque};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

use portable_pty::{ChildKiller, CommandBuilder, MasterPty, PtySize, native_pty_system};
use serde::{Deserialize, Serialize};
use tokio::sync::broadcast;
use tracing::{debug, info, warn};

/// Variables a shell keeps from the daemon's environment: who and where the
/// owner is and how text is encoded. Everything else (keys, tokens, the
/// daemon's own settings) is left out; a login shell sets the rest.
const KEPT_VARIABLES: &[&str] = &[
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "PATH",
    "TMPDIR",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    // Windows: where the system and the owner's folders are.
    "SystemRoot",
    "SystemDrive",
    "windir",
    "ComSpec",
    "PATHEXT",
    "USERPROFILE",
    "USERNAME",
    "HOMEDRIVE",
    "HOMEPATH",
    "APPDATA",
    "LOCALAPPDATA",
    "ProgramData",
    "ProgramFiles",
    "TEMP",
    "TMP",
];

/// What the owner's own terminals keep besides [`KEPT_VARIABLES`]: their
/// desktop session's agents and editor, as their own terminal has them
/// (`git` over SSH, signing). A conversation's shell, which the agent may
/// type into, never gets these.
const OWNER_VARIABLES: &[&str] = &[
    "SSH_AUTH_SOCK",
    "GPG_AGENT_INFO",
    "XDG_RUNTIME_DIR",
    "EDITOR",
    "VISUAL",
];

/// How shells behave.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShellsConfig {
    /// Shells may be opened at all.
    pub enabled: bool,
    /// Shells running at once, across conversations.
    pub max_shells: usize,
    /// No longer used: an app that attaches later gets the shell's screen
    /// and scrollback as the daemon's emulator has them (see
    /// [`Attachment::backlog`]), however much the program wrote.
    pub backlog_bytes: usize,
    /// Lines the agent's view of a shell keeps above its screen.
    pub scrollback_lines: usize,
}

impl Default for ShellsConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_shells: 16,
            backlog_bytes: 512 * 1024,
            scrollback_lines: 2000,
        }
    }
}

/// A shell's id: random, never derived from its conversation.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ShellId(String);

impl ShellId {
    fn random() -> Self {
        Self(format!("sh_{}", uuid::Uuid::new_v4().simple()))
    }

    pub fn from_string(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for ShellId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// A shell as the registry describes it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShellInfo {
    pub id: ShellId,
    /// Its conversation; empty for a terminal of its own.
    pub session_id: String,
    /// What a terminal started in its shell (an agent's id, as the
    /// launcher named it); `None`: just the shell.
    pub program: Option<String>,
    /// The folder it started in.
    pub folder: PathBuf,
    /// What the program called its window (often the folder it is in), or
    /// empty.
    pub title: String,
    pub cols: u16,
    pub rows: u16,
    /// `None` while it runs; its exit code once it ended.
    pub exit_code: Option<u32>,
    pub started_ms: u64,
    /// When it last wrote anything.
    pub last_output_ms: u64,
}

impl ShellInfo {
    pub fn running(&self) -> bool {
        self.exit_code.is_none()
    }

    /// A terminal of its own, tied to no conversation.
    pub fn standalone(&self) -> bool {
        self.session_id.is_empty()
    }
}

/// What a new terminal starts in its shell.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Launch {
    /// What the terminal says it runs (an agent's id).
    pub program: String,
    /// The command line, typed into the shell as it is: quoted already.
    /// Empty: nothing is typed (the opener types it itself, later).
    pub line: String,
    /// Variables the shell starts with for it (a launcher's `env NAME=…`):
    /// set, never typed, so a value never shows on screen, in what an
    /// attaching app replays, or in the shell's history.
    pub env: Vec<(String, String)>,
}

/// A new terminal of the owner's own.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TerminalSpec {
    /// The folder it starts in.
    pub folder: PathBuf,
    /// The shell program (started interactive); `None`: the owner's login
    /// shell.
    pub shell: Option<String>,
    /// What it starts in the shell.
    pub launch: Option<Launch>,
    pub cols: u16,
    pub rows: u16,
}

/// What changed among the shells.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShellChange {
    /// Opened, retitled, resized or ended.
    Updated(ShellInfo),
    /// Gone: closed, or its conversation went.
    Closed { id: ShellId, session_id: String },
}

/// An ordered event from a shell's screen mirror.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShellOutput {
    Data(Arc<str>),
    /// Reset the view and reattach after host lag or reconnection.
    Resync,
    /// Output before this marker used the previous dimensions.
    Resized {
        cols: u16,
        rows: u16,
    },
}

/// An app attached to a shell: what it wrote so far, then what it writes.
pub struct Attachment {
    /// What the shell shows now, its scrollback and its screen, as output
    /// that redraws them in a fresh terminal of the shell's size.
    pub backlog: String,
    /// What it writes from now on. A receiver that falls behind gets
    /// `Lagged` and should attach again.
    pub output: broadcast::Receiver<ShellOutput>,
}

/// The agent's view of a shell: its screen as text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScreenText {
    /// Lines above the screen (oldest first), up to what was asked for.
    pub above: Vec<String>,
    /// The screen's lines, trailing blank lines left out.
    pub screen: Vec<String>,
    /// Where the cursor is on the screen (row, column), from 0.
    pub cursor: (u16, u16),
    /// A full-screen program (an editor, a pager) has the screen.
    pub full_screen: bool,
}

/// Why a shell could not be opened or used.
#[derive(Debug, thiserror::Error, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShellError {
    #[error("shells are turned off")]
    Disabled,
    #[error("no such shell")]
    NotFound,
    #[error("that shell has ended")]
    Ended,
    #[error("too many shells are open")]
    TooMany,
    #[error("the folder does not exist")]
    NoFolder,
    #[error("{0}")]
    Failed(String),
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

fn nonzero(n: u16) -> std::num::NonZeroU16 {
    std::num::NonZeroU16::new(n.max(1)).unwrap_or(std::num::NonZeroU16::MIN)
}

/// The title a program sets on its window, caught as the screen parses.
#[derive(Default)]
struct TitleWatch {
    title: Option<String>,
}

impl vt100::Callbacks for TitleWatch {
    fn set_window_title(&mut self, _: &mut vt100::Screen, title: &[u8]) {
        let title: String = String::from_utf8_lossy(title)
            .chars()
            .filter(|c| !c.is_control())
            .take(120)
            .collect();
        self.title = Some(title);
    }
}

/// Bytes to text across reads: a character cut between two reads waits
/// for the rest; bytes that are no text become U+FFFD.
#[derive(Default)]
struct Utf8Carry {
    pending: Vec<u8>,
}

impl Utf8Carry {
    fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        let mut rest: &[u8] = &self.pending;
        loop {
            match std::str::from_utf8(rest) {
                Ok(text) => {
                    out.push_str(text);
                    rest = &[];
                    break;
                }
                Err(error) => {
                    let (good, after) = rest.split_at(error.valid_up_to());
                    // Valid by `valid_up_to`.
                    out.push_str(std::str::from_utf8(good).unwrap_or_default());
                    match error.error_len() {
                        Some(bad) => {
                            // A lone C1 control (8-bit CSI, OSC, DCS, ST)
                            // is a terminal's, not text: its 7-bit form.
                            match after[..bad] {
                                [0x9B] => out.push_str("\u{1b}["),
                                [0x9D] => out.push_str("\u{1b}]"),
                                [0x90] => out.push_str("\u{1b}P"),
                                [0x9C] => out.push_str("\u{1b}\\"),
                                [b] if (0x80..=0x9F).contains(&b) => {}
                                _ => out.push('\u{FFFD}'),
                            }
                            rest = &after[bad..];
                        }
                        // Cut short: the rest comes with the next read.
                        None => {
                            rest = after;
                            break;
                        }
                    }
                }
            }
        }
        self.pending = rest.to_vec();
        out
    }
}

/// What a shell wrote: parsed (for the agent and for late attachers) and
/// sent to whoever is attached. One lock, so an attach never misses or
/// repeats a write.
struct Output {
    saved_primary: Option<String>,
    alt_prefix: Vec<u8>,
    parser: vt100::Parser<TitleWatch>,
    tx: broadcast::Sender<ShellOutput>,
}

impl Output {
    fn write(&mut self, text: &str) {
        let bytes = text.as_bytes();
        // Fast path: process whole chunks when no alternate-screen transition
        // byte (`h` to enter, `l` to leave) appears in `bytes`.
        let was_alt = self.parser.screen().alternate_screen();
        let needs_byte_scan = if was_alt {
            bytes.contains(&b'l')
        } else {
            bytes.contains(&b'h')
        };
        if !needs_byte_scan {
            self.parser.process(bytes);
            if bytes.len() >= 7 {
                self.alt_prefix.clear();
                self.alt_prefix.extend_from_slice(&bytes[bytes.len() - 7..]);
            } else {
                let overflow = self.alt_prefix.len() + bytes.len();
                if overflow > 7 {
                    self.alt_prefix.drain(..overflow - 7);
                }
                self.alt_prefix.extend_from_slice(bytes);
            }
        } else {
            // Terminal protocol escape sequences, not prose matching.
            // Parse byte by byte around transitions so a sequence split across
            // reads captures the primary screen right before the final `h`.
            for &byte in bytes {
                let was_alt = self.parser.screen().alternate_screen();
                let entering = byte == b'h'
                    && [b"\x1b[?1049".as_slice(), b"\x1b[?1047", b"\x1b[?47"]
                        .iter()
                        .any(|prefix| self.alt_prefix.ends_with(prefix));
                let primary = if !was_alt && entering {
                    Some(self.primary_snapshot())
                } else {
                    None
                };
                if self.alt_prefix.len() == 7 {
                    self.alt_prefix.remove(0);
                }
                self.alt_prefix.push(byte);
                self.parser.process(&[byte]);
                let now_alt = self.parser.screen().alternate_screen();
                if !was_alt && now_alt {
                    self.saved_primary = primary;
                } else if was_alt && !now_alt {
                    self.saved_primary = None;
                }
            }
        }
        let _ = self.tx.send(ShellOutput::Data(Arc::from(text)));
    }

    /// The terminal as it stands, as output for a fresh terminal: the
    /// scrollback's lines, pushed off its screen, then the screen with its
    /// cursor and input modes. Replaying what the program wrote would not
    /// do: programs that redraw in place (moving the cursor up over what
    /// they drew) leave the wrong rows when their output is replayed from
    /// partway, or at another size.
    fn snapshot(&mut self) -> String {
        if self.parser.screen().alternate_screen() {
            return format!(
                "{}\x1b[?1049h{}",
                self.saved_primary.as_deref().unwrap_or_default(),
                self.parser.screen().state_formatted()
            );
        }
        self.primary_snapshot()
    }

    fn primary_snapshot(&mut self) -> String {
        let screen = self.parser.screen_mut();
        let mut out = String::new();
        let (rows, cols) = screen.size();
        let rows = usize::from(rows.get());
        if screen.alternate_screen() {
            // A full-screen program: its screen alone (the one under it is
            // not reachable here).
            out.push_str("\x1b[?1049h");
        } else {
            let older = scrollback_rows(screen, cols.get());
            if !older.is_empty() {
                for line in &older {
                    out.push('\r');
                    out.push_str(line);
                    out.push_str("\x1b[m\r\n");
                }
                // Push them off the screen into the scrollback: from
                // wherever the cursor ended, `rows - 1` new lines do.
                out.push_str(&"\n".repeat(rows - 1));
            }
        }
        out.push_str(&screen.state_formatted());
        out
    }
}

/// The scrollback's lines, the oldest first, formatted. The view is the
/// parser's own: it is put back before this returns.
fn scrollback_rows(screen: &mut vt100::Screen, cols: u16) -> Vec<String> {
    let rows = usize::from(screen.size().0.get());
    let mut older: Vec<String> = Vec::new();
    let mut back = 0;
    loop {
        screen.set_scrollback(back + rows);
        let got = screen.scrollback();
        if got == back {
            break;
        }
        // The view's first `got - back` rows are new.
        let fresh = got - back;
        let mut page: Vec<String> = screen.rows_formatted(0, cols).take(fresh).collect();
        page.append(&mut older);
        older = page;
        back = got;
    }
    screen.set_scrollback(0);
    older
}

const INPUT_CAPACITY: usize = 256 * 1024;

#[derive(Default)]
struct InputState {
    pending: VecDeque<Vec<u8>>,
    bytes: usize,
    stopped: bool,
}

/// A stalled PTY never blocks registry operations or another shell's input.
struct InputQueue {
    state: Arc<(Mutex<InputState>, Condvar)>,
}

impl InputQueue {
    fn start(mut writer: Box<dyn Write + Send>) -> std::io::Result<Self> {
        let state = Arc::new((Mutex::new(InputState::default()), Condvar::new()));
        let worker = state.clone();
        std::thread::Builder::new()
            .name("aidaemon-shell-write".into())
            .spawn(move || {
                let (state, ready) = &*worker;
                loop {
                    let data = {
                        let mut held = lock(state);
                        while held.pending.is_empty() && !held.stopped {
                            held = ready.wait(held).unwrap_or_else(|e| e.into_inner());
                        }
                        if held.stopped {
                            return;
                        }
                        held.pending.pop_front().expect("queue is nonempty")
                    };
                    let result = writer.write_all(&data).and_then(|()| writer.flush());
                    let mut held = lock(state);
                    held.bytes -= data.len();
                    if result.is_err() {
                        held.stopped = true;
                        held.pending.clear();
                        held.bytes = 0;
                        return;
                    }
                }
            })?;
        Ok(Self { state })
    }

    fn enqueue(&self, data: &[u8]) -> Result<(), ShellError> {
        let (state, ready) = &*self.state;
        let mut held = lock(state);
        if held.stopped {
            return Err(ShellError::Ended);
        }
        // Include the in-flight write in the byte budget.
        if data.len() > INPUT_CAPACITY.saturating_sub(held.bytes) {
            return Err(ShellError::Failed("Shell input buffer is full".into()));
        }
        if !data.is_empty() {
            held.bytes += data.len();
            held.pending.push_back(data.to_vec());
            ready.notify_one();
        }
        Ok(())
    }

    fn stop(&self) {
        let (state, ready) = &*self.state;
        let mut held = lock(state);
        held.stopped = true;
        held.pending.clear();
        ready.notify_all();
    }
}

impl Drop for InputQueue {
    fn drop(&mut self) {
        self.stop();
    }
}

struct Shell {
    info: Mutex<ShellInfo>,
    output: Mutex<Output>,
    pty: Pty,
}

/// Where a shell's pseudo-terminal is.
enum Pty {
    /// This process holds it.
    Local {
        writer: InputQueue,
        master: Mutex<Box<dyn MasterPty + Send>>,
        killer: Mutex<Box<dyn ChildKiller + Send + Sync>>,
    },
    /// The terminal host holds it ([`host`]): what to do with it goes there.
    #[cfg(unix)]
    Hosted(Mutex<Arc<host::Link>>),
}

impl Shell {
    fn id(&self) -> ShellId {
        lock(&self.info).id.clone()
    }

    fn is_hosted(&self) -> bool {
        #[cfg(unix)]
        {
            matches!(self.pty, Pty::Hosted(_))
        }
        #[cfg(not(unix))]
        {
            false
        }
    }

    /// What the program wrote: parsed, sent to whoever is attached; its
    /// window's new title, if it set one, told as a change.
    fn wrote(&self, text: &str, changes: &broadcast::Sender<ShellChange>) {
        let retitled = {
            let mut output = lock(&self.output);
            output.write(text);
            let title = output.parser.callbacks_mut().title.take();
            if self.is_hosted() { None } else { title }
        };
        let mut info = lock(&self.info);
        info.last_output_ms = now_ms();
        if let Some(title) = retitled
            && title != info.title
        {
            info.title = title;
            let _ = changes.send(ShellChange::Updated(info.clone()));
        }
    }

    fn type_in(&self, data: &str) -> Result<(), ShellError> {
        match &self.pty {
            Pty::Local { writer, .. } => writer.enqueue(data.as_bytes()),
            #[cfg(unix)]
            Pty::Hosted(link) => {
                let link = lock(link).clone();
                link.send_to_host(&host::ToHostMessage::write(&self.id(), data))
            }
        }
    }

    fn resize_pty(&self, cols: u16, rows: u16) -> Result<(), ShellError> {
        match &self.pty {
            Pty::Local { master, .. } => lock(master)
                .resize(PtySize {
                    rows,
                    cols,
                    pixel_width: 0,
                    pixel_height: 0,
                })
                .map_err(|e| ShellError::Failed(format!("Could not resize the shell: {e}"))),
            #[cfg(unix)]
            Pty::Hosted(link) => {
                let link = lock(link).clone();
                link.send_to_host(&host::ToHostMessage::resize(&self.id(), cols, rows))
            }
        }
    }

    /// End its program.
    fn kill(&self) {
        match &self.pty {
            Pty::Local { killer, writer, .. } => {
                writer.stop();
                let _ = lock(killer).kill();
            }
            #[cfg(unix)]
            Pty::Hosted(link) => {
                let link = lock(link).clone();
                let _ = link.send_to_host(&host::ToHostMessage::close(&self.id()));
            }
        }
    }
}

struct Inner {
    config: ShellsConfig,
    shells: Mutex<HashMap<ShellId, Arc<Shell>>>,
    changes: broadcast::Sender<ShellChange>,
    /// Held from counting the running shells to adding the new one, so
    /// two opens at once never pass `max_shells` together.
    opening: Mutex<()>,
    /// The terminal host that holds the shells, when they outlive this
    /// process; `None`: this process holds them.
    #[cfg(unix)]
    hosting: Option<host::Hosting>,
}

/// Every conversation's shell.
#[derive(Clone)]
pub struct ShellRegistry {
    inner: Arc<Inner>,
}

impl ShellRegistry {
    pub fn new(config: ShellsConfig) -> Self {
        let (changes, _) = broadcast::channel(256);
        Self {
            inner: Arc::new(Inner {
                config,
                shells: Mutex::new(HashMap::new()),
                changes,
                opening: Mutex::new(()),
                #[cfg(unix)]
                hosting: None,
            }),
        }
    }

    /// A registry whose shells a terminal host holds ([`host`]), so they
    /// outlive this process: the host listening on `socket` (picked up at
    /// once, with its shells, when one runs), started with `start` on the
    /// first shell when none does.
    #[cfg(unix)]
    pub fn hosted(config: ShellsConfig, socket: PathBuf, start: Option<host::HostStart>) -> Self {
        let (changes, _) = broadcast::channel(256);
        let inner = Arc::new(Inner {
            config,
            shells: Mutex::new(HashMap::new()),
            changes,
            opening: Mutex::new(()),
            hosting: Some(host::Hosting::new(socket, start)),
        });
        if let Some(hosting) = &inner.hosting {
            hosting.adopt(&inner);
        }
        Self { inner }
    }

    pub fn enabled(&self) -> bool {
        self.inner.config.enabled
    }

    /// Changes to any shell, from now on.
    pub fn subscribe(&self) -> broadcast::Receiver<ShellChange> {
        self.inner.changes.subscribe()
    }

    pub fn list(&self) -> Vec<ShellInfo> {
        let mut all: Vec<ShellInfo> = lock(&self.inner.shells)
            .values()
            .map(|s| lock(&s.info).clone())
            .collect();
        all.sort_by_key(|a| a.started_ms);
        all
    }

    pub fn get(&self, id: &ShellId) -> Option<ShellInfo> {
        self.shell(id).map(|s| lock(&s.info).clone())
    }

    /// The conversation's shell, running or ended.
    pub fn for_session(&self, session_id: &str) -> Option<ShellInfo> {
        if session_id.is_empty() {
            return None;
        }
        lock(&self.inner.shells)
            .values()
            .map(|s| lock(&s.info).clone())
            .find(|info| info.session_id == session_id)
    }

    fn shell(&self, id: &ShellId) -> Option<Arc<Shell>> {
        lock(&self.inner.shells).get(id).cloned()
    }

    /// The conversation's running shell, or a new one in `folder` (an
    /// ended one is replaced).
    pub fn open(
        &self,
        session_id: &str,
        folder: &Path,
        cols: u16,
        rows: u16,
    ) -> Result<ShellInfo, ShellError> {
        if !self.enabled() {
            return Err(ShellError::Disabled);
        }
        if session_id.is_empty() {
            return Err(ShellError::NotFound);
        }
        if let Some(info) = self.for_session(session_id) {
            if info.running() {
                return Ok(info);
            }
            self.forget(&info.id);
        }
        self.start(session_id, None, folder, cols, rows)
    }

    /// A new terminal of the owner's own: their shell in its folder, with
    /// its launch line typed into it when there is one.
    pub fn open_terminal(&self, spec: TerminalSpec) -> Result<ShellInfo, ShellError> {
        if !self.enabled() {
            return Err(ShellError::Disabled);
        }
        self.open_terminal_anyway(spec)
    }

    /// [`Self::open_terminal`] for the terminal bridge, which has its own
    /// switch (`[terminal]`) and opened its terminals before apps had
    /// shells: `[shells] enabled = false` keeps apps away from shells, not
    /// the bridge from its own. Still within `max_shells`.
    pub fn open_bridge_terminal(&self, spec: TerminalSpec) -> Result<ShellInfo, ShellError> {
        self.open_terminal_anyway(spec)
    }

    fn open_terminal_anyway(&self, spec: TerminalSpec) -> Result<ShellInfo, ShellError> {
        let TerminalSpec {
            folder,
            shell,
            launch,
            cols,
            rows,
        } = spec;
        self.start_with("", shell.as_deref(), launch, &folder, cols, rows)
    }

    fn start(
        &self,
        session_id: &str,
        launch: Option<Launch>,
        folder: &Path,
        cols: u16,
        rows: u16,
    ) -> Result<ShellInfo, ShellError> {
        self.start_with(session_id, None, launch, folder, cols, rows)
    }

    fn start_with(
        &self,
        session_id: &str,
        program: Option<&str>,
        launch: Option<Launch>,
        folder: &Path,
        cols: u16,
        rows: u16,
    ) -> Result<ShellInfo, ShellError> {
        if !folder.is_dir() {
            return Err(ShellError::NoFolder);
        }
        let opening = lock(&self.inner.opening);
        // Only running shells count: ended ones hold no process.
        let running = lock(&self.inner.shells)
            .values()
            .filter(|s| lock(&s.info).running())
            .count();
        if running >= self.inner.config.max_shells {
            return Err(ShellError::TooMany);
        }
        self.forget_ended_terminals();
        let (cols, rows) = (cols.clamp(2, 1000), rows.clamp(1, 500));
        #[cfg(unix)]
        if let Some(hosting) = &self.inner.hosting {
            drop(opening);
            let bridge = session_id.is_empty() && !self.enabled();
            let info = hosting.open(
                &self.inner,
                host::HostedOpen {
                    session_id,
                    shell: program,
                    launch,
                    folder,
                    cols,
                    rows,
                    bridge,
                },
            )?;
            info!(shell = %info.id, "Shell started in the terminal host");
            return Ok(info);
        }
        let shell = self.spawn(session_id, program, launch.as_ref(), folder, cols, rows)?;
        let info = lock(&shell.info).clone();
        lock(&self.inner.shells).insert(info.id.clone(), shell.clone());
        drop(opening);
        if let Some(launch) = launch.as_ref().filter(|l| !l.line.is_empty()) {
            // Typed as the owner would: the shell reads it once it is up.
            if let Err(error) = shell.type_in(&format!("{}\r", launch.line)) {
                warn!(%error, "Terminal: typing its program failed");
            }
        }
        if info.standalone() {
            info!(shell = %info.id, program = ?info.program, "Terminal started");
        } else {
            info!(shell = %info.id, session_id, "Conversation shell started");
        }
        let _ = self.inner.changes.send(ShellChange::Updated(info.clone()));
        Ok(info)
    }

    fn spawn(
        &self,
        session_id: &str,
        program: Option<&str>,
        launch: Option<&Launch>,
        folder: &Path,
        cols: u16,
        rows: u16,
    ) -> Result<Arc<Shell>, ShellError> {
        let failed = |what: &str, e: &dyn std::fmt::Display| {
            warn!(error = %e, "Conversation shell: {what} failed");
            ShellError::Failed(format!("Could not start the shell ({what})"))
        };
        let pair = native_pty_system()
            .openpty(PtySize {
                rows,
                cols,
                pixel_width: 0,
                pixel_height: 0,
            })
            .map_err(|e| failed("opening a terminal", &e))?;
        // The owner's login shell (from the account, or `$SHELL`), or the
        // shell asked for, interactive.
        let mut command = match program {
            None => CommandBuilder::new_default_prog(),
            Some(program) => {
                let mut command = CommandBuilder::new(program);
                command.arg(if cfg!(windows) { "-NoLogo" } else { "-i" });
                command
            }
        };
        command.env_clear();
        let owners = if session_id.is_empty() {
            OWNER_VARIABLES
        } else {
            &[]
        };
        for key in KEPT_VARIABLES.iter().chain(owners) {
            if let Some(value) = std::env::var_os(key) {
                command.env(key, value);
            }
        }
        for (key, value) in launch.map(|l| l.env.as_slice()).unwrap_or_default() {
            command.env(key, value);
        }
        command.env("TERM", "xterm-256color");
        command.env("COLORTERM", "truecolor");
        command.cwd(folder);
        let mut child = pair
            .slave
            .spawn_command(command)
            .map_err(|e| failed("starting the program", &e))?;
        drop(pair.slave);
        let killer = child.clone_killer();
        let mut reader = pair
            .master
            .try_clone_reader()
            .map_err(|e| failed("reading the terminal", &e))?;
        let writer = pair
            .master
            .take_writer()
            .map_err(|e| failed("writing to the terminal", &e))?;

        let (tx, _) = broadcast::channel(1024);
        let now = now_ms();
        let id = ShellId::random();
        let shell = Arc::new(Shell {
            info: Mutex::new(ShellInfo {
                id: id.clone(),
                session_id: session_id.to_string(),
                program: launch.map(|l| l.program.clone()),
                folder: folder.to_path_buf(),
                title: String::new(),
                cols,
                rows,
                exit_code: None,
                started_ms: now,
                last_output_ms: now,
            }),
            output: Mutex::new(Output {
                saved_primary: None,
                alt_prefix: Vec::new(),
                parser: vt100::Parser::new_with_callbacks(
                    nonzero(rows),
                    nonzero(cols),
                    self.inner.config.scrollback_lines,
                    TitleWatch::default(),
                ),
                tx,
            }),
            pty: Pty::Local {
                writer: InputQueue::start(writer)
                    .map_err(|e| failed("starting terminal writer", &e))?,
                master: Mutex::new(pair.master),
                killer: Mutex::new(killer),
            },
        });

        // Its output, on a thread of its own: the terminal's reads block.
        let changes = self.inner.changes.clone();
        let reading = Arc::downgrade(&shell);
        std::thread::Builder::new()
            .name("aidaemon-shell-read".into())
            .spawn(move || {
                let mut carry = Utf8Carry::default();
                let mut buf = [0u8; 16 * 1024];
                loop {
                    let n = match reader.read(&mut buf) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => n,
                    };
                    let Some(shell) = reading.upgrade() else {
                        break;
                    };
                    let text = carry.push(&buf[..n]);
                    if text.is_empty() {
                        continue;
                    }
                    shell.wrote(&text, &changes);
                }
            })
            .map_err(|e| failed("reading the terminal", &e))?;

        // Its end, on another: the wait blocks too.
        let changes = self.inner.changes.clone();
        let waiting = Arc::downgrade(&shell);
        std::thread::Builder::new()
            .name("aidaemon-shell-wait".into())
            .spawn(move || {
                let code = child.wait().map(|s| s.exit_code()).unwrap_or(1);
                if let Some(shell) = waiting.upgrade() {
                    let info = {
                        let mut info = lock(&shell.info);
                        info.exit_code = Some(code);
                        info.clone()
                    };
                    debug!(shell = %info.id, code, "Conversation shell ended");
                    let _ = changes.send(ShellChange::Updated(info));
                }
            })
            .map_err(|e| failed("watching the program", &e))?;
        Ok(shell)
    }

    /// Attach to a shell: what it wrote so far and what it writes next.
    pub fn attach(&self, id: &ShellId) -> Result<Attachment, ShellError> {
        let shell = self.shell(id).ok_or(ShellError::NotFound)?;
        let mut output = lock(&shell.output);
        Ok(Attachment {
            backlog: output.snapshot(),
            output: output.tx.subscribe(),
        })
    }

    /// Attach again after the terminal was resized: its screen as it is
    /// now (cleared and drawn again, the cursor and input modes too) and
    /// what it writes next. The app's scrollback stays as it was; its
    /// screen is the shell's again, whatever the resize moved.
    pub fn redraw(&self, id: &ShellId) -> Result<Attachment, ShellError> {
        let shell = self.shell(id).ok_or(ShellError::NotFound)?;
        let output = lock(&shell.output);
        Ok(Attachment {
            backlog: output.parser.screen().state_formatted(),
            output: output.tx.subscribe(),
        })
    }

    /// Type into a shell: keys, a paste, the terminal's answers.
    pub fn write(&self, id: &ShellId, data: &str) -> Result<(), ShellError> {
        let shell = self.shell(id).ok_or(ShellError::NotFound)?;
        if !lock(&shell.info).running() {
            return Err(ShellError::Ended);
        }
        shell.type_in(data)
    }

    /// The terminal's size changed (in cells).
    pub fn resize(&self, id: &ShellId, cols: u16, rows: u16) -> Result<(), ShellError> {
        let shell = self.shell(id).ok_or(ShellError::NotFound)?;
        let (cols, rows) = (cols.clamp(2, 1000), rows.clamp(1, 500));
        let size = {
            let info = lock(&shell.info);
            (info.cols, info.rows)
        };
        if size == (cols, rows) {
            return Ok(());
        }
        if shell.is_hosted() {
            return shell.resize_pty(cols, rows);
        }
        let mut output = lock(&shell.output);
        shell.resize_pty(cols, rows)?;
        output.parser.set_size(nonzero(rows), nonzero(cols));
        let mut info = lock(&shell.info);
        info.cols = cols;
        info.rows = rows;
        let _ = output.tx.send(ShellOutput::Resized { cols, rows });
        let _ = self.inner.changes.send(ShellChange::Updated(info.clone()));
        Ok(())
    }

    /// The shell's screen as text, with up to `above` lines over it.
    pub fn screen(&self, id: &ShellId, above: usize) -> Result<ScreenText, ShellError> {
        let shell = self.shell(id).ok_or(ShellError::NotFound)?;
        let mut output = lock(&shell.output);
        let screen = output.parser.screen_mut();
        let (rows, cols) = screen.size();
        let lines = |screen: &vt100::Screen| -> Vec<String> {
            screen
                .rows(0, cols.get())
                .map(|row| row.trim_end().to_string())
                .collect()
        };
        let mut shown = lines(screen);
        while shown.last().is_some_and(String::is_empty) {
            shown.pop();
        }
        let cursor = screen.cursor_position();
        let full_screen = screen.alternate_screen();
        // Lines above: scroll the view back a screen at a time (the view
        // is the parser's own; it is put back before the lock goes).
        let mut older: Vec<String> = Vec::new();
        if above > 0 && !full_screen {
            let rows = usize::from(rows.get());
            let mut back = 0;
            while older.len() < above {
                let want = back + rows;
                screen.set_scrollback(want);
                let got = screen.scrollback();
                if got == back {
                    break;
                }
                // The view's first `got - back` rows are new to us.
                let page = lines(screen);
                let fresh = (got - back).min(page.len());
                let mut chunk: Vec<String> = page[..fresh].to_vec();
                chunk.append(&mut older);
                older = chunk;
                back = got;
            }
            screen.set_scrollback(0);
            if older.len() > above {
                older.drain(..older.len() - above);
            }
        }
        Ok(ScreenText {
            above: older,
            screen: shown,
            cursor,
            full_screen,
        })
    }

    /// End a shell and forget it.
    pub fn close(&self, id: &ShellId) -> Result<(), ShellError> {
        let shell = self.shell(id).ok_or(ShellError::NotFound)?;
        #[cfg(unix)]
        if let Pty::Hosted(link) = &shell.pty {
            let link = lock(link).clone();
            link.send_to_host(&host::ToHostMessage::close(id))?;
        } else {
            shell.kill();
        }
        #[cfg(not(unix))]
        shell.kill();
        lock(&self.inner.shells).remove(id);
        let session_id = {
            let info = lock(&shell.info);
            info.session_id.clone()
        };
        info!(shell = %id, "Conversation shell closed");
        let _ = self.inner.changes.send(ShellChange::Closed {
            id: id.clone(),
            session_id,
        });
        Ok(())
    }

    /// A conversation went (archived, deleted): its shell goes with it.
    pub fn close_session(&self, session_id: &str) {
        // `for_session` finds no conversation in an empty id: the owner's
        // own terminals never go with one.
        if let Some(info) = self.for_session(session_id) {
            let _ = self.close(&info.id);
        }
    }

    /// Ended terminals stay listed (with what they wrote) until the owner
    /// removes them, but no more of them than shells may run: the oldest
    /// to end goes first.
    fn forget_ended_terminals(&self) {
        let mut ended: Vec<(u64, ShellId)> = lock(&self.inner.shells)
            .values()
            .map(|s| lock(&s.info).clone())
            .filter(|i| i.standalone() && !i.running())
            .map(|i| (i.last_output_ms, i.id))
            .collect();
        let keep = self.inner.config.max_shells.saturating_sub(1);
        if ended.len() > keep {
            ended.sort();
            for (_, id) in ended.drain(..ended.len() - keep) {
                self.forget(&id);
            }
        }
    }

    fn forget(&self, id: &ShellId) {
        let _ = self.close(id);
    }
}

impl Drop for Inner {
    fn drop(&mut self) {
        // This process's own shells end with it; a terminal host's go on
        // (that is what it is for).
        for shell in lock(&self.shells).values() {
            if let Pty::Local { killer, .. } = &shell.pty {
                let _ = lock(killer).kill();
            }
        }
    }
}

/// The terminal host: shells that outlive the daemon.
#[cfg(unix)]
pub mod host;

/// `shared_terminal`, the agent's side of a conversation's shell.
#[cfg(feature = "tool")]
pub mod tool;

#[cfg(test)]
mod tests;

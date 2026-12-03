//! Conversation shells through the gateway (protocol 1.42): the shell
//! commands, the per-terminal socket and the shell events.
//!
//! `open_shell` and `close_shell` run on the main socket as ordinary
//! commands, acked and scope-checked. A shell's output runs on a socket of
//! its own, `/client/v1/shells/{shell_id}/ws`, so it never waits behind
//! chat events or enters the resume log. That socket opens with a
//! single-use ticket from `shell_opened`, bound to the device and the
//! shell, sent as its first message (never in the URL).
//!
//! The owner's own terminals (protocol 1.64) are shells tied to no
//! conversation: `open_terminal` starts one, `attach_shell` reconnects to
//! any shell by id, and their events go to every app that may see shells.
//!
//! A shell runs anything on this computer, so only a device that may also
//! answer every approval (scope `control` and `approve`, no risk ceiling)
//! may open one. Nothing here logs what is typed or what a shell writes.
//!
//! An e-ink reader the owner let use terminals opens them too, over the
//! bridge: the desk keeps which reader opened which, so a reader runs a few
//! at most and loses them when it loses the grant or is unpaired.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use aidaemon_client_protocol::shell::{MAX_CLIENT_MESSAGE, ShellClientMessage, ShellServerMessage};
use aidaemon_client_protocol::{
    self as wire, CommandResult, ErrorCode, Event, ProtocolError, ShellTransport,
};
use aidaemon_shells::{
    Launch, ShellChange, ShellError, ShellId, ShellInfo, ShellOutput, ShellRegistry, TerminalSpec,
};
use aidaemon_store_sqlite::SqliteClientEventLog;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path as UrlPath, State};
use axum::response::Response;
use tokio::sync::broadcast;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;
use tracing::{debug, info};

use crate::pairing::Principal;
use crate::{ClientGateway, Publisher};

/// How long a ticket from `shell_opened` waits to be used.
const TICKET_TTL: Duration = Duration::from_secs(60);
/// How long the socket waits for its ticket.
const AUTH_WITHIN: Duration = Duration::from_secs(10);
/// A socket that hears nothing (not even a pong) for this long closes.
const QUIET_LIMIT: Duration = Duration::from_secs(60);
/// How often the server pings the socket.
const PING_EVERY: Duration = Duration::from_secs(20);
/// The most output one message carries when the shell writes faster than
/// the socket sends.
const MAX_OUTPUT_MESSAGE: usize = 64 * 1024;
/// Lines above the screen `read_terminal` sends.
const SCREEN_ABOVE: usize = 200;
/// The longest line `type_in_terminal` takes, in characters.
const MAX_LINE: usize = 4096;
/// How long `type_in_terminal` waits before reading the screen back.
const SETTLE: Duration = Duration::from_millis(400);
/// Unused tickets a shell keeps at most (one per terminal opening it).
const TICKETS_PER_SHELL: usize = 8;
/// The device id the owner's local token acts as.
const LOCAL_DEVICE: &str = "local";
/// Terminals one e-ink reader may have running at once, so a reader never
/// takes the shells the owner's conversations and apps share.
pub(crate) const READER_TERMINALS: usize = 4;

struct Ticket {
    /// The ticket's hash; the ticket itself is never kept.
    hash: String,
    shell_id: String,
    expires: Instant,
    revoked: CancellationToken,
    /// The size in cells of the screen it was asked for (the shell's
    /// once that screen attached or opened it).
    size: (u16, u16),
}

/// A socket showing a shell, and its screen's size in cells.
type Screen = (u64, (u16, u16));

/// The gateway's side of conversation shells.
pub struct ShellDesk {
    registry: ShellRegistry,
    tickets: Mutex<Vec<Ticket>>,
    /// The terminals e-ink readers opened, by shell id: who opened each,
    /// as they were then (their live access is asked of the pairing).
    readers: Mutex<HashMap<String, Principal>>,
    /// Persisted reader ownership across daemon restarts when backed by SQLite.
    log: Option<SqliteClientEventLog>,
    /// Which socket a shell's size is, by shell id: the one that last
    /// attached or typed. A shell has one size; screens that show it at
    /// another (a phone and a computer on one shell) only watch.
    sized_by: Mutex<HashMap<String, u64>>,
    /// The screens on each shell, by shell id: each socket and its screen's
    /// size, the one that held the shell's size most recently last. When the
    /// holder leaves, the size goes back to the screen before it.
    screens: Mutex<HashMap<String, Vec<Screen>>>,
    /// Tells a socket it holds its shell's size again (shell id, socket),
    /// so its screen is drawn again at that size.
    handed: broadcast::Sender<(String, u64)>,
    /// A shell's size changed (its id): every screen on it is told, so one
    /// of another size draws its cells scaled to fit.
    resized: broadcast::Sender<String>,
    /// Numbers the sockets, for [`Self::sized_by`].
    sockets: std::sync::atomic::AtomicU64,
}

use crate::util::sha;

use crate::util::lock;

fn refusal(error: ShellError) -> ProtocolError {
    let code = match &error {
        ShellError::NotFound | ShellError::Ended => ErrorCode::NotFound,
        ShellError::Disabled => ErrorCode::Forbidden,
        ShellError::TooMany => ErrorCode::RateLimited,
        ShellError::NoFolder => ErrorCode::Invalid,
        ShellError::Failed(_) => ErrorCode::Internal,
    };
    ProtocolError::new(code, error.to_string())
}

/// A shell as the protocol shows it.
pub fn wire_shell(info: &ShellInfo) -> wire::ShellInfo {
    wire::ShellInfo {
        id: info.id.to_string(),
        session_id: info.session_id.clone(),
        program: info.program.clone(),
        folder: info.folder.display().to_string(),
        title: info.title.clone(),
        cols: info.cols,
        rows: info.rows,
        exit_code: info.exit_code,
        started_at_ms: info.started_ms,
    }
}

impl ShellDesk {
    pub fn new(registry: ShellRegistry) -> Arc<Self> {
        Self::make(registry, None)
    }

    pub(crate) fn with_log(registry: ShellRegistry, log: SqliteClientEventLog) -> Arc<Self> {
        Self::make(registry, Some(log))
    }

    fn make(registry: ShellRegistry, log: Option<SqliteClientEventLog>) -> Arc<Self> {
        Arc::new(Self {
            registry,
            tickets: Mutex::new(Vec::new()),
            sized_by: Mutex::new(HashMap::new()),
            screens: Mutex::new(HashMap::new()),
            handed: broadcast::channel(16).0,
            resized: broadcast::channel(64).0,
            sockets: std::sync::atomic::AtomicU64::new(0),
            readers: Mutex::new(HashMap::new()),
            log,
        })
    }

    fn persist_reader(&self, shell_id: &str, device_id: &str) {
        let Some(log) = self.log.clone() else {
            return;
        };
        let (shell_id, device_id) = (shell_id.to_owned(), device_id.to_owned());
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async move {
                if let Err(error) = log.record_shell_reader(&shell_id, &device_id).await {
                    debug!(%error, shell = %shell_id, "Could not persist reader terminal owner");
                }
            });
        }
    }

    fn forget_reader(&self, shell_id: &str) {
        let Some(log) = self.log.clone() else {
            return;
        };
        let shell_id = shell_id.to_owned();
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async move {
                if let Err(error) = log.delete_shell_reader(&shell_id).await {
                    debug!(%error, shell = %shell_id, "Could not forget reader terminal owner");
                }
            });
        }
    }

    pub fn registry(&self) -> &ShellRegistry {
        &self.registry
    }

    /// Whether clients are offered shells at all.
    pub fn enabled(&self) -> bool {
        self.registry.enabled()
    }

    pub fn list(&self) -> Vec<wire::ShellInfo> {
        self.registry.list().iter().map(wire_shell).collect()
    }

    /// `open_shell`: the conversation's shell, started in `folder` when
    /// none runs, and a ticket for its socket.
    pub fn open(
        &self,
        principal: &Principal,
        session_id: &str,
        folder: &Path,
        cols: u16,
        rows: u16,
    ) -> Result<CommandResult, ProtocolError> {
        let shell = self
            .registry
            .open(session_id, folder, cols, rows)
            .map_err(refusal)?;
        Ok(self.opened(principal, shell, "Conversation shell opened from an app"))
    }

    /// `open_terminal`: a new terminal in `folder`, `launch` typed into it.
    pub fn open_terminal(
        &self,
        principal: &Principal,
        folder: &Path,
        launch: Option<Launch>,
        cols: u16,
        rows: u16,
    ) -> Result<CommandResult, ProtocolError> {
        // A reader's count and its new terminal are one step: two opens at
        // once never pass the cap together.
        let mut ended_readers = Vec::new();
        let mut readers = lock(&self.readers);
        if principal.eink {
            readers.retain(|id, _| {
                let keep = self
                    .registry
                    .get(&ShellId::from_string(id.as_str()))
                    .is_some_and(|info| info.running());
                if !keep {
                    ended_readers.push(id.clone());
                }
                keep
            });
            let mine = readers
                .values()
                .filter(|p| p.device_id == principal.device_id)
                .count();
            if mine >= READER_TERMINALS {
                drop(readers);
                for id in ended_readers {
                    self.forget_reader(&id);
                }
                return Err(ProtocolError::new(
                    ErrorCode::RateLimited,
                    format!(
                        "This device has {READER_TERMINALS} terminals running: end one (type exit) first"
                    ),
                ));
            }
        }
        let shell = self
            .registry
            .open_terminal(TerminalSpec {
                folder: folder.to_path_buf(),
                shell: None,
                launch,
                cols,
                rows,
            })
            .map_err(refusal)?;
        if principal.eink {
            readers.insert(shell.id.to_string(), principal.clone());
            if let Some(device_id) = principal.device_id.as_deref() {
                self.persist_reader(shell.id.as_str(), device_id);
            }
        }
        drop(readers);
        for id in ended_readers {
            self.forget_reader(&id);
        }
        Ok(self.opened(principal, shell, "Terminal opened from an app"))
    }

    /// Close the terminals e-ink readers opened that their reader may no
    /// longer use (`may_use` asks its live record: unpaired, lowered, or
    /// its terminal grant withdrawn). The owner's terminals stay.
    pub(crate) fn close_lost(&self, may_use: impl Fn(&Principal) -> bool) {
        let lost: Vec<(String, Option<String>)> = {
            let mut readers = lock(&self.readers);
            let mut lost = Vec::new();
            readers.retain(|id, opener| {
                let keep = may_use(opener);
                if !keep {
                    lost.push((id.clone(), opener.device_id.clone()));
                }
                keep
            });
            lost
        };
        for (id, device) in lost {
            self.forget_reader(&id);
            if self
                .registry
                .close(&ShellId::from_string(id.as_str()))
                .is_ok()
            {
                info!(
                    shell = %id,
                    device = device.as_deref().unwrap_or(LOCAL_DEVICE),
                    "Closed a terminal its e-ink device may no longer use"
                );
            }
        }
    }

    /// Restore persisted e-ink reader ownership for terminals that survived a
    /// daemon restart, closing any whose owning device lost terminal access.
    pub(crate) async fn adopt_readers(&self, pairing: &crate::pairing::Pairing) {
        let Some(log) = self.log.clone() else {
            return;
        };
        let rows = match log.list_shell_readers().await {
            Ok(rows) => rows,
            Err(error) => {
                debug!(%error, "Could not load persisted reader terminal owners");
                return;
            }
        };
        for (shell_id, device_id) in rows {
            let running = self
                .registry
                .get(&ShellId::from_string(shell_id.as_str()))
                .is_some_and(|info| info.running());
            if !running {
                let _ = log.delete_shell_reader(&shell_id).await;
                continue;
            }
            let allowed = pairing
                .active_principal(&device_id)
                .await
                .filter(|p| pairing.may_use_terminals_now(p));
            if let Some(principal) = allowed {
                lock(&self.readers).insert(shell_id, principal);
            } else {
                let _ = log.delete_shell_reader(&shell_id).await;
                if self
                    .registry
                    .close(&ShellId::from_string(shell_id.as_str()))
                    .is_ok()
                {
                    info!(
                        shell = %shell_id,
                        device = %device_id,
                        "Closed a surviving terminal its e-ink device may no longer use"
                    );
                }
            }
        }
    }

    /// Close reader terminals using live persisted device records too, so an
    /// e-ink reader that has not signed back in after a restart still loses its
    /// surviving terminals when its access is revoked or lowered.
    pub(crate) async fn close_lost_live(&self, pairing: &crate::pairing::Pairing) {
        let entries: Vec<(String, Principal)> = lock(&self.readers)
            .iter()
            .map(|(id, p)| (id.clone(), p.clone()))
            .collect();
        let mut allowed_devices: HashMap<String, bool> = HashMap::new();
        for (_, opener) in &entries {
            if let Some(device_id) = opener.device_id.as_deref()
                && !allowed_devices.contains_key(device_id)
            {
                let allowed = pairing
                    .active_principal(device_id)
                    .await
                    .is_some_and(|p| pairing.may_use_terminals_now(&p));
                allowed_devices.insert(device_id.to_owned(), allowed);
            }
        }
        self.close_lost(|opener| {
            let live_ok = opener
                .device_id
                .as_deref()
                .and_then(|id| allowed_devices.get(id).copied())
                .unwrap_or(true);
            live_ok && pairing.may_use_terminals_now(opener)
        });
    }

    /// `attach_shell`: a running shell, resized to this terminal, and a
    /// ticket for its socket.
    pub fn attach(
        &self,
        principal: &Principal,
        shell_id: &str,
        cols: u16,
        rows: u16,
    ) -> Result<CommandResult, ProtocolError> {
        let id = ShellId::from_string(shell_id);
        let shell = self
            .registry
            .get(&id)
            .ok_or_else(|| refusal(ShellError::NotFound))?;
        let before = (shell.cols, shell.rows);
        let _ = self.registry.resize(&id, cols, rows);
        let shell = self.registry.get(&id).unwrap_or(shell);
        // The screens already on it draw it at its new size.
        if (shell.cols, shell.rows) != before {
            let _ = self.resized.send(id.to_string());
        }
        Ok(self.opened(principal, shell, "Shell attached from an app"))
    }

    /// `shell_opened` for `shell`, with a fresh ticket for its socket.
    fn opened(&self, principal: &Principal, shell: ShellInfo, what: &str) -> CommandResult {
        let ticket = format!("tkt_{}", uuid::Uuid::new_v4().simple());
        let mut tickets = lock(&self.tickets);
        // Unused ones go when they expire, and a shell keeps only its
        // latest few: asking again and again never grows the list.
        let now = Instant::now();
        tickets.retain(|t| t.expires > now);
        let id = shell.id.to_string();
        let mine = tickets.iter().filter(|t| t.shell_id == id).count();
        if mine >= TICKETS_PER_SHELL
            && let Some(oldest) = tickets.iter().position(|t| t.shell_id == id)
        {
            tickets.remove(oldest);
        }
        tickets.push(Ticket {
            hash: sha(&ticket),
            shell_id: shell.id.to_string(),
            expires: Instant::now() + TICKET_TTL,
            revoked: principal.revoked.clone(),
            size: (shell.cols, shell.rows),
        });
        info!(
            shell = %shell.id,
            device = principal.device_id.as_deref().unwrap_or(LOCAL_DEVICE),
            "{what}"
        );
        CommandResult::ShellOpened {
            transport: ShellTransport {
                url: format!("/client/v1/shells/{}/ws", shell.id),
                ticket,
            },
            shell: wire_shell(&shell),
        }
    }

    /// `list_terminals`: the owner's own terminals, the newest first.
    pub fn terminals(&self) -> Vec<wire::ShellInfo> {
        let mut all: Vec<ShellInfo> = self
            .registry
            .list()
            .into_iter()
            .filter(ShellInfo::standalone)
            .collect();
        all.sort_by_key(|t| std::cmp::Reverse(t.started_ms));
        all.iter().map(wire_shell).collect()
    }

    /// One of the owner's own terminals; a conversation's shell is not one.
    fn terminal(&self, shell_id: &str) -> Result<(ShellId, ShellInfo), ProtocolError> {
        let id = ShellId::from_string(shell_id);
        let info = self
            .registry
            .get(&id)
            .filter(ShellInfo::standalone)
            .ok_or_else(|| refusal(ShellError::NotFound))?;
        Ok((id, info))
    }

    /// `read_terminal`: its screen as text, with what scrolled above it.
    pub fn read_terminal(&self, shell_id: &str) -> Result<CommandResult, ProtocolError> {
        let (id, info) = self.terminal(shell_id)?;
        let text = self.registry.screen(&id, SCREEN_ABOVE).map_err(refusal)?;
        let above = u32::try_from(text.above.len()).unwrap_or(u32::MAX);
        let mut lines = text.above;
        lines.extend(text.screen);
        Ok(CommandResult::TerminalScreen {
            screen: wire::TerminalScreen {
                shell: wire_shell(&info),
                lines,
                cursor_line: above.saturating_add(u32::from(text.cursor.0)),
                cursor_column: text.cursor.1,
                full_screen: text.full_screen,
            },
        })
    }

    /// `type_in_terminal`: a line (then Enter) or a key, then its screen
    /// a moment after. Nothing typed is logged.
    pub async fn type_in_terminal(
        &self,
        principal: &Principal,
        shell_id: &str,
        input: wire::TerminalInput,
    ) -> Result<CommandResult, ProtocolError> {
        let (id, _) = self.terminal(shell_id)?;
        let data = match input {
            wire::TerminalInput::Line { text } => {
                if text.chars().count() > MAX_LINE || text.chars().any(char::is_control) {
                    return Err(ProtocolError::new(
                        ErrorCode::Invalid,
                        "Send one line of text, without control characters",
                    ));
                }
                format!("{text}\r")
            }
            wire::TerminalInput::Key { key } => key
                .bytes()
                .ok_or_else(|| ProtocolError::new(ErrorCode::Invalid, "Unknown key"))?
                .to_string(),
            wire::TerminalInput::Unknown => {
                return Err(ProtocolError::new(ErrorCode::Invalid, "Unknown input"));
            }
        };
        let registry = self.registry.clone();
        let write_id = id.clone();
        tokio::task::spawn_blocking(move || registry.write(&write_id, &data))
            .await
            .map_err(|e| {
                ProtocolError::new(ErrorCode::Internal, format!("Shell write task failed: {e}"))
            })?
            .map_err(refusal)?;
        info!(
            shell = %id,
            device = principal.device_id.as_deref().unwrap_or(LOCAL_DEVICE),
            "Typed into a terminal as text"
        );
        // Long enough for most programs to answer; the client can read
        // again for the rest.
        tokio::time::sleep(SETTLE).await;
        self.read_terminal(shell_id)
    }

    /// `close_shell`.
    pub fn close(&self, shell_id: &str) -> Result<CommandResult, ProtocolError> {
        self.registry
            .close(&ShellId::from_string(shell_id))
            .map_err(refusal)?;
        lock(&self.readers).remove(shell_id);
        self.forget_reader(shell_id);
        Ok(CommandResult::Reply {
            text: "The shell was closed".into(),
        })
    }

    fn redeem(&self, shell_id: &str, ticket: &str) -> Option<(CancellationToken, (u16, u16))> {
        let hash = sha(ticket);
        let now = Instant::now();
        let mut tickets = lock(&self.tickets);
        tickets.retain(|t| t.expires > now);
        let index = tickets
            .iter()
            .position(|t| t.hash == hash && t.shell_id == shell_id)?;
        let ticket = tickets.swap_remove(index);
        (!ticket.revoked.is_cancelled()).then_some((ticket.revoked, ticket.size))
    }

    /// Socket `socket`, on a screen of `size` cells, holds shell `id`'s size
    /// now (it attached, or typed): the shell takes that size. Returns whether
    /// the mirror changed immediately. Hosted resizes complete later; their
    /// ShellOutput::Resized event drives the redraw after acknowledgement.
    pub(crate) fn hold_size(&self, id: &ShellId, socket: u64, size: (u16, u16)) -> bool {
        lock(&self.sized_by).insert(id.to_string(), socket);
        self.seen(id, socket, size, true);
        let now = |d: &Self| d.registry.get(id).map(|i| (i.cols, i.rows));
        let before = now(self);
        let _ = self.registry.resize(id, size.0, size.1);
        let changed = now(self) != before;
        if changed {
            let _ = self.resized.send(id.to_string());
        }
        changed
    }

    /// Note socket `socket`'s screen size on shell `id`; `held` moves it
    /// to the end, as the screen that held the size most recently.
    pub(crate) fn seen(&self, id: &ShellId, socket: u64, size: (u16, u16), held: bool) {
        let mut screens = lock(&self.screens);
        let list = screens.entry(id.to_string()).or_default();
        let at = list.iter().position(|(s, _)| *s == socket);
        match at {
            Some(i) if held => {
                list.remove(i);
                list.push((socket, size));
            }
            Some(i) => list[i].1 = size,
            None if held => list.push((socket, size)),
            None => list.insert(0, (socket, size)),
        }
    }

    /// Socket `socket` left shell `id`. When it held the size, the screen
    /// that held it before takes it back (a phone that typed leaves, and
    /// the computer's terminal is as wide as its window again).
    pub(crate) fn leave(&self, id: &ShellId, socket: u64) {
        let next = {
            let mut screens = lock(&self.screens);
            let Some(list) = screens.get_mut(id.as_str()) else {
                return;
            };
            list.retain(|(s, _)| *s != socket);
            let next = list.last().copied();
            if list.is_empty() {
                screens.remove(id.as_str());
            }
            next
        };
        let mut sized_by = lock(&self.sized_by);
        if sized_by.get(id.as_str()) != Some(&socket) {
            return;
        }
        match next {
            Some((other, size)) => {
                sized_by.insert(id.to_string(), other);
                drop(sized_by);
                let _ = self.registry.resize(id, size.0, size.1);
                let _ = self.resized.send(id.to_string());
                let _ = self.handed.send((id.to_string(), other));
            }
            None => {
                sized_by.remove(id.as_str());
            }
        }
    }

    /// Whether socket `socket` holds shell `id`'s size.
    pub(crate) fn holds_size(&self, id: &ShellId, socket: u64) -> bool {
        lock(&self.sized_by).get(id.as_str()) == Some(&socket)
    }

    /// A number for a new screen on a shell (a socket, an SSH session).
    #[cfg(feature = "ssh")]
    pub(crate) fn next_screen(&self) -> u64 {
        self.sockets
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    }

    /// Told when a screen holds its shell's size again (shell id, screen).
    #[cfg(feature = "ssh")]
    pub(crate) fn handed(&self) -> broadcast::Receiver<(String, u64)> {
        self.handed.subscribe()
    }

    /// Publish the registry's changes as events.
    pub(crate) fn spawn_pump(self: &Arc<Self>, publisher: Publisher) {
        let desk = Arc::downgrade(self);
        let mut changes = self.registry.subscribe();
        tokio::spawn(async move {
            loop {
                let change = changes.recv().await;
                let Some(desk) = desk.upgrade() else { return };
                match change {
                    Ok(ShellChange::Updated(info)) => {
                        if !info.running() {
                            lock(&desk.readers).remove(info.id.as_str());
                            desk.forget_reader(info.id.as_str());
                        }
                        publisher.publish(
                            conversation(&info.session_id),
                            Event::ShellUpdated {
                                shell: wire_shell(&info),
                            },
                        );
                    }
                    Ok(ShellChange::Closed { id, session_id }) => {
                        lock(&desk.readers).remove(id.as_str());
                        desk.forget_reader(id.as_str());
                        publisher.publish(
                            conversation(&session_id),
                            Event::ShellClosed {
                                shell_id: id.to_string(),
                                session_id,
                            },
                        );
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => {
                        for info in desk.registry.list() {
                            publisher.publish(
                                conversation(&info.session_id),
                                Event::ShellUpdated {
                                    shell: wire_shell(&info),
                                },
                            );
                        }
                    }
                    Err(broadcast::error::RecvError::Closed) => return,
                }
            }
        });
    }
}

/// The conversation a shell's event belongs to; `None` for a terminal of
/// the owner's own, which belongs to none.
fn conversation(session_id: &str) -> Option<String> {
    (!session_id.is_empty()).then(|| session_id.to_owned())
}

/// `GET /client/v1/shells/{shell_id}/ws`.
pub(crate) async fn shell_socket(
    State(gateway): State<Arc<ClientGateway>>,
    UrlPath(shell_id): UrlPath<String>,
    upgrade: WebSocketUpgrade,
) -> Response {
    upgrade
        .max_message_size(MAX_CLIENT_MESSAGE)
        .on_upgrade(move |socket| async move {
            let Some(desk) = gateway.shell_desk() else {
                return;
            };
            if let Err(error) = run_shell(desk, socket, shell_id).await {
                debug!(%error, "Shell socket closed");
            }
        })
}

async fn send(socket: &mut WebSocket, message: &ShellServerMessage) -> anyhow::Result<()> {
    socket
        .send(Message::Text(serde_json::to_string(message)?.into()))
        .await?;
    Ok(())
}

async fn close_with(socket: &mut WebSocket, reason: &str) -> anyhow::Result<()> {
    let _ = send(
        socket,
        &ShellServerMessage::Closed {
            reason: reason.to_string(),
        },
    )
    .await;
    let _ = socket.send(Message::Close(None)).await;
    Ok(())
}

async fn run_shell(
    desk: Arc<ShellDesk>,
    mut socket: WebSocket,
    shell_id: String,
) -> anyhow::Result<()> {
    let auth = match tokio::time::timeout(AUTH_WITHIN, socket.recv()).await {
        Ok(Some(Ok(Message::Text(text)))) => serde_json::from_str::<ShellClientMessage>(&text).ok(),
        _ => None,
    };
    let Some(ShellClientMessage::Auth { ticket }) = auth else {
        return close_with(&mut socket, "Send the ticket first").await;
    };
    let Some((revoked, size)) = desk.redeem(&shell_id, &ticket) else {
        return close_with(&mut socket, "That ticket is not valid").await;
    };
    let id = ShellId::from_string(shell_id);
    let Some(shell) = desk.registry.get(&id) else {
        return close_with(&mut socket, "That shell has ended").await;
    };
    send(
        &mut socket,
        &ShellServerMessage::Ready {
            shell: wire_shell(&shell),
        },
    )
    .await?;
    let me = desk
        .sockets
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let pumped = pump(&desk, &mut socket, &id, revoked, me, size).await;
    // However the socket ended, its screen no longer shows the shell.
    desk.leave(&id, me);
    close_with(&mut socket, pumped?).await
}

/// Tell the socket shell `id`'s size when it is not the one it was told.
async fn tell_size(
    desk: &ShellDesk,
    socket: &mut WebSocket,
    id: &ShellId,
    told: &mut Option<(u16, u16)>,
) -> anyhow::Result<()> {
    let Some(size) = desk.registry.get(id).map(|i| (i.cols, i.rows)) else {
        return Ok(());
    };
    if *told != Some(size) {
        *told = Some(size);
        send(
            socket,
            &ShellServerMessage::Size {
                cols: size.0,
                rows: size.1,
            },
        )
        .await?;
    }
    Ok(())
}

/// Coalesce only contiguous output. Any discontinuity discards the partial
/// batch: a fresh atomic snapshot replaces it, including bytes already read.
pub(crate) fn output_batch(
    first: Result<ShellOutput, broadcast::error::RecvError>,
    output: &mut broadcast::Receiver<ShellOutput>,
    limit: usize,
) -> Result<ShellOutput, broadcast::error::RecvError> {
    use broadcast::error::{RecvError, TryRecvError};
    let mut data = match first? {
        ShellOutput::Data(data) => data.to_string(),
        event => return Ok(event),
    };
    while data.len() < limit {
        match output.try_recv() {
            Ok(ShellOutput::Data(more)) => data.push_str(&more),
            // A resize after consumed data also needs the scrollback replay:
            // a screen-only redraw would lose lines from the discarded batch.
            Ok(ShellOutput::Resized { .. } | ShellOutput::Resync) => {
                return Ok(ShellOutput::Resync);
            }
            Err(TryRecvError::Lagged(skipped)) => return Err(RecvError::Lagged(skipped)),
            Err(TryRecvError::Empty | TryRecvError::Closed) => break,
        }
    }
    Ok(ShellOutput::Data(data.into()))
}

/// The shell's output to the socket and the owner's typing to the shell,
/// until one side goes. Returns why it ended.
async fn pump(
    desk: &Arc<ShellDesk>,
    socket: &mut WebSocket,
    id: &ShellId,
    revoked: CancellationToken,
    me: u64,
    size: (u16, u16),
) -> anyhow::Result<&'static str> {
    // This screen's size, and whether it holds the shell's: attaching sized
    // the shell to it. Another screen that attaches or types takes the size
    // over; this one then watches until its owner types here again, or the
    // screen that took it leaves.
    let mut mine = size;
    lock(&desk.sized_by).insert(id.to_string(), me);
    desk.seen(id, me, mine, true);
    let mut handed = desk.handed.subscribe();
    let mut resized_rx = desk.resized.subscribe();
    // The shell's size as this screen was last told it.
    let mut told: Option<(u16, u16)> = None;
    let mut changes = desk.registry.subscribe();
    let mut ping = tokio::time::interval_at(Instant::now() + PING_EVERY, PING_EVERY);
    let mut heard = Instant::now();
    let mut ended_sent = false;
    // After a resize the app keeps its scrollback and gets the screen.
    let mut resized = false;
    'attach: loop {
        let attached = if std::mem::take(&mut resized) {
            desk.registry.redraw(id)
        } else {
            desk.registry.attach(id)
        };
        let Ok(mut attached) = attached else {
            return Ok("The shell was closed");
        };
        // Size must precede the snapshot drawn at those dimensions.
        tell_size(desk, socket, id, &mut told).await?;
        if !attached.backlog.is_empty() {
            send(
                socket,
                &ShellServerMessage::Output {
                    data: std::mem::take(&mut attached.backlog),
                },
            )
            .await?;
        }
        if !ended_sent && let Some(info) = desk.registry.get(id).filter(|i| !i.running()) {
            ended_sent = true;
            send(
                socket,
                &ShellServerMessage::Ended {
                    exit_code: info.exit_code,
                },
            )
            .await?;
        }
        loop {
            tokio::select! {
                () = revoked.cancelled() => return Ok("This device was signed out"),
                out = attached.output.recv() => match output_batch(out, &mut attached.output, MAX_OUTPUT_MESSAGE) {
                    Ok(ShellOutput::Data(data)) => {
                        send(socket, &ShellServerMessage::Output { data: data.to_string() }).await?;
                    }
                    Ok(ShellOutput::Resync) | Err(broadcast::error::RecvError::Lagged(_)) => {
                        send(socket, &ShellServerMessage::Reset).await?;
                        continue 'attach;
                    }
                    Ok(ShellOutput::Resized { .. }) => {
                        // Hosted resize completes asynchronously. Only now is
                        // the mirror ready for a redraw at its new size.
                        resized = true;
                        continue 'attach;
                    }
                    Err(broadcast::error::RecvError::Closed) => {
                        return Ok("The shell was closed");
                    }
                },
                shell = resized_rx.recv() => match shell {
                    Ok(shell) if shell == id.as_str() => {
                        tell_size(desk, socket, id, &mut told).await?;
                    }
                    Ok(_) | Err(broadcast::error::RecvError::Lagged(_)) => {
                        tell_size(desk, socket, id, &mut told).await?;
                    }
                    Err(broadcast::error::RecvError::Closed) => return Ok("The daemon stopped"),
                },
                back = handed.recv() => match back {
                    // The size came back to this screen: draw it again.
                    Ok((shell, socket)) if socket == me && shell == id.as_str() => {
                        resized = true;
                        continue 'attach;
                    }
                    Ok(_) | Err(broadcast::error::RecvError::Lagged(_)) => {}
                    Err(broadcast::error::RecvError::Closed) => return Ok("The daemon stopped"),
                },
                change = changes.recv() => match change {
                    Ok(ShellChange::Updated(info)) if info.id == *id && !info.running() => {
                        if !ended_sent {
                            ended_sent = true;
                            send(socket, &ShellServerMessage::Ended { exit_code: info.exit_code })
                                .await?;
                        }
                    }
                    Ok(ShellChange::Closed { id: gone, .. }) if gone == *id => {
                        return Ok("The shell was closed");
                    }
                    Ok(_) | Err(broadcast::error::RecvError::Lagged(_)) => {}
                    Err(broadcast::error::RecvError::Closed) => return Ok("The daemon stopped"),
                },
                message = socket.recv() => {
                    heard = Instant::now();
                    let text = match message {
                        Some(Ok(Message::Text(text))) => text,
                        Some(Ok(Message::Close(_))) | None | Some(Err(_)) => {
                            return Ok("The app closed the shell");
                        }
                        Some(Ok(_)) => continue,
                    };
                    match serde_json::from_str::<ShellClientMessage>(&text) {
                        Ok(ShellClientMessage::Input { data }) => {
                            // The screen typed on takes the size: what the
                            // program draws next fits the screen in use.
                            let taken = if !desk.holds_size(id, me) {
                                let desk_for_size = desk.clone();
                                let id_for_size = id.clone();
                                tokio::task::spawn_blocking(move || {
                                    desk_for_size.hold_size(&id_for_size, me, mine)
                                })
                                .await
                                .unwrap_or(false)
                            } else {
                                false
                            };
                            let registry_for_write = desk.registry.clone();
                            let id_for_write = id.clone();
                            if let Ok(Err(error)) = tokio::task::spawn_blocking(move || {
                                registry_for_write.write(&id_for_write, &data)
                            })
                            .await
                            {
                                debug!(%error, "Typing into a shell failed");
                            }
                            if taken {
                                resized = true;
                                continue 'attach;
                            }
                        }
                        Ok(ShellClientMessage::Resize { cols, rows }) => {
                            // A new size moves rows between the screen and
                            // the scrollback, and the app's terminal does
                            // not move them as the shell's does (growing,
                            // it adds blank rows where the shell's brings
                            // lines back): from then on a program that
                            // places its cursor would draw on the wrong
                            // rows. So the app's screen is drawn again from
                            // the shell's at the new size.
                            // A screen that only watches keeps its new size
                            // for when it types.
                            mine = (cols, rows);
                            desk.seen(id, me, mine, false);
                            if desk.holds_size(id, me) {
                                let desk_for_size = desk.clone();
                                let id_for_size = id.clone();
                                if tokio::task::spawn_blocking(move || {
                                    desk_for_size.hold_size(&id_for_size, me, mine)
                                })
                                .await
                                .unwrap_or(false)
                                {
                                    resized = true;
                                    continue 'attach;
                                }
                            }
                        }
                        Ok(_) | Err(_) => {}
                    }
                }
                _ = ping.tick() => {
                    if heard.elapsed() > QUIET_LIMIT {
                        return Ok("The app stopped answering");
                    }
                    socket.send(Message::Ping(Vec::new().into())).await?;
                }
            }
        }
    }
}

#[cfg(all(test, unix))]
mod reader_terminal_tests {
    use super::*;
    use aidaemon_client_protocol::Scope;

    fn reader(device: &str) -> Principal {
        Principal {
            device_id: Some(device.into()),
            device_name: Some("Synthetic Kindle".into()),
            scopes: vec![Scope::Observe, Scope::Chat, Scope::Approve, Scope::Terminal],
            ceiling: Some(aidaemon_client_protocol::Risk::High),
            eink: true,
            revoked: CancellationToken::new(),
        }
    }

    fn open(desk: &ShellDesk, who: &Principal, folder: &Path) -> Result<String, ProtocolError> {
        match desk.open_terminal(who, folder, None, 80, 24)? {
            CommandResult::ShellOpened { shell, .. } => Ok(shell.id),
            other => panic!("expected shell_opened, got {other:?}"),
        }
    }

    /// A reader runs a few terminals at most, the owner is not counted
    /// with it, and a reader that loses terminals loses the ones it
    /// opened, not the owner's or another reader's.
    #[test]
    fn a_reader_runs_a_few_terminals_and_loses_them_with_its_access() {
        let folder = tempfile::tempdir().unwrap();
        let desk = ShellDesk::new(ShellRegistry::new(aidaemon_shells::ShellsConfig::default()));
        let kindle = reader("dv-synthetic-kindle");
        let other = reader("dv-synthetic-other");
        let mine: Vec<String> = (0..READER_TERMINALS)
            .map(|_| open(&desk, &kindle, folder.path()).unwrap())
            .collect();
        let refused = open(&desk, &kindle, folder.path()).unwrap_err();
        assert_eq!(refused.code, ErrorCode::RateLimited);
        let owners = open(&desk, &Principal::owner(), folder.path()).unwrap();
        let others = open(&desk, &other, folder.path()).unwrap();

        kindle.revoked.cancel();
        desk.close_lost(|p| !p.revoked.is_cancelled());
        let running = |id: &str| {
            desk.registry()
                .get(&ShellId::from_string(id))
                .is_some_and(|i| i.running())
        };
        assert!(mine.iter().all(|id| !running(id)), "the reader's closed");
        assert!(running(&owners), "the owner's stays");
        assert!(running(&others), "another reader's stays");
        for id in [owners, others] {
            let _ = desk.close(&id);
        }
    }

    /// Surviving terminals retain their e-ink reader quota and revocation
    /// cleanup across a daemon restart (a fresh `ShellDesk` backed by the same
    /// SQLite event log and surviving `ShellRegistry`).
    #[tokio::test]
    async fn reader_terminal_ownership_survives_restart_and_honors_revocation() {
        let folder = tempfile::tempdir().unwrap();
        let pool = sqlx::SqlitePool::connect("sqlite::memory:").await.unwrap();
        let log = SqliteClientEventLog::open(pool).await.unwrap();
        let pairing = crate::pairing::Pairing::new(
            log.clone(),
            None,
            crate::PublicUrl {
                endpoints: aidaemon_core::EndpointSource::fixed(Vec::new()),
                fallback: "http://127.0.0.1:0".into(),
            },
            aidaemon_client_protocol::Risk::Low,
            "synthetic-fingerprint".into(),
        );
        let device_id = pairing
            .add_bridge_device("Synthetic Kindle", b"synthetic-pubkey-1")
            .await
            .unwrap();
        pairing.set_eink_terminal(&device_id, true).await.unwrap();
        let kindle = pairing.active_principal(&device_id).await.unwrap();

        let registry = ShellRegistry::new(aidaemon_shells::ShellsConfig::default());
        let first_desk = ShellDesk::with_log(registry.clone(), log.clone());
        let opened: Vec<String> = (0..READER_TERMINALS)
            .map(|_| open(&first_desk, &kindle, folder.path()).unwrap())
            .collect();
        // Let the spawned DB inserts settle.
        tokio::time::sleep(Duration::from_millis(50)).await;

        // Simulate daemon restart: brand-new ShellDesk with empty in-memory maps
        // adopting the surviving registry and persisted ownership rows.
        let restarted_desk = ShellDesk::with_log(registry.clone(), log.clone());
        restarted_desk.adopt_readers(&pairing).await;

        let refused = open(&restarted_desk, &kindle, folder.path()).unwrap_err();
        assert_eq!(refused.code, ErrorCode::RateLimited);

        // Revoking the reader's terminal grant before it ever signs back in
        // must still close its surviving terminals.
        pairing.set_eink_terminal(&device_id, false).await.unwrap();
        restarted_desk.close_lost_live(&pairing).await;

        for id in opened {
            assert!(
                !registry
                    .get(&ShellId::from_string(&id))
                    .is_some_and(|i| i.running()),
                "surviving terminal {id} should have closed after grant removal"
            );
        }
    }
}

#[cfg(test)]
mod output_batch_tests {
    use super::*;

    #[tokio::test]
    async fn lag_mid_coalescing_discards_the_successfully_received_prefix() {
        let (tx, mut rx) = broadcast::channel(2);
        tx.send(ShellOutput::Data("partial escape: \x1b[".into()))
            .unwrap();
        let first = rx.recv().await;
        // The producer overtakes the receiver after recv succeeds but before
        // try_recv runs, exactly where treating every error as Empty loses it.
        for _ in 0..3 {
            tx.send(ShellOutput::Data("newer".into())).unwrap();
        }
        assert!(matches!(
            output_batch(first, &mut rx, 1024),
            Err(broadcast::error::RecvError::Lagged(_))
        ));
    }

    #[tokio::test]
    async fn control_events_mid_coalescing_discard_partial_data() {
        for event in [
            ShellOutput::Resync,
            ShellOutput::Resized {
                cols: 100,
                rows: 30,
            },
        ] {
            let (tx, mut rx) = broadcast::channel(4);
            tx.send(ShellOutput::Data("stale".into())).unwrap();
            let first = rx.recv().await;
            tx.send(ShellOutput::Data("also stale".into())).unwrap();
            tx.send(event.clone()).unwrap();
            let batch = output_batch(first, &mut rx, 1024).unwrap();
            match event {
                ShellOutput::Resync => assert!(matches!(batch, ShellOutput::Resync)),
                ShellOutput::Resized { .. } => assert!(matches!(batch, ShellOutput::Resync)),
                ShellOutput::Data(_) => unreachable!(),
            }
        }
    }

    #[tokio::test]
    async fn contiguous_data_is_flushed_even_when_the_sender_closed() {
        let (tx, mut rx) = broadcast::channel(4);
        tx.send(ShellOutput::Data("one".into())).unwrap();
        tx.send(ShellOutput::Data("two".into())).unwrap();
        drop(tx);
        let first = rx.recv().await;
        assert!(matches!(output_batch(first, &mut rx, 1024).unwrap(),
            ShellOutput::Data(data) if data.as_ref() == "onetwo"));
        let first = rx.recv().await;
        assert!(matches!(
            output_batch(first, &mut rx, 1024),
            Err(broadcast::error::RecvError::Closed)
        ));
    }
}

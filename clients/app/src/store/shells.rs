//! The terminal on screen, attached to its conversation's shell (protocol
//! 1.42) or to one of the owner's own terminals (protocol 1.64). One
//! terminal is attached at a time: the one in the details pane, or the
//! Terminal page's. Moving away detaches it; each shell keeps running on
//! the daemon meanwhile, and its output so far comes back when it is
//! attached again.
//!
//! The shell's output never enters a signal: it goes straight to the
//! terminal view's sink, so a busy shell does not rebuild pages.

use std::rc::Rc;

use aidaemon_client_core::client::NEW_TERMINAL;
use aidaemon_client_core::shells::{self, ShellEvent};
use aidaemon_client_protocol::{ShellInfo, ShellTransport};

use super::Store;

/// A shell socket as the link opened it.
pub type ShellLink = super::SocketLink;

/// Where a terminal view takes its shell's events.
pub type ShellSink = Rc<dyn Fn(ShellEvent)>;

/// What the Terminal page shows: a terminal to start, or one by id.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TerminalTarget {
    /// Start one running `program` (`None`: the shell) in `folder`
    /// (`None`: home).
    New {
        program: Option<String>,
        folder: Option<String>,
    },
    /// Attach to this one.
    Id(String),
}

/// The terminal attached now.
pub(super) struct Attached {
    /// What it was opened as: its conversation, a terminal's id, or
    /// [`NEW_TERMINAL`] until the daemon names the new one.
    session_id: String,
    sink: ShellSink,
    link: Option<ShellLink>,
    epoch: u64,
}

/// The socket address of a shell: `transport.url` (a path) on the gateway
/// at `http_base`.
fn socket_url(http_base: &str, transport: &ShellTransport) -> String {
    aidaemon_client_core::surfaces::path_socket_url(http_base, &transport.url)
}

impl Store {
    /// A terminal for conversation `session_id` is laid out at `cols` by
    /// `rows` cells: attach it to the conversation's shell (started in its
    /// folder when none runs). Its events go to `sink`.
    pub fn attach_shell(&self, session_id: &str, cols: u32, rows: u32, sink: ShellSink) {
        let (cols, rows) = self.attach_view(session_id.to_owned(), cols, rows, sink);
        self.act(|c| c.open_shell(session_id, cols, rows));
    }

    /// Detach what was attached and attach a terminal as `key` (what its
    /// shell is opened as); the size in cells the daemon takes.
    fn attach_view(&self, key: String, cols: u32, rows: u32, sink: ShellSink) -> (u16, u16) {
        self.detach_shell();
        let epoch = self.shell_epoch.with(|e| *e) + 1;
        self.shell_epoch.replace(epoch);
        self.shell.replace(Some(Attached {
            session_id: key,
            sink,
            link: None,
            epoch,
        }));
        shells::cells(cols, rows)
    }

    /// The terminal went away (another conversation, another tab).
    pub fn detach_shell(&self) {
        if let Some(attached) = self.shell.replace(None)
            && let Some(link) = attached.link
        {
            (link.close)();
        }
    }

    /// The terminal of conversation `session_id` went away: detach it,
    /// unless another conversation's has taken its place already.
    pub fn detach_shell_of(&self, session_id: &str) {
        let mine = self
            .shell
            .with(|a| a.as_ref().is_some_and(|a| a.session_id == session_id));
        if mine {
            self.detach_shell();
        }
    }

    /// The daemon opened the shell: connect the attached terminal to it.
    /// A new terminal takes the id the daemon gave it.
    pub(super) fn connect_shell(
        &self,
        session_id: &str,
        shell_id: &str,
        transport: &ShellTransport,
    ) {
        let epoch = self.shell.with(|attached| {
            let a = attached
                .as_mut()
                .filter(|a| a.session_id == session_id && a.link.is_none())?;
            if session_id == NEW_TERMINAL {
                a.session_id = shell_id.to_owned();
            }
            Some(a.epoch)
        });
        let Some(epoch) = epoch else {
            return;
        };
        if session_id == NEW_TERMINAL {
            self.terminal_target
                .replace(Some(TerminalTarget::Id(shell_id.to_owned())));
            self.terminal_shown.set(Some(shell_id.to_owned()));
        }
        let base = self.gateway_base.with(|b| b.clone());
        let url = socket_url(&base, transport);
        crate::link::open_shell(*self, epoch, url, transport.ticket.clone());
    }

    /// The link opened the socket of opening `epoch`.
    pub fn shell_attached(&self, epoch: u64, link: ShellLink) {
        let stale = self.shell.with(|attached| match attached {
            Some(a) if a.epoch == epoch => {
                if let Some(old) = a.link.replace(link) {
                    (old.close)();
                }
                None
            }
            _ => Some(link),
        });
        if let Some(link) = stale {
            (link.close)();
        }
    }

    /// Something came on the socket of opening `epoch`.
    pub fn shell_event(&self, epoch: u64, event: ShellEvent) {
        let sink = self.shell.with(|attached| {
            let a = attached.as_mut().filter(|a| a.epoch == epoch)?;
            if matches!(event, ShellEvent::Closed(_)) {
                a.link = None;
            }
            Some(a.sink.clone())
        });
        if let Some(sink) = sink {
            sink(event);
        }
    }

    fn shell_send(&self, text: String) {
        self.shell.with(|attached| {
            if let Some(link) = attached.as_ref().and_then(|a| a.link.as_ref()) {
                (link.send)(text);
            }
        });
    }

    /// What the owner typed into the attached terminal.
    pub fn shell_input(&self, data: &str) {
        self.shell_send(shells::input(data));
    }

    /// The attached terminal's size changed.
    pub fn shell_resize(&self, cols: u32, rows: u32) {
        let (cols, rows) = shells::cells(cols, rows);
        self.shell_send(shells::resize(cols, rows));
    }

    /// End conversation `session_id`'s shell.
    pub fn close_shell(&self, session_id: &str) {
        self.act(|c| c.close_shell(session_id));
    }

    /// Conversation `session_id`'s shell, running or ended (tracked).
    pub fn shell_of(&self, session_id: &str) -> Option<ShellInfo> {
        self.read(|c| c.state.shells.get(session_id).cloned())
    }

    /// The conversations' running shells, the newest first (tracked).
    pub fn conversation_shells(&self) -> Vec<ShellInfo> {
        let mut all: Vec<ShellInfo> = self.read(|c| {
            c.state
                .shells
                .values()
                .filter(|s| s.exit_code.is_none())
                .cloned()
                .collect()
        });
        all.sort_by_key(|s| std::cmp::Reverse(s.started_at_ms));
        all
    }

    /// Why conversation `session_id`'s shell could not open (tracked).
    pub fn shell_error(&self, session_id: &str) -> Option<String> {
        self.read(|c| c.shell_errors.get(session_id).cloned())
    }

    // ----- The owner's own terminals (protocol 1.64) ----------------------

    /// The owner's terminals, the newest first (tracked).
    pub fn terminals(&self) -> Vec<ShellInfo> {
        let mut all: Vec<ShellInfo> = self.read(|c| c.state.terminals.values().cloned().collect());
        all.sort_by_key(|t| std::cmp::Reverse(t.started_at_ms));
        all
    }

    /// Terminal `id`, running or ended (tracked).
    pub fn terminal(&self, id: &str) -> Option<ShellInfo> {
        self.read(|c| c.state.terminals.get(id).cloned())
    }

    /// The Terminal page's terminal, once it has an id (tracked).
    pub fn terminal_shown(&self) -> Option<String> {
        self.terminal_shown.get()
    }

    /// What the Terminal page was opened on (read when it is built).
    pub fn terminal_target(&self) -> Option<TerminalTarget> {
        self.terminal_target.with(|t| t.clone())
    }

    /// Each opening of the Terminal page (tracked): a new view each time.
    pub fn terminal_view(&self) -> u64 {
        self.terminal_view.get()
    }

    /// Show terminal `id` on the Terminal page.
    pub fn open_terminal(&self, id: &str) {
        self.terminal_target
            .replace(Some(TerminalTarget::Id(id.to_owned())));
        self.terminal_shown.set(Some(id.to_owned()));
        self.show_terminal_page();
    }

    /// Start a terminal with what the new screen chose, on the Terminal
    /// page. This device remembers the choice for the next one.
    pub fn start_terminal(&self) {
        let program = self.terminal_program.get_untracked();
        let folder = self.terminal_folder.get_untracked();
        let _ = nsh_core::storage::Storage::set_item(
            super::TERMINAL_PROGRAM_KEY,
            program.clone().unwrap_or_default(),
        );
        let _ = nsh_core::storage::Storage::set_item(
            super::TERMINAL_FOLDER_KEY,
            folder.clone().unwrap_or_default(),
        );
        self.terminal_target
            .replace(Some(TerminalTarget::New { program, folder }));
        self.terminal_shown.set(None);
        self.show_terminal_page();
    }

    fn show_terminal_page(&self) {
        crate::ui::motion::next_layout();
        self.close_panes();
        self.terminal_view.update(|v| *v += 1);
        self.page.set(super::Page::Terminal);
    }

    /// The Terminal page's view is laid out at `cols` by `rows`: attach it
    /// to `target` (starting it when new). Its events go to `sink`.
    pub fn attach_terminal(&self, target: &TerminalTarget, cols: u32, rows: u32, sink: ShellSink) {
        let key = match target {
            TerminalTarget::New { .. } => NEW_TERMINAL.to_owned(),
            TerminalTarget::Id(id) => id.clone(),
        };
        let (cols, rows) = self.attach_view(key, cols, rows, sink);
        match target {
            TerminalTarget::New { program, folder } => {
                self.act(|c| c.open_terminal(program.as_deref(), folder.as_deref(), cols, rows))
            }
            TerminalTarget::Id(id) => self.act(|c| c.attach_terminal(id, cols, rows)),
        }
    }

    /// End terminal `id`.
    pub fn close_terminal(&self, id: &str) {
        self.act(|c| c.close_terminal(id));
    }

    /// Why the Terminal page's terminal could not open (tracked).
    pub fn terminal_error(&self) -> Option<String> {
        let key = self
            .terminal_shown
            .get()
            .unwrap_or_else(|| NEW_TERMINAL.to_owned());
        self.read(|c| c.shell_errors.get(&key).cloned())
    }

    /// Whether the new screen starts a terminal (tracked).
    pub fn new_is_terminal(&self) -> bool {
        self.new_terminal.get()
    }

    /// Choose Terminal on the new screen, and ask what it can run.
    pub fn place_terminal(&self) {
        self.new_terminal.set(true);
        self.act(|c| c.refresh_terminal_options());
    }

    /// Ask what a new terminal can run and where (also names terminals'
    /// programs).
    pub fn refresh_terminal_options(&self) {
        self.act(|c| c.refresh_terminal_options());
    }

    /// Leave Terminal on the new screen (Chat or Code was chosen).
    pub fn leave_terminal(&self) {
        self.new_terminal.set(false);
    }

    /// What a new terminal can run and where (tracked).
    pub fn terminal_options(
        &self,
    ) -> aidaemon_client_core::client::Read<aidaemon_client_protocol::TerminalOptions> {
        self.read(|c| c.terminal_options.clone())
    }

    /// What a new terminal runs (`None`: the shell) (tracked).
    pub fn terminal_program(&self) -> Option<String> {
        self.terminal_program.get()
    }

    pub fn set_terminal_program(&self, program: Option<String>) {
        self.terminal_program.set(program);
    }

    /// Where a new terminal starts (`None`: home) (tracked).
    pub fn terminal_folder(&self) -> Option<String> {
        self.terminal_folder.get()
    }

    pub fn set_terminal_folder(&self, folder: Option<String>) {
        self.terminal_folder.set(folder);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shell_socket_is_on_the_gateway_s_origin() {
        let transport = ShellTransport {
            url: "/client/v1/shells/sh_1/ws".into(),
            ticket: "tkt".into(),
        };
        assert_eq!(
            socket_url("https://daemon.example.invalid/", &transport),
            "wss://daemon.example.invalid/client/v1/shells/sh_1/ws"
        );
        assert_eq!(
            socket_url("http://127.0.0.1:8788", &transport),
            "ws://127.0.0.1:8788/client/v1/shells/sh_1/ws"
        );
    }
}

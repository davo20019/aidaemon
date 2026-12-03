//! The details' Terminal tab: the conversation's shell, which the owner and
//! the agent share. It starts in the conversation's project folder the
//! first time it is shown and keeps running on the daemon while the owner
//! is in another conversation; coming back shows what it wrote meanwhile.

use std::cell::Cell;
use std::rc::Rc;

use aidaemon_client_core::shells::ShellEvent;
use nsh_base::{Terminal, TerminalApi, TerminalEvent};
use nsh_core::element::ComponentRef;
use nsh_core::prelude::*;

use crate::store::{ShellSink, Store};
use crate::ui::{self, colors};

pub fn terminal_tab(store: Store) -> View {
    view().flex_1().min_h(px(0.0)).child(dynamic(move || {
        let session = store.selected()?;
        Some(untracked(move || shell_view(store, session)))
    }))
}

fn shell_view(store: Store, session: String) -> View {
    // A terminal in a terminal adds nothing: the TUI build points at the
    // others.
    if idiom() == nsh_core::platform::Idiom::Terminal {
        return view().p_4().child(ui::note(
            "The conversation's terminal is in the desktop and web apps.",
        ));
    }
    // Ctrl on the phone's key bar: the next letter goes as its control key.
    let ctrl = signal(false);
    let live = live_terminal(
        store,
        Some(ctrl),
        Rc::new({
            let session = session.clone();
            move |cols, rows, sink| store.attach_shell(&session, cols, rows, sink)
        }),
    );
    {
        let session = session.clone();
        cleanup(move || store.detach_shell_of(&session));
    }
    let LiveTerminal {
        term,
        wrote,
        ended,
        dropped,
        shell,
        bracketed,
        reattach,
        on_event,
    } = live;

    let folder = {
        let session = session.clone();
        move || {
            store
                .shell_of(&session)
                .map(|shell| {
                    if shell.title.is_empty() {
                        shell.folder
                    } else {
                        shell.title
                    }
                })
                .unwrap_or_else(|| "Starting the terminal".to_owned())
        }
    };
    let error = {
        let session = session.clone();
        move || store.shell_error(&session)
    };
    let restart = move || reattach();
    let close = {
        let session = session.clone();
        move || store.close_shell(&session)
    };
    view()
        .flex_1()
        .min_h(px(0.0))
        .child(
            view()
                .flex_row()
                .items_center()
                .gap_2()
                .px_3()
                .py_1()
                .child(
                    ui::meta(folder)
                        .flex_1()
                        .min_w(px(0.0))
                        .number_of_lines(1)
                        .font_family(ui::theme::MONO)
                        .text_color(colors::MUTED),
                )
                .child(when(
                    move || ended.get().is_some() || dropped.get().is_some(),
                    move || {
                        let restart = restart.clone();
                        ui::row_action("Start again", restart)
                    },
                ))
                .child(when(
                    move || ended.get().is_none() && dropped.get().is_none(),
                    move || {
                        let close = close.clone();
                        ui::destructive(
                            "End",
                            || "End this terminal?".to_owned(),
                            || {
                                "It stops this conversation's terminal and what it is running."
                                    .to_owned()
                            },
                            "End",
                            close,
                        )
                    },
                )),
        )
        .child(dynamic(move || {
            let line = match (error(), ended.get(), dropped.get()) {
                (Some(why), ..) => why,
                (None, Some(Some(code)), _) => format!("The terminal exited ({code})."),
                (None, Some(None), _) => "The terminal exited".to_owned(),
                (None, None, Some(why)) => format!("Disconnected: {why}."),
                (None, None, None) => return None,
            };
            Some(untracked(move || {
                ui::meta(line)
                    .px_3()
                    .pb_1()
                    .text_color(colors::MUTED)
                    .into_element()
            }))
        }))
        .child(ui::interactive_terminal(
            term,
            wrote,
            shell,
            move |event: &TerminalEvent| on_event(event),
            "The conversation's terminal",
        ))
        .child(when(ui::touch, move || {
            super::terminals::key_bar(store, ctrl, term, bracketed)
        }))
}

/// The smallest terminal a view asks its shell for: a layout smaller than
/// this is a box not really there yet (or any more).
const MIN_COLS: u32 = 20;
const MIN_ROWS: u32 = 4;

/// A terminal view attached to a shell on the daemon, shared by the
/// details' Terminal tab and the Terminal page: its emulator, whether the
/// shell ended or its socket dropped, attaching again, and what the
/// emulator's events do. It attaches through `attach` once laid out (the
/// shell starts or is resized to that size); later sizes resize it. With
/// `ctrl`, a letter typed while it is set goes as its control key.
pub(crate) struct LiveTerminal {
    pub term: ComponentRef<Terminal>,
    /// Counts what the program wrote (and resets), for views that follow it.
    pub wrote: Signal<u64>,
    /// The shell ended, with its exit code when it gave one.
    pub ended: Signal<Option<Option<u32>>>,
    /// The socket closed, and why.
    pub dropped: Signal<Option<String>>,
    /// The shell's size in cells as the daemon last told it (protocol
    /// 1.68): when another screen holds it, this one draws it scaled.
    pub shell: Signal<Option<(u16, u16)>>,
    /// The program asked for bracketed pastes (mode 2004), so a paste goes
    /// to it between `ESC [ 200~` and `ESC [ 201~`.
    pub bracketed: Signal<bool>,
    /// Clear the emulator and attach again.
    pub reattach: Rc<dyn Fn()>,
    pub on_event: Rc<dyn Fn(&TerminalEvent)>,
}

/// How a [`LiveTerminal`] attaches: its size in cells and where its
/// shell's events go.
pub(crate) type Attach = Rc<dyn Fn(u32, u32, ShellSink)>;

pub(crate) fn live_terminal(
    store: Store,
    ctrl: Option<Signal<bool>>,
    attach: Attach,
) -> LiveTerminal {
    let term = component_ref::<Terminal>();
    let wrote = signal(0u64);
    let ended = signal(None::<Option<u32>>);
    let dropped = signal(None::<String>);
    let shell = signal(None::<(u16, u16)>);
    let bracketed = signal(false);
    let modes = Rc::new(std::cell::RefCell::new(PasteMode::default()));
    let attached = Rc::new(Cell::new(false));
    let size = Rc::new(Cell::new((0u32, 0u32)));

    let ready_size = size.clone();
    let sink: ShellSink = Rc::new(move |event| {
        let api = term.api::<TerminalApi>();
        match event {
            ShellEvent::Ready => {
                dropped.set(None);
                // The size it has now: the one it attached with may be a
                // first layout's (a box not laid out yet, one row tall), and
                // a resize before the socket opened went nowhere.
                let (cols, rows) = ready_size.get();
                if cols >= 2 && rows >= 1 {
                    store.shell_resize(cols, rows);
                }
            }
            ShellEvent::Output(data) => {
                if let Some(on) = modes.borrow_mut().scan(&data) {
                    bracketed.set(on);
                }
                if let Some(api) = api {
                    api.write(data);
                }
                wrote.update(|n| *n += 1);
            }
            ShellEvent::Reset => {
                *modes.borrow_mut() = PasteMode::default();
                bracketed.set(false);
                if let Some(api) = api {
                    api.reset();
                }
                wrote.update(|n| *n += 1);
            }
            ShellEvent::Ended(code) => ended.set(Some(code)),
            ShellEvent::Closed(why) => dropped.set(Some(why)),
            ShellEvent::Size(cols, rows) => shell.set(Some((cols, rows))),
        }
    });
    let connect: Rc<dyn Fn()> = {
        let (attached, size) = (attached.clone(), size.clone());
        Rc::new(move || {
            let (cols, rows) = size.get();
            if cols < 2 || rows < 1 {
                return;
            }
            attached.set(true);
            ended.set(None);
            dropped.set(None);
            attach(cols, rows, sink.clone());
        })
    };
    let on_event: Rc<dyn Fn(&TerminalEvent)> = {
        let connect = connect.clone();
        Rc::new(move |event: &TerminalEvent| match event {
            TerminalEvent::Data(data) => match ctrl {
                Some(ctrl) if ctrl.get_untracked() => {
                    ctrl.set(false);
                    store.shell_input(&control_key(data));
                }
                _ => store.shell_input(data),
            },
            // A box collapsed for a moment (the page in the background, a
            // layout not done yet) is no screen: the shell keeps its last
            // real size rather than shrink to a row or two (where a coding
            // agent cannot even draw its input).
            TerminalEvent::Resize(cols, rows) if *cols < MIN_COLS || *rows < MIN_ROWS => {}
            TerminalEvent::Resize(cols, rows) => {
                size.set((*cols, *rows));
                if attached.get() {
                    store.shell_resize(*cols, *rows);
                } else {
                    connect();
                }
            }
            _ => {}
        })
    };
    let reattach: Rc<dyn Fn()> = Rc::new(move || {
        if let Some(api) = term.api::<TerminalApi>() {
            api.reset();
        }
        connect();
    });
    LiveTerminal {
        term,
        wrote,
        ended,
        dropped,
        shell,
        bracketed,
        reattach,
        on_event,
    }
}

/// Follows the program's bracketed-paste mode in its output: the last
/// `ESC [ ? 2004 h` (on) or `l` (off), across chunks that split one.
#[derive(Default)]
pub(crate) struct PasteMode {
    /// The end of the last chunk, which may start a sequence the next ends.
    tail: String,
}

impl PasteMode {
    // Machine format: the DEC private-mode escape sequences for mode 2004.
    const ON: &'static str = "\x1b[?2004h";
    const OFF: &'static str = "\x1b[?2004l";

    /// The mode `data` leaves set, when it sets one.
    pub(crate) fn scan(&mut self, data: &str) -> Option<bool> {
        let text = std::mem::take(&mut self.tail) + data;
        let on = text.rfind(Self::ON);
        let off = text.rfind(Self::OFF);
        let keep = Self::ON.len() - 1;
        let mut cut = text.len().saturating_sub(keep);
        while !text.is_char_boundary(cut) {
            cut += 1;
        }
        self.tail = text[cut..].to_owned();
        match (on, off) {
            (Some(a), Some(b)) => Some(a > b),
            (Some(_), None) => Some(true),
            (None, Some(_)) => Some(false),
            (None, None) => None,
        }
    }
}

/// `text` as a paste: line ends as Enter, between the bracketed-paste
/// markers when the program asked for them.
pub(crate) fn paste_input(text: &str, bracketed: bool) -> String {
    let text = text.replace("\r\n", "\r").replace('\n', "\r");
    if bracketed {
        format!("\x1b[200~{text}\x1b[201~")
    } else {
        text
    }
}

/// `data` as its control key when it is one letter (Ctrl+C is ETX);
/// anything else as it is.
pub(crate) fn control_key(data: &str) -> String {
    let mut chars = data.chars();
    match (chars.next(), chars.next()) {
        (Some(c), None) if c.is_ascii_alphabetic() || "@[\\]^_".contains(c) => {
            char::from((c.to_ascii_uppercase() as u8) & 0x1f).to_string()
        }
        _ => data.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::{PasteMode, control_key, paste_input};

    #[test]
    fn the_paste_mode_follows_the_last_switch_even_split_across_chunks() {
        let mut m = PasteMode::default();
        assert_eq!(m.scan("hello"), None);
        assert_eq!(m.scan("\x1b[?2004h% "), Some(true));
        assert_eq!(m.scan("x\x1b[?20"), None);
        assert_eq!(m.scan("04l"), Some(false));
        assert_eq!(m.scan("\x1b[?2004l\x1b[?2004h"), Some(true));
        // A chunk boundary inside a multibyte character.
        assert_eq!(m.scan("é→"), None);
    }

    #[test]
    fn a_paste_is_bracketed_only_when_asked() {
        assert_eq!(paste_input("a\nb\r\nc", false), "a\rb\rc");
        assert_eq!(paste_input("ls", true), "\x1b[200~ls\x1b[201~");
    }

    #[test]
    fn a_letter_with_ctrl_is_its_control_key() {
        assert_eq!(control_key("c"), "\u{3}");
        assert_eq!(control_key("D"), "\u{4}");
        assert_eq!(control_key("["), "\u{1b}");
        assert_eq!(control_key("ab"), "ab");
    }
}

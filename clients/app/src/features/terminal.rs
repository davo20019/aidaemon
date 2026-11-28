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
use crate::ui::{self, Size, Variant, btn, colors, type_scale};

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
        return view().p_4().child(
            text("The conversation's terminal is in the desktop and web apps.")
                .text_size(px(type_scale::SM))
                .text_color(colors::MUTED),
        );
    }
    let live = live_terminal(
        store,
        None,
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
        ended,
        dropped,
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
                .unwrap_or_else(|| "Starting the shell…".to_owned())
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
                    text(folder)
                        .flex_1()
                        .min_w(px(0.0))
                        .number_of_lines(1)
                        .font_family(ui::theme::MONO)
                        .text_size(px(type_scale::XS))
                        .text_color(colors::MUTED),
                )
                .child(when(
                    move || ended.get().is_some() || dropped.get().is_some(),
                    move || {
                        let restart = restart.clone();
                        btn("Restart", Variant::Ghost, Size::Sm, restart)
                    },
                ))
                .child(when(
                    move || ended.get().is_none() && dropped.get().is_none(),
                    move || {
                        let close = close.clone();
                        btn("End", Variant::Ghost, Size::Sm, close)
                    },
                )),
        )
        .child(dynamic(move || {
            let line = match (error(), ended.get(), dropped.get()) {
                (Some(why), ..) => why,
                (None, Some(Some(code)), _) => format!("The shell exited ({code})."),
                (None, Some(None), _) => "The shell exited.".to_owned(),
                (None, None, Some(why)) => format!("Disconnected: {why}."),
                (None, None, None) => return None,
            };
            Some(untracked(move || {
                text(line)
                    .px_3()
                    .pb_1()
                    .text_size(px(type_scale::XS))
                    .text_color(colors::MUTED)
                    .into_element()
            }))
        }))
        .child(ui::interactive_terminal(
            term,
            move |event: &TerminalEvent| on_event(event),
            "The conversation's terminal",
        ))
        .child(when(ui::touch, move || {
            touch_typing(store, None, Typed::new())
        }))
}

/// A terminal view attached to a shell on the daemon, shared by the
/// details' Terminal tab and the Terminal page: its emulator, whether the
/// shell ended or its socket dropped, attaching again, and what the
/// emulator's events do. It attaches through `attach` once laid out (the
/// shell starts or is resized to that size); later sizes resize it. With
/// `ctrl`, a letter typed while it is set goes as its control key.
pub(crate) struct LiveTerminal {
    pub term: ComponentRef<Terminal>,
    /// The shell ended, with its exit code when it gave one.
    pub ended: Signal<Option<Option<u32>>>,
    /// The socket closed, and why.
    pub dropped: Signal<Option<String>>,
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
    let ended = signal(None::<Option<u32>>);
    let dropped = signal(None::<String>);
    let attached = Rc::new(Cell::new(false));
    let size = Rc::new(Cell::new((0u32, 0u32)));

    let sink: ShellSink = Rc::new(move |event| {
        let api = term.api::<TerminalApi>();
        match event {
            ShellEvent::Ready => dropped.set(None),
            ShellEvent::Output(data) => {
                if let Some(api) = api {
                    api.write(data);
                }
            }
            ShellEvent::Reset => {
                if let Some(api) = api {
                    api.reset();
                }
            }
            ShellEvent::Ended(code) => ended.set(Some(code)),
            ShellEvent::Closed(why) => dropped.set(Some(why)),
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
        ended,
        dropped,
        reattach,
        on_event,
    }
}

/// What the phone typing field holds: what it sent and what it shows,
/// both starting with [`MARK`].
#[derive(Clone, Copy)]
pub(crate) struct Typed {
    sent: Signal<String>,
    shown: Signal<String>,
    composing: Signal<bool>,
}

/// An invisible character the field always starts with, so the phone
/// keyboard's Backspace changes the field (and is sent) even when nothing
/// else is in it: an empty field reports no change for it.
const MARK: char = '\u{200B}';

/// A field this long (in characters) starts afresh after a space, so it
/// never holds much: a field that keeps everything can resend it all.
const KEEP: usize = 32;

impl Typed {
    pub(crate) fn new() -> Self {
        Self {
            sent: signal(MARK.to_string()),
            shown: signal(MARK.to_string()),
            composing: signal(false),
        }
    }

    /// Starts the field afresh (after Enter, a control key, Escape), unless
    /// an input method is mid-word, which a reset would break.
    pub(crate) fn reset(self) {
        if self.composing.get_untracked() {
            return;
        }
        self.sent.set(MARK.to_string());
        self.shown.set(MARK.to_string());
    }
}

/// What turns `before` into `now` in a terminal: a Backspace per character
/// removed after their common start, then the new text.
fn typed_change(before: &str, now: &str) -> String {
    let common = before
        .chars()
        .zip(now.chars())
        .take_while(|(a, b)| a == b)
        .count();
    let gone = before.chars().count() - common;
    let fresh: String = now.chars().skip(common).filter(|c| *c != MARK).collect();
    format!("{}{fresh}", "\u{7f}".repeat(gone))
}

/// A field for typing into a shell on a phone (a phone's browser raises
/// its keyboard only for a field the user taps): each change goes at once,
/// deletions as Backspace, Return as Enter.
pub(crate) fn touch_typing(store: Store, ctrl: Option<Signal<bool>>, typed: Typed) -> View {
    let Typed {
        sent,
        shown,
        composing,
    } = typed;
    let on_change = move |now: &str| {
        let before = sent.get_untracked();
        let held = ctrl.is_some_and(|c| c.get_untracked());
        if held
            && let Some(ctrl) = ctrl
            && let Some(added) = now.strip_prefix(before.as_str())
            && !added.is_empty()
        {
            ctrl.set(false);
            store.shell_input(&control_key(added));
            // A control key is not text: the field starts afresh.
            shown.set(before);
            typed.reset();
            return;
        }
        let change = typed_change(&before, now);
        if !change.is_empty() {
            store.shell_input(&change);
        }
        sent.set(now.to_owned());
        shown.set(now.to_owned());
        // The mark was deleted (Backspace on an empty field), or the field
        // grew long at a word's end: start afresh.
        let long = now.ends_with(' ') && now.chars().count() > KEEP;
        if !now.starts_with(MARK) || long {
            typed.reset();
        }
    };
    view().px_2().pt_1().child(
        ui::field("Type here", shown)
            .on_change(on_change)
            .on_submit(move |_: &str| {
                store.shell_input("\r");
                typed.reset();
            })
            .on_composition_change(move |c: &nsh_core::element::Composition| {
                composing.set(c.composing);
            })
            // The caret stays at the end: typing elsewhere in the field
            // would not be where the shell's cursor is.
            .selected_range(move || {
                let end = shown.get().encode_utf16().count() as u32;
                (end, end)
            })
            .auto_correct(false)
            .auto_capitalize(nsh_core::element::AutoCapitalize::None)
            .font_family(ui::theme::MONO)
            .label("Type into the terminal"),
    )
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
    use super::{MARK, control_key, typed_change};

    #[test]
    fn a_letter_with_ctrl_is_its_control_key() {
        assert_eq!(control_key("c"), "\u{3}");
        assert_eq!(control_key("D"), "\u{4}");
        assert_eq!(control_key("["), "\u{1b}");
        assert_eq!(control_key("ab"), "ab");
    }

    #[test]
    fn the_field_sends_what_changed() {
        let m = MARK.to_string();
        // Typed at the end.
        assert_eq!(typed_change(&m, &format!("{m}ls")), "ls");
        // Backspace on an empty field deletes the mark: one Backspace.
        assert_eq!(typed_change(&m, ""), "\u{7f}");
        // An autocorrection: Backspace over the old word, then the new.
        assert_eq!(
            typed_change(&format!("{m}teh"), &format!("{m}the")),
            "\u{7f}\u{7f}he"
        );
    }
}

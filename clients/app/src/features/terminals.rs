//! The owner's own terminals (protocol 1.64): "your terminal, from
//! anywhere". A terminal is a shell on the daemon's computer tied to no
//! conversation, in a folder the owner chose, optionally running a coding
//! agent's own program in it. The drawer lists them (Terminals), the new
//! screen starts one (Chat · Code · Terminal), and the Terminal page shows
//! one in the whole main area.
//!
//! The terminal reaches the daemon the way the rest of the app does
//! (directly, through a tunnel, or by key through the relay), since its
//! socket is a path on the gateway.

use std::cell::RefCell;
use std::rc::Rc;

use aidaemon_client_core::client::Read;
use aidaemon_client_protocol::ShellInfo;
use nsh_base::TerminalEvent;
use nsh_core::prelude::*;

use super::terminal::{LiveTerminal, live_terminal};
use crate::store::{Page, Store, TerminalTarget};
use crate::ui::{self, Glyph, Size, Tone, Variant, btn, colors};

/// What a terminal runs, in words: the agent's name, or "Shell".
pub fn program_name(store: Store, program: Option<&str>) -> String {
    let Some(id) = program else {
        return "Shell".to_owned();
    };
    match store.terminal_options() {
        Read::Ready(options) => options
            .programs
            .iter()
            .find(|p| p.id == id)
            .map_or_else(|| id.to_owned(), |p| p.name.clone()),
        _ => id.to_owned(),
    }
}

/// A terminal's name in a list: what it runs, or the title its program
/// gave its window when it is just the shell.
fn terminal_name(store: Store, info: &ShellInfo) -> String {
    match (&info.program, info.title.is_empty()) {
        (None, false) => info.title.clone(),
        (program, _) => program_name(store, program.as_deref()),
    }
}

// ----- The drawer's section --------------------------------------------

/// The drawer's Terminals: the owner's terminals (running ones, and ended
/// ones until removed), then the conversations' running shells, which hold
/// a shell on the daemon's computer just the same. Hidden while there are
/// none; "+" opens the new screen on Terminal.
pub fn sidebar_section(store: Store) -> View {
    let ids = computed(move || {
        store
            .terminals()
            .into_iter()
            .map(|t| t.id)
            .collect::<Vec<_>>()
    });
    let chats = computed(move || {
        store
            .conversation_shells()
            .into_iter()
            .map(|s| s.session_id)
            .collect::<Vec<_>>()
    });
    // Their programs' names come with the launcher's options: ask once
    // there is a terminal to name.
    effect(move || {
        if !ids.with(Vec::is_empty)
            && matches!(untracked(|| store.terminal_options()), Read::NotYet)
        {
            store.refresh_terminal_options();
        }
    });
    view().gap(px(1.0)).child(when(
        move || !ids.with(Vec::is_empty) || !chats.with(Vec::is_empty),
        move || {
            view()
                .gap(px(1.0))
                .child(ui::sidebar_section_header(
                    "Terminals",
                    Some(ui::icon_btn(
                        Glyph::Plus,
                        "New terminal",
                        Size::Sm,
                        move || {
                            store.leave_drawer(move || {
                                store.select(None);
                                store.place_terminal();
                            })
                        },
                    )),
                ))
                .child(each(
                    ids,
                    |id: &String| id.clone(),
                    move |id, _| terminal_row(store, id.get_untracked()),
                ))
                .child(each(
                    chats,
                    |id: &String| id.clone(),
                    move |id, _| conversation_shell_row(store, id.get_untracked()),
                ))
        },
    ))
}

fn terminal_row(store: Store, id: String) -> View {
    let (lit, open, read, cross, menu) = (id.clone(), id.clone(), id.clone(), id.clone(), id);
    let info = computed(move || store.terminal(&read));
    shell_row(ShellRow {
        info,
        name: Rc::new(move |info| terminal_name(store, info)),
        kind: "Terminal",
        end_label: "End this terminal",
        lit: Rc::new(move || {
            store.page() == Page::Terminal
                && store.terminal_shown().as_deref() == Some(lit.as_str())
        }),
        open: Rc::new(move || {
            let open = open.clone();
            store.leave_drawer(move || store.open_terminal(&open))
        }),
        end: Rc::new(move || ask_end_terminal(store, &cross)),
        menu_end: Rc::new(move || ask_end_terminal(store, &menu)),
    })
}

/// A conversation's running shell: named by its conversation, opened in
/// that conversation's Terminal pane, ended like a terminal.
fn conversation_shell_row(store: Store, session: String) -> View {
    let (lit, open, read, cross, menu) = (
        session.clone(),
        session.clone(),
        session.clone(),
        session.clone(),
        session,
    );
    let info = computed(move || store.shell_of(&read).filter(|s| s.exit_code.is_none()));
    shell_row(ShellRow {
        info,
        name: Rc::new(move |info| conversation_shell_name(store, info)),
        kind: "Conversation terminal",
        end_label: "End this conversation's terminal",
        lit: Rc::new(move || {
            store.page() == Page::Conversation
                && store.selected().as_deref() == Some(lit.as_str())
                && store.inspector_tab().get() == crate::store::TERMINAL_TAB
        }),
        open: Rc::new(move || {
            let open = open.clone();
            store.leave_drawer(move || {
                store.select(Some(open.clone()));
                store.show_detail(crate::store::TERMINAL_TAB);
            })
        }),
        end: Rc::new(move || ask_end_conversation_shell(store, &cross)),
        menu_end: Rc::new(move || ask_end_conversation_shell(store, &menu)),
    })
}

/// A conversation's terminal in a list: its conversation's title.
fn conversation_shell_name(store: Store, info: &ShellInfo) -> String {
    let title = store.title(&info.session_id);
    if title.is_empty() {
        "Conversation terminal".to_owned()
    } else {
        title
    }
}

/// What a row in the drawer's Terminals shows and does.
struct ShellRow {
    info: Memo<Option<ShellInfo>>,
    name: Rc<dyn Fn(&ShellInfo) -> String>,
    /// What it is, for the screen reader.
    kind: &'static str,
    end_label: &'static str,
    lit: Rc<dyn Fn() -> bool>,
    open: Rc<dyn Fn()>,
    end: Rc<dyn Fn()>,
    menu_end: Rc<dyn Fn()>,
}

fn shell_row(row: ShellRow) -> View {
    let ShellRow {
        info,
        name,
        kind,
        end_label,
        lit,
        open,
        end,
        menu_end,
    } = row;
    let (label_name, text_name, about_name) = (name.clone(), name.clone(), name);
    let line = ui::sidebar_row(move || lit(), move || open())
        .min_h(px(ui::fit::compact_row()))
        .accessibility_label(move || {
            info.with(|info| {
                info.as_ref().map(|info| {
                    let state = if info.exit_code.is_some() {
                        ", ended"
                    } else {
                        ""
                    };
                    SharedString::from(format!(
                        "{kind}: {}, {}{state}",
                        label_name(info),
                        info.folder
                    ))
                })
            })
        })
        .child(
            ui::icon(Glyph::Command)
                .text_color(colors::MUTED)
                .accessibility_elements_hidden(true),
        )
        .child(
            view()
                .flex_1()
                .min_w(px(0.0))
                .child(
                    text(move || {
                        info.with(|i| i.as_ref().map(|i| text_name(i)).unwrap_or_default())
                    })
                    .number_of_lines(1)
                    .text_size(px(ui::fit::body()))
                    .text_color(move || {
                        if info.with(|i| i.as_ref().is_some_and(|i| i.exit_code.is_some())) {
                            colors::MUTED
                        } else {
                            colors::TEXT
                        }
                    }),
                )
                .child(
                    text(move || {
                        info.with(|i| {
                            i.as_ref()
                                .map(|i| super::sidebar::short_path(&i.folder))
                                .unwrap_or_default()
                        })
                    })
                    .number_of_lines(1)
                    .font_family(ui::theme::MONO)
                    .text_size(px(ui::fit::meta()))
                    .text_color(colors::FAINT),
                ),
        )
        .child(when(
            move || info.with(|i| i.as_ref().is_some_and(|i| i.exit_code.is_some())),
            || ui::badge("Ended", Tone::Neutral),
        ));
    // A long press (a right click) ends it from the list: running ones
    // stop, ended ones go. On a phone an × beside it does too.
    let line = line.child(when(ui::touch, move || {
        let end = end.clone();
        ui::icon_btn(Glyph::Close, end_label, Size::Sm, move || end())
    }));
    let about = signal(false);
    let actions = vec![ui::MenuAction::new("End", move || menu_end())];
    ui::with_menu_about(
        move || {
            info.with(|i| {
                i.as_ref()
                    .map(|i| format!("{} in {}", about_name(i), i.folder))
                    .unwrap_or_default()
            })
        },
        about,
        line.style_when(move || about.get(), ui::menu_target),
        actions,
    )
}

/// Ends conversation `session`'s terminal, asking first (what it runs stops).
fn ask_end_conversation_shell(store: Store, session: &str) {
    let Some(info) = untracked(|| store.shell_of(session)) else {
        return;
    };
    let session = session.to_owned();
    let name = conversation_shell_name(store, &info);
    ui::confirm(
        "End this terminal?".to_owned(),
        format!(
            "It stops the terminal of {name} in {} and what it is running.",
            super::sidebar::short_path(&info.folder)
        ),
        "End",
        move || store.close_shell(&session),
    );
}

/// Ends terminal `id`, asking first while it runs (what it runs stops).
fn ask_end_terminal(store: Store, id: &str) {
    let Some(info) = untracked(|| store.terminal(id)) else {
        return;
    };
    let id = id.to_owned();
    if info.exit_code.is_some() {
        end_terminal(store, &id);
        return;
    }
    let name = terminal_name(store, &info);
    ui::confirm(
        format!("End {name}?"),
        format!(
            "It stops {name} in {} and what it is running.",
            super::sidebar::short_path(&info.folder)
        ),
        "End",
        move || end_terminal(store, &id),
    );
}

/// Ends terminal `id`, leaving its page if it is the one shown.
fn end_terminal(store: Store, id: &str) {
    let shown = untracked(|| {
        store.page() == Page::Terminal && store.terminal_shown().as_deref() == Some(id)
    });
    store.close_terminal(id);
    if shown {
        store.select(None);
    }
}

// ----- The new screen's launcher ---------------------------------------

/// Terminal on the new screen: what to run (the shell, or an installed
/// coding agent), where, and Start.
pub fn launcher(store: Store) -> View {
    let options = computed(move || store.terminal_options());
    view()
        .w_full()
        .max_w(px(420.0))
        .gap_3()
        .child(dynamic(move || {
            let read = options.get();
            Some(untracked(move || match read {
                Read::Failed(why) => view().child(ui::failed(
                    format!("This daemon can't open terminals: {why}"),
                    Some(Box::new(move || store.refresh_terminal_options())),
                )),
                Read::Ready(options) => choices(store, options),
                Read::NotYet | Read::Loading => {
                    view().child(ui::loading("Looking for what's installed"))
                }
            }))
        }))
}

fn choices(store: Store, options: aidaemon_client_protocol::TerminalOptions) -> View {
    // A program chosen on another computer may not be here: the shell.
    if let Some(chosen) = untracked(|| store.terminal_program())
        && !options.programs.iter().any(|p| p.id == chosen)
    {
        store.set_terminal_program(None);
    }
    if let Some(chosen) = untracked(|| store.terminal_folder())
        && !options.folders.contains(&chosen)
    {
        store.set_terminal_folder(None);
    }
    let mut programs = view()
        .flex_row()
        .flex_wrap()
        .justify_center()
        .gap_2()
        .child({
            let shell = computed(move || store.terminal_program().is_none());
            ui::chip(
                "Shell",
                move || shell.get(),
                move || store.set_terminal_program(None),
            )
        });
    for program in &options.programs {
        let (id, pick) = (program.id.clone(), program.id.clone());
        let chosen = computed(move || store.terminal_program().as_deref() == Some(id.as_str()));
        programs = programs.child(ui::chip(
            program.name.clone(),
            move || chosen.get(),
            move || store.set_terminal_program(Some(pick.clone())),
        ));
    }
    let folders = options.folders.clone();
    let home = folders.last().cloned().unwrap_or_default();
    let folders = Rc::new(folders);
    let shown = computed(move || store.terminal_folder().unwrap_or_else(|| home.clone()));
    let items = computed(move || {
        let folder_items = &folders;
        let chosen = store.terminal_folder();
        folder_items
            .iter()
            .enumerate()
            .map(|(at, folder)| {
                let checked = match &chosen {
                    Some(c) => c == folder,
                    None => at + 1 == folder_items.len(),
                };
                ui::PickItem::new(folder.clone(), super::sidebar::short_path(folder))
                    .detail(folder.clone())
                    .glyph(Glyph::Folder)
                    .checked(checked)
            })
            .collect::<Vec<_>>()
    });
    view()
        .w_full()
        .items_center()
        .gap_3()
        .child(programs)
        .child(ui::pick_list(
            ui::Picker {
                title: "Start in",
                items: move || items.get(),
                pick: move |folder: String| store.set_terminal_folder(Some(folder)),
                action: None,
            },
            move || format!("Start in {}, change", shown.get()),
            folder_card(shown),
            true,
        ))
        .child(dynamic(move || {
            let label = format!("Start {}", program_name(store, store.terminal_program().as_deref()));
            Some(untracked(move || {
                btn(label, Variant::Primary, Size::Md, move || store.start_terminal())
                    .test_id("start-terminal")
                    .into_element()
            }))
        }))
        .child(
            ui::meta("Runs as you on the daemon's computer. Agents sign in as they do in your own terminal.")
                .text_center(),
        )
}

fn folder_card(shown: Memo<String>) -> View {
    view()
        .w_full()
        .min_h(px(if ui::touch() { 52.0 } else { 44.0 }))
        .flex_row()
        .items_center()
        .gap_2()
        .px_3()
        .rounded(px(ui::radius::CONTROL))
        .border_1()
        .border_color(colors::EDGE)
        .bg(colors::SURFACE)
        .child(
            ui::icon(Glyph::Folder)
                .text_color(colors::MUTED)
                .accessibility_elements_hidden(true),
        )
        .child(
            text(move || shown.get())
                .flex_1()
                .min_w(px(0.0))
                .number_of_lines(1)
                .font_family(ui::theme::MONO)
                .text_size(px(ui::fit::small()))
                .text_color(colors::TEXT),
        )
        .child(
            ui::icon(Glyph::Chevron)
                .text_color(colors::FAINT)
                .accessibility_elements_hidden(true),
        )
}

// ----- The Terminal page -----------------------------------------------

/// One terminal in the whole main area: a bar (the drawer, what it runs
/// and where, End), the terminal, and on a phone a row of the keys its
/// keyboard lacks.
pub fn page(store: Store) -> View {
    let Some(target) = untracked(|| store.terminal_target()) else {
        return view();
    };
    // Ctrl on the key bar: the next letter typed is sent as its control key.
    let ctrl = signal(false);
    // What attaching again opens: the terminal by its id once the daemon
    // named it, or a new one like an ended one ("Start again").
    let next = Rc::new(RefCell::new(None::<TerminalTarget>));
    let live = live_terminal(
        store,
        Some(ctrl),
        Rc::new({
            let (next, target) = (next.clone(), target.clone());
            move |cols, rows, sink| {
                let target = next
                    .borrow_mut()
                    .take()
                    .or_else(|| untracked(|| store.terminal_target()))
                    .unwrap_or_else(|| target.clone());
                store.attach_terminal(&target, cols, rows, sink);
            }
        }),
    );
    cleanup(move || store.detach_shell());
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
    // The terminal takes the keys when it opens, since typing is what it
    // was opened for: on a phone its keyboard comes up, at a computer the
    // next key goes to it (opened from the list, the focus was left on the
    // page).
    set_timeout(std::time::Duration::from_millis(300), move || {
        if let Some(api) = term.api::<nsh_base::TerminalApi>() {
            api.focus();
        }
    });

    let info = computed(move || store.terminal_shown().and_then(|id| store.terminal(&id)));
    let starting = match &target {
        TerminalTarget::New { program, .. } => program.clone(),
        TerminalTarget::Id(_) => None,
    };
    let title = move || {
        info.with(|i| match i {
            Some(i) => terminal_name(store, i),
            None => program_name(store, starting.as_deref()),
        })
    };
    let place = move || {
        info.with(|i| {
            i.as_ref().map_or_else(
                || "Starting…".to_owned(),
                |i| super::sidebar::short_path(&i.folder),
            )
        })
    };
    let end = move || {
        if let Some(id) = untracked(|| store.terminal_shown()) {
            store.close_terminal(&id);
        }
        store.select(None);
    };
    let again = move || {
        // An ended one starts over as it was; a dropped one reconnects.
        let restart = ended.get_untracked().is_some();
        *next.borrow_mut() = untracked(|| info.get()).map(|i| {
            if restart {
                TerminalTarget::New {
                    program: i.program,
                    folder: Some(i.folder),
                }
            } else {
                TerminalTarget::Id(i.id)
            }
        });
        reattach();
    };
    let named = move || {
        untracked(|| {
            info.with(|i| {
                i.as_ref()
                    .map_or_else(|| "this terminal".to_owned(), |i| terminal_name(store, i))
            })
        })
    };
    let action_size = if ui::touch() { Size::Sm } else { Size::Md };
    view()
        .test_id("terminal-page")
        .flex_1()
        .min_w(px(0.0))
        .child(
            view()
                .min_h(px(ui::fit::bar()))
                .flex_row()
                .items_center()
                .gap(px(4.0))
                .px(px(if ui::touch() { 6.0 } else { 12.0 }))
                .border_b_1()
                .border_color(colors::LINE)
                .child(when(
                    move || store.is_compact() || !store.sidebar_open(),
                    move || {
                        ui::icon_btn(Glyph::Sidebar, "Conversations", action_size, move || {
                            store.open_sidebar()
                        })
                    },
                ))
                .child(
                    view()
                        .flex_1()
                        .min_w(px(0.0))
                        .px_2()
                        .child(
                            text(title)
                                .role(AccessibilityRole::Header)
                                .number_of_lines(1)
                                .text_size(px(ui::fit::body()))
                                .font_weight(FontWeight::SEMIBOLD),
                        )
                        .child(
                            ui::meta(place)
                                .number_of_lines(1)
                                .font_family(ui::theme::MONO)
                                .text_color(colors::MUTED),
                        ),
                )
                .child(dynamic(move || {
                    let (over, gone) = (ended.get().is_some(), dropped.get().is_some());
                    let (again, end) = (again.clone(), end);
                    Some(untracked(move || {
                        let mut bar = view().flex_row().gap_1();
                        if over || gone {
                            let label = if over { "Start again" } else { "Reconnect" };
                            bar = bar.child(ui::row_action(label, again));
                        }
                        // An ended one has nothing left to stop: Remove goes
                        // at once; a running one asks first.
                        if over {
                            bar = bar.child(ui::row_action("Remove", end));
                        } else {
                            bar = bar.child(ui::destructive(
                                "End",
                                move || format!("End {}?", named()),
                                move || format!("It stops {} and what it is running.", named()),
                                "End",
                                end,
                            ));
                        }
                        bar.into_element()
                    }))
                })),
        )
        .child(dynamic(move || {
            let line = match (store.terminal_error(), ended.get(), dropped.get()) {
                (Some(why), ..) => why,
                (None, Some(Some(code)), _) => format!("The terminal exited ({code})."),
                (None, Some(None), _) => "The terminal exited".to_owned(),
                (None, None, Some(why)) => format!("Disconnected: {why}."),
                (None, None, None) => return None,
            };
            Some(untracked(move || {
                ui::meta(line)
                    .px_3()
                    .py_1()
                    .text_color(colors::MUTED)
                    .into_element()
            }))
        }))
        .child(ui::interactive_terminal(
            term,
            wrote,
            shell,
            move |event: &TerminalEvent| on_event(event),
            "Terminal",
        ))
        .child(when(ui::touch, move || {
            // Typing goes into the terminal itself (tapping it raises the
            // keyboard); the bar has the keys a phone keyboard lacks.
            key_bar(store, ctrl, term, bracketed)
        }))
}

/// The keys a phone keyboard lacks, over it in two rows: the keyboard
/// itself (into `term`), Esc, Tab,
/// Shift+Tab (a coding agent's mode switch), Ctrl (held for the next
/// letter), Ctrl+C; the arrows, Paste, Backspace and Enter. Paste is
/// here because a phone's own paste menu does not reach the terminal's
/// hidden input.
pub(crate) fn key_bar(
    store: Store,
    ctrl: Signal<bool>,
    term: nsh_core::element::ComponentRef<nsh_base::Terminal>,
    bracketed: Signal<bool>,
) -> View {
    let key = move |label: &'static str, name: &'static str, send: &'static str| {
        btn(label, Variant::Secondary, Size::Sm, move || {
            store.shell_input(send);
            if send == "\r" {
                // A line sent: the keyboard composes only what comes next.
                ui::clear_typed(term);
            }
        })
        .flex_1()
        .accessibility_label(name)
    };
    let row = || view().flex_row().gap_1();
    let keyboard = btn("⌨", Variant::Secondary, Size::Sm, move || {
        if let Some(api) = term.api::<nsh_base::TerminalApi>() {
            api.focus();
        }
    })
    .flex_1()
    .accessibility_label("Show the keyboard");
    let first = row()
        .child(keyboard)
        .child(key("esc", "Escape", "\x1b"))
        .child(key("tab", "Tab", "\t"))
        .child(key("⇧tab", "Shift Tab", "\x1b[Z"))
        // Lit while held for the next letter.
        .child(dynamic(move || {
            let held = ctrl.get();
            Some(untracked(move || {
                let variant = if held {
                    Variant::Primary
                } else {
                    Variant::Secondary
                };
                btn("ctrl", variant, Size::Sm, move || {
                    ctrl.update(|on| *on = !*on)
                })
                .flex_1()
                .accessibility_label(if held {
                    "Control, held for the next letter"
                } else {
                    "Control, for the next letter"
                })
                .into_element()
            }))
        }))
        .child(key("^C", "Control C, interrupt", "\x03"));
    let second = row()
        .child(key("←", "Left", "\x1b[D"))
        .child(key("↑", "Up", "\x1b[A"))
        .child(key("↓", "Down", "\x1b[B"))
        .child(key("→", "Right", "\x1b[C"))
        .child(
            btn("paste", Variant::Secondary, Size::Sm, move || {
                spawn(async move {
                    let pasted = clipboard_string().await;
                    if pasted.is_empty() {
                        store.say("The clipboard is empty, or the browser didn't allow reading it");
                        return;
                    }
                    let bracketed = bracketed.get_untracked();
                    store.shell_input(&super::terminal::paste_input(&pasted, bracketed));
                });
            })
            .flex_1()
            .accessibility_label("Paste"),
        )
        .child(key("⌫", "Backspace", "\u{7f}"))
        .child(key("⏎", "Enter", "\r"));
    view()
        .gap_1()
        .px_2()
        .py_1()
        .border_t_1()
        .border_color(colors::LINE)
        .child(first)
        .child(second)
}

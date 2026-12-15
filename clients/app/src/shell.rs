//! The window: sidebar, conversation, details (Changes and Steps), and the
//! command palette over them. Narrow windows fold the details away first,
//! then the sidebar. The terminal is a coding tool first: the conversation
//! fills it, the list and the details open on a key, and run in a
//! project's folder it starts in that project.

use aidaemon_client_protocol::ApprovalDecision;
use nsh_base::{CommandEntry, CommandItem, command, dialog};
use nsh_core::platform::Idiom;
use nsh_core::prelude::*;

use crate::features::{conversation, inspector::inspector, sidebar::sidebar};
use crate::store::{AnswerSurface, Connection, Store};
use crate::ui::{self, colors, radius, size, type_scale};

pub fn shell(store: Store) -> View {
    let terminal = idiom() == Idiom::Terminal;
    // What the window has room for beside the page. The store hears of it
    // and every layout below reads the store, so what is laid out and what
    // is open never disagree.
    let room = computed(ui::Room::now);
    store.set_inspector(!terminal);
    if terminal {
        store.set_sidebar(false);
    }
    effect(move || store.set_room(room.get()));
    listen_for_pairing_links(store);
    crate::features::notify::approvals(store);
    crate::features::notify::replies(store);
    crate::features::notify::questions(store);
    crate::features::links::surface_links(store);
    // The clock running work's elapsed times read: a second's tick, only
    // while something runs (or the link waits to try again).
    let busy = computed(move || store.needs_tick());
    ui::tick_while(
        move || busy.get(),
        std::time::Duration::from_secs(1),
        move || store.advance_tick(),
    );
    // Back after a while away (a phone that froze the page, a minimized
    // window), everything is read again.
    effect(move || {
        let now = lifecycle();
        crate::link::seen(now == nsh_core::platform::Lifecycle::Active);
        if now == nsh_core::platform::Lifecycle::Active {
            // The link's socket may have died in the background: check it
            // now, or try again now instead of after the backoff.
            crate::link::woke();
        }
        store.note_lifecycle(now);
    });
    // A computer back from sleep: its connections may not have lived through it.
    effect(move || {
        if wake_count() > 0 {
            crate::link::woke();
        }
    });
    let palette = signal(false);
    // Only entering and leaving setup remakes the page, not each step's news.
    let in_setup = computed(move || {
        store
            .setup()
            .is_some_and(|s| !matches!(s.step, aidaemon_client_protocol::SetupStep::Done))
    });

    on_key("mod+k", move |_| palette.update(|open| *open = !*open));
    // A new conversation from the keyboard keeps the project of the one on
    // screen: Ctrl+N in a project's work stays in that project.
    on_key("mod+n", move |_| {
        store.new_in_project(store.current_project())
    });
    on_key("mod+b", move |_| store.open_sidebar());
    on_key(steps_key(), move |_| store.open_inspector());
    // The changes of the conversation on screen.
    on_key("mod+d", move |_| store.show_changes());
    on_key("mod+g", move |_| store.take_suggestion());
    // Fires while typing too (an input would keep Esc to itself), and
    // still reaches the input after.
    on_key_with(
        "escape",
        KeyOptions {
            pass_through: true,
            ..always()
        },
        move |_| {
            // Esc closes what is open first (the terminal's palette does not
            // see it), then stops the turn.
            if palette.get_untracked() {
                palette.set(false);
                return;
            }
            // A drawer (a pane of a window with no room for it beside the
            // page) is what is open over the page.
            // Selection mode ends before the drawer it is in closes.
            if untracked(|| store.picking()) {
                store.stop_picking();
                return;
            }
            if store.drawer_open_untracked() {
                close_drawer(store);
                return;
            }
            if let Some(id) = store.selected()
                && store.is_running(&id)
            {
                store.stop(&id);
            }
        },
    );
    // Copy the last reply, anywhere.
    on_key_with("mod+shift+c", always(), move |_| copy_reply(store));
    if let Some(key) = SYSTEM_KEY {
        on_key(key, move |_| store.open_system());
    }
    if let Some(key) = REFRESH_KEY {
        on_key(key, move |_| store.pull_refresh());
    }
    if terminal {
        // One meaning per state: stop the turn; else press twice to quit.
        let armed = stored(0_u64);
        on_key_with("mod+c", always(), move |_| {
            if let Some(id) = store.selected_untracked()
                && store.is_running(&id)
            {
                store.stop(&id);
                return;
            }
            let now = crate::store::now_ms();
            if now.saturating_sub(armed.replace(now)) < 2_000 {
                if let Some(text) = store.transcript_markdown() {
                    crate::set_parting_words(text);
                }
                nsh_core::element::desktop::quit();
            } else {
                store.say("Press Ctrl+C again to quit");
            }
        });
        on_key_with("mod+y", always(), move |_| copy_reply(store));
    }

    // Only install each binding while that answer is offered for the open
    // conversation and the composer is empty. A focused input otherwise owns
    // these ordinary letters, rather than a global shortcut swallowing them.
    let approval_keys = if terminal {
        Some(
            view().children(aidaemon_client_core::client::APPROVAL_KEYS.into_iter().map(
                |(key, _)| {
                    when(
                        move || store.key_answer(key),
                        move || {
                            on_key_with(key, always(), move |_| {
                                store.answer_by_key(key);
                            });
                            view()
                        },
                    )
                },
            )),
        )
    } else {
        None
    };

    let main = view()
        .child(approval_keys)
        .flex_1()
        .flex_row()
        // Clear of the notch, the status bar and the home indicator (a
        // phone's browser in full screen, an installed web app), and of the
        // on-screen keyboard: what is typed stays in view above it. The
        // keyboard's height already covers the home indicator.
        .pt_safe_area()
        .px_safe_area()
        .pb(move || px(keyboard_height().0.max(safe_area().bottom.0)))
        // A narrow window shows one thing at a time: a pane, full-screen,
        // or the conversation.
        // A narrow window's panes are drawers over the page: each slides in
        // from its own edge over a dimmed page, and back out.
        .child(when(
            move || store.is_compact(),
            move || {
                view()
                    .child(ui::drawer(
                        Placement::Left,
                        move || store.sidebar_open(),
                        move || store.close_panes(),
                        move || store.drawer_gone(),
                        view()
                            .w_full()
                            .h_full()
                            .child(sidebar(store))
                            .child(when(move || store.sidebar_open(), move || toasts(store))),
                    ))
                    .child(ui::drawer(
                        Placement::Right,
                        move || store.details_open(),
                        move || store.close_panes(),
                        move || store.drawer_gone(),
                        inspector(store, move || store.details_open()),
                    ))
            },
        ))
        // A window too narrow for the details beside the page but not a
        // phone: the details (asked for from the header, a key, the Agents
        // chip) and a run's view, opened from its row, slide in from the
        // right over the page, as on a phone.
        .child(when(
            move || !store.is_compact() && !store.details_beside(),
            move || {
                ui::drawer(
                    Placement::Right,
                    move || store.details_open(),
                    move || close_drawer(store),
                    move || store.drawer_gone(),
                    inspector(store, move || store.details_open()),
                )
            },
        ))
        // A narrow window (a phone): the page alone, as wide as the screen.
        // A roomy one: the panes beside the page, each as wide as the owner
        // drags it. Only crossing between the two remakes the layout.
        .child(dynamic(move || {
            if store.is_compact() {
                return Some(untracked(|| {
                    view().flex_1().flex_row().child(page(store, in_setup))
                }));
            }
            Some(untracked(|| {
                view().flex_1().flex_row().child(
                    ui::split()
                        .flex_1()
                        .child(ui::pane(
                            ui::Edge::Left,
                            // A terminal's cells are wide: titles need more of them.
                            if terminal { 340.0 } else { ui::size::SIDEBAR },
                            200.0,
                            420.0,
                            move || store.sidebar_open() && !store.is_compact(),
                            sidebar(store),
                        ))
                        .child(ui::pane_rest(page(store, in_setup)))
                        .child(ui::pane_sized(
                            ui::Edge::Right,
                            move || {
                                let width = window().width.0;
                                if store.open_run_id().is_some() {
                                    if store.run_pane_expanded() {
                                        (width * 0.52).clamp(
                                            ui::size::INSPECTOR_WIDE,
                                            ui::size::INSPECTOR_EXPANDED,
                                        )
                                    } else {
                                        (width * 0.36)
                                            .clamp(ui::size::INSPECTOR, ui::size::INSPECTOR_WIDE)
                                    }
                                } else {
                                    ui::size::INSPECTOR
                                }
                            },
                            260.0,
                            // Room for a terminal, a wide run thread, or the agent's browser.
                            1100.0,
                            move || store.details_open() && store.details_beside(),
                            inspector(store, move || {
                                store.details_open() && store.details_beside()
                            }),
                        )),
                )
            }))
        }))
        .child(when(palette, move || palette_dialog(store, palette)))
        .child(crate::features::sidebar::move_picker(store))
        .child({
            store.keep_viewed_link_fresh();
            crate::ui::picture_viewer(store.viewing(), picture_actions(store))
        })
        .child(crate::ui::live_screen(live_screen(store, false)))
        // A phone's open list is a surface of its own, over this one: a
        // note about what was done there shows in it (see the drawer).
        .child(when(
            move || !(store.is_compact() && store.sidebar_open()),
            move || toasts(store),
        ));
    if terminal {
        view().flex_1().child(main).child(key_line(store))
    } else {
        main
    }
}

/// Close the drawer over the page (Esc, a press beside it): back to the
/// conversation. A medium window's details drawer holding a run's view
/// closes the run with it, as its Back does.
fn close_drawer(store: Store) {
    if !store.is_compact_untracked() {
        store.close_run();
    }
    store.close_panes();
}

/// The app's notes, wherever they are shown.
/// Pairing links opened on this device (a QR code, a tapped link), whatever
/// screen is up: nsh hands each to one listener, so this is the only one.
/// Every link is confirmed first, naming the daemon it pairs with: any page
/// or message can open an `aidaemon-pair:` link, and pairing hands that
/// daemon what is typed here next (model keys in setup, messages). An app
/// already paired is also told that pairing replaces its pairing. A link
/// is kept for the pairing screen only when that screen is what comes next;
/// one that has nothing to pair is dropped, never kept for later.
fn listen_for_pairing_links(store: Store) {
    spawn(async move {
        loop {
            let opened = next_url_scheme_open().await;
            let Some(parsed) = aidaemon_client_core::signin::PairingLink::parse(&opened) else {
                log::warn!("ignored a link that is not a pairing link");
                continue;
            };
            let daemon = pairing_target(&parsed.gateway, parsed.remote.as_deref());
            let paired = crate::link::signs_in_paired();
            let detail = if paired {
                format!(
                    "This link pairs this app with {daemon}. This app is paired already: pairing with this link replaces that pairing. Pair only if you opened this link from your own AIDaemon."
                )
            } else {
                format!(
                    "This link pairs this app with {daemon}. Pair only if you opened this link from your own AIDaemon: it receives what you type here."
                )
            };
            crate::ui::confirm("Pair with this AIDaemon?", detail, "Pair", move || {
                let waiting_for_pairing = matches!(
                    store.connection_untracked(),
                    Connection::NoDaemon | Connection::NeedsPairing
                );
                if waiting_for_pairing {
                    store.open_pairing_link(opened);
                } else if paired {
                    store.open_pairing_link(opened);
                    crate::link::pair_again(store);
                } else {
                    // Signed in on the daemon's own machine: nothing to pair.
                    log::warn!("ignored a pairing link: this app signs in on its daemon's machine");
                }
            });
        }
    });
}

/// The daemon a pairing link names, as the owner can check it: the key of
/// its peer-to-peer address when it has one (machine format: the authority
/// of an `iroh://<key>@<relay>` URL), and its gateway's host.
fn pairing_target(gateway: &str, remote: Option<&str>) -> String {
    let host = gateway
        .split_once("://")
        .map_or(gateway, |(_, rest)| rest)
        .split(['/', '?', '#'])
        .next()
        .unwrap_or_default();
    let key = remote
        .and_then(|r| r.strip_prefix("iroh://"))
        .and_then(|r| r.split(['@', '/', '?']).next())
        .filter(|k| !k.is_empty());
    match (key, host.is_empty()) {
        (Some(key), true) => format!("the AIDaemon whose key is {key}"),
        (Some(key), false) => format!("the AIDaemon at {host}, whose key is {key}"),
        (None, false) => format!("the AIDaemon at {host}"),
        (None, true) => "an AIDaemon this link does not name".to_owned(),
    }
}

fn toasts(store: Store) -> impl IntoElement {
    ui::toasts(
        move || store.toast(),
        move || store.withdrawn_notes(),
        move || store.dismiss_toast(),
        move |session: &str| store.select(Some(session.to_owned())),
        move |sessions: &[String]| store.undo(sessions),
    )
}

/// Which page shows beside the panes.
#[derive(Clone, PartialEq, Debug)]
enum Shown {
    Where,
    Setup,
    Pairing,
    Memory,
    Settings,
    Automations,
    Files,
    /// The Terminal page, its `n`th opening.
    Terminal(u64),
    System,
    Conversation(Option<String>),
}

/// The page beside the panes: setup, pairing, a page or a conversation.
/// Built again only when which one it is changes, not whenever what
/// decided it does (the connection going down and up again would rebuild
/// the page, and a terminal on it attached again each time).
fn page(store: Store, in_setup: Memo<bool>) -> impl IntoElement {
    let shown = computed(move || {
        use crate::store::Page;
        if store.connection() == Connection::NoDaemon {
            return Shown::Where;
        }
        if in_setup.get() {
            return Shown::Setup;
        }
        if store.connection() == Connection::NeedsPairing {
            return Shown::Pairing;
        }
        match store.page() {
            Page::Memory => Shown::Memory,
            Page::Settings => Shown::Settings,
            Page::Automations => Shown::Automations,
            Page::Files => Shown::Files,
            // A new view each time one is opened; none as the daemon
            // names a new one.
            Page::Terminal => Shown::Terminal(store.terminal_view()),
            Page::System => Shown::System,
            // A new page per conversation: its list and draft are its own.
            Page::Conversation => Shown::Conversation(store.selected()),
        }
    });
    // The pages built so far, kept: going back to one only shows it again
    // (as it was, scrolled where it was) instead of building it from
    // scratch. Each stays laid out where it is and only the one in front
    // shows (`invisible`), so a switch changes two views, not every view
    // of two pages. A kept page's key bindings and timers run only while
    // it shows (`ui::while_shown`). The last few conversations are kept;
    // setup, pairing and the daemon's address are made again each time.
    let pages = signal(Kept::default());
    effect(move || {
        let now = shown.get();
        untracked(|| pages.update(|pages| pages.show(now)));
    });
    let kept = computed(move || pages.with(|pages| pages.order.clone()));
    // A row, as the page's own `flex_1` grows along it: in a column it would
    // take only the width its content asks for.
    view()
        .flex_1()
        .flex_row()
        .min_w(px(0.0))
        .child(each(kept, Shown::key, move |item, _| {
            let me = item.get_untracked();
            let front = {
                let me = me.clone();
                computed(move || shown.with(|now| *now == me))
            };
            provide_context(ui::PageShown(front));
            view()
                .absolute()
                .top(px(0.0))
                .left(px(0.0))
                .right(px(0.0))
                .bottom(px(0.0))
                .flex_row()
                .style_when(move || !front.get(), |s| s.invisible())
                .accessibility_elements_hidden(move || !front.get())
                .child(build_page(store, me))
        }))
}

/// How many conversations' pages are kept besides the one in front.
const KEPT_CONVERSATIONS: usize = 6;

/// The pages kept, in the order they were built (moving one would move
/// its views), and which was shown longest ago, for dropping.
#[derive(Default, Clone, PartialEq)]
struct Kept {
    order: Vec<Shown>,
    recent: Vec<Shown>,
}

impl Kept {
    /// `now` in front: kept; the pages made fresh each time dropped, an
    /// earlier opening of the Terminal page dropped (each opening is a new
    /// view), and the conversations shown longest ago dropped past
    /// [`KEPT_CONVERSATIONS`].
    fn show(&mut self, now: Shown) {
        let fresh = |page: &Shown| {
            matches!(page, Shown::Where | Shown::Setup | Shown::Pairing)
                || matches!(page, Shown::Terminal(_)) && matches!(now, Shown::Terminal(_))
        };
        self.order.retain(|page| *page == now || !fresh(page));
        if !self.order.contains(&now) {
            self.order.push(now.clone());
        }
        let order = &self.order;
        self.recent
            .retain(|page| *page != now && order.contains(page));
        self.recent.push(now);
        let conversation = |page: &Shown| matches!(page, Shown::Conversation(_));
        while self.recent.iter().filter(|page| conversation(page)).count() > KEPT_CONVERSATIONS + 1
        {
            let at = self
                .recent
                .iter()
                .position(conversation)
                .expect("counted one");
            let gone = self.recent.remove(at);
            self.order.retain(|page| *page != gone);
        }
    }
}

impl Shown {
    fn key(&self) -> String {
        match self {
            Shown::Where => "where".into(),
            Shown::Setup => "setup".into(),
            Shown::Pairing => "pairing".into(),
            Shown::Memory => "memory".into(),
            Shown::Settings => "settings".into(),
            Shown::Automations => "automations".into(),
            Shown::Files => "files".into(),
            Shown::Terminal(opening) => format!("terminal-{opening}"),
            Shown::System => "system".into(),
            Shown::Conversation(selected) => {
                format!("conversation-{}", selected.clone().unwrap_or_default())
            }
        }
    }
}

fn build_page(store: Store, page: Shown) -> View {
    let key = page.key();
    match page {
        Shown::Where => crate::features::setup::where_page(store),
        Shown::Setup => crate::features::setup::page(store),
        Shown::Pairing => crate::features::pairing::pairing(store),
        Shown::Memory => crate::features::memory::page(store),
        Shown::Settings => crate::features::settings::page(store),
        Shown::Automations => crate::features::automations::page(store),
        Shown::Files => crate::features::files::page(store),
        Shown::Terminal(_) => crate::features::terminals::page(store),
        Shown::System => crate::features::system::page(store),
        Shown::Conversation(selected) => conversation::page(store, selected),
    }
    .key(key)
}

/// A binding that fires while the composer has the keyboard too.
fn always() -> KeyOptions {
    KeyOptions {
        when: nsh_core::keymap::When::Always,
        ..KeyOptions::default()
    }
}

fn copy_reply(store: Store) {
    match store.last_reply() {
        Some(reply) => {
            drop(set_clipboard_text(reply));
            store.say("Copied the last reply");
        }
        None => store.say("No reply to copy yet"),
    }
}

/// The terminal's last line: where the keys are, for the screen in front.
pub fn key_line(store: Store) -> View {
    let keys = move || {
        let mut keys = vec![
            (key_label("mod+k"), "commands"),
            (key_label("mod+n"), "new"),
            (key_label("mod+b"), "list"),
        ];
        // Only work on code has the details (changes, and steps beside).
        if store.coding_on_screen() {
            keys.push((key_label("mod+d"), "changes"));
            keys.push((key_label(steps_key()), "steps"));
        }
        if let Some(id) = store.selected()
            && store.is_running(&id)
        {
            keys.push((key_label("mod+c"), "stop"));
        } else {
            keys.push((key_label("mod+y"), "copy reply"));
            keys.push((format!("{} ×2", key_label("mod+c")), "quit"));
        }
        keys.into_iter()
            .map(|(key, what)| format!("{key} {what}"))
            .collect::<Vec<_>>()
            .join("  ·  ")
    };
    crate::ui::key_line(keys)
}

fn palette_dialog(store: Store, open: Signal<bool>) -> impl IntoElement {
    let mut items = vec![
        CommandItem::new("new", "New conversation")
            .group("Conversation")
            .shortcut("mod+n"),
        CommandItem::new("sidebar", "Show or hide the sidebar")
            .group("View")
            .shortcut("mod+b"),
        CommandItem::new("inspector", "Show or hide the details")
            .group("View")
            .shortcut(steps_key()),
        CommandItem::new("changes", "Show the changes of this conversation")
            .group("View")
            .shortcut("mod+d"),
        CommandItem::new("terminal", "Open this conversation's terminal").group("View"),
        CommandItem::new("browser", "Watch the agent's browser in this conversation").group("View"),
    ];
    let system = CommandItem::new("system", "System: how the daemon is doing").group("View");
    items.push(match SYSTEM_KEY {
        Some(key) => system.shortcut(key),
        None => system,
    });
    items.push(
        CommandItem::new(
            "automations",
            "Automations: what runs on its own (pause, resume, run now)",
        )
        .group("View"),
    );
    let refresh = CommandItem::new("refresh", "Refresh: read everything again").group("View");
    items.push(match REFRESH_KEY {
        Some(key) => refresh.shortcut(key),
        None => refresh,
    });
    items.push(CommandItem::new("memory", "Memory: what the daemon remembers").group("View"));
    items.push(CommandItem::new("settings", "Settings: change how the daemon runs").group("View"));
    items.push(
        CommandItem::new(
            "activity",
            format!(
                "Tool activity in replies: {} (change)",
                store.activity_mode().label()
            ),
        )
        .group("View"),
    );
    items.push(CommandItem::new("new-project", "New project").group("Projects"));
    if let Some(project) = store.current_project().and_then(|id| store.project(&id)) {
        items.push(
            CommandItem::new(
                "edit-project",
                format!("Edit {}: name or folder", project.name),
            )
            .group("Projects"),
        );
    }
    // Every waiting approval, answerable from the keyboard.
    for approval in store.approvals() {
        // Listed now: Enter on it arms from here, not from when its card
        // was first drawn (it may have just appeared under the selection).
        untracked(|| store.answer_shown(AnswerSurface::Palette, &approval.id));
        let what = approval.summary.clone();
        items.push(
            CommandItem::new(
                format!("approve:{}", approval.id),
                format!("Allow once: {what}"),
            )
            .group("Waiting for you"),
        );
        items.push(
            CommandItem::new(format!("deny:{}", approval.id), format!("Deny: {what}"))
                .group("Waiting for you"),
        );
        items.push(
            CommandItem::new(format!("show:{}", approval.id), format!("Show: {what}"))
                .group("Waiting for you"),
        );
    }
    for id in store.session_ids().into_iter().take(50) {
        items.push(
            CommandItem::new(format!("go:{id}"), store.title(&id))
                .group("Go to")
                .keywords([store.channel(&id).unwrap_or_default()]),
        );
    }
    dialog()
        .on_cancel(move || open.set(false))
        .items_center()
        .pt(px(96.0))
        .child(
            view()
                .w(px(560.0))
                .max_w(percentage(0.92))
                .rounded(px(radius::SURFACE))
                .border_1()
                .border_color(colors::EDGE)
                .bg(colors::SURFACE)
                .shadow_lg()
                .p_2()
                .child(
                    command()
                        .items(items)
                        .placeholder("Search conversations and commands…")
                        .accessibility_label("Commands")
                        .auto_focus(true)
                        // Escape clears the search, then closes the palette.
                        .on_cancel(move || open.set(false))
                        .on_select(move |id: &SharedString| {
                            open.set(false);
                            // Typing goes back to the composer, except
                            // where the command opens a form to type in.
                            if !matches!(id.as_ref(), "new-project" | "edit-project") {
                                store.refocus_composer();
                            }
                            match id.as_ref() {
                                "new" => store.new_in_project(store.current_project()),
                                "sidebar" => store.open_sidebar(),
                                "inspector" => store.open_inspector(),
                                "changes" => store.show_changes(),
                                "terminal" => store.show_detail(crate::store::TERMINAL_TAB),
                                "browser" => store.show_detail(crate::store::BROWSER_TAB),
                                "new-project" => {
                                    store.reveal_sidebar();
                                    store.show_project_form(true);
                                }
                                "edit-project" => {
                                    if let Some(id) = store.current_project() {
                                        store.reveal_sidebar();
                                        store.edit_project(&id);
                                    }
                                }
                                "system" => store.open_system(),
                                "refresh" => store.pull_refresh(),
                                "memory" => store.open_memory(),
                                "automations" => store.open_automations(),
                                "settings" => store.open_settings(),
                                "activity" => store.cycle_activity_mode(),
                                "copy-reply" => copy_reply(store),
                                "copy-all" => {
                                    if let Some(text) = store.transcript_markdown() {
                                        drop(set_clipboard_text(text));
                                        store.say("Copied the conversation");
                                    }
                                }
                                "pin" => {
                                    if let Some(id) = store.selected_untracked() {
                                        store.toggle_pin(&id);
                                    }
                                }
                                other => {
                                    if let Some(session) = other.strip_prefix("go:") {
                                        store.select(Some(session.to_owned()));
                                    } else if let Some(id) = other.strip_prefix("approve:") {
                                        store.resolve_clicked(
                                            AnswerSurface::Palette,
                                            id,
                                            ApprovalDecision::ApproveOnce,
                                        );
                                    } else if let Some(id) = other.strip_prefix("deny:") {
                                        store.resolve(id, ApprovalDecision::Deny);
                                    } else if let Some(id) = other.strip_prefix("show:") {
                                        store.show_approval(id);
                                    }
                                }
                            }
                        })
                        .empty(
                            text("Nothing matches.")
                                .p_3()
                                .text_size(px(type_scale::SM))
                                .text_color(colors::MUTED),
                        )
                        .h(px(360.0))
                        .item_class("rounded-md focus:bg-accent selected:bg-accent")
                        .render_item(|entry: &CommandEntry| {
                            view()
                                .flex_row()
                                .items_center()
                                .h(px(size::ROW))
                                .px_2()
                                .gap_2()
                                .child(
                                    text(entry.label.clone())
                                        .flex_1()
                                        .number_of_lines(1)
                                        .text_size(px(type_scale::BASE)),
                                )
                                .child(
                                    text(entry.shortcut_label.clone().unwrap_or_default())
                                        .text_size(px(type_scale::XS))
                                        .text_color(colors::FAINT),
                                )
                        }),
                ),
        )
}

/// The System page's key. A browser keeps ⌘, for its own settings, and a
/// shifted comma arrives as "<", so the web build has none: the palette and
/// the sidebar reach the page there.
#[cfg(not(target_arch = "wasm32"))]
const SYSTEM_KEY: Option<&str> = Some("mod+,");
#[cfg(target_arch = "wasm32")]
const SYSTEM_KEY: Option<&str> = None;

/// Refresh's key. A browser keeps ⌘R to reload the page (which also
/// refreshes), so the web build has none: a pull or the palette.
#[cfg(not(target_arch = "wasm32"))]
const REFRESH_KEY: Option<&str> = Some("mod+r");
#[cfg(target_arch = "wasm32")]
const REFRESH_KEY: Option<&str> = None;

/// The details pane's key. A terminal sends Ctrl+I as Tab, so there it is
/// Ctrl+O.
fn steps_key() -> &'static str {
    if idiom() == nsh_core::platform::Idiom::Terminal {
        "mod+o"
    } else {
        "mod+i"
    }
}

/// The live view of the agent's browser, read and driven through the store.
/// `docked`: the one drawn in the details' Browser tab, which shows while
/// that tab does; the other is over the window the rest of the time.
pub(crate) fn live_screen(store: Store, docked: bool) -> crate::ui::LiveScreen {
    use std::rc::Rc;
    crate::ui::LiveScreen {
        open: Rc::new(move || store.live_open() && store.live_docked() == docked),
        title: Rc::new(move || {
            store.live_surface().map_or_else(
                || "The agent's browser".to_owned(),
                |s| match s.site {
                    Some(site) if !s.title.is_empty() => format!("{} · {site}", s.title),
                    Some(site) => site,
                    None => s.title,
                },
            )
        }),
        status: Rc::new(move || {
            if let Some(why) = store.live_error() {
                return why;
            }
            let waiting = store.live_surface().is_some_and(|s| s.handoff_pending);
            match (store.live_controlling(), waiting) {
                (true, true) => "You're in control. When you're finished, tap Done to hand back",
                (true, false) => "You're in control: the agent waits until you give it back",
                (false, true) => {
                    "The agent is waiting for you: take control, or tap Done if you finished at \
                     the computer"
                }
                (false, false) => "Watching: the agent keeps working",
            }
            .to_owned()
        }),
        frame: store.live_frame(),
        controlling: Rc::new(move || store.live_controlling()),
        focus: Rc::new(move || store.live_focus()),
        focus_rect: Rc::new(move || store.live_focus_rect()),
        typing: Rc::new(move || {
            use aidaemon_client_protocol::media::FocusTyping;
            match store.live_typing() {
                None => crate::ui::LiveTyping::None,
                Some(FocusTyping::Text) => crate::ui::LiveTyping::Text,
                Some(FocusTyping::Secret | FocusTyping::Unknown) => crate::ui::LiveTyping::Secret,
            }
        }),
        typed: Rc::new(move || store.live_typed()),
        can_control: Rc::new(move || store.live_surface().is_some_and(|s| s.interactive)),
        waiting: Rc::new(move || store.live_surface().is_some_and(|s| s.handoff_pending)),
        pointer: Rc::new(move |action, x, y| store.live_pointer(action, x, y)),
        point: Rc::new(move |x, y| store.live_point(x, y)),
        button_pointer: Rc::new(move |action, x, y, button| store.live_mouse(action, x, y, button)),
        key_event: Rc::new(move |down, code, key, mods| {
            store.live_key_event(down, code, key, &mods)
        }),
        mouse: !crate::ui::touch(),
        can_point: Rc::new(move || store.live_surface().is_some_and(|s| s.session_id.is_some())),
        wheel: Rc::new(move |x, y, dx, dy| store.live_wheel(x, y, dx, dy)),
        text: Rc::new(move |text| store.live_text(text)),
        key: Rc::new(move |code, key| store.live_key(code, key)),
        take: Rc::new(move || store.live_take()),
        give_back: Rc::new(move || store.live_give_back()),
        done: Rc::new(move || store.live_finish(true)),
        not_now: Rc::new(move || store.live_finish(false)),
        close: Rc::new(move || store.hide_live()),
        room_changed: Rc::new(move |room| store.live_room_changed(room)),
        docked,
    }
}

/// What the picture viewer offers. The browser saves a copy, shares it
/// through the system's sheet (where there is one) and draws marks over it
/// for the message; a window opens it in the system's browser.
fn picture_actions(store: Store) -> crate::ui::ViewerActions {
    use crate::ui::{Glyph, Viewed, ViewerAction, ViewerActions};
    use std::rc::Rc;
    #[cfg(target_arch = "wasm32")]
    {
        use crate::link::web;
        ViewerActions {
            save: ViewerAction {
                label: "Download",
                glyph: Glyph::Download,
                run: Rc::new(|shown: &Viewed| web::download(&shown.url, &shown.name)),
            },
            share: web::can_share().then(|| ViewerAction {
                label: "Share",
                glyph: Glyph::Share,
                run: Rc::new(|shown: &Viewed| web::share_file(&shown.url, &shown.name)),
            }),
            can_mark_up: Rc::new(move || store.takes_files()),
            mark_up: Rc::new(move |shown: &Viewed, strokes| store.attach_marked(shown, strokes)),
            opened: Rc::new(|shown: &Viewed| web::prefetch_share(&shown.url)),
            failed: Rc::new(move |_: &Viewed| store.viewed_failed()),
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        ViewerActions {
            save: ViewerAction {
                // A phone hands over a copy (the browser would load the
                // link from this app's bridge, gone once it is behind).
                label: if crate::link::MOBILE {
                    "Open in…"
                } else {
                    "Open in browser"
                },
                glyph: Glyph::External,
                run: Rc::new(move |shown: &Viewed| {
                    crate::link::open_outside(store, shown.url.clone(), shown.name.clone())
                }),
            },
            share: None,
            can_mark_up: Rc::new(|| false),
            mark_up: Rc::new(|_: &Viewed, _| {}),
            opened: Rc::new(|_: &Viewed| {}),
            failed: Rc::new(move |_: &Viewed| store.viewed_failed()),
        }
    }
}

#[cfg(test)]
mod kept_tests {
    use super::{KEPT_CONVERSATIONS, Kept, Shown};

    fn chat(n: usize) -> Shown {
        Shown::Conversation(Some(format!("app:synthetic-{n}")))
    }

    #[test]
    fn pages_stay_where_they_were_built_and_old_conversations_go() {
        let mut kept = Kept::default();
        kept.show(Shown::Memory);
        kept.show(chat(0));
        kept.show(Shown::Memory);
        // Shown again, a page keeps its place (its views do not move).
        assert_eq!(kept.order, vec![Shown::Memory, chat(0)]);
        for n in 1..=KEPT_CONVERSATIONS + 1 {
            kept.show(chat(n));
        }
        // The one in front and the last few: the one shown longest ago goes.
        assert!(!kept.order.contains(&chat(0)));
        assert!(kept.order.contains(&chat(1)));
        assert!(kept.order.contains(&Shown::Memory));
        // A conversation shown again is the newest, not the next to go.
        kept.show(chat(1));
        kept.show(chat(KEPT_CONVERSATIONS + 2));
        assert!(kept.order.contains(&chat(1)));
        assert!(!kept.order.contains(&chat(2)));
    }

    #[test]
    fn setup_is_made_fresh_and_a_terminal_opening_replaces_the_last() {
        let mut kept = Kept::default();
        kept.show(Shown::Setup);
        kept.show(Shown::Terminal(1));
        assert_eq!(kept.order, vec![Shown::Terminal(1)]);
        kept.show(Shown::Settings);
        kept.show(Shown::Terminal(2));
        assert_eq!(kept.order, vec![Shown::Settings, Shown::Terminal(2)]);
    }
}

//! The sidebar. Home: its name, Search (a field once pressed) and one New
//! conversation, the conversations
//! that need the owner or are working, the pinned ones, the projects used
//! last (one line each; a press goes inside one), then every conversation
//! newest first, each with its time and tagged with its project or the
//! chat it came from. A project's
//! page: its header (name, folder path, files, archived, menu), New
//! conversation there, its conversations.
//! Then the pages and, when something is wrong, the connection.

use nsh_core::prelude::*;

use crate::store::{AnswerSurface, Felt, Page, SearchRead, SidebarView, Source, Store, now_ms};
use crate::ui::{self, Glyph, Tone, colors, icon, sidebar_row, sidebar_section_header, status};
use aidaemon_client_core::machine::DropKind;
use aidaemon_client_protocol::{Approval, ApprovalDecision};

pub fn sidebar(store: Store) -> View {
    // While the pointer is over the list its rows hold still: a row that
    // moved under the pointer as another conversation got busy would take
    // the click meant for its neighbour. Leaving the list shows the order
    // as it is.
    let held = signal(false);
    let shown = std::rc::Rc::new(std::cell::RefCell::new(Vec::<String>::new()));
    let ids = computed(move || {
        let fresh = store.visible_ids();
        let next = if held.get() {
            hold_order(&shown.borrow(), fresh)
        } else {
            fresh
        };
        shown.borrow_mut().clone_from(&next);
        next
    });
    // What waits on the owner first; the rest by time, each row saying
    // whether it works.
    let needs = computed(move || {
        ids.with(|ids| {
            ids.iter()
                .filter(|id| store.needs_you(id))
                .cloned()
                .collect::<Vec<_>>()
        })
    });
    let rest = computed(move || {
        ids.with(|ids| {
            ids.iter()
                .filter(|id| !store.needs_you(id))
                .cloned()
                .collect::<Vec<_>>()
        })
    });
    let query = signal(store.filter());
    effect(move || {
        let q = query.get();
        untracked(|| {
            store.set_filter(q.clone());
            // Every conversation's messages, not only the ones loaded here.
            store.search_messages(&q);
        });
    });
    let searching = move || !store.filter().trim().is_empty();
    // Long lists are made a page at a time (`ui::Paged`); a new view
    // starts again at one.
    let room = ui::Paged::new();
    effect(move || {
        let _ = (store.sidebar_view(), searching(), store.showing_archived());
        room.reset();
    });
    // A selection belongs to the view it was made in: another view, filter
    // or search ends it, so nothing picked is ever out of sight.
    effect(move || {
        let _ = (
            store.sidebar_view(),
            store.filter(),
            store.showing_archived(),
            store.source_filter(),
        );
        untracked(|| store.stop_picking());
    });
    // What Select all picks and a Shift-click's range runs through: every
    // conversation the view lists, in the order it shows them, scrolled to
    // or not (the client has them all; paging only draws them).
    let scope = computed(move || {
        let flat = searching();
        let archived = store.showing_archived();
        match store.sidebar_view() {
            SidebarView::Projects if !flat => Vec::new(),
            SidebarView::Project(p) if !flat => ids.with(|ids| {
                ids.iter()
                    .filter(|id| store.session_project(id).as_ref() == Some(&p))
                    .cloned()
                    .collect()
            }),
            _ if archived && !flat => ids.get(),
            // Home and a search: Needs you first, then (Home) the pinned,
            // then the rest under the source filter.
            _ => {
                let mut out = needs.get();
                rest.with(|rest| {
                    if flat {
                        out.extend(rest.iter().cloned());
                        return;
                    }
                    out.extend(rest.iter().filter(|id| store.is_pinned(id)).cloned());
                    out.extend(
                        rest.iter()
                            .filter(|id| !store.is_pinned(id) && store.in_source(id))
                            .cloned(),
                    );
                });
                out
            }
        }
    });
    effect(move || {
        let order = scope.get();
        untracked(|| store.set_pick_order(order));
    });
    // On touch, All projects shows its drag handles only while the owner
    // has turned on Reorder (a handle on every row would take the scrolls
    // meant for the list); leaving the page turns it off.
    let reordering = signal(false);
    effect(move || {
        if !matches!(store.sidebar_view(), SidebarView::Projects) {
            untracked(|| reordering.set(false));
        }
    });
    view()
        .w_full()
        .flex_1()
        .bg(colors::SIDEBAR)
        // Compact drawers draw their exposed edge via `ui::drawer` (`BORDER`);
        // on desktop the docked sidebar keeps a quiet `LINE` separator.
        .style_when(
            move || !store.is_compact(),
            |s| s.border_r_1().border_color(colors::LINE),
        )
        // The top line: the name, connection dot (opens System), Search,
        // (a phone's) New conversation and Close; Search turns the line into
        // the field, Cancel turns it back.
        .child(
            when(move || store.picking(), move || picking_head(store, scope))
                .otherwise(move || top_line(store, query)),
        )
        // Pinned subview header (All projects, a project, or Archived) so deep
        // scrolling never loses the Back button or page title.
        .child(subview_head(store, reordering))
        // Under the page's header, so Back and the project's name lead and
        // the row below them starts a conversation there.
        .child(when(!ui::touch(), move || {
            view().px(px(ui::fit::sidebar_list_inset())).pt_1().child(
                sidebar_row(
                    move || store.page() == Page::Conversation && store.selected().is_none(),
                    move || new_here(store),
                )
                .accessibility_label(move || match store.sidebar_view() {
                    SidebarView::Project(_) => Some("New conversation in this project".into()),
                    _ => Some("New conversation".into()),
                })
                .child(icon(Glyph::Compose).text_color(colors::MUTED))
                .child(
                    // Inside a project its header, just above, names it.
                    text("New conversation")
                        .flex_1()
                        .number_of_lines(1)
                        .text_size(px(ui::fit::body())),
                )
                .child(when(
                    move || !store.is_compact(),
                    || ui::kbd(key_label("mod+n")),
                )),
            )
        }))
        .child(ui::refreshable(
            scroll()
                .flex_1()
                .on_scroll(move |e: &ScrollEvent| room.on_scroll(e))
                .child(
                    view()
                        .px(px(ui::fit::sidebar_list_inset()))
                        .pb_4()
                        .gap(px(1.0))
                        .on_mouse_enter(move |_: &MouseEvent| held.set(true))
                        .on_mouse_leave(move |_: &MouseEvent| held.set(false))
                        .child(dynamic(move || {
                            // Searching lists every match flat, and so do the
                            // archived; otherwise the view the owner is in.
                            let flat = searching();
                            let archived = store.showing_archived();
                            let shown = store.sidebar_view();
                            Some(untracked(move || {
                                if archived && !flat {
                                    // A project's own, asked for on its page.
                                    let project = match &shown {
                                        SidebarView::Project(id) => Some(id.clone()),
                                        _ => None,
                                    };
                                    return archived_page(store, project, ids, room);
                                }
                                if flat {
                                    return view()
                                        .gap(px(1.0))
                                        .child(group(store, "Needs you", needs, room))
                                        .child(group(store, "Conversations", rest, room));
                                }
                                match shown {
                                    SidebarView::Home => home(store, needs, rest, room),
                                    SidebarView::Projects => all_projects(store, ids, reordering),
                                    SidebarView::Project(id) => project_page(store, id, ids, room),
                                }
                            }))
                        }))
                        // Message hits open a message; picking acts on
                        // conversations, so they step aside meanwhile.
                        .child(when(move || !store.picking(), move || search_hits(store)))
                        // Only show a local empty-title message when message search
                        // has not run; once message search is Ready, `search_hits`
                        // owns the combined empty state so it never contradicts hits.
                        .child(when(
                            move || {
                                ids.with(Vec::is_empty)
                                    && !store.filter().trim().is_empty()
                                    && matches!(store.search(), SearchRead::Idle)
                            },
                            || {
                                ui::empty_line("No conversation matches")
                                    .px(px(ui::fit::sidebar_row_inset()))
                                    .py_2()
                            },
                        )),
                ),
            move || store.pull_refreshing(),
            move || store.pull_refresh(),
        ))
        .child(when(move || store.picking(), move || picking_bar(store)))
        // The connection line shows only when something is wrong: the dot by
        // the name opens System when healthy.
        .child(
            view()
                .style_when(
                    move || {
                        matches!(
                            store.felt(),
                            Felt::Online | Felt::Connecting | Felt::Reconnecting
                        )
                    },
                    |s| s.hidden(),
                )
                .child(ui::separator())
                .child(connection(store)),
        )
}

/// The list in the order it was shown, `fresh` being the order now: rows
/// still listed keep their places, rows gone drop out and new ones go at
/// the end, out of the way until the list is let go.
fn hold_order(shown: &[String], fresh: Vec<String>) -> Vec<String> {
    let now: std::collections::HashSet<&String> = fresh.iter().collect();
    let mut held: Vec<String> = shown
        .iter()
        .filter(|id| now.contains(id))
        .cloned()
        .collect();
    let kept: std::collections::HashSet<String> = held.iter().cloned().collect();
    held.extend(fresh.into_iter().filter(|id| !kept.contains(id)));
    held
}

/// A conversation's row, with its menu on a right click or a long press:
/// open it, pin or unpin it, stop its work, move it to a project.
fn session_row(store: Store, id: String, dated: bool) -> View {
    let editing = id.clone();
    let shown = id.clone();
    // Rename shows the name as a field in the row's place.
    view().child(
        when(
            move || store.renaming().as_deref() == Some(editing.as_str()),
            move || rename_field(store, id.clone()),
        )
        .otherwise(move || {
            let work = shown.clone();
            view()
                .child(menu_row(store, shown.clone(), dated))
                .child(work_line(store, work))
        }),
    )
}

/// Under a conversation's row, while it has agents at work: what waits on
/// the owner (an approval, answered here), else a failure, else how many
/// agents of each kind and how far along ("1 of 3 done · Claude Code ×2,
/// Codex"). Steps stay in the conversation; a tap opens its agents.
fn work_line(store: Store, id: String) -> View {
    let ask_id = id.clone();
    let asking = computed(move || store.approvals_for(&ask_id).into_iter().next());
    let open_id = id.clone();
    let work_id = id;
    let work = computed(move || store.agent_work(&work_id));
    view().child(dynamic(move || {
        if let Some(approval) = asking.get() {
            return Some(untracked(move || ask_line(store, approval)));
        }
        let work = work.get()?;
        let open_id = open_id.clone();
        Some(untracked(move || {
            let (words, color) = work_words(&work);
            let began = work.began_at_ms;
            let label = format!("{words}, open its agents");
            let btn = nsh_base::button()
                .w_full()
                .accessibility_label(label)
                .rounded(px(ui::radius::CONTROL))
                .active(|s| s.bg(colors::SELECTED))
                .focus_visible(|s| s.outline(px(2.0)).outline_color(colors::ACCENT))
                .on_press(move || store.open_agents(open_id.clone()));
            let btn = if ui::touch() {
                btn
            } else {
                btn.hover(|s| s.bg(colors::HOVER))
            };
            view().child(
                btn.child(
                    view()
                        .w_full()
                        .min_h(px(ui::Size::Sm.height()))
                        .flex_row()
                        .items_center()
                        .gap_2()
                        .pl(px(ui::fit::sidebar_body_indent()))
                        .pr(px(ui::fit::sidebar_row_inset()))
                        .py_1()
                        .child(work_marks(&work, words, color))
                        .child(
                            text(move || {
                                store.tick();
                                ui::time::span(now_ms().saturating_sub(began) / 1000)
                            })
                            .tabular_nums()
                            .text_size(px(ui::fit::meta()))
                            .text_color(colors::FAINT),
                        ),
                ),
            )
        }))
    }))
}

/// The work line's body: a failure in words; else how far along, then
/// each kind of agent by its mark with how many ("1 of 3 done · ◆×2 ●"),
/// a lone agent by its mark and name. The words stay the line's label.
fn work_marks(work: &crate::store::AgentWork, words: String, color: AdaptiveColor) -> View {
    let size = px(ui::fit::meta());
    let line = view()
        .flex_row()
        .items_center()
        .gap_1()
        .flex_1()
        .min_w(px(0.0));
    if !work.failed.is_empty() {
        return line.child(
            text(words)
                .flex_1()
                .min_w(px(0.0))
                .number_of_lines(1)
                .text_size(size)
                .text_color(color),
        );
    }
    let mut line = line;
    if work.total > 1 {
        line = line.child(
            text(format!("{} of {} done ·", work.done, work.total))
                .flex_shrink(0.0)
                .text_size(size)
                .text_color(color),
        );
    }
    let alone = work.kinds.len() == 1 && work.total == 1;
    for (name, mark, count) in &work.kinds {
        // Typed: the mark its runs record.
        let glyph = ui::agent_glyph(mark.as_deref());
        line = line.child(ui::icon_inline(glyph).text_color(color));
        if alone {
            line = line.child(
                text(name.clone())
                    .min_w(px(0.0))
                    .number_of_lines(1)
                    .text_size(size)
                    .text_color(color),
            );
        } else if *count > 1 {
            line = line.child(text(format!("×{count}")).text_size(size).text_color(color));
        }
    }
    line
}

/// The work line's words and colour: a failure first, else progress.
fn work_words(work: &crate::store::AgentWork) -> (String, AdaptiveColor) {
    if let Some(failed) = work.failed.first() {
        let running = work.total - work.done;
        let words = match running {
            0 => format!("{failed} failed"),
            n => format!("{failed} failed · {n} still running"),
        };
        return (words, colors::DANGER);
    }
    let kinds = work
        .kinds
        .iter()
        .map(|(name, _, count)| match count {
            1 => name.clone(),
            n => format!("{name} ×{n}"),
        })
        .collect::<Vec<_>>()
        .join(", ");
    // Progress first: a narrow row cuts the end, never the count.
    let mut words = if work.total > 1 {
        format!("{} of {} done · {kinds}", work.done, work.total)
    } else {
        kinds
    };
    if work.lined_up() {
        words.push_str(&format!(
            " · {}",
            ui::WorkState::Queued.word().to_lowercase()
        ));
    }
    (words, colors::MUTED)
}

/// A waiting approval under its conversation's row: who asks and what,
/// and Allow once / Deny when the card offers them, answered from here.
fn ask_line(store: Store, approval: Approval) -> View {
    let words = match approval
        .card
        .as_ref()
        .and_then(|card| card.asked_by.clone())
    {
        Some(who) => format!("{who}: {}", approval.summary),
        None => approval.summary.clone(),
    };
    let mut line = view()
        .flex_row()
        .items_center()
        .gap_2()
        .pl(px(ui::fit::sidebar_body_indent()))
        .pr(px(ui::fit::sidebar_row_inset()))
        .pb_1()
        .child(
            text(words)
                .flex_1()
                .min_w(px(0.0))
                .number_of_lines(2)
                .text_size(px(ui::fit::meta()))
                .text_color(colors::WARNING),
        );
    let review =
        approval.risk >= aidaemon_client_protocol::Risk::High || !approval.warnings.is_empty();
    store.answer_shown(AnswerSurface::Line, &approval.id);
    if approval.choices.is_empty() {
        for (decision, label, variant) in [
            // As the approval card words and styles them.
            (
                ApprovalDecision::ApproveOnce,
                "Allow once",
                ui::Variant::Primary,
            ),
            (ApprovalDecision::Deny, "Deny", ui::Variant::Danger),
        ] {
            if approval.options.contains(&decision) {
                let id = approval.id.clone();
                if review && decision == ApprovalDecision::ApproveOnce {
                    line = line.child(ui::action("Review", move || {
                        let id = id.clone();
                        store.leave_drawer(move || store.show_approval(&id));
                    }));
                    continue;
                }
                line = line.child(ui::btn(label, variant, ui::Size::Sm, move || {
                    store.resolve_clicked(AnswerSurface::Line, &id, decision);
                }));
            }
        }
    }
    line
}

/// The row with its menu.
fn menu_row(store: Store, id: String, dated: bool) -> View {
    let (open, pin, stop) = (id.clone(), id.clone(), id.clone());
    let pinned = untracked(|| store.is_pinned(&id));
    let current = untracked(|| store.session_project(&id));
    let mut actions = vec![
        ui::MenuAction::new("Open", move || {
            let open = open.clone();
            store.leave_drawer(move || store.select(Some(open)))
        }),
        {
            let first = id.clone();
            ui::MenuAction::new("Select", move || store.start_picking(Some(&first)))
        },
        ui::MenuAction::new(if pinned { "Unpin" } else { "Pin" }, move || {
            store.toggle_pin(&pin)
        }),
        {
            let working = stop.clone();
            ui::MenuAction::new("Stop its work", move || store.stop(&stop))
                .shown_when(move || store.is_working(&working))
        },
    ];
    // One line however many projects there are: the picker lists them,
    // with No project first to take it out of one.
    if untracked(|| !store.projects().is_empty()) {
        let session = id.clone();
        actions.push(ui::MenuAction::new(
            if current.is_some() {
                "Move to another project…"
            } else {
                "Move to project…"
            },
            move || store.start_moving(&session),
        ));
    }
    {
        let session = id.clone();
        actions.push(ui::MenuAction::new("Rename", move || {
            store.set_renaming(Some(session.clone()))
        }));
    }
    {
        let session = id.clone();
        let archived = untracked(|| store.is_archived(&id));
        actions.push(ui::MenuAction::new(
            if archived { "Bring back" } else { "Archive" },
            move || store.archive_session(&session, !archived),
        ));
    }
    {
        let session = id.clone();
        actions.push(
            ui::MenuAction::new("Delete", move || delete_session(store, &session))
                .shown_when(move || store.can_delete_sessions()),
        );
    }
    let (preview, title, open) = (id.clone(), id.clone(), id.clone());
    let is_open = computed(move || store.selected().as_deref() == Some(open.as_str()));
    // While the menu is up its row is the marked one, whichever
    // conversation is open behind it.
    let about = signal(false);
    ui::with_menu_about(
        move || store.title(&title),
        about,
        ui::with_preview(
            session_button(store, id, dated).style_when(move || about.get(), ui::menu_target),
            move || session_preview(store, preview),
            // The open conversation is on the page already.
            move || is_open.get(),
        ),
        actions,
    )
}

/// The row's name as a field: Return or Save keeps it, Esc or Cancel
/// leaves it; an empty name goes back to the one taken from what was said.
fn rename_field(store: Store, id: String) -> View {
    let name = signal(untracked(|| store.title(&id)));
    let save = {
        let id = id.clone();
        move || store.rename_session(&id, name.get_untracked())
    };
    let keep = save.clone();
    view()
        .px_2()
        .py_1()
        .gap_1()
        .child(
            ui::field("Name", name)
                .label("Conversation name")
                .auto_focus(true)
                .on_submit(move |_: &str| keep())
                .w_full(),
        )
        .child(
            view()
                .flex_row()
                .gap_1()
                .child(ui::submit("Save", save))
                .child(ui::row_action("Cancel", move || store.set_renaming(None))),
        )
}

/// More about a conversation than its row says: its title, where it is,
/// who answers it, when it last moved, and its last message.
fn session_preview(store: Store, id: String) -> View {
    let (title, place, agent, when, last) = (id.clone(), id.clone(), id.clone(), id.clone(), id);
    view()
        .gap_1()
        .child(
            text(move || store.title(&title))
                .number_of_lines(2)
                .text_size(px(ui::fit::small()))
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(colors::TEXT),
        )
        .child(
            text(move || {
                let mut parts = vec![store.place(&place)];
                if let Some(agent) = store.session_agent(&agent) {
                    parts.push(agent);
                }
                if let Some(at) = store.last_activity(&when) {
                    parts.push(ui::time::ago(at, crate::store::now_ms()));
                }
                parts.retain(|p| !p.is_empty());
                parts.join(" · ")
            })
            .number_of_lines(1)
            .text_size(px(ui::fit::meta()))
            .text_color(colors::FAINT),
        )
        .child(
            text(move || match store.last_message(&last) {
                Some((true, text)) => format!("You: {}", text.trim()),
                Some((false, text)) => text.trim().to_owned(),
                None => "Open it to read it.".to_owned(),
            })
            .number_of_lines(4)
            .text_size(px(ui::fit::meta()))
            .text_color(colors::MUTED),
        )
}

/// The sidebar's top line. Shut: "AIDaemon", Search, New conversation
/// (a phone's; a window has its own row) and Close (or ⌘K's hint). Open:
/// the search field across the line, focused, and Cancel, which clears it.
/// A search left in the field keeps it open.
/// The name button's own padding, taken from the line's so the name stays
/// aligned with the 16 pt sidebar content rail.
const NAME_INSET: f32 = 4.0;

fn top_line(store: Store, query: Signal<String>) -> View {
    let open = signal(!untracked(|| query.get()).trim().is_empty());
    let close = move || {
        query.set(String::new());
        open.set(false);
    };
    let header_action_size = if ui::touch() {
        ui::Size::Sm
    } else {
        ui::Size::Md
    };
    view()
        .min_h(px(ui::fit::bar()))
        .flex_row()
        .items_center()
        .pl(px(16.0 - NAME_INSET))
        // Touch: 2 pt right edge + 44 pt Close button centres × at 24 pt,
        // matching ⋮ below and the 22 pt grip/chevron rail. Desktop: 16 pt
        // right edge aligns ⌘K cleanly with timestamps.
        .pr(px(if ui::touch() {
            2.0
        } else {
            ui::fit::sidebar_list_inset() + ui::fit::sidebar_row_inset()
        }))
        .gap_1()
        .border_b_1()
        .border_color(colors::LINE)
        .child(
            when(
                move || open.get(),
                move || {
                    view()
                        .flex_1()
                        .flex_row()
                        .items_center()
                        .gap_1()
                        .pr(px(if ui::touch() { 6.0 } else { 0.0 }))
                        .child(
                            ui::field("Search", query)
                                .label("Search conversations")
                                .auto_focus(true)
                                .flex_1(),
                        )
                        // Search, then select what it found: the way to
                        // clear out many alike.
                        .child(when(
                            move || !query.get().trim().is_empty(),
                            move || {
                                ui::icon_btn(
                                    Glyph::Select,
                                    "Select conversations",
                                    header_action_size,
                                    move || store.start_picking(None),
                                )
                            },
                        ))
                        .child(ui::row_action("Cancel", close))
                },
            )
            .otherwise(move || {
                view()
                    .flex_1()
                    .flex_row()
                    .items_center()
                    .gap(px(if ui::touch() { 0.0 } else { 4.0 }))
                    // The name and connection dot sit tightly together as one
                    // unit (~8 pt gap): the name goes home; the dot opens System.
                    .child(
                        view()
                            .flex_row()
                            .items_center()
                            .child(ui::name_btn("AIDaemon", NAME_INSET, move || {
                                store.show_sidebar_view(SidebarView::Home);
                                store.leave_drawer(move || store.select(None));
                            }))
                            // Only when something is wrong: connected needs no
                            // mark, and the dot then opens System.
                            .child(when(
                                move || !matches!(store.felt(), Felt::Online),
                                move || {
                                    ui::status_dot(
                                        move || felt_status(&store.felt()).0,
                                        move || {
                                            format!("{}, open System", felt_status(&store.felt()).1)
                                        },
                                        move || store.leave_drawer(move || store.open_system()),
                                    )
                                },
                            )),
                    )
                    .child(view().flex_1())
                    .child(settings_button(store, header_action_size))
                    // Selection mode (All projects lists projects, not
                    // conversations).
                    .child(when(
                        move || !matches!(store.sidebar_view(), SidebarView::Projects),
                        move || {
                            ui::icon_btn(
                                Glyph::Select,
                                "Select conversations",
                                header_action_size,
                                move || store.start_picking(None),
                            )
                        },
                    ))
                    .child(ui::icon_btn(
                        Glyph::Search,
                        "Search conversations",
                        header_action_size,
                        move || open.set(true),
                    ))
                    .child(when(ui::touch(), move || {
                        ui::icon_btn(
                            Glyph::Compose,
                            "New conversation",
                            header_action_size,
                            move || new_here(store),
                        )
                    }))
                    // In a drawer it closes with a swipe toward its edge, a
                    // press beside it or the back button: no close button.
                    .child(when(
                        move || !store.is_compact(),
                        || ui::kbd(key_label("mod+k")),
                    ))
                    // A wide window's pane folds away (as Mod+B does); the
                    // page's bar then has the button that brings it back.
                    .child(when(
                        move || !store.is_compact(),
                        move || {
                            ui::icon_btn(
                                Glyph::Sidebar,
                                "Hide sidebar",
                                header_action_size,
                                move || store.toggle_sidebar(),
                            )
                        },
                    ))
            }),
        )
}

/// New conversation from the sidebar: inside a project's page it starts
/// there. At once, not after a drawer's slide (`Store::leave_drawer`):
/// its composer must take the focus inside the tap, the only place iOS
/// Safari raises the keyboard for it; the page is a light one.
fn new_here(store: Store) {
    match untracked(|| store.sidebar_view()) {
        SidebarView::Project(id) => store.new_in_project(Some(id)),
        // From a conversation in a project: a new one on code in the same
        // project's folder.
        _ => match untracked(|| store.current_project()) {
            Some(project) => store.new_in_project(Some(project)),
            None => store.with_keyboard(|| store.select(None)),
        },
    }
}

/// Home lists every project up to this many; past it, the pinned and the
/// ones used last (one fewer) and "All projects" in the last one's place.
const HOME_PROJECTS: usize = 4;

/// Home: what needs the owner, the pinned, the projects
/// used last, then every other conversation, newest first.
fn home(store: Store, needs: Memo<Vec<String>>, rest: Memo<Vec<String>>, room: ui::Paged) -> View {
    let pinned = computed(move || {
        rest.with(|ids| {
            ids.iter()
                .filter(|id| store.is_pinned(id))
                .cloned()
                .collect::<Vec<_>>()
        })
    });
    let recent = computed(move || {
        rest.with(|ids| {
            ids.iter()
                .filter(|id| !store.is_pinned(id) && store.in_source(id))
                .cloned()
                .collect::<Vec<_>>()
        })
    });
    let all = computed(move || store.projects());
    // As sorted (the pinned first, then the owner's order, else the ones
    // used last); "All projects" takes the last place when some are left
    // out.
    let shown = computed(move || {
        let room = if all.with(Vec::len) > HOME_PROJECTS {
            HOME_PROJECTS - 1
        } else {
            HOME_PROJECTS
        };
        store.home_projects(room)
    });
    let more = computed(move || all.with(Vec::len) > shown.with(Vec::len));
    let total_projects = computed(move || all.with(Vec::len));
    // A finger reorders Home's projects from the row's menu (Move up,
    // Move down): a handle on each row would take the list's scrolls.
    let reorder = Reorder::new(shown, false, signal(!ui::touch()));
    view()
        .gap(px(1.0))
        .child(group(store, "Needs you", needs, room))
        .child(super::terminals::sidebar_section(store))
        .child(group(store, "Pinned", pinned, room))
        // Its plus opens the new project form right here, as the
        // Terminals header's opens a new terminal.
        .child(sidebar_section_header(
            "Projects",
            Some(ui::icon_btn(
                Glyph::Plus,
                "New project",
                ui::Size::Sm,
                move || store.show_project_form(!store.project_form_open()),
            )),
        ))
        .child(when(
            move || store.project_form_open(),
            move || project_form(store),
        ))
        .child(view().gap(px(ROW_GAP)).child(each(
            shown,
            |id: &String| id.clone(),
            move |id, _| project_row(store, id.get_untracked(), Some(reorder)),
        )))
        .child(when(more, move || {
            sidebar_row(
                || false,
                move || store.show_sidebar_view(SidebarView::Projects),
            )
            .min_h(px(ui::fit::compact_row()))
            .accessibility_label("All projects")
            .child(icon(Glyph::Grid).text_color(colors::FAINT))
            .child(
                text("All projects")
                    .flex_1()
                    .text_size(px(ui::fit::body()))
                    .text_color(colors::MUTED),
            )
            .child(
                text(move || total_projects.get().to_string())
                    .tabular_nums()
                    .text_size(px(ui::fit::meta()))
                    .text_color(colors::FAINT),
            )
            .child(ui::icon_inline(Glyph::Chevron).text_color(colors::FAINT))
        }))
        // Their heading, with which ones are listed as one filter: where
        // they came from (when from more than one place) and the archived
        // (when there are any).
        .child(sidebar_section_header(
            "Recent",
            Some(view().child(when(
                move || !store.sources().is_empty() || store.archived_count() > 0,
                move || source_filter(store),
            ))),
        ))
        .child(listed(store, recent, room))
        .child(when(
            move || recent.with(Vec::is_empty) && store.source_filter() != Source::All,
            || {
                ui::empty_line("None from here")
                    .px(px(ui::fit::sidebar_row_inset()))
                    .py_1()
            },
        ))
}

/// A drag reordering a list of projects (Home's, or every project's):
/// which one and how far it moved, the list as it stands, and how tall its
/// rows are (`detailed`: a second line, the folder). `measured_row` tracks
/// the actual laid-out row height so drag landing stays accurate under large
/// system text sizes.
#[derive(Clone, Copy)]
struct Reorder {
    drag: Signal<Option<(String, f32)>>,
    order: Memo<Vec<String>>,
    detailed: bool,
    measured_row: Signal<f32>,
    /// Whether the rows show their drag handles (always with a pointer).
    handles: Signal<bool>,
}

/// The gap between two project rows.
const ROW_GAP: f32 = 1.0;

impl Reorder {
    fn new(order: Memo<Vec<String>>, detailed: bool, handles: Signal<bool>) -> Self {
        let initial = ui::fit::compact_row()
            + if detailed {
                if ui::touch() { 18.0 } else { 14.0 }
            } else {
                0.0
            };
        Self {
            drag: signal(None),
            order,
            detailed,
            measured_row: signal(initial),
            handles,
        }
    }

    /// A row's minimum height, falling back to the measured height when OS
    /// font scaling grows the row past its baseline.
    fn min_row(&self) -> f32 {
        ui::fit::compact_row()
            + if self.detailed {
                if ui::touch() { 18.0 } else { 14.0 }
            } else {
                0.0
            }
    }

    /// Current laid-out row height for drag stride and handle height.
    fn row(&self) -> f32 {
        self.measured_row.get().max(self.min_row())
    }

    fn note_row_height(&self, height: f32) {
        if height > 0.0 && (self.measured_row.get_untracked() - height).abs() > 0.5 {
            self.measured_row.set(height);
        }
    }

    /// A drag moves a row a place each this far.
    fn step(&self) -> f32 {
        self.row() + ROW_GAP
    }
}

impl Reorder {
    /// Where the dragged row would land: `(from, to)`.
    fn target(&self) -> Option<(usize, usize)> {
        let (id, dy) = self.drag.get()?;
        self.order.with(|ids| {
            let from = ids.iter().position(|p| *p == id)?;
            let step = self.step();
            let to = (from as f32 + (dy / step).round()).clamp(0.0, (ids.len() - 1) as f32);
            Some((from, to as usize))
        })
    }

    /// How far row `id` moves while another is dragged: a place, out of
    /// the dragged one's way; the dragged one follows the pointer.
    fn offset(&self, id: &str) -> f32 {
        let Some((dragged, dy)) = self.drag.get() else {
            return 0.0;
        };
        if dragged == id {
            return dy;
        }
        let Some((from, to)) = self.target() else {
            return 0.0;
        };
        let at = self.order.with(|ids| ids.iter().position(|p| p == id));
        let step = self.step();
        match at {
            Some(at) if from < to && at > from && at <= to => -step,
            Some(at) if to < from && at >= to && at < from => step,
            _ => 0.0,
        }
    }
}

/// A project's row: its name and how many conversations it has; a press
/// goes inside it, its menu pins, moves or deletes it. `reorder` adds a
/// quiet inline drag handle (and `detailed` shows its folder).
fn project_row(store: Store, id: String, reorder: Option<Reorder>) -> View {
    let (name, folder, label, open, count_id) =
        (id.clone(), id.clone(), id.clone(), id.clone(), id.clone());
    let count = computed(move || {
        store
            .session_ids()
            .iter()
            .filter(|s| {
                store.session_project(s).as_deref() == Some(count_id.as_str())
                    && !store.is_archived(s)
            })
            .count()
    });
    let (start, edit, pin, gone) = (id.clone(), id.clone(), id.clone(), id.clone());
    let (up, can_up, down, can_down) = (id.clone(), id.clone(), id.clone(), id.clone());
    let pinned_id = id.clone();
    let pinned = move || store.is_project_pinned(&pinned_id);
    let pin_label = if untracked(&pinned) {
        "Unpin"
    } else {
        "Pin to the top"
    };
    let actions = vec![
        // At once, as `new_here`: the keyboard comes up inside the tap.
        ui::MenuAction::new("New conversation here", move || {
            store.new_in_project(Some(start.clone()))
        }),
        ui::MenuAction::new(pin_label, move || store.toggle_project_pin(&pin)),
        ui::MenuAction::new("Move up", move || store.move_project_by(&up, -1))
            .shown_when(move || reorder.is_some() && store.can_move_project(&can_up, -1)),
        ui::MenuAction::new("Move down", move || store.move_project_by(&down, 1))
            .shown_when(move || reorder.is_some() && store.can_move_project(&can_down, 1)),
        ui::MenuAction::new("Edit name or folder", move || {
            store.show_sidebar_view(SidebarView::Project(edit.clone()));
            store.edit_project(&edit);
        }),
        ui::MenuAction::new("Delete project…", move || confirm_delete(store, &gone)),
    ];
    let mut names = view().flex_1().min_w(px(0.0)).gap(px(2.0)).child(
        text(move || store.project(&name).map(|p| p.name).unwrap_or_default())
            .number_of_lines(1)
            .text_size(px(ui::fit::body())),
    );
    if reorder.is_some_and(|r| r.detailed) {
        names = names.child(
            text(move || {
                store
                    .project(&folder)
                    .and_then(|p| p.path)
                    .map(|path| short_path(&path))
                    .unwrap_or_else(|| "No folder".to_owned())
            })
            .number_of_lines(1)
            .text_size(px(ui::fit::meta()))
            .text_color(colors::FAINT),
        );
    }
    let star = pinned.clone();
    let mut line = sidebar_row(
        || false,
        move || store.show_sidebar_view(SidebarView::Project(open.clone())),
    )
    .min_h(px(ui::fit::compact_row()))
    .accessibility_label(move || {
        Some(SharedString::from(format!(
            "Project {}{}, {} conversations",
            store.project(&label).map(|p| p.name).unwrap_or_default(),
            if pinned() { ", pinned" } else { "" },
            count.get()
        )))
    })
    .child(icon(Glyph::Folder).text_color(colors::MUTED))
    .child(names)
    .child(when(star, || {
        ui::icon_inline(Glyph::Pinned).text_color(colors::FAINT)
    }))
    .child(
        view().flex_row().justify_end().min_w(px(20.0)).child(
            text(move || match count.get() {
                0 => String::new(),
                n => n.to_string(),
            })
            .tabular_nums()
            .text_size(px(ui::fit::meta()))
            .text_color(colors::FAINT),
        ),
    );
    let about = signal(false);
    line = line.style_when(move || about.get(), ui::menu_target);
    let about_id = id.clone();
    let about_name = move || store.project(&about_id).map(|p| p.name).unwrap_or_default();
    let Some(reorder) = reorder else {
        return ui::with_menu_about(
            about_name,
            about,
            line.child(ui::icon_inline(Glyph::Chevron).text_color(colors::FAINT)),
            actions,
        );
    };
    // Tighten inner right padding before the sibling drag handle so the count
    // sits closer to the grip and the grip centres on the chevron rail.
    // Without a handle the row ends in its chevron, as any other.
    line = line
        .min_h(px(reorder.min_row()))
        .style_when(move || reorder.handles.get(), |s| s.pr_0())
        .child(when(
            move || !reorder.handles.get(),
            || ui::icon_inline(Glyph::Chevron).text_color(colors::FAINT),
        ));
    let (moving, offset_id, handle_id) = (id.clone(), id.clone(), id.clone());
    let lifted = move || {
        reorder
            .drag
            .with(|d| d.as_ref().is_some_and(|(d, _)| *d == moving))
    };
    view()
        .translate_y(move || DefiniteLength::from(px(reorder.offset(&offset_id))))
        .z_index({
            let lifted = lifted.clone();
            move || if lifted() { 1 } else { 0 }
        })
        .rounded(px(ui::radius::CONTROL))
        .style_when(lifted, |s| s.bg(colors::SURFACE).shadow_md())
        .on_layout(move |bounds: &Bounds<Points>| reorder.note_row_height(bounds.size.height.0))
        .child(
            view()
                .flex_row()
                .items_center()
                .child(
                    view()
                        .flex_1()
                        .min_w(px(0.0))
                        .child(ui::with_menu_about(about_name, about, line, actions)),
                )
                .child(when(
                    move || reorder.handles.get(),
                    move || drag_handle(store, reorder, handle_id.clone()),
                )),
        )
}

/// The handle a project's row is dragged by, up or down the list.
fn drag_handle(store: Store, reorder: Reorder, id: String) -> View {
    let (grant, end) = (id.clone(), id.clone());
    view()
        .test_id(&format!("drag:{id}"))
        // 36 pt visual lane + 4 pt hit_slop on each side = 44 pt touch target,
        // centring the inline grip on the same right rail as All projects' chevron.
        .w(px(if ui::touch() { 36.0 } else { 24.0 }))
        .h(move || px(reorder.row()))
        .hit_slop(EdgeInsets::all(px(if ui::touch() { 4.0 } else { 0.0 })))
        .items_center()
        .justify_center()
        // The mouse's and a finger's; the keyboard and a screen reader
        // have Move up and Move down in the row's menu. Kept at full FAINT
        // token contrast (no extra opacity dimming) so contrast stays >= 4.5:1.
        .child(ui::icon_inline(Glyph::Grip).text_color(colors::FAINT))
        .claim_touches(TouchClaim::on_start())
        .keep_touches(true)
        .on_responder_grant(move |_: &ResponderEvent| {
            reorder.drag.set(Some((grant.clone(), 0.0)));
        })
        .on_responder_move(move |e: &ResponderEvent| {
            reorder.drag.update(|d| {
                if let Some((_, dy)) = d {
                    *dy = e.gesture.delta.y.0;
                }
            });
        })
        .on_responder_release(move |_: &ResponderEvent| {
            let target = untracked(|| reorder.target());
            reorder.drag.set(None);
            if let Some((from, to)) = target
                && from != to
            {
                store.move_project(&end, to);
            }
        })
        .on_responder_terminate(move |_: &ResponderEvent| reorder.drag.set(None))
}

/// Ask, then delete a project: its conversations go to no project, its
/// folder stays.
fn confirm_delete(store: Store, id: &str) {
    let Some(project) = untracked(|| store.project(id)) else {
        return;
    };
    let chats = untracked(|| {
        store
            .session_ids()
            .iter()
            .filter(|s| store.session_project(s).as_deref() == Some(id))
            .count()
    });
    let moved = match chats {
        0 => "It has no conversations.".to_owned(),
        1 => "Its conversation moves to No project.".to_owned(),
        n => format!("Its {n} conversations move to No project."),
    };
    let folder = match project.path {
        Some(path) => format!(" The folder {} stays as it is.", short_path(&path)),
        None => String::new(),
    };
    let id = id.to_owned();
    ui::confirm(
        delete_question(&project.name),
        format!("{moved}{folder}"),
        "Delete",
        move || store.delete_project(&id),
    );
}

/// "Delete <name>?", without doubling the punctuation a name (often a
/// conversation's first message) already ends with: "Delete Say hi?", not
/// "Delete Say hi.?".
fn delete_question(name: &str) -> String {
    let name = name.trim_end().trim_end_matches(['.', ',', ':', ';']);
    if name.ends_with(['?', '!']) {
        format!("Delete {name}")
    } else {
        format!("Delete {name}?")
    }
}

/// Ask, then delete a conversation for good, as `/wipe` erases one.
/// Delete one conversation: at once with Undo on the note, unless its
/// work still runs, which a delete stops: then the dialog asks first.
fn delete_session(store: Store, id: &str) {
    if untracked(|| store.is_working(id)) {
        confirm_delete_session(store, id);
    } else {
        store.delete_later(vec![id.to_owned()]);
    }
}

fn confirm_delete_session(store: Store, id: &str) {
    let title = untracked(|| store.title(id));
    let id = id.to_owned();
    ui::confirm(
        delete_question(&title),
        "Its messages, runs and summaries are erased for good, and its running work stops. \
         Facts already saved to memory are kept."
            .to_owned(),
        "Delete",
        move || store.delete_later(vec![id]),
    );
}

/// The top line while picking: Cancel, how many are picked, and Select
/// all (every conversation `scope` lists, scrolled to or not) or, once
/// all are, Select none.
fn picking_head(store: Store, scope: Memo<Vec<String>>) -> View {
    let count = computed(move || store.picked().len());
    let all = computed(move || {
        let total = scope.with(Vec::len);
        total > 0 && count.get() >= total && scope.with(|s| s.iter().all(|id| store.is_picked(id)))
    });
    view()
        .min_h(px(ui::fit::bar()))
        .flex_row()
        .items_center()
        .gap_1()
        .px(px(ui::fit::sidebar_list_inset()))
        .border_b_1()
        .border_color(colors::LINE)
        .child(ui::row_action("Cancel", move || store.stop_picking()))
        .child(
            text(move || match count.get() {
                0 => "0 selected".to_owned(),
                n => format!("{n} selected"),
            })
            .flex_1()
            .min_w(px(0.0))
            .number_of_lines(1)
            .text_size(px(ui::fit::body()))
            .font_weight(FontWeight::SEMIBOLD)
            .text_color(colors::TEXT)
            .accessibility_live_region(|| nsh_core::LiveRegion::Polite),
        )
        .child(dynamic(move || {
            // Rebuilt as the count or the scope changes: its words say it.
            // Short, so the count beside it is never cut: the list under
            // it already shows what "all" is (a search's matches, a project).
            let label = if all.get() {
                "Select none".to_owned()
            } else {
                match scope.with(Vec::len) {
                    1 => "Select 1".to_owned(),
                    n => format!("Select all {n}"),
                }
            };
            let empty = scope.with(Vec::is_empty);
            Some(untracked(move || {
                ui::row_action(label, move || {
                    if all.get_untracked() {
                        store.pick_only(Vec::new());
                    } else {
                        store.pick_all();
                    }
                })
                .disabled(empty)
            }))
        }))
}

/// Under the list while picking: what to do with the picked ones. Archive
/// (Bring back when all are archived), Move…, Pin (Unpin when all are
/// pinned) and Delete…, last; none does anything with none picked.
fn picking_bar(store: Store) -> View {
    let none = move || store.picked().is_empty();
    let all_archived = move || {
        let picked = store.picked();
        !picked.is_empty() && picked.iter().all(|id| store.is_archived(id))
    };
    let all_pinned = move || {
        let picked = store.picked();
        !picked.is_empty() && picked.iter().all(|id| store.is_pinned(id))
    };
    view()
        .flex_row()
        .flex_wrap()
        .items_center()
        .justify_between()
        .gap_1()
        .px(px(ui::fit::sidebar_list_inset()))
        .py_2()
        .pb_safe_area()
        .border_t_1()
        .border_color(colors::LINE)
        .child(
            when(all_archived, move || {
                ui::row_action("Bring back", move || store.archive_picked(false)).disabled(none)
            })
            .otherwise(move || {
                ui::row_action("Archive", move || store.archive_picked(true)).disabled(none)
            }),
        )
        .child(when(
            move || !store.projects().is_empty(),
            move || {
                ui::row_action("Move…", move || {
                    store.start_moving_all(untracked(|| store.picked()))
                })
                .disabled(none)
            },
        ))
        .child(
            when(all_pinned, move || {
                ui::row_action("Unpin", move || store.pin_picked(false)).disabled(none)
            })
            .otherwise(move || {
                ui::row_action("Pin", move || store.pin_picked(true)).disabled(none)
            }),
        )
        .child(when(
            move || store.can_delete_sessions(),
            move || ui::row_action("Delete", move || delete_picked(store)).disabled(none),
        ))
}

/// Delete the picked conversations: at once, with Undo on the note for
/// as long as it shows. When some still work (a delete stops it) a dialog
/// asks first: how many, the first few by name, how many work, and what
/// is kept.
fn delete_picked(store: Store) {
    let ids = untracked(|| store.picked());
    if ids.is_empty() {
        return;
    }
    let working = untracked(|| ids.iter().filter(|id| store.is_working(id)).count());
    if working == 0 {
        store.delete_picked();
        return;
    }
    let n = ids.len();
    let named: Vec<String> = untracked(|| ids.iter().take(3).map(|id| store.title(id)).collect());
    ui::confirm(
        format!("Delete {}?", crate::store::conversations(n)),
        delete_many_detail(&named, n, working),
        format!("Delete {n}"),
        move || store.delete_picked(),
    );
}

/// The body of [`delete_picked`]'s question.
fn delete_many_detail(named: &[String], total: usize, working: usize) -> String {
    let mut out = named.join(", ");
    if total > named.len() {
        out.push_str(&format!(" and {} more", total - named.len()));
    }
    out.push_str(
        ". Their messages, runs and summaries are erased for good. \
         Facts already saved to memory are kept.",
    );
    match working {
        0 => {}
        1 => out.push_str(" 1 is still working: its work stops."),
        n => out.push_str(&format!(" {n} are still working: their work stops.")),
    }
    out
}

/// "New project": opens the form.
fn new_project_row(store: Store) -> View {
    view().child(
        sidebar_row(|| false, move || store.show_project_form(true))
            .min_h(px(ui::fit::compact_row()))
            .accessibility_label("New project")
            .child(icon(Glyph::Plus).text_color(colors::FAINT))
            .child(
                text("New project")
                    .flex_1()
                    .text_size(px(ui::fit::body()))
                    .text_color(colors::MUTED),
            ),
    )
}

/// Pinned subview header rendered above the scroll area for All projects,
/// a project page, or Archived, so deep scrolling keeps Back and the title
/// in view.
fn subview_head(store: Store, reordering: Signal<bool>) -> View {
    view().child(dynamic(move || {
        if !store.filter().trim().is_empty() {
            return None;
        }
        let archived = store.showing_archived();
        let shown = store.sidebar_view();
        if archived {
            let project = match shown {
                SidebarView::Project(id) => Some(id),
                _ => None,
            };
            return Some(untracked(move || {
                page_head(
                    store,
                    move || match project.as_ref().and_then(|id| store.project(id)) {
                        Some(project) => format!("Archived in {}", project.name),
                        None => "Archived".to_owned(),
                    },
                    None,
                    view(),
                )
            }));
        }
        match shown {
            SidebarView::Home => None,
            SidebarView::Projects => Some(untracked(move || {
                // A finger drags a project only after asking to: Reorder
                // shows the handles, Done puts them away.
                let tools = view();
                let tools = if ui::touch() {
                    tools.child(dynamic(move || {
                        let on = reordering.get();
                        if !on && store.projects().len() < 2 {
                            return None;
                        }
                        Some(untracked(move || {
                            ui::action(if on { "Done" } else { "Reorder" }, move || {
                                reordering.set(!on)
                            })
                        }))
                    }))
                } else {
                    tools
                };
                page_head(store, || "Projects".to_owned(), None, tools)
            })),
            SidebarView::Project(id) => Some(untracked(move || {
                let (name, edit, put_away) = (id.clone(), id.clone(), id.clone());
                let (pin, unpin, pinned, unpinned, gone) =
                    (id.clone(), id.clone(), id.clone(), id.clone(), id.clone());
                let (copy, copyable) = (id.clone(), id.clone());
                let archived_btn = dynamic(move || {
                    let any = store.session_ids().iter().any(|s| {
                        store.is_archived(s)
                            && store.session_project(s).as_deref() == Some(put_away.as_str())
                    });
                    any.then(|| {
                        untracked(|| {
                            ui::icon_btn(
                                Glyph::Archive,
                                "Archived conversations in this project",
                                ui::Size::Sm,
                                move || store.show_archived(true),
                            )
                        })
                    })
                });
                // Its folder: the way into its files (a page of their own,
                // no conversation needed), lit while that page shows them;
                // without one, the way to add one.
                let (files, files_on, add, has) = (id.clone(), id.clone(), id.clone(), id.clone());
                let folder_btn = dynamic(move || {
                    let any = store
                        .project(&has)
                        .and_then(|p| p.path)
                        .is_some_and(|f| !f.trim().is_empty());
                    let (files, files_on, add) = (files.clone(), files_on.clone(), add.clone());
                    Some(untracked(move || {
                        if any {
                            let on = computed(move || store.showing_files_of(&files_on));
                            ui::icon_nav_btn(
                                Glyph::Folder,
                                "This project's files",
                                ui::Size::Sm,
                                move || on.get(),
                                || false,
                                move || store.open_project_files(&files),
                            )
                        } else {
                            ui::icon_btn(
                                Glyph::Folder,
                                "Add a folder to this project",
                                ui::Size::Sm,
                                move || store.edit_project(&add),
                            )
                        }
                    }))
                });
                // The folder's path under the name, whole in its hint.
                let at = id.clone();
                let path = dynamic(move || {
                    let path = store
                        .project(&at)
                        .and_then(|p| p.path)
                        .filter(|f| !f.trim().is_empty())?;
                    Some(untracked(move || {
                        // The folder's own name always shows: what leads to
                        // it gives way first, cut from its start where the
                        // platform can (the web build cuts its end).
                        let shown = home_path(&path);
                        let (lead, name) = match shown.trim_end_matches('/').rfind('/') {
                            Some(at) => (shown[..at].to_owned(), shown[at..].to_owned()),
                            None => (String::new(), shown.clone()),
                        };
                        let part = |words: String| {
                            text(words)
                                .min_w(px(0.0))
                                .number_of_lines(1)
                                .font_family(ui::theme::MONO)
                                .text_size(px(ui::fit::small()))
                                .text_color(colors::MUTED)
                        };
                        ui::with_hint(
                            path.clone(),
                            view()
                                .flex_row()
                                .min_w(px(0.0))
                                .child(
                                    part(lead)
                                        .flex_shrink(1000.0)
                                        .text_overflow(nsh_core::EllipsizeMode::Head),
                                )
                                .child(part(name).flex_shrink(1.0)),
                        )
                    }))
                });
                let tools = view()
                    .flex_row()
                    .items_center()
                    .child(folder_btn)
                    .child(archived_btn)
                    .child(ui::press_menu(
                        Glyph::More,
                        "Project options",
                        vec![
                            ui::MenuAction::new("Pin to the top", move || {
                                store.toggle_project_pin(&pin)
                            })
                            .shown_when(move || !store.is_project_pinned(&unpinned)),
                            ui::MenuAction::new("Unpin", move || store.toggle_project_pin(&unpin))
                                .shown_when(move || store.is_project_pinned(&pinned)),
                            ui::MenuAction::new("Copy folder path", move || {
                                if let Some(path) = store.project(&copy).and_then(|p| p.path) {
                                    drop(set_clipboard_text(path));
                                }
                            })
                            .shown_when(move || {
                                store
                                    .project(&copyable)
                                    .and_then(|p| p.path)
                                    .is_some_and(|f| !f.trim().is_empty())
                            }),
                            ui::MenuAction::new("Edit name or folder", move || {
                                store.edit_project(&edit)
                            }),
                            ui::MenuAction::new("Delete project…", move || {
                                confirm_delete(store, &gone)
                            }),
                        ],
                    ));
                page_head(
                    store,
                    move || store.project(&name).map(|p| p.name).unwrap_or_default(),
                    Some(view().child(path)),
                    tools,
                )
            })),
        }
    }))
}

/// The top of a page inside the sidebar: Back, its title and what it
/// offers. Back is 44 pt on touch starting at 4 pt so the title lands on the
/// 48 pt inner rail beside the folder/New-conversation labels below it.
fn page_head(
    store: Store,
    title: impl Fn() -> String + 'static,
    under: Option<View>,
    tools: View,
) -> View {
    let in_project = untracked(|| {
        store.showing_archived() && matches!(store.sidebar_view(), SidebarView::Project(_))
    });
    view()
        .flex_row()
        .items_center()
        .gap(px(if ui::touch() { 0.0 } else { 4.0 }))
        .pl(px(if ui::touch() {
            4.0
        } else {
            ui::fit::sidebar_list_inset()
        }))
        .pr(px(if ui::touch() {
            2.0
        } else {
            ui::fit::sidebar_list_inset()
        }))
        .py(px(2.0))
        .border_b_1()
        .border_color(colors::LINE)
        .child(ui::icon_btn(
            Glyph::Back,
            if in_project {
                "Back to the project"
            } else {
                "Back to all conversations"
            },
            ui::Size::Sm,
            move || {
                // A project's archived are a page of the project's.
                if in_project {
                    store.show_archived(false);
                } else {
                    store.show_sidebar_view(SidebarView::Home)
                }
            },
        ))
        .child(
            view()
                .flex_1()
                .min_w(px(0.0))
                .child(
                    text(title)
                        .number_of_lines(1)
                        .role(AccessibilityRole::Header)
                        .text_size(px(ui::fit::body()))
                        .font_weight(FontWeight::SEMIBOLD),
                )
                .children(under),
        )
        .child(tools)
}

/// Every project, each with its folder, the pinned first and each dragged
/// into place by its handle, then New project.
fn all_projects(store: Store, _ids: Memo<Vec<String>>, reordering: Signal<bool>) -> View {
    let handles = if ui::touch() {
        reordering
    } else {
        signal(true)
    };
    let reorder = Reorder::new(computed(move || store.sorted_projects()), true, handles);
    view()
        .pt_1()
        .gap(px(1.0))
        .child(view().gap(px(ROW_GAP)).child(each(
            reorder.order,
            |id: &String| id.clone(),
            move |id, _| project_row(store, id.get_untracked(), Some(reorder)),
        )))
        .child(when(
            move || store.project_form_open(),
            move || project_form(store),
        ))
        .child(when(
            move || !store.project_form_open(),
            move || new_project_row(store),
        ))
}

/// One project's conversations (its header, pinned above, carries its
/// folder). A window's top row already starts one here; on a phone the
/// Conversations header's plus does, as the Projects and Terminals
/// headers' do, and with none yet a labelled row stands in for the list so
/// a new project shows the way plainly.
fn project_page(store: Store, id: String, ids: Memo<Vec<String>>, room: ui::Paged) -> View {
    let mine = {
        let id = id.clone();
        computed(move || {
            ids.with(|ids| {
                ids.iter()
                    .filter(|s| store.session_project(s).as_deref() == Some(id.as_str()))
                    .cloned()
                    .collect::<Vec<_>>()
            })
        })
    };
    // At once, as `new_here`: the keyboard comes up inside the tap.
    let start = move || store.new_in_project(Some(id.clone()));
    let plus = start.clone();
    view()
        .pt_1()
        .gap(px(1.0))
        .child(when(
            move || store.project_form_open(),
            move || project_form(store),
        ))
        .child(when(
            move || !mine.with(Vec::is_empty),
            move || {
                let plus = plus.clone();
                sidebar_section_header(
                    "Conversations",
                    ui::touch().then(|| {
                        ui::icon_btn(
                            Glyph::Plus,
                            "New conversation in this project",
                            ui::Size::Sm,
                            plus,
                        )
                    }),
                )
            },
        ))
        .child(when(
            move || !ui::touch() && mine.with(Vec::is_empty),
            move || {
                ui::empty_line("No conversations yet")
                    .px(px(ui::fit::sidebar_row_inset()))
                    .py_1()
            },
        ))
        .child(when(
            move || ui::touch() && mine.with(Vec::is_empty),
            move || {
                let start = start.clone();
                sidebar_row(|| false, start)
                    .min_h(px(ui::fit::compact_row()))
                    .accessibility_label("New conversation in this project")
                    .child(icon(Glyph::Compose).text_color(colors::MUTED))
                    .child(
                        text("New conversation")
                            .flex_1()
                            .number_of_lines(1)
                            .text_size(px(ui::fit::body())),
                    )
            },
        ))
        .child(listed(store, mine, room))
}

/// Conversations newest first, each with when it last moved; no day
/// headings, nothing held back but what scrolling has not reached yet
/// ([`ui::Paged`]).
fn listed(store: Store, ids: Memo<Vec<String>>, room: ui::Paged) -> View {
    view().gap(px(1.0)).child(each(
        room.of(ids),
        |id: &String| id.clone(),
        move |id, _| session_row(store, id.get_untracked(), true),
    ))
}

/// Which conversations are listed, as one filter: where they came from,
/// and last the archived, which open as their own page.
fn source_filter(store: Store) -> View {
    const ARCHIVED: &str = "archived";
    let shown = move || store.source_filter().label().to_owned();
    // With one place only there is still "All" to be on.
    let sources = move || match store.sources() {
        found if found.is_empty() => vec![Source::All],
        found => found,
    };
    ui::pick_list(
        ui::Picker {
            title: "Show",
            items: move || {
                let chosen = store.source_filter();
                let mut items = sources()
                    .into_iter()
                    .enumerate()
                    .map(|(at, source)| {
                        let item = ui::PickItem::new(at.to_string(), source.label())
                            .checked(source == chosen);
                        match filter_glyph(source) {
                            Some(glyph) => item.glyph(glyph),
                            None => item,
                        }
                    })
                    .collect::<Vec<_>>();
                match store.archived_count() {
                    0 => {}
                    count => items.push(
                        ui::PickItem::new(ARCHIVED, "Archived")
                            .detail(if count == 1 {
                                "1 conversation".to_owned()
                            } else {
                                format!("{count} conversations")
                            })
                            .glyph(Glyph::Archive),
                    ),
                }
                items
            },
            pick: move |picked: String| {
                if picked == ARCHIVED {
                    store.show_archived(true);
                } else if let Some(source) = picked
                    .parse::<usize>()
                    .ok()
                    .and_then(|at| sources().into_iter().nth(at))
                {
                    store.set_source_filter(source);
                }
            },
            action: None,
        },
        move || format!("Show conversations from: {}", shown()),
        view()
            .min_h(px(if ui::touch() { 32.0 } else { 24.0 }))
            .hit_slop(EdgeInsets::all(px(if ui::touch() { 6.0 } else { 0.0 })))
            .flex_row()
            .items_center()
            .gap_1()
            .px_2()
            .child(dynamic(move || {
                let glyph = filter_glyph(store.source_filter())?;
                Some(untracked(move || {
                    ui::icon_inline(glyph)
                        .text_color(colors::MUTED)
                        .accessibility_elements_hidden(true)
                }))
            }))
            .child(
                text(shown)
                    .text_size(px(ui::fit::meta()))
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(colors::MUTED),
            )
            .child(
                ui::icon_inline(Glyph::Down)
                    .text_color(colors::FAINT)
                    .accessibility_elements_hidden(true),
            ),
        false,
    )
}

/// The project form: a new project, or the one being edited.
fn project_form(store: Store) -> View {
    let editing = untracked(|| store.project_editing().and_then(|id| store.project(&id)));
    let name = signal(editing.as_ref().map(|p| p.name.clone()).unwrap_or_default());
    let path = signal(
        editing
            .as_ref()
            .and_then(|p| p.path.clone())
            .unwrap_or_default(),
    );
    let picking = signal(false);
    // The daemon's own folder chooser, drawn here: for a device that cannot
    // open the computer's (a phone, the web app, another computer).
    let browsing = signal(false);
    let native = crate::link::can_browse_project_folders();
    let (saving_label, folder_label) = if editing.is_some() {
        ("Save", "Make the folder and save")
    } else {
        ("Create project", "Make the folder and the project")
    };
    // The daemon refused only because the folder is missing, and the field
    // still names that folder: offer to make it.
    let can_make_folder = move || {
        store
            .project_missing_folder()
            .is_some_and(|missing| path.with(|typed| typed.trim() == missing))
    };
    view()
        .px_2()
        .py_2()
        .gap_2()
        // The form opens to be typed in (a phone keeps its keyboard down).
        .child(
            ui::field("Name", name)
                .label("Project name")
                .auto_focus(!ui::touch())
                .w_full(),
        )
        .child(
            view()
                .flex_row()
                .items_center()
                .gap_2()
                .child(
                    ui::field("Folder, e.g. ~/projects/acme-site", path)
                        .label("Project folder on the daemon's computer")
                        .flex_1()
                        .min_w(px(0.0)),
                )
                .child(when(
                    move || !native && store.can_browse_folders(),
                    move || {
                        ui::btn("Browse…", ui::Variant::Outline, ui::Size::Sm, move || {
                            browsing.update(|open| *open = !*open)
                        })
                    },
                ))
                .child(when(native, move || {
                    ui::btn("Browse…", ui::Variant::Outline, ui::Size::Sm, move || {
                        if picking.get_untracked() {
                            return;
                        }
                        picking.set(true);
                        let current = path.get_untracked();
                        spawn(async move {
                            let mut dialog = nsh_core::file_dialog::OpenDialog::folders()
                                .title("Choose project folder")
                                .button_label("Choose folder");
                            let current = std::path::Path::new(current.trim());
                            if current.is_absolute() && current.is_dir() {
                                dialog = dialog.directory(current);
                            }
                            match pick_paths(dialog).await {
                                Ok(folders) => {
                                    if let Some(folder) =
                                        folders.and_then(|paths| paths.into_iter().next())
                                    {
                                        match folder.into_os_string().into_string() {
                                            Ok(folder) => path.set(folder),
                                            Err(_) => store
                                                .say("This folder path cannot be entered as text."),
                                        }
                                    }
                                }
                                Err(error) => {
                                    store.say(format!("Could not open the folder chooser: {error}"))
                                }
                            }
                            picking.set(false);
                        });
                    })
                    .disabled(move || picking.get())
                })),
        )
        .child(when(
            move || browsing.get(),
            move || {
                crate::features::folder_chooser::chooser(
                    store,
                    path.get_untracked(),
                    move |folder| path.set(folder),
                    move || browsing.set(false),
                )
            },
        ))
        .child(
            text("Any folder: a site, a repository, designs. Leave it empty for none.")
                .text_size(px(ui::fit::meta()))
                .text_color(colors::FAINT),
        )
        // A missing folder the daemon can make is a question, not an error.
        .child(when(
            move || store.project_error().is_some() && !can_make_folder(),
            move || {
                ui::banner(
                    move || store.project_error().unwrap_or_default(),
                    Tone::Danger,
                )
            },
        ))
        .child(when(can_make_folder, move || {
            ui::banner(
                move || {
                    format!(
                        "{} doesn't exist yet. Make it?",
                        store.project_missing_folder().unwrap_or_default()
                    )
                },
                Tone::Neutral,
            )
        }))
        .child(
            view()
                .flex_row()
                .gap_2()
                .child(when(
                    move || !can_make_folder(),
                    move || {
                        ui::btn(
                            saving_label,
                            ui::Variant::Primary,
                            ui::Size::Sm,
                            move || {
                                store.save_project(
                                    &name.get_untracked(),
                                    &path.get_untracked(),
                                    false,
                                )
                            },
                        )
                    },
                ))
                .child(when(can_make_folder, move || {
                    ui::btn(
                        folder_label,
                        ui::Variant::Primary,
                        ui::Size::Sm,
                        move || {
                            store.save_project(&name.get_untracked(), &path.get_untracked(), true)
                        },
                    )
                }))
                .child(ui::row_action("Cancel", move || {
                    store.show_project_form(false)
                })),
        )
}

/// A folder for a row: the home folder as `~`, and only its last parts
/// when long.
/// The project picker of a conversation's "Move to project…".
pub fn move_picker(store: Store) -> View {
    ui::pick_dialog(
        ui::Picker {
            title: "Move to project",
            items: move || {
                // Checked: the project all of them are in, if they share one.
                let moving = store.moving();
                let mut places = moving.iter().map(|id| store.session_project(id));
                let current = places
                    .next()
                    .flatten()
                    .filter(|first| places.all(|p| p.as_ref() == Some(first)));
                project_choices(store, current, Some("No project"))
            },
            pick: move |project: String| {
                store.finish_moving(Some(project).filter(|p| !p.is_empty()));
            },
            action: None,
        },
        store.moving_open(),
    )
}

/// The projects to choose from, `chosen` checked: past four, the three
/// last worked in under Recent, then the rest by name under All projects.
/// `none` (a title) adds a first choice of no project, id "".
pub fn project_choices(
    store: Store,
    chosen: Option<String>,
    none: Option<&str>,
) -> Vec<ui::PickItem> {
    let mut projects = store.projects();
    projects.sort_by_key(|p| p.name.to_lowercase());
    let item = |p: &aidaemon_client_protocol::ProjectSummary, group: Option<&str>| {
        let row = ui::PickItem::new(p.id.clone(), p.name.clone())
            .detail(
                p.path
                    .as_deref()
                    .map_or_else(|| "No folder".to_owned(), short_path),
            )
            .glyph(ui::Glyph::Folder)
            .checked(chosen.as_deref() == Some(p.id.as_str()));
        match group {
            Some(group) => row.group(group),
            None => row,
        }
    };
    let mut out = Vec::new();
    if let Some(title) = none {
        out.push(ui::PickItem::new("", title).checked(chosen.is_none()));
    }
    if projects.len() <= 4 {
        out.extend(projects.iter().map(|p| item(p, None)));
        return out;
    }
    let mut recent = Vec::<String>::new();
    for id in store.session_ids() {
        if let Some(project) = store.session_project(&id)
            && !recent.contains(&project)
        {
            recent.push(project);
            if recent.len() == 3 {
                break;
            }
        }
    }
    out.extend(
        recent
            .iter()
            .filter_map(|id| projects.iter().find(|p| &p.id == id))
            .map(|p| item(p, Some("Recent"))),
    );
    out.extend(
        projects
            .iter()
            .filter(|p| !recent.contains(&p.id))
            .map(|p| item(p, Some("All projects"))),
    );
    out
}

/// `path` with the home folder as `~`.
pub fn home_path(path: &str) -> String {
    let home = std::env::var("HOME").unwrap_or_default();
    match path.strip_prefix(&home) {
        Some(rest) if !home.is_empty() => format!("~{rest}"),
        _ => path.to_owned(),
    }
}

pub fn short_path(path: &str) -> String {
    let shown = home_path(path);
    let parts: Vec<&str> = shown.split('/').filter(|p| !p.is_empty()).collect();
    if parts.len() > 3 {
        format!("…/{}", parts[parts.len() - 2..].join("/"))
    } else {
        shown
    }
}

fn session_button(store: Store, id: String, dated: bool) -> nsh_base::ButtonElement {
    let (a, b, c, d, e) = (id.clone(), id.clone(), id.clone(), id.clone(), id.clone());
    let (f, g, h) = (id.clone(), id.clone(), id.clone());
    let label_id = id.clone();
    let date_id = id.clone();
    let (picked, mark, clicked) = (id.clone(), id.clone(), id.clone());
    // A click with Cmd/Ctrl or Shift picks (the mouse's release says which
    // keys were held); the press that follows it then opens nothing.
    let by_keys = stored(false);
    let row = sidebar_row(
        // Lit only while the conversation is what the page shows, not
        // behind another page (Files, Memory, …); while picking, the
        // picked ones are.
        move || {
            if store.picking() {
                return store.is_picked(&a);
            }
            store.page() == Page::Conversation && store.selected().as_deref() == Some(a.as_str())
        },
        move || {
            if by_keys.replace(false) {
                return;
            }
            // While picking a press picks or unpicks; nothing opens.
            if untracked(|| store.picking()) {
                store.toggle_picked(&b);
                return;
            }
            let b = b.clone();
            store.leave_drawer(move || store.select(Some(b)))
        },
    )
    .selected(move || store.picking() && store.is_picked(&picked))
    .on_mouse_up(move |e: &MouseEvent| {
        if e.button != Some(MouseButton::Left) {
            return;
        }
        let keys = e.modifiers;
        if keys.shift {
            by_keys.replace(true);
            store.pick_range(&clicked);
        } else if keys.cmd || keys.ctrl {
            by_keys.replace(true);
            store.pick_toggle(&clicked);
        }
    })
    // One-line conversations sit at 44 pt on touch (matching Projects);
    // two-line rows grow naturally to ~54–56 pt from their content.
    .min_h(px(ui::fit::compact_row()))
    .py(px(if ui::touch() { 6.0 } else { 5.0 }))
    // Read as one item: its name, where it lives, who answers and whether it is working.
    .accessibility_label(move || {
        let id = &label_id;
        let mut parts = vec![store.title(id), store.place(id)];
        if let Some(agent) = store.session_agent(id) {
            parts.push(agent);
        }
        if store.is_pinned(id) {
            parts.push("pinned".into());
        }
        if store.waits_to_start(id) {
            parts.push(ui::WorkState::Queued.word().to_lowercase());
        } else if store.is_running(id) {
            parts.push("working".into());
        }
        if store.is_unread(id) {
            parts.push("new reply".into());
        }
        Some(SharedString::from(parts.join(", ")))
    });
    // Desktop keeps the 16 pt leading dot slot so project names and
    // conversation titles stay aligned at 40 pt, top-aligned to line 1 so the
    // dot shares line 1's baseline with the title and timestamp. On touch, the
    // dot tucks into the row's 12 pt left padding on line 1.
    // While picking each row leads with its checkbox.
    let row = row.child(when(
        move || store.picking(),
        move || {
            let mark = std::rc::Rc::new(mark.clone());
            ui::pick_mark(move || store.is_picked(&mark))
        },
    ));
    let row = if !ui::touch() {
        row.items_start().child(
            ui::state_dot(
                move || store.is_unread(&c),
                move || {
                    if store.is_unread(&e) {
                        colors::TEXT
                    } else {
                        colors::TRANSPARENT
                    }
                },
            )
            .h(px(19.0)),
        )
    } else {
        row
    };
    row.child(row_names(store, id, d, f, g, h, date_id, dated))
}

/// A conversation row's name, trailing state/timestamp on line 1, and where it
/// is from on line 2: its project's name (outside that project's page), then
/// for a Code conversation who does the work there, by mark and name (the
/// coding agent it is set to, or AIDaemon), or the chat it came from when not
/// the app (Telegram, Discord and Slack by their icons, a group adding
/// people; any other by name). A chat names no worker: a worker on line 2 is
/// what marks a Code row. A row with nothing to say stays one line.
#[allow(clippy::too_many_arguments)]
fn row_names(
    store: Store,
    id: String,
    d: String,
    f: String,
    g: String,
    h: String,
    date_id: String,
    dated: bool,
) -> View {
    let unread_id = h.clone();
    let title = text(move || store.title(&d))
        .flex_1()
        .min_w(px(0.0))
        .number_of_lines(1)
        .text_size(px(ui::fit::body()))
        // The name is what a row is found by: body text always, a new
        // reply adding weight (beside its dot) rather than brightness.
        .text_color(colors::TEXT)
        .style_when(
            move || store.is_unread(&h),
            |s| s.font_weight(FontWeight::MEDIUM),
        );
    let star = when(
        move || store.is_pinned(&f),
        || ui::icon_inline(Glyph::Pinned).text_color(colors::FAINT),
    );
    // At line 1's end, what it is doing: waiting on the owner ("Needs you",
    // amber), working (a turning ring), else when it last moved ("3m", "Nov 24")
    // where the list shows times. Aligned to the title line so 1-line and
    // 2-line rows match and metadata below gets the row's full width.
    let trailing = view().flex_shrink(0.0).child(dynamic(move || {
        let state = if store.needs_you(&date_id) {
            RowState::NeedsYou
        } else if store.is_working(&date_id) {
            // Offline, the app only knows it was working when the link
            // dropped: the finish may have happened since.
            if !matches!(store.felt(), Felt::Online) {
                RowState::WasWorking
            } else if store.waits_to_start(&date_id) {
                RowState::Queued
            } else {
                RowState::Working
            }
        } else {
            RowState::Quiet
        };
        let at = date_id.clone();
        Some(untracked(move || match state {
            RowState::NeedsYou => ui::badge_dot("Needs you", Tone::Warning),
            RowState::Working => ui::spinner("Working"),
            RowState::Queued => ui::spinner_waiting(ui::WorkState::Queued.word()),
            RowState::WasWorking => ui::spinner_stale("Was working when the connection dropped"),
            RowState::Quiet => view().child(when(dated, move || {
                let at = at.clone();
                text(move || {
                    store
                        .last_activity(&at)
                        .map(|at| ui::time::stamp(at, now_ms()))
                        .unwrap_or_default()
                })
                .tabular_nums()
                .text_size(px(ui::fit::meta()))
                .text_color(colors::FAINT)
            })),
        }))
    }));
    let (tag_id, mark_id, any_id) = (g, id.clone(), id);
    let tag_shown_id = tag_id.clone();
    let folder_id = tag_id.clone();
    let agent_id = tag_id.clone();
    let agent_shown_id = tag_id.clone();
    let tag = move || row_tag(store, &tag_id);
    let has_tag = move || !row_tag(store, &tag_shown_id).is_empty();
    // The project's name leads with the folder mark the projects list
    // uses, so the line reads as two parallel items, where it works and who
    // works there, even when both are named AIDaemon.
    let tag_text = move || {
        let tag = tag.clone();
        let folder_id = folder_id.clone();
        view()
            .flex_row()
            .items_center()
            .min_w(px(0.0))
            .gap_1()
            .child(when(
                move || in_project(store, &folder_id),
                || {
                    ui::icon_inline(Glyph::Folder)
                        .flex_shrink(0.0)
                        .text_color(colors::FAINT)
                },
            ))
            .child(
                text(tag)
                    .min_w(px(0.0))
                    .flex_shrink(1.0)
                    .number_of_lines(1)
                    .text_size(px(ui::fit::meta()))
                    .text_color(colors::MUTED),
            )
    };
    // Who works in a Code conversation: one worker by mark and name (so a
    // lone icon never floats), several by their marks alone, the one its
    // messages go to first, at most three and then how many more. The
    // row's label names them all. The project's name gives way first.
    let has_agent = move || !store.session_workers(&agent_shown_id).is_empty();
    let agent_text = move || {
        let id = agent_id.clone();
        dynamic(move || {
            let workers = store.session_workers(&id);
            if workers.is_empty() {
                return None;
            }
            Some(untracked(move || {
                let said = workers
                    .iter()
                    .map(|(_, name)| name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ");
                let mut line = view()
                    .flex_row()
                    .items_center()
                    .min_w(px(0.0))
                    .flex_shrink(1.0)
                    .gap_1()
                    .role(AccessibilityRole::Image)
                    .label(said);
                let mark = |glyph| {
                    ui::icon_inline(glyph)
                        .flex_shrink(0.0)
                        .text_color(colors::FAINT)
                };
                let meta = |words: String| {
                    text(words)
                        .min_w(px(0.0))
                        .number_of_lines(1)
                        .text_size(px(ui::fit::meta()))
                        .text_color(colors::MUTED)
                        .accessibility_elements_hidden(true)
                };
                if let [(glyph, name)] = workers.as_slice() {
                    return line.child(mark(*glyph)).child(meta(name.clone()));
                }
                for (glyph, _) in workers.iter().take(MARKS_SHOWN) {
                    line = line.child(mark(*glyph));
                }
                let more = workers.len().saturating_sub(MARKS_SHOWN);
                if more > 0 {
                    line = line.child(meta(format!("+{more}")).flex_shrink(0.0));
                }
                line
            }))
        })
    };
    let mark = move || {
        let id = mark_id.clone();
        dynamic(move || {
            let glyph = row_glyph(store, &id)?;
            // The platform's name beside its mark ("Telegram", "Slack
            // group"), so a lone icon never floats on the line.
            let said = store.source_tag(&id);
            Some(untracked(move || {
                view()
                    .flex_row()
                    .items_center()
                    .min_w(px(0.0))
                    .flex_shrink(1.0)
                    .role(AccessibilityRole::Image)
                    .label(said.clone())
                    .gap_1()
                    .child(
                        ui::icon_inline(glyph)
                            .flex_shrink(0.0)
                            .text_color(colors::FAINT),
                    )
                    .child(
                        text(said.clone())
                            .min_w(px(0.0))
                            .number_of_lines(1)
                            .text_size(px(ui::fit::meta()))
                            .text_color(colors::MUTED)
                            .accessibility_elements_hidden(true),
                    )
            }))
        })
    };
    // Two lines everywhere: the title + time/state, then where it is and who
    // answers (one desktop line had no room for both beside a title).
    let said = move || {
        !row_tag(store, &any_id).is_empty()
            || row_glyph(store, &any_id).is_some()
            || !store.session_workers(&any_id).is_empty()
    };
    let mut top = view().flex_row().items_center().gap_2();
    if ui::touch() {
        top = top.child(ui::sidebar_unread_dot_inset(move || {
            store.is_unread(&unread_id)
        }));
    }
    top = top.child(title).child(star).child(trailing);
    view()
        .flex_1()
        .min_w(px(0.0))
        .gap(px(if ui::touch() { 3.0 } else { 2.0 }))
        .child(top)
        .child(when(said, move || {
            let has_tag = has_tag.clone();
            let tag_text = tag_text.clone();
            let has_agent = has_agent.clone();
            let agent_text = agent_text.clone();
            // The line shrinks with the row, and the project's name gives
            // way (one line, ending in "…") before the agent and source icons:
            // empty slots stay unmounted so they add no leading flex gap.
            // Wider between items than inside one (mark to name), so
            // where it works and who works there read apart.
            view()
                .flex_row()
                .items_center()
                .min_w(px(0.0))
                .gap_3()
                .child(when(has_tag, move || {
                    // Shrinks well before the workers' names do.
                    tag_text().min_w(px(0.0)).flex_shrink(4.0)
                }))
                .child(when(has_agent, agent_text))
                .child(mark())
        }))
}

/// How many workers' marks a row shows before saying how many more.
const MARKS_SHOWN: usize = 3;

/// The words a conversation row is tagged with: its project's name outside
/// that project's page, else the chat it came from when it has no icon.
fn row_tag(store: Store, id: &str) -> String {
    let tag = row_place(store, id);
    // Found by a search among the others: it says it was put away.
    if store.is_archived(id) && !store.showing_archived() {
        return match tag.as_str() {
            "" => "Archived".to_owned(),
            tag => format!("Archived · {tag}"),
        };
    }
    tag
}

/// The row's tag names its project (the conversation is in one, shown
/// outside that project's page).
fn in_project(store: Store, id: &str) -> bool {
    store
        .session_project(id)
        .and_then(|p| store.project(&p))
        .is_some()
        && !row_place(store, id).is_empty()
}

fn row_place(store: Store, id: &str) -> String {
    if let Some(project) = store.session_project(id).and_then(|p| store.project(&p)) {
        // Global search always names the project even when started inside one.
        let searching = !store.filter().trim().is_empty();
        return match store.sidebar_view() {
            SidebarView::Project(_) if !searching => String::new(),
            _ => project.name,
        };
    }
    match source_glyph(store.source(id)) {
        Some(_) => String::new(),
        None => store.source_tag(id),
    }
}

/// The chat icon a conversation row shows: none once it is in a project.
fn row_glyph(store: Store, id: &str) -> Option<Glyph> {
    let in_project = store
        .session_project(id)
        .and_then(|p| store.project(&p))
        .is_some();
    source_glyph(store.source(id)).filter(|_| !in_project)
}

/// The icon of a chat platform a conversation came from; none for the app
/// or a platform without one.
fn source_glyph(source: Source) -> Option<Glyph> {
    match source {
        Source::Telegram => Some(Glyph::Telegram),
        Source::Discord => Some(Glyph::Discord),
        Source::Slack => Some(Glyph::Slack),
        _ => None,
    }
}

/// A source filter's icon: every inbox for All, the app's chat, the
/// platform's mark, people for groups.
fn filter_glyph(source: Source) -> Option<Glyph> {
    match source {
        Source::All => Some(Glyph::Inbox),
        Source::App | Source::Chat => Some(Glyph::Chat),
        Source::Groups => Some(Glyph::Group),
        source => source_glyph(source),
    }
}

/// What a conversation's row says at its end.
#[derive(Clone, Copy, PartialEq, Eq)]
enum RowState {
    NeedsYou,
    Working,
    /// Its work is lined up and has not started.
    Queued,
    WasWorking,
    Quiet,
}

/// Settings as one icon in the sidebar's header, beside search: opens the
/// configuration hub (Settings, Automations, Memory and System, switched
/// from their shared top bar). Highlighted while any of the four is open,
/// with an accent dot when automations have unseen news. No row of its own:
/// the drawer's height is the conversations'.
fn settings_button(store: Store, size: ui::Size) -> impl IntoElement {
    let active = move || {
        matches!(
            store.page(),
            Page::Settings | Page::Automations | Page::Memory | Page::System
        )
    };
    // Its dot is automations' news, so while there is some a press reads
    // it (Automations) and the button says so; else it opens Settings.
    let news = computed(move || store.automation_news());
    dynamic(move || {
        let n = news.get();
        Some(untracked(move || {
            if n == 0 {
                ui::icon_nav_btn(
                    Glyph::Settings,
                    "Settings: change how the daemon runs",
                    size,
                    active,
                    || false,
                    move || store.leave_drawer(move || store.open_settings()),
                )
            } else {
                ui::icon_nav_btn(
                    Glyph::Settings,
                    format!(
                        "Automations: {n} new {} to read",
                        if n == 1 { "run" } else { "runs" }
                    ),
                    size,
                    active,
                    || true,
                    move || store.leave_drawer(move || store.open_automations()),
                )
            }
        }))
    })
}

/// A titled group of conversations, shown only when it has any.
fn group(store: Store, title: &'static str, ids: Memo<Vec<String>>, room: ui::Paged) -> View {
    view()
        .gap(px(1.0))
        .child(when(
            move || !ids.with(Vec::is_empty),
            move || sidebar_section_header(title, None),
        ))
        .child(each(
            room.of(ids),
            |id: &String| id.clone(),
            move |id, _| session_row(store, id.get_untracked(), false),
        ))
}

/// Messages matching the search, from every conversation the daemon has.
fn search_hits(store: Store) -> View {
    view().gap(px(1.0)).child(dynamic(move || {
        let read = store.search();
        Some(untracked(move || match read {
            SearchRead::Idle => view(),
            SearchRead::Loading(_) => {
                view().child(sidebar_section_header("In messages: searching…", None))
            }
            SearchRead::Failed(error) => view().child(
                text(error)
                    .px(px(ui::fit::sidebar_row_inset()))
                    .text_size(px(ui::fit::small()))
                    .text_color(colors::MUTED),
            ),
            // Conversations already listed above match: "nothing" here
            // would read as if the search found nothing at all.
            SearchRead::Ready { hits, .. }
                if hits.is_empty() && !store.visible_ids().is_empty() =>
            {
                view()
            }
            SearchRead::Ready { hits, .. } => {
                let mut list = view().gap(px(1.0)).child(sidebar_section_header(
                    if hits.is_empty() {
                        "Nothing matches, in titles or messages"
                    } else {
                        "In messages"
                    },
                    None,
                ));
                for hit in hits {
                    let open = hit.session_id.clone();
                    let who = if hit.role == "user" {
                        "You"
                    } else {
                        "AIDaemon"
                    };
                    let title = store.title(&hit.session_id);
                    let title = if store.is_archived(&hit.session_id) {
                        format!("{title} (archived)")
                    } else {
                        title
                    };
                    list = list.child(
                        sidebar_row(
                            || false,
                            move || {
                                let open = open.clone();
                                store.leave_drawer(move || store.select(Some(open)))
                            },
                        )
                        // Align search results with the conversation title rail
                        // on both touch (16 pt) and desktop (40 pt).
                        .pl(px(ui::fit::sidebar_body_indent()))
                        .py(px(if ui::touch() { 6.0 } else { 5.0 }))
                        .accessibility_label(format!("{title}: {}", hit.snippet))
                        .child(
                            view()
                                .flex_1()
                                .min_w(px(0.0))
                                .gap(px(2.0))
                                .child(
                                    view()
                                        .flex_row()
                                        .items_center()
                                        .gap_2()
                                        .child(
                                            text(title)
                                                .flex_1()
                                                .min_w(px(0.0))
                                                .number_of_lines(1)
                                                .text_size(px(ui::fit::body()))
                                                .font_weight(FontWeight::MEDIUM)
                                                .text_color(colors::TEXT),
                                        )
                                        .child(
                                            text(ui::time::ago(hit.at_ms, now_ms()))
                                                .flex_shrink(0.0)
                                                .tabular_nums()
                                                .text_size(px(ui::fit::meta()))
                                                .text_color(colors::FAINT),
                                        ),
                                )
                                .child(
                                    text(format!("{who}: {}", hit.snippet))
                                        .number_of_lines(2)
                                        .text_size(px(ui::fit::small()))
                                        .text_color(colors::MUTED),
                                ),
                        ),
                    );
                }
                list
            }
        }))
    }))
}

/// The connection's dot colour and words.
fn felt_status(felt: &Felt) -> (Tone, String) {
    match felt {
        Felt::Online => (Tone::Success, "Connected to the daemon".into()),
        Felt::Connecting => (Tone::Warning, "Connecting…".into()),
        Felt::Reconnecting => (Tone::Warning, "Reconnecting…".into()),
        Felt::NeedsPairing => (Tone::Warning, "Not paired yet".into()),
        Felt::NoDaemon => (Tone::Warning, "No daemon yet".into()),
        Felt::Down { kind, reason } => (
            Tone::Danger,
            match kind {
                DropKind::DaemonNotRunning => "Can't reach the daemon".into(),
                DropKind::Unauthorized => format!("The daemon refused this app: {reason}"),
                DropKind::VersionUnsupported => "The daemon needs a newer app".into(),
                DropKind::Dropped => "Connection lost".into(),
            },
        ),
    }
}

fn connection(store: Store) -> View {
    view().px_4().py_2().child(dynamic(move || {
        let felt = store.felt();
        Some(untracked(move || match felt {
            Felt::Online => status("Connected to the daemon", Tone::Success),
            Felt::Connecting => status("Connecting…", Tone::Accent),
            Felt::NeedsPairing => status("Not paired yet", Tone::Warning),
            Felt::NoDaemon => status("No daemon yet", Tone::Warning),
            // A few seconds in: not alarm yet, the next try is near.
            Felt::Reconnecting => status("Reconnecting…", Tone::Accent),
            Felt::Down { kind, reason } => {
                let headline = match kind {
                    DropKind::DaemonNotRunning => "Can't reach the daemon",
                    DropKind::Unauthorized => "The daemon refused this app",
                    DropKind::VersionUnsupported => "The daemon needs a newer app",
                    DropKind::Dropped => "Connection lost",
                };
                // One row: the footer sits under the conversation list and
                // must not eat its room on a phone.
                let detail = if kind == DropKind::Unauthorized {
                    reason
                } else {
                    "Reconnecting…".to_string()
                };
                // A paired key the daemon refused (revoked, or the daemon
                // was reset), or a daemon not reached for long (it may have
                // moved where the saved address no longer finds it), does
                // not come back on its own: offer to pair again.
                let repair = crate::link::signs_in_paired() && store.may_pair_again();
                view()
                    .flex_row()
                    .items_center()
                    .gap_2()
                    .child(status(headline, Tone::Danger).flex_1().min_w(px(0.0)))
                    .child(
                        text(detail)
                            .number_of_lines(1)
                            .text_size(px(ui::fit::meta()))
                            .text_color(colors::FAINT),
                    )
                    .child(when(repair, move || {
                        ui::btn(
                            "Pair again",
                            ui::Variant::Secondary,
                            ui::Size::Sm,
                            move || crate::link::pair_again(store),
                        )
                    }))
            }
        }))
    }))
}

/// The archived conversations, as a page of the sidebar: Back, how one is
/// brought back, then the conversations. `project`: only that project's,
/// asked for on its page.
fn archived_page(
    store: Store,
    project: Option<String>,
    ids: Memo<Vec<String>>,
    room: ui::Paged,
) -> View {
    let ids = computed(move || {
        ids.with(|ids| {
            ids.iter()
                .filter(|s| project.is_none() || store.session_project(s) == project)
                .cloned()
                .collect::<Vec<_>>()
        })
    });
    view()
        .pt_1()
        .gap(px(1.0))
        .child(
            ui::empty_line(move || {
                if ids.with(Vec::is_empty) {
                    "Nothing is archived"
                } else if ui::touch() {
                    "Hold a conversation to bring it back."
                } else {
                    "Right-click a conversation to bring it back."
                }
            })
            .px(px(ui::fit::sidebar_row_inset()))
            .py_1(),
        )
        .child(listed(store, ids, room))
}

#[cfg(test)]
mod hold_tests {
    use super::hold_order;

    fn v(ids: &[&str]) -> Vec<String> {
        ids.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn held_rows_keep_their_places_and_new_ones_go_last() {
        let shown = v(&["a", "b", "c", "d"]);
        // "c" got busy and moved up, "b" was archived, "e" is new.
        let fresh = v(&["e", "c", "a", "d"]);
        assert_eq!(hold_order(&shown, fresh), v(&["a", "c", "d", "e"]));
    }

    #[test]
    fn nothing_shown_yet_takes_the_fresh_order() {
        assert_eq!(hold_order(&[], v(&["b", "a"])), v(&["b", "a"]));
    }
}

#[cfg(test)]
mod delete_question_tests {
    use super::delete_question;

    #[test]
    fn a_name_keeps_one_question_mark() {
        assert_eq!(delete_question("Notes"), "Delete Notes?");
        assert_eq!(
            delete_question("Reply with ready."),
            "Delete Reply with ready?"
        );
        assert_eq!(
            delete_question("What is my model?"),
            "Delete What is my model?"
        );
        assert_eq!(delete_question("Ship it!"), "Delete Ship it!");
    }
}

#[cfg(test)]
mod delete_many_tests {
    use super::delete_many_detail;

    fn v(names: &[&str]) -> Vec<String> {
        names.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn names_the_first_few_and_counts_the_rest() {
        let said = delete_many_detail(&v(&["Notes", "Plans", "Trip"]), 23, 0);
        assert!(
            said.starts_with("Notes, Plans, Trip and 20 more. "),
            "{said}"
        );
        assert!(!said.contains("working"), "{said}");
    }

    #[test]
    fn says_how_many_are_still_working() {
        let said = delete_many_detail(&v(&["Notes", "Plans"]), 2, 1);
        assert!(said.starts_with("Notes, Plans. "), "{said}");
        assert!(
            said.ends_with(" 1 is still working: its work stops."),
            "{said}"
        );
        let said = delete_many_detail(&v(&["Notes"]), 5, 3);
        assert!(
            said.ends_with(" 3 are still working: their work stops."),
            "{said}"
        );
    }
}

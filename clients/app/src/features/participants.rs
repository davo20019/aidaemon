//! The Agents tab: a conversation's participants, one row per coding agent
//! session that worked in it (`aidaemon_client_core::participants`). Two
//! Claude Code runs started apart are two rows; a follow-up joins the row
//! of the session it continues. A row says who it is, what it is doing or
//! how it ended, whether it can take a follow-up and when it last acted,
//! and opens its thread, where a follow-up goes to it. The owner can name
//! it ("Designer"): every client shows the name the daemon keeps.

use aidaemon_client_core::participants::Participant;
use aidaemon_client_protocol::RunPhase;
use nsh_base::button;
use nsh_core::prelude::*;

use crate::store::Store;
use crate::ui::{self, Glyph, colors, section_label, type_scale};

pub fn participants(store: Store) -> View {
    let list = computed(move || store.participants());
    view().flex_1().child(
        scroll().flex_1().child(
            view()
                .px_3()
                .pb_4()
                .gap_2()
                .child(board(store))
                .child(section_label(move || match list.with(Vec::len) {
                    1 => "1 agent".to_string(),
                    n => format!("{n} agents"),
                }))
                .child(each(list, |p| p.thread.clone(), move |p, _| row(store, p))),
        ),
    )
}

/// What it is doing, or how it ended and whether it takes a follow-up.
pub fn state_words(p: &Participant) -> &'static str {
    if p.waiting {
        return "waiting on you";
    }
    match p.latest.phase {
        RunPhase::Running => "working",
        _ if p.can_continue() => "can continue",
        RunPhase::Succeeded => "finished",
        RunPhase::Failed => "failed",
        RunPhase::Stopped if p.latest.stopped_by_owner => "stopped by you",
        RunPhase::Stopped => "stopped",
        RunPhase::Unknown => "",
    }
}

/// Its plan ran out of usage on its latest run: `Some(true)` while the
/// usage is still out (or the agent did not say when it resets),
/// `Some(false)` once its reset time has passed.
fn paused(p: &Participant, now_ms: u64) -> Option<bool> {
    if p.working() {
        return None;
    }
    let out = p.latest.out_of_usage?;
    Some(out.resets_at_ms.is_none_or(|at| at > now_ms))
}

/// What a follow-up says to an agent whose usage has reset.
const GO_ON: &str = "Your usage limit has reset. Go on from where you stopped.";

fn row(store: Store, p: ReadSignal<Participant>) -> View {
    let editing = signal(false);
    view()
        .w_full()
        .child(when(
            move || !editing.get(),
            move || shown(store, p, editing),
        ))
        .child(when(
            move || editing.get(),
            move || rename_field(store, p, editing),
        ))
}

/// Its name as a field: Return or Save keeps it, Cancel leaves it; an
/// empty name goes back to what it was started for.
fn rename_field(store: Store, p: ReadSignal<Participant>, editing: Signal<bool>) -> View {
    let name = signal(p.with_untracked(|p| {
        if p.named {
            p.name.clone()
        } else {
            String::new()
        }
    }));
    let save = move || {
        let (session, thread) =
            p.with_untracked(|p| (p.latest.session_id.clone(), p.thread.clone()));
        store.rename_agent(&session, &thread, name.get_untracked());
        editing.set(false);
    };
    view()
        .px_2()
        .py_1()
        .gap_1()
        .child(
            ui::field("Designer, Tester…", name)
                .label("Agent name")
                .auto_focus(true)
                .on_submit(move |_: &str| save())
                .w_full(),
        )
        .child(
            view()
                .flex_row()
                .gap_1()
                .child(ui::btn("Save", ui::Variant::Primary, ui::Size::Sm, save))
                .child(ui::btn(
                    "Cancel",
                    ui::Variant::Ghost,
                    ui::Size::Sm,
                    move || editing.set(false),
                )),
        )
}

fn shown(store: Store, p: ReadSignal<Participant>, editing: Signal<bool>) -> View {
    let mark = computed(move || {
        store.tick();
        let now = crate::store::now_ms();
        p.with(|p| match p.latest.phase {
            _ if p.waiting => (Glyph::Approval, colors::WARNING),
            // Out of usage: a pause, not an error.
            _ if paused(p, now) == Some(true) => (Glyph::Clock, colors::WARNING),
            RunPhase::Running => (Glyph::Work, colors::ACCENT),
            RunPhase::Failed => (Glyph::Warning, colors::DANGER),
            RunPhase::Stopped => (Glyph::Warning, colors::WARNING),
            _ if p.can_continue() => (Glyph::Dot, colors::SUCCESS),
            _ => (Glyph::Check, colors::MUTED),
        })
    });
    let title = computed(move || p.with(Participant::title));
    let detail = computed(move || {
        store.tick();
        p.with(|p| {
            let now = crate::store::now_ms();
            let mut words = match (paused(p, now), p.latest.out_of_usage) {
                (Some(true), Some(out)) => match out.resets_at_ms {
                    Some(at) => format!("out of usage until {}", ui::time::clock(at)),
                    None => "out of usage".to_string(),
                },
                (Some(false), _) => "usage reset · can continue".to_string(),
                _ => state_words(p).to_string(),
            };
            if p.working() && !p.waiting && !p.latest.step.is_empty() {
                words = format!("{words} · {}", p.latest.step);
            }
            if p.runs > 1 {
                words.push_str(&format!(" · {} runs", p.runs));
            }
            let ago = ui::time::ago(p.last_activity_ms, crate::store::now_ms());
            if !p.working() && !ago.is_empty() {
                words.push_str(&format!(" · {ago}"));
            }
            words
        })
    });
    view()
        .w_full()
        .flex_row()
        .items_center()
        .gap_1()
        .child(
            button()
                .flex_1()
                .min_w(px(0.0))
                .accessibility_label(move || {
                    Some(SharedString::from(format!(
                        "{}, {}, open its thread",
                        title.get(),
                        detail.get()
                    )))
                })
                .on_press(move || store.open_run(&p.with_untracked(|p| p.latest.id.clone())))
                .child(
                    view()
                        .w_full()
                        .flex_row()
                        .items_start()
                        .gap_2()
                        .px_2()
                        .py_1p5()
                        .rounded(px(ui::radius::CONTROL))
                        .hover(|s| s.bg(colors::HOVER))
                        .child(dynamic(move || {
                            let (glyph, color) = mark.get();
                            Some(untracked(move || {
                                ui::icon(glyph).text_color(color).mt(px(2.0))
                            }))
                        }))
                        .child(
                            view()
                                .flex_1()
                                .min_w(px(0.0))
                                .gap(px(2.0))
                                .child(
                                    text(move || title.get())
                                        .number_of_lines(1)
                                        .text_size(px(type_scale::SM))
                                        .font_weight(FontWeight::MEDIUM),
                                )
                                .child(
                                    text(move || detail.get())
                                        .number_of_lines(1)
                                        .text_size(px(type_scale::XS))
                                        .text_color(colors::FAINT),
                                ),
                        ),
                ),
        )
        // Once its usage reset, one press has it go on where it stopped.
        .child(dynamic(move || {
            store.tick();
            let ready =
                p.with(|p| paused(p, crate::store::now_ms()) == Some(false) && p.can_continue());
            ready.then(|| {
                untracked(move || {
                    ui::btn("Continue", ui::Variant::Outline, ui::Size::Sm, move || {
                        let (session, run) = p
                            .with_untracked(|p| (p.latest.session_id.clone(), p.latest.id.clone()));
                        store.follow_up(&session, &run, GO_ON);
                    })
                })
            })
        }))
        .child(ui::icon_btn(
            Glyph::Pen,
            "Rename this agent",
            ui::Size::Sm,
            move || editing.set(true),
        ))
}

/// The conversation's board, when its agents posted to one: every post,
/// under what the lead was asked in that exchange ("For: Harden the
/// parser"), oldest first; a press on an agent's name shows only what it
/// wrote or was sent.
fn board(store: Store) -> View {
    let exchanges = computed(move || store.board());
    let only: Signal<Option<String>> = signal(None);
    // Everyone who posted or was written to, in order of first post.
    let names = computed(move || {
        exchanges.with(|exchanges| {
            let mut names: Vec<String> = Vec::new();
            for post in exchanges.iter().flat_map(|e| e.posts.iter()) {
                for name in [&post.from, &post.to] {
                    if name != "everyone" && name != "You" && !names.contains(name) {
                        names.push(name.clone());
                    }
                }
            }
            names
        })
    });
    let shown = computed(move || {
        let only = only.get();
        exchanges.with(|exchanges| {
            exchanges
                .iter()
                .cloned()
                .map(|mut exchange| {
                    if let Some(name) = &only {
                        exchange
                            .posts
                            .retain(|post| &post.from == name || &post.to == name);
                        exchange.moments.retain(|moment| involves(moment, name));
                    }
                    exchange
                })
                .filter(|exchange| !exchange.moments.is_empty())
                .collect::<Vec<_>>()
        })
    });
    let any = computed(move || exchanges.with(|e| !e.is_empty()));
    view().w_full().child(when(
        move || any.get(),
        move || {
            view()
                .w_full()
                .gap_2()
                .pb_2()
                .child(section_label(move || {
                    // Everything that happened counts (posts, who joined,
                    // who ran again, who ended), as the rows below list it.
                    let all = exchanges.with(|e| e.iter().map(|e| e.moments.len()).sum::<usize>());
                    let shown = shown.with(|e| e.iter().map(|e| e.moments.len()).sum::<usize>());
                    match (all, shown) {
                        (1, _) => "Board · 1 event".to_string(),
                        (n, shown) if shown < n => format!("Board · {shown} of {n} events"),
                        (n, _) => format!("Board · {n} events"),
                    }
                }))
                .child(
                    view()
                        .flex_row()
                        .flex_wrap()
                        .gap_1()
                        .child(ui::chip(
                            "Everyone",
                            move || only.get().is_none(),
                            move || only.set(None),
                        ))
                        .child(each(
                            names,
                            |name: &String| name.clone(),
                            move |name, _| {
                                let label = untracked(|| name.get());
                                let chosen = label.clone();
                                let picked = computed(move || {
                                    only.get().as_deref() == Some(chosen.as_str())
                                });
                                ui::chip(
                                    label.clone(),
                                    move || picked.get(),
                                    move || {
                                        only.update(|o| {
                                            *o = if o.as_deref() == Some(label.as_str()) {
                                                None
                                            } else {
                                                Some(label.clone())
                                            }
                                        })
                                    },
                                )
                            },
                        )),
                )
                .child(each(
                    shown,
                    |e: &aidaemon_client_core::teams::BoardExchange| {
                        format!("{}:{}", e.tree, e.lead_run)
                    },
                    move |exchange, _| exchange_posts(exchange),
                ))
        },
    ))
}

/// One exchange's posts, under what its lead was asked.
fn exchange_posts(exchange: ReadSignal<aidaemon_client_core::teams::BoardExchange>) -> View {
    let asked = computed(move || exchange.with(|e| e.asked.clone()));
    let moments = computed(move || {
        exchange.with(|e| e.moments.iter().cloned().enumerate().collect::<Vec<_>>())
    });
    view()
        .w_full()
        .gap_1()
        .child(when(
            move || !asked.with(String::is_empty),
            move || {
                text(move || format!("For: {}", asked.get()))
                    .number_of_lines(1)
                    .text_size(px(type_scale::XS))
                    .text_color(colors::FAINT)
            },
        ))
        .child(each(
            moments,
            |(n, _): &(usize, aidaemon_client_core::teams::Moment)| n.to_string(),
            move |moment, _| {
                let moment = computed(move || moment.get().1);
                super::team::moment_row(moment, true)
            },
        ))
}

/// Whether `moment` is about the agent named `name`: it wrote or was sent a
/// post, joined, ran again or ended.
fn involves(moment: &aidaemon_client_core::teams::Moment, name: &str) -> bool {
    use aidaemon_client_core::teams::MomentKind;
    match &moment.kind {
        MomentKind::Posted { from, to, .. } => from == name || to == name,
        MomentKind::Joined { name: who, by, .. } => who == name || by == name,
        MomentKind::RanAgain { name: who, .. } | MomentKind::Ended { name: who, .. } => who == name,
    }
}

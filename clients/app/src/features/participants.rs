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
use crate::ui::{self, Glyph, WorkState, colors, section_label};

pub fn participants(store: Store) -> View {
    let list = computed(move || store.participants());
    // What needs the owner first, then who works, then who finished:
    // finished agents fold away while others still work.
    let live = computed(move || {
        list.with(|l| {
            l.iter()
                .filter(|p| p.waiting || p.working())
                .cloned()
                .collect::<Vec<_>>()
        })
    });
    let done = computed(move || {
        list.with(|l| {
            l.iter()
                .filter(|p| !(p.waiting || p.working()))
                .cloned()
                .collect::<Vec<_>>()
        })
    });
    let done_open = signal(false);
    // The latest exchange of the conversation's team: its open questions,
    // waits, overlaps and proof lead the tab, as they lead its card.
    let latest = computed(move || {
        let session = store.selected()?;
        let exchange = store.board().into_iter().last()?;
        store.team_view(&session, &exchange.tree, &exchange.lead_run)
    });
    view().flex_1().child(
        scroll().flex_1().child(
            view()
                .px_3()
                .pb_4()
                .gap_2()
                .child(when(
                    move || latest.with(|t| t.as_ref().is_some_and(|t| !super::team::quiet(t))),
                    move || {
                        view()
                            .pt_2()
                            .child(super::team::team_findings(store, latest))
                    },
                ))
                .child(section_label(move || match list.with(Vec::len) {
                    1 => "1 agent".to_string(),
                    n => format!("{n} agents"),
                }))
                .child(each(live, |p| p.thread.clone(), move |p, _| row(store, p)))
                .child(dynamic(move || {
                    let any_live = live.with(|l| !l.is_empty());
                    let finished = done.with(Vec::len);
                    Some(untracked(move || {
                        let rows = move || {
                            view().gap_2().child(each(
                                done,
                                |p| p.thread.clone(),
                                move |p, _| row(store, p),
                            ))
                        };
                        // A few finished agents stay in sight (what each
                        // delivered); three or more fold while others work.
                        if !any_live || finished < 3 {
                            return rows().into_element();
                        }
                        view()
                            .gap_1()
                            .child(ui::quiet_disclosure(
                                move || {
                                    SharedString::from(match done.with(Vec::len) {
                                        1 => "1 finished".to_string(),
                                        n => format!("{n} finished"),
                                    })
                                },
                                done_open,
                            ))
                            .child(ui::unfold(done_open, rows))
                            .into_element()
                    }))
                }))
                .child(view().pt_2().child(board(store))),
        ),
    )
}

/// Where its work stands: waiting on the owner first, then out of usage
/// while that lasts, else its latest run's phase. Finished and "can
/// continue" are one state; a stop is quiet.
fn work_state_of(p: &Participant, now_ms: u64) -> WorkState {
    if p.waiting {
        return WorkState::NeedsYou;
    }
    // Out of usage: a pause, not an error.
    if paused(p, now_ms) == Some(true) {
        return WorkState::OutOfUsage;
    }
    match p.latest.phase {
        RunPhase::Running if p.queued => WorkState::Queued,
        RunPhase::Running => WorkState::Working,
        RunPhase::Failed => WorkState::Failed,
        RunPhase::Stopped if p.latest.stopped_by_owner => WorkState::StoppedByYou,
        RunPhase::Stopped => WorkState::Stopped,
        RunPhase::Succeeded => WorkState::Finished,
        RunPhase::Unknown => WorkState::Queued,
    }
}

/// What it is doing, or how it ended and whether it takes a follow-up
/// ("Finished · can continue").
pub fn state_words(p: &Participant) -> String {
    if p.waiting {
        return WorkState::NeedsYou.word().to_string();
    }
    if p.latest.phase == RunPhase::Unknown {
        return String::new();
    }
    let state = work_state_of(p, crate::store::now_ms());
    let mut words = state.word().to_string();
    if p.can_continue() && !p.working() {
        words.push_str(" · can continue");
    }
    words
}

/// A sentence starts with a capital ("wrote a.rs" is "Wrote a.rs").
fn sentence_case(words: String) -> String {
    let mut chars = words.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().chain(chars).collect(),
        None => words,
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
                .child(ui::submit("Save", save))
                .child(ui::row_action("Cancel", move || editing.set(false))),
        )
}

fn shown(store: Store, p: ReadSignal<Participant>, editing: Signal<bool>) -> View {
    // A working agent's mark says what its run is doing (its step's typed
    // kind), as its lane on the team card does; any other state shows the
    // state's own mark.
    let mark = computed(move || {
        store.tick();
        let now = crate::store::now_ms();
        p.with(|p| match work_state_of(p, now) {
            WorkState::Working if p.latest.phase.is_running() => {
                Err(ui::Activity::of(p.latest.step_kind))
            }
            WorkState::Working => Err(ui::Activity::Busy),
            state => Ok(state.mark()),
        })
    });
    let title = computed(move || p.with(Participant::title));
    let detail = computed(move || {
        store.tick();
        p.with(|p| {
            let now = crate::store::now_ms();
            let mut words = match (paused(p, now), p.latest.out_of_usage) {
                (Some(true), Some(out)) => match out.resets_at_ms {
                    Some(at) => format!(
                        "{} until {}",
                        WorkState::OutOfUsage.word(),
                        ui::time::clock(at)
                    ),
                    None => WorkState::OutOfUsage.word().to_string(),
                },
                (Some(false), _) => "Usage reset · can continue".to_string(),
                // What it delivered, not only that it ended.
                _ if p.latest.phase == RunPhase::Succeeded
                    && !aidaemon_client_core::teams::outcome(&p.latest).is_empty() =>
                {
                    sentence_case(aidaemon_client_core::teams::outcome(&p.latest))
                }
                _ => state_words(p),
            };
            // Its running run's status (the same words every surface uses),
            // else its step as kept.
            let step = if p.working() && !p.queued && p.latest.phase.is_running() {
                p.latest.status_line(crate::store::now_ms()).words
            } else {
                p.step.clone()
            };
            if p.working() && !p.waiting && !step.is_empty() {
                // Lined up, its step already says it waits and for what.
                words = if p.queued {
                    step
                } else {
                    format!("{words} · {step}")
                };
            }
            if p.runs > 1 {
                words.push_str(&format!(" · {} runs", p.runs));
            }
            if !p.working() {
                let ago = ui::time::ago_words(p.last_activity_ms, crate::store::now_ms());
                if !ago.is_empty() {
                    words.push_str(&format!(" · {ago}"));
                }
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
                // As `ui::row`: a touch-sized target and a visible focus.
                .min_h(px(ui::fit::row()))
                .rounded(px(ui::radius::CONTROL))
                .focus_visible(|s| s.outline(px(2.0)).outline_color(colors::ACCENT))
                .accessibility_label(move || {
                    Some(SharedString::from(format!(
                        "{}, {}, open its thread",
                        title.get(),
                        detail.get()
                    )))
                })
                .on_press(move || store.open_run(&p.with_untracked(|p| p.latest.id.clone())))
                .child(
                    quiet_row_hover(
                        view()
                            .w_full()
                            .flex_row()
                            .items_start()
                            .gap_2()
                            .px_2()
                            .py_1p5()
                            .rounded(px(ui::radius::CONTROL)),
                    )
                    .child(dynamic(move || {
                        let mark = mark.get();
                        Some(untracked(move || {
                            match mark {
                                Ok((glyph, color)) => ui::icon(glyph).text_color(color),
                                Err(activity) => activity.icon(),
                            }
                            .mt(px(2.0))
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
                                    .text_size(px(ui::fit::small()))
                                    .font_weight(FontWeight::MEDIUM),
                            )
                            .child(ui::meta(move || detail.get()).number_of_lines(1)),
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
                    ui::action("Continue", move || {
                        let (session, run) = p
                            .with_untracked(|p| (p.latest.session_id.clone(), p.latest.id.clone()));
                        store.thread_shortcut(&session, &run, GO_ON);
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

/// A row's wash on hover, as `ui::row`: not on touch, where a tap would
/// leave it stuck on.
fn quiet_row_hover(row: View) -> View {
    if ui::touch() {
        row
    } else {
        row.hover(|s| s.bg(colors::HOVER))
    }
}

/// The conversation's board, when its agents posted to one: every post,
/// under what the lead was asked in that exchange ("For: Harden the
/// parser"), oldest first; a press on an agent's name shows only what it
/// wrote or was sent.
fn board(store: Store) -> View {
    store.want_agent_marks();
    let exchanges = computed(move || store.board());
    let only: Signal<Option<String>> = signal(None);
    // Every agent on the board, in order of first appearance, with its
    // mark when that tells it apart.
    let names = computed(move || {
        use aidaemon_client_core::teams::MomentKind;
        exchanges.with(|exchanges| {
            let mut names: Vec<(String, Option<String>)> = Vec::new();
            let mut add =
                |name: &String, agent: &Option<aidaemon_client_core::teams::PartyAgent>| {
                    let agent = agent.as_ref().map(|agent| agent.id.clone());
                    if name != "everyone"
                        && name != "You"
                        && !name.is_empty()
                        && !names.iter().any(|(n, _)| n == name)
                    {
                        names.push((name.clone(), agent));
                    }
                };
            for moment in exchanges.iter().flat_map(|e| e.moments.iter()) {
                match &moment.kind {
                    MomentKind::Work {
                        name,
                        agent,
                        by,
                        by_agent,
                        ..
                    } => {
                        add(by, by_agent);
                        add(name, agent);
                    }
                    MomentKind::Posted {
                        from,
                        from_agent,
                        to,
                        to_agent,
                        ..
                    } => {
                        add(from, from_agent);
                        add(to, to_agent);
                    }
                }
            }
            names
        })
    });
    let several = computed(move || exchanges.with(|e| e.len() > 1));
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
    // The team's history, in order: a record to look back on, folded (what
    // needs the owner and each agent's line are above it).
    let open = signal(false);
    view().w_full().child(when(
        move || any.get(),
        move || {
            view()
                .w_full()
                .gap_2()
                .pb_2()
                .child(ui::quiet_disclosure(
                    move || {
                        let all =
                            exchanges.with(|e| e.iter().map(|e| e.moments.len()).sum::<usize>());
                        let shown =
                            shown.with(|e| e.iter().map(|e| e.moments.len()).sum::<usize>());
                        SharedString::from(match (all, shown) {
                            (1, _) => "History · 1 event".to_string(),
                            (n, shown) if shown < n => format!("History · {shown} of {n} events"),
                            (n, _) => format!("History · {n} events"),
                        })
                    },
                    open,
                ))
                .child(ui::unfold(open, move || {
                    view()
                        .w_full()
                        .gap_2()
                        // Picking one agent's part is worth a row of chips only once
                        // there are three or more.
                        .child(when(
                            move || names.with(Vec::len) >= 3,
                            move || {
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
                                        |(name, _): &(String, Option<String>)| name.clone(),
                                        move |name, _| {
                                            let (label, agent) = untracked(|| name.get());
                                            let chosen = label.clone();
                                            let picked = computed(move || {
                                                only.get().as_deref() == Some(chosen.as_str())
                                            });
                                            ui::chip_marked(
                                                // Every member's chip has its agent's
                                                // mark, beside its name.
                                                agent
                                                    .as_deref()
                                                    .and_then(|agent| store.agent_mark_of(agent)),
                                                label.clone(),
                                                move || picked.get(),
                                                move || {
                                                    only.update(|o| {
                                                        *o = if o.as_deref() == Some(label.as_str())
                                                        {
                                                            None
                                                        } else {
                                                            Some(label.clone())
                                                        }
                                                    })
                                                },
                                            )
                                        },
                                    ))
                            },
                        ))
                        .child(each(
                            shown,
                            |e: &aidaemon_client_core::teams::BoardExchange| {
                                format!("{}:{}", e.tree, e.lead_run)
                            },
                            move |exchange, _| exchange_posts(store, exchange, several),
                        ))
                }))
        },
    ))
}

/// One exchange's posts, under what its lead was asked.
fn exchange_posts(
    store: Store,
    exchange: ReadSignal<aidaemon_client_core::teams::BoardExchange>,
    several: Memo<bool>,
) -> View {
    let moments = computed(move || {
        exchange.with(|e| {
            // The divider shows when it began, once there are several.
            super::team::with_times(&e.moments, several.get().then_some(e.started_at_ms))
        })
    });
    view()
        .w_full()
        .gap_1()
        // Exchanges apart by a hairline and when each began (what it was
        // for is in the conversation, above its card).
        .child(when(
            move || several.get(),
            move || {
                let at = exchange.with(|e| ui::time::clock(e.started_at_ms));
                view()
                    .flex_row()
                    .items_center()
                    .gap_2()
                    .pt_1()
                    .child(view().flex_1().h(px(1.0)).bg(colors::LINE))
                    .child(ui::meta(at))
                    .child(view().flex_1().h(px(1.0)).bg(colors::LINE))
            },
        ))
        .child(each(
            moments,
            |(n, _, show): &(usize, aidaemon_client_core::teams::Moment, bool)| {
                format!("{n}:{show}")
            },
            move |moment, _| {
                let show = untracked(|| moment.with(|m| m.2));
                let moment = computed(move || moment.get().1);
                super::team::moment_row(store, moment, show, ui::touch())
            },
        ))
}

/// Whether `moment` is about the agent named `name`: it wrote or was sent a
/// post, joined, ran again or ended.
fn involves(moment: &aidaemon_client_core::teams::Moment, name: &str) -> bool {
    moment.kind.involves(name)
}

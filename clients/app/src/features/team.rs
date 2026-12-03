//! A team of coding agents in the transcript (protocol 1.73): one card per
//! exchange where a conversation's lead agent delegated to others or used
//! their shared board. Its heading says at a glance how the team stands
//! ("agy + 4 agents · 2 working · 1 needs you"); under it, a lane per agent
//! nested under the one that delegated to it (its name, what it was given
//! or is doing now, its time, Stop), and the newest posts of the board
//! between them ("Codex → agy · Review findings"), each opening to what it
//! says. The lead's answer stays the conversation's message, under the card.
//!
//! Every word is the team's typed record (roster, runs, posts), drawn from
//! `aidaemon_client_core::teams`; post bodies are agents' words, rendered
//! as Markdown with HTML off.

use aidaemon_client_core::teams::{self, Lane, LaneState, TeamView};
use aidaemon_client_protocol::{BoardPost, RunSummary};
use nsh_base::button;
use nsh_core::prelude::*;

use crate::store::Store;
use crate::ui::{self, Glyph, Size, Variant, colors, type_scale};

/// What an exchange key starts with ([`teams::exchange_key`]).
const EXCHANGE: &str = "team:";

/// How many posts the card shows while its team works, newest last.
const LIVE_POSTS: usize = 3;

/// Whether `key` names a team's exchange.
pub(super) fn is_exchange_key(key: &str) -> bool {
    key.starts_with(EXCHANGE)
}

/// The team and lead run an exchange key names.
fn parse(key: &str) -> Option<(String, String)> {
    let rest = key.strip_prefix(EXCHANGE)?;
    let (tree, lead_run) = rest.split_once(':')?;
    Some((tree.to_string(), lead_run.to_string()))
}

/// One exchange of a team: its card, then the lead's answer. An exchange
/// where the lead worked alone shows as any run does.
pub(super) fn exchange(store: Store, session: String, key: String, headed: Memo<bool>) -> View {
    let Some((tree, lead_run)) = parse(&key) else {
        return view();
    };
    let team = {
        let session = session.clone();
        computed(move || store.team_view(&session, &tree, &lead_run))
    };
    let is_team = computed(move || team.with(|t| t.as_ref().is_some_and(TeamView::is_team)));
    view().w_full().gap_2().child(dynamic(move || {
        let is_team = is_team.get();
        let session = session.clone();
        let key = key.clone();
        Some(untracked(move || {
            if !is_team {
                return super::conversation::run_group(store, session, key, headed).into_element();
            }
            // The lead's answer, once it has one: the conversation's
            // message, as when it works alone.
            let answer = computed(move || {
                team.with(|t| {
                    t.as_ref()
                        .and_then(|t| t.lanes.iter().find(|lane| lane.is_lead()))
                        .and_then(|lane| lane.run.clone())
                        .filter(|run| run.result.is_some())
                        .into_iter()
                        .collect::<Vec<RunSummary>>()
                })
            });
            view()
                .w_full()
                .gap_2()
                .child(card(store, team))
                .child(super::conversation::run_rows(store, answer))
                .into_element()
        }))
    }))
}

/// The team's card: its heading, and under it its lanes and board.
fn card(store: Store, team: Memo<Option<TeamView>>) -> View {
    let lanes =
        computed(move || team.with(|t| t.as_ref().map(|t| t.lanes.clone()).unwrap_or_default()));
    let live = computed(move || team.with(|t| t.as_ref().is_some_and(|t| t.live() > 0)));
    // Open while any works, waits on the owner or did not finish; folded
    // once every one finished. The owner's own unfolding stands until that
    // changes.
    let settled = computed(move || {
        lanes.with(|lanes| lanes.iter().all(|lane| lane.state == LaneState::Finished))
    });
    let open = signal(!untracked(|| settled.get()));
    effect(move || {
        let settled = settled.get();
        untracked(|| open.set(!settled));
    });
    let running =
        computed(move || team.with(|t| t.as_ref().map(TeamView::running_runs).unwrap_or_default()));
    ui::surface()
        .w_full()
        .px_3()
        .py_2()
        .gap_1()
        .child(
            view()
                .flex_row()
                .items_center()
                .gap_2()
                .child(
                    view().flex_1().min_w(px(0.0)).child(
                        ui::quiet_disclosure(
                            move || {
                                store.tick();
                                // A narrow screen keeps the heading to who it is;
                                // how they stand wraps on its own line under it, so
                                // "needs you" is never cut off.
                                SharedString::from(team.with(|t| {
                                    t.as_ref()
                                        .map(|t| {
                                            if store.is_compact() {
                                                heading_parts(t).swap_remove(0)
                                            } else {
                                                heading(t)
                                            }
                                        })
                                        .unwrap_or_default()
                                }))
                            },
                            open,
                        )
                        // The whole heading opens and folds it, not only its words.
                        .w_full(),
                    ),
                )
                .child(when(
                    move || running.with(|ids| ids.len() > 1),
                    move || {
                        ui::btn("Stop all", Variant::Ghost, Size::Sm, move || {
                            for id in untracked(|| running.get()) {
                                store.stop_run(&id);
                            }
                        })
                    },
                )),
        )
        .child(when(
            move || store.is_compact(),
            move || {
                text(move || {
                    store.tick();
                    team.with(|t| {
                        t.as_ref()
                            .map(|t| heading_parts(t)[1..].join(" · "))
                            .unwrap_or_default()
                    })
                })
                .pl(px(22.0))
                .text_size(px(type_scale::XS))
                .text_color(colors::MUTED)
            },
        ))
        .child(ui::unfold(open, move || {
            view()
                .gap_1()
                .child(each(
                    lanes,
                    |lane: &Lane| lane.peer.clone(),
                    move |lane, _| lane_row(store, lane),
                ))
                .child(board(store, team, live))
                // The whole board, every exchange, in the details pane.
                .child(when(
                    move || team.with(|t| t.as_ref().is_some_and(|t| t.posts_in_all > 0)),
                    move || {
                        ui::btn("Open the board", Variant::Ghost, Size::Sm, move || {
                            if let Some(session) = store.selected() {
                                store.open_agents(session);
                            }
                        })
                        .self_start()
                    },
                ))
        }))
}

/// The card's heading: the lead and how many it works with, then what
/// stands out. While any works: who works, who needs the owner, who
/// failed, the board's posts ("agy + 3 agents · 2 working · 1 needs you ·
/// 5 posts"); once all ended, how they ended, what they changed and how
/// long ("agy + 3 agents · all finished · changed 4 files · 6m").
fn heading(team: &TeamView) -> String {
    heading_parts(team).join(" · ")
}

/// [`heading`] in its parts: who, then each thing it says.
fn heading_parts(team: &TeamView) -> Vec<String> {
    let lead = team
        .lanes
        .iter()
        .find(|lane| lane.is_lead())
        .map(|lane| lane.name.clone())
        .unwrap_or_else(|| "Lead".to_string());
    let others = team.lanes.len().saturating_sub(1);
    let mut parts = vec![match others {
        0 => lead,
        1 => format!("{lead} + 1 agent"),
        n => format!("{lead} + {n} agents"),
    }];
    let needs = team.count(LaneState::NeedsYou);
    let failed = team.count(LaneState::Failed);
    if team.live() > 0 {
        let working = team.count(LaneState::Working);
        let queued = team.count(LaneState::Queued);
        if working > 0 {
            parts.push(format!("{working} working"));
        }
        if queued > 0 {
            parts.push(format!("{queued} waiting to start"));
        }
        if needs > 0 {
            parts.push(format!("{needs} needs you"));
        }
        if failed > 0 {
            parts.push(format!("{failed} failed"));
        }
    } else {
        let stopped = team.count(LaneState::Stopped) + team.count(LaneState::StoppedByYou);
        if failed == 0 && stopped == 0 {
            parts.push("all finished".to_string());
        } else {
            let finished = team.count(LaneState::Finished);
            if finished > 0 {
                parts.push(format!("{finished} finished"));
            }
            if failed > 0 {
                parts.push(format!("{failed} failed"));
            }
            if stopped > 0 {
                parts.push(format!("{stopped} stopped"));
            }
        }
        let mut files: Vec<&str> = team
            .lanes
            .iter()
            .filter_map(|lane| lane.run.as_ref())
            .flat_map(|run| run.edited.iter().map(String::as_str))
            .collect();
        files.sort_unstable();
        files.dedup();
        match files.len() {
            0 => {}
            1 => parts.push(format!("changed {}", super::files::file_name(files[0]))),
            n => parts.push(format!("changed {n} files")),
        }
        let runs = team.lanes.iter().filter_map(|lane| lane.run.as_ref());
        let start = runs.clone().map(|run| run.started_at_ms).min();
        let end = runs.filter_map(|run| run.ended_at_ms).max();
        if let (Some(start), Some(end)) = (start, end) {
            parts.push(ui::time::span(end.saturating_sub(start) / 1000));
        }
    }
    match team.posts.len() {
        0 => {}
        1 => parts.push("1 post".to_string()),
        n => parts.push(format!("{n} posts")),
    }
    parts
}

/// What a lane says after its name: what it is doing, or how it ended.
fn lane_detail(lane: &Lane) -> String {
    let run = lane.run.as_ref();
    let task = || {
        if lane.task.is_empty() {
            run.map(|run| run.label.clone()).unwrap_or_default()
        } else {
            lane.task.clone()
        }
    };
    match lane.state {
        LaneState::Queued => "Waiting to start".to_string(),
        LaneState::NeedsYou => "Waiting on your approval".to_string(),
        LaneState::Working => match run.map(|run| run.step.as_str()) {
            Some(step) if !step.is_empty() => step.to_string(),
            _ => task(),
        },
        LaneState::Finished => {
            let edited = run.map(|run| run.edited.len()).unwrap_or(0);
            match edited {
                0 => task(),
                1 => format!(
                    "{} · changed {}",
                    task(),
                    super::files::file_name(&run.expect("a run edited").edited[0])
                ),
                n => format!("{} · changed {n} files", task()),
            }
        }
        LaneState::Failed => match run.and_then(|run| run.reason.clone()) {
            Some(why) => format!("Failed: {why}"),
            None => "Failed".to_string(),
        },
        LaneState::StoppedByYou => "Stopped by you".to_string(),
        LaneState::Stopped => match run.and_then(|run| run.reason.clone()) {
            Some(why) => format!("Stopped: {why}"),
            None => "Stopped".to_string(),
        },
    }
}

/// A lane's mark: how it stands by its glyph as well as its colour.
fn lane_mark(state: LaneState) -> (Glyph, AdaptiveColor) {
    match state {
        LaneState::Queued => (Glyph::Clock, colors::FAINT),
        LaneState::Working => (Glyph::Work, colors::ACCENT),
        LaneState::NeedsYou => (Glyph::Approval, colors::WARNING),
        LaneState::Finished => (Glyph::Check, colors::SUCCESS),
        LaneState::Failed => (Glyph::Warning, colors::DANGER),
        LaneState::StoppedByYou | LaneState::Stopped => (Glyph::Warning, colors::FAINT),
    }
}

/// One agent of the team: its mark, name and what it is doing or how it
/// ended, its time, and Stop while it runs. Pressing it opens its run.
fn lane_row(store: Store, lane: ReadSignal<Lane>) -> View {
    let depth = untracked(|| lane.with(|lane| lane.depth));
    let name = computed(move || lane.with(|lane| lane.name.clone()));
    let detail = computed(move || lane.with(lane_detail));
    let mark = computed(move || lane.with(|lane| lane_mark(lane.state)));
    let needs = computed(move || lane.with(|lane| lane.state == LaneState::NeedsYou));
    let run_id = computed(move || lane.with(|lane| lane.run.as_ref().map(|run| run.id.clone())));
    let stoppable = computed(move || {
        lane.with(|lane| {
            lane.run
                .as_ref()
                .is_some_and(|run| run.phase.is_running() && !lane.is_lead())
        })
    });
    view()
        .w_full()
        .flex_row()
        .items_center()
        .gap_2()
        // Under the agent that delegated to it.
        .pl(px(4.0 + 16.0 * depth.min(3) as f32))
        .child(
            button()
                .flex_1()
                .min_w(px(0.0))
                .accessibility_label(move || {
                    Some(SharedString::from(format!(
                        "{}, {}, show its steps",
                        name.get(),
                        detail.get()
                    )))
                })
                .on_press(move || {
                    if let Some(id) = untracked(|| run_id.get()) {
                        store.open_run(&id);
                    }
                })
                .child(
                    view()
                        .flex_row()
                        .items_center()
                        .gap_2()
                        .child(dynamic(move || {
                            let (glyph, color) = mark.get();
                            Some(untracked(move || ui::icon(glyph).text_color(color)))
                        }))
                        .child(
                            text(move || name.get())
                                .flex_shrink(0.0)
                                .max_w(px(160.0))
                                .number_of_lines(1)
                                .text_size(px(ui::fit::small()))
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(colors::TEXT),
                        )
                        .child(
                            text(move || detail.get())
                                .flex_1()
                                .min_w(px(0.0))
                                .number_of_lines(1)
                                .text_size(px(ui::fit::small()))
                                .text_color(move || {
                                    if needs.get() {
                                        colors::WARNING
                                    } else {
                                        colors::MUTED
                                    }
                                }),
                        ),
                ),
        )
        // How long it has run (a tick a second), or took once it ended.
        .child(
            text(move || {
                store.tick();
                lane.with(|lane| {
                    lane.run
                        .as_ref()
                        .map(|run| {
                            let end = run.ended_at_ms.unwrap_or_else(crate::store::now_ms);
                            ui::time::span(end.saturating_sub(run.started_at_ms) / 1000)
                        })
                        .unwrap_or_default()
                })
            })
            .number_of_lines(1)
            .tabular_nums()
            .text_size(px(type_scale::XS))
            .text_color(colors::FAINT),
        )
        .child(when(
            move || stoppable.get(),
            move || {
                ui::btn("Stop", Variant::Ghost, Size::Sm, move || {
                    if let Some(id) = untracked(|| run_id.get()) {
                        store.stop_run(&id);
                    }
                })
            },
        ))
}

/// The board under the lanes: while the team works, its newest posts;
/// all of them on demand ("Show all 12 posts"). Once the team ended, its
/// posts fold behind one line.
fn board(store: Store, team: Memo<Option<TeamView>>, live: Memo<bool>) -> View {
    let posts =
        computed(move || team.with(|t| t.as_ref().map(|t| t.posts.clone()).unwrap_or_default()));
    let all = signal(false);
    let shown = computed(move || {
        posts.with(|posts| {
            if all.get() || !live.get() {
                posts.clone()
            } else {
                posts[posts.len().saturating_sub(LIVE_POSTS)..].to_vec()
            }
        })
    });
    let hidden = computed(move || posts.with(Vec::len).saturating_sub(shown.with(Vec::len)));
    let ended_open = signal(false);
    let list = move || {
        view().gap_1().child(each(
            shown,
            |post: &BoardPost| format!("{}:{}", post.tree, post.seq),
            move |post, _| post_row(store, team, post),
        ))
    };
    view().w_full().child(dynamic(move || {
        let has_posts = posts.with(|p| !p.is_empty());
        let live = live.get();
        Some(untracked(move || {
            if !has_posts {
                return view().into_element();
            }
            if live {
                return view()
                    .gap_1()
                    .pt_1()
                    .border_t_1()
                    .border_color(colors::LINE)
                    .child(when(
                        move || hidden.get() > 0 || all.get(),
                        move || {
                            ui::count_toggle(
                                move || {
                                    SharedString::from(if all.get() {
                                        "Show the newest posts".to_string()
                                    } else {
                                        format!("Show all {} posts", posts.with(Vec::len))
                                    })
                                },
                                all,
                            )
                            .self_start()
                        },
                    ))
                    .child(list())
                    .into_element();
            }
            view()
                .gap_1()
                .pt_1()
                .border_t_1()
                .border_color(colors::LINE)
                .child(ui::quiet_disclosure(
                    move || {
                        SharedString::from(match posts.with(Vec::len) {
                            1 => "1 post on the board".to_string(),
                            n => format!("{n} posts on the board"),
                        })
                    },
                    ended_open,
                ))
                .child(ui::unfold(ended_open, list))
                .into_element()
        }))
    }))
}

/// One post: who to whom, its topic and when; pressing it opens what it
/// says (an agent's words: Markdown, HTML off).
fn post_row(store: Store, team: Memo<Option<TeamView>>, post: ReadSignal<BoardPost>) -> View {
    let parties = computed(move || {
        let (from, to, tree) = post.with(|p| (p.from.clone(), p.to.clone(), p.tree.clone()));
        team.with(|t| {
            let Some(view) = t.as_ref() else {
                return String::new();
            };
            let roster = store.team(&tree);
            format!(
                "{} → {}",
                teams::party(view, roster.as_ref(), Some(&from)),
                teams::party(view, roster.as_ref(), to.as_deref())
            )
        })
    });
    posted(
        parties,
        computed(move || post.get()),
        store.is_compact_untracked(),
    )
}

/// One post as a row: who to whom (`parties`), its topic and when;
/// pressing it opens what it says (an agent's words: Markdown, HTML off).
/// `stacked`: the topic on a line of its own, under who to whom (a
/// narrow pane), else beside it.
pub(super) fn posted(parties: Memo<String>, post: Memo<BoardPost>, stacked: bool) -> View {
    let open = signal(false);
    let topic = computed(move || post.with(|p| p.topic.clone()));
    let at = computed(move || post.with(|p| p.at_ms.map(ui::time::clock).unwrap_or_default()));
    let body = computed(move || post.with(|p| SharedString::from(p.body.clone())));
    view()
        .w_full()
        .gap_1()
        .child(
            button()
                .w_full()
                .accessibility_label(move || {
                    Some(SharedString::from(format!(
                        "{}: {}, {}",
                        parties.get(),
                        topic.get(),
                        if open.get() {
                            "hide what it says"
                        } else {
                            "show what it says"
                        }
                    )))
                })
                .on_press(move || open.update(|o| *o = !*o))
                .child({
                    let chevron = ui::icon(Glyph::Chevron)
                        .text_color(colors::FAINT)
                        .rotate(move || deg(if open.get() { 90.0 } else { 0.0 }))
                        .accessibility_elements_hidden(true);
                    let who = text(move || parties.get())
                        .number_of_lines(1)
                        .text_size(px(type_scale::XS))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(colors::MUTED);
                    let what = text(move || topic.get())
                        .min_w(px(0.0))
                        .text_size(px(ui::fit::small()))
                        .text_color(colors::TEXT);
                    let when_at = text(move || at.get())
                        .number_of_lines(1)
                        .tabular_nums()
                        .text_size(px(type_scale::XS))
                        .text_color(colors::FAINT);
                    if stacked {
                        // Who to whom and when, then the topic in full.
                        view()
                            .flex_row()
                            .items_start()
                            .gap_2()
                            .pl_1()
                            .child(chevron)
                            .child(
                                view()
                                    .flex_1()
                                    .min_w(px(0.0))
                                    .child(
                                        view()
                                            .flex_row()
                                            .items_center()
                                            .gap_2()
                                            .child(who.flex_1().min_w(px(0.0)))
                                            .child(when_at),
                                    )
                                    .child(what.number_of_lines(2)),
                            )
                    } else {
                        view()
                            .flex_row()
                            .items_center()
                            .gap_2()
                            .pl_1()
                            .child(chevron)
                            .child(who.flex_shrink(0.0).max_w(px(220.0)))
                            .child(what.flex_1().number_of_lines(1))
                            .child(when_at)
                    }
                }),
        )
        .child(ui::unfold(open, move || {
            ui::inset()
                .ml(px(20.0))
                .child(super::conversation::compact_markdown(
                    move || body.get(),
                    || false,
                ))
        }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_exchange_key_reads_back_its_team_and_lead_run() {
        assert_eq!(
            parse("team:tree-1:cli_agent:abc"),
            Some(("tree-1".to_string(), "cli_agent:abc".to_string()))
        );
        assert!(is_exchange_key("team:t:r"));
        assert!(!is_exchange_key("task-9"));
    }
}

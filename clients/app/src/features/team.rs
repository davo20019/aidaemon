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

use aidaemon_client_core::teams::{
    self, Lane, LaneState, Moment, MomentKind, PartyAgent, TeamView, Verdict,
};
use aidaemon_client_protocol::{BoardPost, RunSummary};
use nsh_base::button;
use nsh_core::prelude::*;

use crate::store::Store;
use crate::ui::{self, Glyph, WorkState, colors};

/// What an exchange key starts with ([`teams::exchange_key`]).
const EXCHANGE: &str = "team:";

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
    // Its rows show each agent by its maker's mark.
    store.want_agent_marks();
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
                                // The heading names the team and where it
                                // stands; what else it says wraps on its own
                                // line under it, so nothing is cut off.
                                SharedString::from(team.with(|t| {
                                    t.as_ref()
                                        .map(|t| {
                                            let parts = heading_parts(t);
                                            parts[..parts.len().min(2)].join(" · ")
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
                        ui::action("Stop all", move || {
                            for id in untracked(|| running.get()) {
                                store.stop_run(&id);
                            }
                        })
                    },
                )),
        )
        .child(when(
            move || team.with(|t| t.as_ref().is_some_and(|t| heading_parts(t).len() > 2)),
            move || {
                ui::note(move || {
                    store.tick();
                    team.with(|t| {
                        t.as_ref()
                            .map(|t| heading_parts(t)[2..].join(" · "))
                            .unwrap_or_default()
                    })
                })
                .pl(px(22.0))
            },
        ))
        .child(team_findings(store, team))
        .child(ui::unfold(open, move || {
            view()
                .gap_1()
                .child(each(
                    lanes,
                    |lane: &Lane| lane.peer.clone(),
                    move |lane, _| lane_row(store, lane),
                ))
                // Each agent's thread and the team's history, in the
                // details pane; the card keeps to what needs the owner and
                // one line an agent.
                .child(when(
                    move || team.with(|t| t.as_ref().is_some_and(TeamView::is_team)),
                    move || {
                        ui::go("Open agents", move || {
                            if let Some(session) = store.selected() {
                                store.open_agents(session);
                            }
                        })
                        .self_start()
                    },
                ))
        }))
}

/// Nothing about the team needs the owner or stands out ([`team_findings`]).
pub(super) fn quiet(team: &TeamView) -> bool {
    findings(team).is_empty() && team.questions.is_empty()
}

/// What needs the owner or stands out about a team, as lines that stay in
/// sight (its open questions with their answers one press each, members
/// waiting on an approval, overlaps, what its builds and tests prove): the
/// card's and the Agents tab's top.
pub(super) fn team_findings(store: Store, team: Memo<Option<TeamView>>) -> View {
    view()
        .w_full()
        .gap_1()
        // Each open question, its offered answers under it, one press each: the answer goes to
        // whoever asked, as the owner's words.
        .child(each(
            computed(move || {
                team.with(|t| {
                    t.as_ref()
                        .map(|t| {
                            t.questions
                                .iter()
                                .map(|q| {
                                    let run = t
                                        .lanes
                                        .iter()
                                        .find(|lane| lane.peer == q.peer)
                                        .and_then(|lane| lane.run.as_ref())
                                        .map(|run| run.id.clone());
                                    (q.clone(), run)
                                })
                                .collect::<Vec<_>>()
                        })
                        .unwrap_or_default()
                })
            }),
            |(q, _): &(teams::Question, Option<String>)| format!("{}:{}", q.peer, q.question),
            move |entry, _| {
                let (question, run) = entry.get_untracked();
                let options = if question.options.is_empty() {
                    String::new()
                } else {
                    format!(" ({})", question.options.join(" / "))
                };
                let line = view()
                    .flex_row()
                    .items_start()
                    .gap_2()
                    .pl_1()
                    .child(ui::icon(Glyph::Approval).text_color(colors::WARNING))
                    .child(
                        text(format!(
                            "{} asks you: {}{options}",
                            question.name, question.question
                        ))
                        .flex_1()
                        .min_w(px(0.0))
                        .text_size(px(ui::fit::small()))
                        .text_color(colors::WARNING),
                    );
                if question.options.is_empty() {
                    return view().w_full().child(line);
                }
                let mut row = view()
                    .flex_row()
                    .flex_wrap()
                    .items_center()
                    .gap_2()
                    .pl(px(24.0))
                    .child(ui::note(format!("Answer {}:", question.name)));
                for option in question.options.clone() {
                    let words = format!("On \"{}\": {option}", question.question);
                    let run = run.clone();
                    let peer = question.peer.clone();
                    row = row.child(ui::action(option.clone(), move || {
                        let Some(session) = store.selected() else {
                            return;
                        };
                        // A member's question goes to that member (through
                        // its team); the lead's, to the conversation.
                        match run.as_deref() {
                            Some(run) if peer != aidaemon_client_protocol::TEAM_LEAD => {
                                store.thread_shortcut(&session, run, &words);
                            }
                            _ => store.ask(&session, words.clone()),
                        }
                    }));
                }
                // Its answers right under it.
                view().w_full().gap_1().child(line).child(row)
            },
        ))
        .child(each(
            computed(move || {
                team.with(|t| {
                    t.as_ref()
                        .map(|t| findings(t).into_iter().enumerate().collect::<Vec<_>>())
                        .unwrap_or_default()
                })
            }),
            |(n, (_, _, words)): &(usize, (Glyph, AdaptiveColor, String))| format!("{n}:{words}"),
            |line, _| {
                let (_, (glyph, color, words)) = line.get_untracked();
                view()
                    .flex_row()
                    .items_start()
                    .gap_2()
                    .pl_1()
                    .child(ui::icon(glyph).text_color(color))
                    .child(
                        text(words)
                            .flex_1()
                            .min_w(px(0.0))
                            .text_size(px(ui::fit::small()))
                            .text_color(color),
                    )
            },
        ))
}

/// The card's heading in its parts: the lead and how many it works with,
/// then what stands out (who works, who needs the owner, who failed; once
/// all ended, how they ended, what they wrote, how long, the tokens).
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
    match team.questions.len() {
        0 => {}
        1 => parts.push("a question for you".to_string()),
        n => parts.push(format!("{n} questions for you")),
    }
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
        let waiting = team.count(LaneState::Waiting);
        if waiting > 0 {
            parts.push(format!("{waiting} waiting on others"));
        }
        if needs > 0 {
            parts.push(match needs {
                1 => "1 needs you".to_string(),
                n => format!("{n} need you"),
            });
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
            .flat_map(|run| run.wrote.iter().map(|p| teams::file_name(p)))
            .collect();
        files.sort_unstable();
        files.dedup();
        match files.len() {
            0 => {}
            1 => parts.push(format!("wrote {}", files[0])),
            n => parts.push(format!("wrote {n} files")),
        }
        let runs = team.lanes.iter().filter_map(|lane| lane.run.as_ref());
        let start = runs.clone().map(|run| run.started_at_ms).min();
        let end = runs.filter_map(|run| run.ended_at_ms).max();
        if let (Some(start), Some(end)) = (start, end) {
            parts.push(ui::time::span(end.saturating_sub(start) / 1000));
        }
        if let Some(tokens) = team.tokens {
            // A total that leaves someone out says so.
            parts.push(match team.uncounted.as_slice() {
                [] => format!("{} tokens", tokens_words(tokens)),
                names => format!(
                    "{} tokens, not counting {}",
                    tokens_words(tokens),
                    names.join(", ")
                ),
            });
        }
    }
    match team.posts.len() {
        0 => {}
        1 => parts.push("1 post".to_string()),
        n => parts.push(format!("{n} posts")),
    }
    parts
}

/// A token count as read at a glance: "840", "12.3k", "1.2M".
fn tokens_words(tokens: u64) -> String {
    match tokens {
        0..=999 => tokens.to_string(),
        1_000..=999_999 => format!("{:.1}k", tokens as f64 / 1_000.0).replace(".0k", "k"),
        _ => format!("{:.1}M", tokens as f64 / 1_000_000.0).replace(".0M", "M"),
    }
}

/// Who ran a check, and where when not in the shared folder: "Codex (in
/// its own copy)".
fn checker_words(checker: &teams::Checker) -> String {
    if checker.isolated {
        format!("{} (in its own copy)", checker.name)
    } else {
        checker.name.clone()
    }
}

/// What stands out about the team, each a line that stays in sight even
/// when the card is folded: who waits on the owner, what the daemon saw
/// (two members writing the same file), and what the builds and tests the
/// members ran prove (judged once the team ended).
fn findings(team: &TeamView) -> Vec<(Glyph, AdaptiveColor, String)> {
    let mut lines = Vec::new();
    for lane in team.lanes.iter().filter(|l| l.state == LaneState::NeedsYou) {
        lines.push((
            Glyph::Approval,
            colors::WARNING,
            format!(
                "{} is {}",
                lane.name,
                ui::copy::WAITING_FOR_APPROVAL.to_lowercase()
            ),
        ));
    }
    for overlap in &team.overlaps {
        lines.push((
            Glyph::Warning,
            colors::WARNING,
            format!(
                "{} and {} both wrote {}",
                overlap.names[..overlap.names.len().saturating_sub(1)].join(", "),
                overlap.names.last().cloned().unwrap_or_default(),
                overlap.files.join(", ")
            ),
        ));
    }
    match &team.verdict {
        Some(Verdict::Failing { check, by }) => lines.push((
            Glyph::Warning,
            colors::DANGER,
            format!(
                "{} fails · last run by {}",
                teams::check_words(check),
                checker_words(by)
            ),
        )),
        Some(Verdict::Passed { checks, by }) if team.live() == 0 => lines.push((
            Glyph::Check,
            colors::SUCCESS,
            format!(
                "{} passed · run by {}",
                checks
                    .iter()
                    .map(teams::check_words)
                    .collect::<Vec<_>>()
                    .join(", "),
                by.iter().map(checker_words).collect::<Vec<_>>().join(", ")
            ),
        )),
        Some(Verdict::NotChecked) if team.live() == 0 => lines.push((
            Glyph::Warning,
            colors::WARNING,
            "Changed files, but no agent built or tested them".to_string(),
        )),
        _ => {}
    }
    lines
}

/// What a lane says after its name: what it is doing, or how it ended.
fn lane_detail(lane: &Lane) -> String {
    let run = lane.run.as_ref();
    // What it was given. The lead's is what the owner said, in the
    // conversation right above: its lane says what it does or did instead.
    let task = || {
        if lane.is_lead() {
            String::new()
        } else if lane.task.is_empty() {
            run.map(|run| run.label.clone()).unwrap_or_default()
        } else {
            lane.task.clone()
        }
    };
    let detail = match lane.state {
        LaneState::Queued => "Waiting to start".to_string(),
        LaneState::NeedsYou => ui::copy::WAITING_FOR_APPROVAL.to_string(),
        LaneState::Waiting => match &lane.waiting_for {
            Some(on) => format!("Waiting for {on}"),
            None => "Waiting".to_string(),
        },
        LaneState::OutOfUsage => match run
            .and_then(|run| run.out_of_usage)
            .and_then(|out| out.resets_at_ms)
        {
            Some(at) => format!("Out of usage until {}", ui::time::clock(at)),
            None => "Out of usage".to_string(),
        },
        LaneState::Working => match run.map(|run| run.status_line(crate::store::now_ms()).words) {
            Some(step) if !step.is_empty() => step,
            _ if lane.is_lead() => "Working".to_string(),
            _ => task(),
        },
        LaneState::Finished => match (run.map(teams::outcome).filter(|o| !o.is_empty()), task()) {
            (Some(outcome), task) if task.is_empty() => outcome,
            (Some(outcome), task) => format!("{task} · {outcome}"),
            (None, task) if task.is_empty() => "Finished".to_string(),
            (None, task) => task,
        },
        LaneState::Failed => match run.and_then(|run| run.reason.clone()) {
            Some(why) => format!("Failed: {why}"),
            None => "Failed".to_string(),
        },
        LaneState::StoppedByYou => "Stopped by you".to_string(),
        LaneState::Stopped => match run.and_then(|run| run.reason.clone()) {
            Some(why) => format!("Stopped: {why}"),
            None => "Stopped".to_string(),
        },
    };
    // A build or test of its own that keeps failing leads (a loop).
    match &lane.failing {
        Some(check) if lane.state.is_live() => format!(
            "{} failed {} times · {detail}",
            teams::check_words(check),
            check.failures
        ),
        _ => detail,
    }
}

/// How long a working lane has said nothing new, when that is long enough
/// to say (three minutes): a display, never a limit.
fn quiet_for(store: Store, lane: &Lane) -> Option<u64> {
    if lane.state != LaneState::Working {
        return None;
    }
    let run = lane.run.as_ref()?;
    let moved = store.run_moved(&run.id).unwrap_or(run.started_at_ms);
    let quiet = crate::store::now_ms().saturating_sub(moved) / 1000;
    (quiet >= 180).then_some(quiet)
}

// Keep the failure or wait reason ahead of secondary metadata.
fn lane_status(lane: &Lane) -> String {
    let detail = lane_detail(lane);
    if !lane.read_only || lane.is_lead() {
        return detail;
    }
    if detail.is_empty() {
        return "read only".into();
    }
    if lane.failing.is_some()
        || matches!(
            lane.state,
            LaneState::Waiting | LaneState::NeedsYou | LaneState::Failed
        )
    {
        format!("{detail} · read only")
    } else {
        format!("read only · {detail}")
    }
}

/// One agent of the team: its mark, name and what it is doing or how it
/// ended, its time, and Stop while it runs. Pressing it opens its run.
fn lane_row(store: Store, lane: ReadSignal<Lane>) -> View {
    let depth = untracked(|| lane.with(|lane| lane.depth));
    let name = computed(move || lane.with(|lane| lane.name.clone()));
    let detail = computed(move || lane.with(lane_status));
    // A working lane's mark says what its run is doing (its step's typed
    // kind); any other state shows the state's own mark.
    let mark = computed(move || {
        lane.with(|lane| match (lane.state, lane.run.as_ref()) {
            (LaneState::Working, Some(run)) => Err(ui::Activity::of(run.step_kind)),
            (LaneState::Working, None) => Err(ui::Activity::Busy),
            (state, _) => Ok(WorkState::from(state).mark()),
        })
    });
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
                    // Held to the button's width, so its words cut short
                    // instead of running under the time and Stop.
                    view()
                        .w_full()
                        .min_w(px(0.0))
                        .flex_row()
                        .items_center()
                        .gap_2()
                        .child(dynamic(move || {
                            let mark = mark.get();
                            Some(untracked(move || match mark {
                                Ok((glyph, color)) => ui::icon(glyph).text_color(color),
                                Err(activity) => activity.icon(),
                            }))
                        }))
                        .child(
                            view()
                                .flex_1()
                                .min_w(px(0.0))
                                .gap_1()
                                .child(
                                    text(move || name.get())
                                        .min_w(px(0.0))
                                        .number_of_lines(1)
                                        .text_size(px(ui::fit::small()))
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(colors::TEXT),
                                )
                                .child(
                                    text(move || {
                                        store.tick();
                                        let quiet = lane.with(|lane| quiet_for(store, lane));
                                        match quiet {
                                            Some(secs) => format!(
                                                "{} · quiet for {}",
                                                detail.get(),
                                                ui::time::span(secs)
                                            ),
                                            None => detail.get(),
                                        }
                                    })
                                    .min_w(px(0.0))
                                    .number_of_lines(2)
                                    .text_size(px(ui::fit::small()))
                                    .text_color(move || {
                                        if needs.get() {
                                            colors::WARNING
                                        } else if lane.with(|lane| {
                                            lane.failing.is_some() && lane.state.is_live()
                                        }) {
                                            colors::DANGER
                                        } else {
                                            colors::MUTED
                                        }
                                    }),
                                ),
                        ),
                ),
        )
        // How long it has run (a tick a second), or took once it ended.
        .child(
            ui::meta(move || {
                store.tick();
                lane.with(|lane| {
                    lane.run
                        .as_ref()
                        .map(|run| {
                            let end = run.ended_at_ms.unwrap_or_else(crate::store::now_ms);
                            let took = ui::time::span(end.saturating_sub(run.started_at_ms) / 1000);
                            // What its runs cost, when its agent counted it.
                            match lane.tokens.filter(|_| !store.is_compact()) {
                                Some(tokens) => format!("{took} · {}", tokens_words(tokens)),
                                None => took,
                            }
                        })
                        .unwrap_or_default()
                })
            })
            .flex_shrink(0.0)
            .number_of_lines(1),
        )
        .child(when(
            move || stoppable.get(),
            move || {
                ui::action("Stop", move || {
                    if let Some(id) = untracked(|| run_id.get()) {
                        store.stop_run(&id);
                    }
                })
            },
        ))
}

/// Whether each of `moments` shows its time: not when the one before it
/// showed the same minute.
/// `shown_at`: a time already shown above them (an exchange's divider).
pub(super) fn with_times(moments: &[Moment], shown_at: Option<u64>) -> Vec<(usize, Moment, bool)> {
    let mut last = shown_at.map(ui::time::clock).unwrap_or_default();
    moments
        .iter()
        .cloned()
        .enumerate()
        .map(|(n, moment)| {
            let at = ui::time::clock(moment.at_ms);
            let show = at != last;
            last = at;
            (n, moment, show)
        })
        .collect()
}

/// A party of a row: its agent's mark, alone when that tells it apart in
/// the exchange, beside its name when another member has the same agent
/// ("Ⓐ Claude Code 2"); just its name with no mark ("You", "everyone", an
/// agent with only the generic mark). Names are in the row's label.
fn party(store: Store, name: &str, agent: Option<&PartyAgent>) -> View {
    let mark = agent.and_then(|agent| store.agent_mark_of(&agent.id));
    let named = view().child(ui::caption(name.to_string()).number_of_lines(1));
    match (mark, agent) {
        (Some(glyph), Some(agent)) => {
            let mark = ui::icon(glyph)
                .text_color(colors::MUTED)
                .accessibility_elements_hidden(true);
            if agent.shared {
                view()
                    .flex_row()
                    .items_center()
                    .gap_1()
                    .child(mark)
                    .child(named)
            } else {
                mark
            }
        }
        _ => named,
    }
}

/// How a member's work stands, in a word or two and its mark.
fn work_state(state: LaneState, outcome: &str, runs: usize) -> (Glyph, AdaptiveColor, String) {
    let state = WorkState::from(state);
    let (glyph, color) = state.mark();
    let again = if runs > 1 {
        format!(" · {runs} runs")
    } else {
        String::new()
    };
    let words = match state {
        // What it delivered, not only that it ended.
        WorkState::Finished if !outcome.is_empty() => format!("{outcome}{again}"),
        WorkState::Finished | WorkState::Failed | WorkState::Working => {
            format!("{}{again}", state.word())
        }
        other => other.word().to_string(),
    };
    (glyph, color, words)
}

/// One moment of a team's timeline, on one line: a member's work (who gave
/// whom what, how it stands now), or a post (who to whom and its first
/// line; it opens to what it says). `show_time`: its time, unless the row
/// before showed the same minute. `stacked`: a narrow pane, two lines.
pub(super) fn moment_row(
    store: Store,
    moment: Memo<Moment>,
    show_time: bool,
    stacked: bool,
) -> View {
    view().w_full().child(dynamic(move || {
        let moment = moment.get();
        Some(untracked(move || {
            // A narrow pane keeps the time short.
            let at = match (show_time, stacked) {
                (false, _) => String::new(),
                (true, true) => ui::time::short_clock(moment.at_ms),
                (true, false) => ui::time::clock(moment.at_ms),
            };
            match moment.kind {
                MomentKind::Posted {
                    from,
                    from_agent,
                    to,
                    to_agent,
                    post,
                } => posted(store, (from, from_agent), (to, to_agent), post, at, stacked)
                    .into_element(),
                MomentKind::Work {
                    name,
                    agent,
                    by,
                    by_agent,
                    by_lead,
                    task,
                    state,
                    outcome,
                    runs,
                    run,
                    ..
                } => {
                    let (glyph, color, standing) = work_state(state, &outcome, runs);
                    let label = if by.is_empty() {
                        format!("{name}: {task}, {standing}")
                    } else {
                        format!("{by} gave {name}: {task}, {standing}")
                    };
                    let mut row = view().flex_row().items_center().gap_1().pl_1();
                    // Who gave it, unless the lead (as most is).
                    if !by.is_empty() && !by_lead {
                        row = row.child(party(store, &by, by_agent.as_ref())).child(
                            // A plain arrow between parties (a terminal draws it too).
                            ui::meta("→"),
                        );
                    }
                    let time = ui::meta(at)
                        .min_w(px(if stacked { 34.0 } else { 52.0 }))
                        .text_right()
                        .number_of_lines(1);
                    let standing_view = view()
                        .flex_row()
                        .items_center()
                        .gap_1()
                        .min_w(px(0.0))
                        .child(ui::icon(glyph).text_color(color))
                        .child(
                            ui::meta(standing)
                                .flex_shrink(1.0)
                                .min_w(px(0.0))
                                .number_of_lines(1)
                                .text_color(color),
                        );
                    let row = row.child(party(store, &name, agent.as_ref())).child(
                        text(task)
                            .flex_1()
                            .min_w(px(0.0))
                            .number_of_lines(1)
                            .text_size(px(ui::fit::small()))
                            .text_color(colors::TEXT),
                    );
                    // A narrow pane: how it stands on a line of its own, under
                    // its task; else beside it.
                    let row = if stacked {
                        view()
                            .w_full()
                            .child(row.child(time))
                            .child(standing_view.pl(px(28.0)))
                    } else {
                        row.child(standing_view.max_w(px(260.0))).child(time)
                    };
                    // Its run opens on a press.
                    button()
                        .w_full()
                        .accessibility_label(format!("{label}, show its steps"))
                        .on_press(move || store.open_run(&run))
                        .child(row)
                        .into_element()
                }
            }
        }))
    }))
}

/// One post as a row: who to whom (marks), its first line and when;
/// pressing it opens what it says (an agent's words: Markdown, HTML off).
pub(super) fn posted(
    store: Store,
    from: (String, Option<PartyAgent>),
    to: (String, Option<PartyAgent>),
    post: BoardPost,
    at: String,
    stacked: bool,
) -> View {
    let open = signal(false);
    let line = teams::post_line(&post);
    let label = format!("{} to {}: {line}", from.0, to.0);
    let body = SharedString::from(post.body.clone());
    view()
        .w_full()
        .gap_1()
        .child(
            button()
                .w_full()
                .accessibility_label(move || {
                    Some(SharedString::from(format!(
                        "{label}, {}",
                        if open.get() {
                            "hide what it says"
                        } else {
                            "show what it says"
                        }
                    )))
                })
                .on_press(move || open.update(|o| *o = !*o))
                .child(
                    view()
                        .flex_row()
                        .items_center()
                        .gap_1()
                        .pl_1()
                        .child(party(store, &from.0, from.1.as_ref()))
                        .child(
                            // A plain arrow between parties (a terminal draws it too).
                            ui::meta("→"),
                        )
                        .child(party(store, &to.0, to.1.as_ref()))
                        .child(
                            text(line)
                                .flex_1()
                                .min_w(px(0.0))
                                .number_of_lines(if stacked { 2 } else { 1 })
                                .text_size(px(ui::fit::small()))
                                .text_color(colors::TEXT),
                        )
                        .child(
                            ui::meta(at)
                                .min_w(px(if stacked { 34.0 } else { 52.0 }))
                                .text_right()
                                .number_of_lines(1),
                        ),
                ),
        )
        .child(ui::unfold(open, move || {
            let body = body.clone();
            ui::inset()
                .ml(px(20.0))
                .child(super::conversation::compact_markdown(
                    move || body.clone(),
                    || false,
                ))
        }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn narrow_lane_leads_with_what_needs_attention() {
        let mut lane = Lane {
            peer: "reviewer".into(),
            depth: 1,
            name: "Reviewer".into(),
            agent: "test".into(),
            task: "Check the synthetic parser".into(),
            state: LaneState::Working,
            run: None,
            waiting_for: None,
            read_only: true,
            isolated: false,
            tokens: Some(50000),
            failing: Some(aidaemon_client_protocol::SeenCheck {
                program: "cargo".into(),
                subcommand: Some("test".into()),
                passed: Some(false),
                failures: 3,
            }),
        };
        assert!(lane_status(&lane).starts_with("cargo test failed 3 times"));
        lane.state = LaneState::Waiting;
        lane.failing = None;
        lane.waiting_for = Some("the lead".into());
        assert_eq!(lane_status(&lane), "Waiting for the lead · read only");
    }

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

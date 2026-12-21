//! A conversation: its transcript (Markdown replies, streamed as they
//! arrive), the approvals it waits on, and the composer. A new
//! conversation is the same page with no session yet.

use aidaemon_client_core::state::Line;
use aidaemon_client_protocol::{
    AttachmentRef, MidRun, RunPhase, RunSummary, ServedBy, ToolCallInfo,
};
use nsh_base::{
    MarkdownOptions, TextViewLinkPressEvent, TextViewLinks, TextViewPart, TextViewParts, button,
    input, text_view,
};
use nsh_core::platform::Idiom;
use nsh_core::prelude::*;

use super::approvals;
use crate::store::{ActivityMode, DraftFileState, DraftKey, Felt, Store};
use crate::ui::{self, Glyph, Size, Variant, colors, radius, size, working};

/// A row of the transcript.
#[derive(Debug, Clone, PartialEq)]
enum Row {
    /// A day break: "Today", "Yesterday", "Mar 3".
    Day(String),
    /// The owner's message: its text, when, its files, and the agent's
    /// thread it was sent to (where Send again sends it).
    User(String, u64, Vec<AttachmentRef>, Option<String>),
    /// A message sent that the daemon has not shown back yet: shown at
    /// once, marked as sending, then as sent once the daemon has it (it
    /// may wait there for its turn).
    Sending(String, Vec<AttachmentRef>, bool),
    /// A reply: its text, time and files, whether it only says the work
    /// went on in the background, whether its time and Copy show (the
    /// last reply before the owner speaks again), and the provider and
    /// model that wrote it.
    Assistant(
        String,
        u64,
        Vec<AttachmentRef>,
        bool,
        bool,
        Option<ServedBy>,
    ),
    Note(String),
    /// A message another conversation's lead sent: its words and whose.
    FromConversation(String, u64, aidaemon_client_protocol::ConversationFrom),
    /// A message this conversation's lead sent another: its words and where.
    ToConversation(String, u64, aidaemon_client_protocol::ConversationFrom),
    /// Another agent leads the conversation from here.
    LeadChange(aidaemon_client_protocol::LeadChange),
    /// The reply being written and what the agent is doing.
    Live,
    Approval(String),
    /// The tools a reply's turn used, how many seconds it took, and what
    /// each was given and gave back as far as known.
    Activity(Vec<String>, u64, Vec<ToolCallInfo>),
    /// The last turn failed or was stopped: send its message again.
    Retry,
    /// Work handed to the background runs; its report comes here.
    Background,
    /// The runs one request started (`RunSummary.group`, or a run alone:
    /// its id), under the reply that started them; `headed`: with their
    /// own heading (the running turn's line heads them while it runs).
    Runs {
        key: String,
        headed: bool,
    },
}

impl Row {
    fn key(&self, index: usize) -> String {
        match self {
            Self::Live => "live".into(),
            Self::Retry => "retry".into(),
            Self::Background => "background".into(),
            Self::Approval(id) => format!("approval-{id}"),
            // Not by whether it is headed: a request's rows stay one row
            // (and keep the owner's unfolding) when its turn ends.
            Self::Runs { key, .. } => format!("runs-{key}"),
            Self::Day(label) => format!("day-{label}-{index}"),
            _ => format!("line-{index}"),
        }
    }
}

fn rows(store: Store, session: &str) -> Vec<Row> {
    let now = crate::store::now_ms();
    let mode = store.activity_mode();
    let mut rows: Vec<Row> = Vec::new();
    let mut last_day = None;
    for line in store.lines(session) {
        let at = match &line {
            Line::User { at_ms, .. } | Line::Assistant { at_ms, .. } => *at_ms,
            Line::FromConversation { at_ms, .. } | Line::ToConversation { at_ms, .. } => *at_ms,
            Line::Note { .. } | Line::Activity { .. } | Line::LeadChange { .. } => 0,
        };
        if at > 0 {
            let day = ui::time::day(at);
            if last_day != Some(day) {
                last_day = Some(day);
                rows.push(Row::Day(ui::time::day_label(at, now)));
            }
        }
        let outcome = match &line {
            Line::Assistant {
                outcome,
                handed_off: false,
                ..
            } => *outcome,
            _ => None,
        };
        rows.push(match line {
            Line::User {
                text,
                at_ms,
                attachments,
                thread,
                ..
            } => Row::User(text, at_ms, attachments, thread),
            // A turn its agents answered ships no reply: nothing to show.
            Line::Assistant {
                text, attachments, ..
            } if text.trim().is_empty() && attachments.is_empty() => continue,
            Line::Assistant {
                text,
                at_ms,
                attachments,
                handed_off,
                served_by,
                ..
            } => Row::Assistant(text, at_ms, attachments, handed_off, false, served_by),
            Line::Note { text, .. } => Row::Note(text),
            Line::FromConversation { text, at_ms, from } => {
                Row::FromConversation(text, at_ms, from)
            }
            Line::ToConversation { text, at_ms, to } => Row::ToConversation(text, at_ms, to),
            Line::LeadChange { change, .. } => Row::LeadChange(change),
            Line::Activity { .. } if mode == ActivityMode::Hidden => continue,
            Line::Activity { tools, secs, calls } => Row::Activity(tools, secs, calls),
        });
        use aidaemon_client_protocol::WorkOutcome;
        match outcome {
            Some(WorkOutcome::Partial) => rows.push(Row::Note(
                "Partial · Review what remains before continuing".into(),
            )),
            Some(WorkOutcome::Failed) => {
                rows.push(Row::Note("Task failed · Review the reply and steps".into()))
            }
            _ => {}
        }
    }
    // A run of replies shows its time and Copy once, under the last; a
    // launch line never does (its report is the reply that matters).
    let mut last_of_run = true;
    for row in rows.iter_mut().rev() {
        match row {
            Row::User(..) => last_of_run = true,
            Row::Assistant(_, _, _, handed_off, footer, _) if !*handed_off => {
                *footer = last_of_run;
                last_of_run = false;
            }
            _ => {}
        }
    }
    // Each request's runs sit under the reply that started them, and stay
    // there once they end: which agents ran and how each ended. A request
    // still being answered has its runs under its live line.
    let runs = store.runs_for(session);
    let tail = place_runs(&mut rows, &runs);
    let mut rows = without_launch_lines(rows);
    let live = store.is_live(session);
    let tail = tail.into_iter().map(|key| Row::Runs { key, headed: !live });
    if live {
        rows.push(Row::Live);
        rows.extend(tail);
    } else if store.in_background(session)
        && !matches!(rows.last(), Some(Row::Assistant(_, _, _, true, ..)))
    {
        // A launch line already says it; the work's own rows show it
        // running, with Stop.
        rows.extend(tail);
        rows.push(Row::Background);
    } else {
        rows.extend(tail);
        if store.can_retry(session) {
            rows.push(Row::Retry);
        }
    }
    rows.extend(
        store
            .approvals_for(session)
            .into_iter()
            .map(|a| Row::Approval(a.id)),
    );
    // In a direct coding-agent conversation the center column IS the thread
    // with the coding agent(s), so owner-addressed follow-ups stay inline
    // instead of being folded into a side drawer.
    let is_direct = matches!(
        store.model_of(Some(session)).0,
        aidaemon_client_protocol::ModelChoice::Agent { .. }
    );
    let mut rows = if is_direct {
        rows
    } else {
        threaded(rows, &runs)
    };
    // What was just sent, at the end until the daemon shows it back; one
    // addressed to an agent's thread shows there when threads fold away.
    rows.extend(
        store
            .sending(session)
            .into_iter()
            .filter(|sent| is_direct || sent.thread.is_none())
            .map(|sent| Row::Sending(sent.text, sent.attachments, sent.accepted)),
    );
    rows
}

/// `rows` without each launch line ("Started in the background: …") that
/// sits over its own runs' rows: the rows say it, live.
fn without_launch_lines(rows: Vec<Row>) -> Vec<Row> {
    let mut kept = Vec::with_capacity(rows.len());
    let mut iter = rows.into_iter().peekable();
    while let Some(row) = iter.next() {
        let launch_over_runs = matches!(row, Row::Assistant(_, _, _, true, ..))
            && matches!(iter.peek(), Some(Row::Runs { .. }));
        if !launch_over_runs {
            kept.push(row);
        }
    }
    kept
}

/// The conversation is the owner's with aidaemon: each exchange the owner
/// had with an agent directly (a request whose one run was the owner's
/// follow-up, `RunSummary::asked`) lives in that agent's thread, not here.
/// Its message, its turn's activity line and its run's row go; the
/// thread's first run counts its replies.
fn threaded(rows: Vec<Row>, runs: &[RunSummary]) -> Vec<Row> {
    let mut dropped = vec![false; rows.len()];
    for at in 0..rows.len() {
        let Row::Runs { key, .. } = &rows[at] else {
            continue;
        };
        let group: Vec<&RunSummary> = runs.iter().filter(|run| run_key(run) == *key).collect();
        let [run] = group.as_slice() else {
            continue;
        };
        if !run.asked.as_ref().is_some_and(|asked| asked.by_owner) {
            continue;
        }
        dropped[at] = true;
        let Some(user) = rows[..at]
            .iter()
            .rposition(|row| matches!(row, Row::User(..)))
        else {
            continue;
        };
        dropped[user] = true;
        for between in user + 1..at {
            if matches!(rows[between], Row::Activity(..)) {
                dropped[between] = true;
            }
        }
    }
    rows.into_iter()
        .zip(dropped)
        .filter_map(|(row, dropped)| (!dropped).then_some(row))
        .collect()
}

/// The replies in run `root`'s thread (the runs that go on from it), and
/// its newest run: how many, whether its agent works on one (`Working`) or
/// only has one lined up (`Queued`), when it last moved.
fn replies_of(
    runs: &[RunSummary],
    root: &str,
) -> Option<(usize, Option<ui::WorkState>, u64, String)> {
    let replies: Vec<&RunSummary> = runs
        .iter()
        .filter(|run| run.id != root && run.thread.as_deref() == Some(root))
        .collect();
    let newest = replies.iter().max_by_key(|run| run.started_at_ms)?;
    let thread = || {
        runs.iter()
            .filter(|run| run.id == root || run.thread.as_deref() == Some(root))
    };
    let state = if aidaemon_client_core::participants::lined_up(thread()) {
        Some(ui::WorkState::Queued)
    } else if thread().any(|run| run.phase.is_running()) {
        Some(ui::WorkState::Working)
    } else {
        None
    };
    Some((
        replies.len(),
        state,
        newest.ended_at_ms.unwrap_or(newest.started_at_ms),
        newest.id.clone(),
    ))
}

/// Under a running agent's row: what it last told the owner as it works
/// (its progress line, or its answer to a note sent mid-run), when its row
/// does not already say it. One line, in the agent's own words.
fn said_line(store: Store, row: ReadSignal<WorkRow>, grouped: bool) -> View {
    let said = computed(move || {
        let now = {
            store.tick();
            crate::store::now_ms()
        };
        match row.get() {
            // Between steps (and not quiet) its row already reads its words.
            WorkRow::Run { run, .. }
                if run.phase.is_running()
                    && !run.queued
                    && !(run.between_steps && !run.status_line(now).quiet) =>
            {
                run.said
                    .as_deref()
                    .and_then(|said| said.lines().map(str::trim).find(|line| !line.is_empty()))
                    .map(str::to_owned)
            }
            _ => None,
        }
    });
    view().child(dynamic(move || {
        let said = said.get()?;
        Some(untracked(move || {
            text(said)
                .number_of_lines(2)
                .pl(px(if grouped { 36.0 } else { 28.0 }))
                .text_size(px(ui::fit::small()))
                .text_color(colors::FAINT)
        }))
    }))
}

/// Under a thread's first run: how many replies it has and when the last
/// came, or that its agent works on one; opening the thread at its newest.
fn replies(store: Store, root: String) -> View {
    let info = computed(move || replies_of(&store.all_runs(), &root));
    view().child(dynamic(move || {
        let (count, working, at, newest) = info.get()?;
        Some(untracked(move || {
            let noun = if count == 1 {
                "follow-up"
            } else {
                "follow-ups"
            };
            let words = match working {
                Some(state) => format!("{count} {noun} · {}", state.word().to_lowercase()),
                None => format!("{count} {noun} · last {}", ui::time::clock(at)),
            };
            button()
                .self_start()
                .accessibility_label(format!("{count} {noun}, open the thread"))
                .on_press(move || store.open_run(&newest))
                .child(
                    view()
                        .flex_row()
                        .items_center()
                        .gap_1()
                        .pl(px(12.0))
                        .child(ui::icon(Glyph::Chat).text_color(colors::ACCENT))
                        .child(
                            text(words)
                                .text_size(px(ui::fit::meta()))
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(colors::ACCENT),
                        )
                        .child(
                            ui::icon(Glyph::Chevron)
                                .text_color(colors::FAINT)
                                .accessibility_elements_hidden(true),
                        ),
                )
        }))
    }))
}

/// A run's group: its team's exchange (the lead and the agents it
/// delegated to meanwhile), the request that started it, or the run alone.
pub(super) fn run_key(run: &RunSummary) -> String {
    aidaemon_client_core::teams::exchange_key(run)
        .or_else(|| run.group.clone())
        .unwrap_or_else(|| run.id.clone())
}

/// Places each request's runs under the first reply written at or after
/// the first of them started (the reply that started them); returns, in
/// order, the groups no reply follows yet (their request is still being
/// answered, or its reply has not come).
fn place_runs(rows: &mut Vec<Row>, runs: &[RunSummary]) -> Vec<String> {
    // Each group: its key, when its first run started, and when its last
    // ended (`None` while one works).
    let mut groups: Vec<(String, u64, Option<u64>)> = Vec::new();
    for run in runs {
        let key = run_key(run);
        let ended = if run.phase.is_running() {
            None
        } else {
            Some(run.ended_at_ms.unwrap_or(run.started_at_ms))
        };
        match groups.iter_mut().find(|(k, _, _)| *k == key) {
            Some((_, at, end)) => {
                *at = (*at).min(run.started_at_ms);
                *end = match (*end, ended) {
                    (Some(a), Some(b)) => Some(a.max(b)),
                    _ => None,
                };
            }
            None => groups.push((key, run.started_at_ms, ended)),
        }
    }
    groups.sort_by_key(|(_, at, _)| *at);
    let mut tail = Vec::new();
    // From the last group back, so each insert leaves earlier places as
    // they were.
    // A request its agents answered has no reply of its own: its runs sit
    // before the owner's next message instead.
    for (key, at, end) in groups.into_iter().rev() {
        let place = rows.iter().position(|row| match row {
            Row::Assistant(_, reply_at, ..) => *reply_at >= at,
            Row::User(_, asked_at, ..) => *asked_at > at,
            _ => false,
        });
        match place {
            Some(index) if matches!(rows[index], Row::User(..)) => {
                // Before the groups already placed there: they started
                // later (placed from the last back).
                let mut index = index;
                while index > 0 && matches!(rows[index - 1], Row::Runs { .. }) {
                    index -= 1;
                }
                rows.insert(index, Row::Runs { key, headed: true })
            }
            Some(index) => {
                // Messages between conversations its runs sent or got while
                // they worked come before their row (it ends with their
                // answer); its launch line moves with it, so it still gives
                // way to the row.
                let mut at_row = index + 1;
                let mut moved = false;
                while rows.get(at_row).is_some_and(|row| match row {
                    Row::FromConversation(_, said, _) | Row::ToConversation(_, said, _) => {
                        *said >= at && end.is_none_or(|end| *said <= end)
                    }
                    _ => false,
                }) {
                    at_row += 1;
                    moved = true;
                }
                if moved && matches!(rows[index], Row::Assistant(_, _, _, true, ..)) {
                    let launch = rows.remove(index);
                    at_row -= 1;
                    rows.insert(at_row, launch);
                    at_row += 1;
                }
                rows.insert(at_row, Row::Runs { key, headed: true })
            }
            None => tail.insert(0, key),
        }
    }
    tail
}

/// The page for `session` (`None`: a new conversation).
pub fn page(store: Store, session: Option<String>) -> View {
    // Connecting a model takes the page's place until it is done or left.
    let shown = session.clone();
    let body = when(
        move || store.connect_open(),
        move || crate::features::connect_model::step_page(store),
    )
    .otherwise(move || match &shown {
        Some(id) => transcript(store, id.clone()).into_element(),
        None => welcome(store).into_element(),
    });
    view()
        .test_id("conversation")
        .flex_1()
        .min_w(px(0.0))
        .child(header(store, session.clone()))
        .child(view().flex_1().min_h(px(0.0)).child(body))
        .child(offers(store, session.clone()))
        .child(notices(store))
        .child(running_work(store, session.clone()))
        .child(match session.clone() {
            // A group hears what is sent from here: the owner says so first.
            Some(id) if untracked(|| store.is_group(&id)) => {
                let gate = id.clone();
                when(move || store.may_post(&gate), {
                    let session = session.clone();
                    move || composer(store, session.clone())
                })
                .otherwise(move || group_gate(store, id.clone()))
                .into_element()
            }
            // Terminal on the new screen starts with its own button.
            None => when(
                move || !store.new_is_terminal(),
                move || composer(store, None),
            )
            .into_element(),
            _ => composer(store, session).into_element(),
        })
}

/// An older daemon's background work, over the composer: its task list.
/// A daemon with run records (protocol 1.46) has its runs in the
/// transcript, under the reply that started them.
fn running_work(store: Store, session: Option<String>) -> View {
    let Some(session) = session else {
        return view();
    };
    let has_runs = {
        let session = session.clone();
        computed(move || !store.runs_for(&session).is_empty())
    };
    view().child(when(
        move || !has_runs.get(),
        move || task_rows(store, session.clone()),
    ))
}

/// One request's runs in the transcript: several under a line that says
/// how they are doing ("3 agents working together · 1 done") and, once
/// every one ended, how they ended, folded when all of them finished; a
/// run alone is its row. Each row says what its run is doing or how it
/// ended, with Stop while it runs, and opens its steps.
pub(super) fn run_group(store: Store, session: String, key: String, headed: Memo<bool>) -> View {
    let runs = computed(move || {
        store
            .runs_for(&session)
            .into_iter()
            .filter(|run| run_key(run) == key)
            .collect::<Vec<_>>()
    });
    let several = computed(move || runs.with(Vec::len) > 1);
    // Folded once every one finished; open while any runs, or when one
    // did not finish. The owner's own unfolding stands until that changes.
    let settled =
        computed(move || runs.with(|runs| runs.iter().all(|run| run.phase == RunPhase::Succeeded)));
    let open = signal(!untracked(|| settled.get()));
    effect(move || {
        let settled = settled.get();
        untracked(|| open.set(!settled));
    });
    view().w_full().gap_1().child(dynamic(move || {
        let several = several.get();
        // The running turn's line heads its agents while it runs.
        let heading =
            several && (headed.get() || runs.with(|r| r.iter().all(|r| !r.phase.is_running())));
        Some(untracked(move || {
            if !heading {
                return run_rows(store, runs).into_element();
            }
            // Stop all: the background runs still going, one press.
            let running = computed(move || {
                runs.with(|runs| {
                    runs.iter()
                        .filter(|run| run.phase.is_running() && run.background)
                        .map(|run| run.id.clone())
                        .collect::<Vec<_>>()
                })
            });
            view()
                .gap_1()
                .child(
                    view()
                        .flex_row()
                        .items_center()
                        .gap_2()
                        .child(view().flex_1().min_w(px(0.0)).child(ui::quiet_disclosure(
                            move || {
                                store.tick();
                                SharedString::from(runs.with(|runs| group_summary(runs)))
                            },
                            open,
                        )))
                        .child(when(
                            move || running.with(|ids| ids.len() > 1),
                            move || {
                                ui::btn("Stop all", Variant::Outline, Size::Sm, move || {
                                    for id in untracked(|| running.get()) {
                                        store.stop_run(&id);
                                    }
                                })
                            },
                        )),
                )
                .child(ui::unfold(open, move || run_rows(store, runs)))
                .into_element()
        }))
    }))
}

/// A group's line: how many are working and done while any runs; once
/// all ended, how they ended, what they changed and how long it took
/// ("3 agents finished · changed 3 files · 1m 12s").
fn group_summary(runs: &[RunSummary]) -> String {
    let total = runs.len();
    let ended = runs.iter().filter(|r| !r.phase.is_running()).count();
    if ended < total {
        let queued = runs
            .iter()
            .filter(|r| r.phase.is_running() && r.queued)
            .count();
        return group_line(total, ended, queued);
    }
    let count = |phase: RunPhase, by_owner: bool| {
        runs.iter()
            .filter(|r| r.phase == phase && r.stopped_by_owner == by_owner)
            .count()
    };
    let finished = count(RunPhase::Succeeded, false);
    let mut line = if finished == total {
        format!("{total} agents finished")
    } else {
        let mut how = Vec::new();
        for (n, words) in [
            (finished, "finished"),
            (count(RunPhase::Failed, false), "failed"),
            (count(RunPhase::Stopped, true), "stopped by you"),
            (count(RunPhase::Stopped, false), "stopped"),
        ] {
            if n > 0 {
                how.push(format!("{n} {words}"));
            }
        }
        format!("{total} agents · {}", how.join(", "))
    };
    let mut files: Vec<&str> = runs
        .iter()
        .flat_map(|r| r.edited.iter().map(String::as_str))
        .collect();
    files.sort_unstable();
    files.dedup();
    match files.as_slice() {
        [] => {}
        [one] => line.push_str(&format!(" · changed {}", super::files::file_name(one))),
        many => line.push_str(&format!(" · changed {} files", many.len())),
    }
    let start = runs.iter().map(|r| r.started_at_ms).min().unwrap_or(0);
    let end = runs
        .iter()
        .filter_map(|r| r.ended_at_ms)
        .max()
        .unwrap_or(start);
    line.push_str(&format!(
        " · {}",
        ui::time::span(end.saturating_sub(start) / 1000)
    ));
    line
}

/// A row of the running work: a group's heading, or one run.
#[derive(Clone, PartialEq)]
enum WorkRow {
    /// Runs one request started together (`RunSummary.group`), when there
    /// are two or more: how many, and how many ended.
    Group {
        key: String,
        total: usize,
        ended: usize,
    },
    /// A run; `grouped`: it sits under its group's heading.
    Run { run: Box<RunSummary>, grouped: bool },
}

impl WorkRow {
    fn key(&self) -> String {
        match self {
            Self::Group { key, .. } => format!("group:{key}"),
            // A run that replied is drawn as its agent's message: a new
            // row when the reply lands.
            Self::Run { run, .. } => format!("{}:{}", run.id, run.result.is_some()),
        }
    }
}

/// The runs in order, each group of two or more under its heading.
fn work_rows(runs: &[RunSummary]) -> Vec<WorkRow> {
    let mut rows = Vec::new();
    let mut headed = std::collections::HashSet::new();
    for run in runs {
        if let Some(group) = run.group.as_deref()
            && headed.insert(group.to_string())
        {
            let members: Vec<_> = runs
                .iter()
                .filter(|other| other.group.as_deref() == Some(group))
                .collect();
            if members.len() > 1 {
                rows.push(WorkRow::Group {
                    key: group.to_string(),
                    total: members.len(),
                    ended: members.iter().filter(|m| !m.phase.is_running()).count(),
                });
                rows.extend(members.into_iter().map(|run| WorkRow::Run {
                    run: Box::new(run.clone()),
                    grouped: true,
                }));
                continue;
            }
        }
        if !rows
            .iter()
            .any(|row| matches!(row, WorkRow::Run { run: r, .. } if r.id == run.id))
        {
            rows.push(WorkRow::Run {
                run: Box::new(run.clone()),
                grouped: false,
            });
        }
    }
    rows
}

/// The running turn's line while agents it started run: "Working with
/// Codex", "Working with 3 agents · 1 done"; "Codex waits to start" while
/// none of those still running started.
fn working_with(work: &crate::store::AgentWork) -> String {
    if work.lined_up() {
        return match (work.total, work.done) {
            (1, _) => format!(
                "{} waits to start",
                work.kinds
                    .first()
                    .map(|(name, _, _)| name.as_str())
                    .unwrap_or("An agent")
            ),
            (total, 0) => format!("{total} agents waiting to start"),
            (total, done) => format!(
                "{total} agents · {done} done · {} waiting to start",
                work.queued
            ),
        };
    }
    match (work.total, work.done) {
        (1, _) => format!(
            "Working with {}",
            work.kinds
                .first()
                .map(|(name, _, _)| name.as_str())
                .unwrap_or("an agent")
        ),
        (total, 0) => format!("Working with {total} agents"),
        (total, done) => format!("Working with {total} agents · {done} done"),
    }
}

/// A group's heading: "2 agents working together · 1 done"; while none of
/// those still running started (`queued` of them lined up), "2 agents
/// waiting to start".
fn group_line(total: usize, ended: usize, queued: usize) -> String {
    if queued > 0 && queued == total - ended {
        return if ended == 0 {
            format!("{total} agents waiting to start")
        } else {
            format!("{total} agents · {ended} done · {queued} waiting to start")
        };
    }
    if ended == total {
        format!("{total} agents · all done")
    } else if ended == 0 {
        format!("{total} agents working together")
    } else {
        format!("{total} agents working together · {ended} done")
    }
}

/// A run's line: the agent (or its name), then what it is doing or how it
/// ended. Every word comes from the run's record.
fn run_line(r: &RunSummary, now_ms: u64) -> String {
    let state = match r.phase {
        // Its status, the same words every surface uses: its open step and
        // for how long, what it waits for, what it said while it thinks,
        // or how long it has been quiet.
        RunPhase::Running => r.status_line(now_ms).words,
        RunPhase::Succeeded => match r.edited.len() {
            0 => "Finished".into(),
            1 => format!(
                "Finished · changed {}",
                super::files::file_name(&r.edited[0])
            ),
            n => format!("Finished · changed {n} files"),
        },
        RunPhase::Failed => match &r.reason {
            Some(why) => format!("Failed: {why}"),
            None => "Failed".into(),
        },
        RunPhase::Stopped if r.stopped_by_owner => "Stopped by you".into(),
        RunPhase::Stopped => match &r.reason {
            Some(why) => format!("Stopped: {why}"),
            None => "Stopped".into(),
        },
        RunPhase::Unknown => String::new(),
    };
    // A coding agent's run names the agent, then what it is doing (its
    // task's title until its first step).
    let name = r.agent.clone().unwrap_or_else(|| r.label.clone());
    let state = if state.is_empty() && r.agent.is_some() {
        r.label.clone()
    } else {
        state
    };
    if state.is_empty() {
        name
    } else {
        format!("{name} · {state}")
    }
}

/// A request's runs, a row each (under its group's line when there are
/// several): its state, name and step, its time, and Stop while it runs.
/// A run's row opens its view: what it did, step by step.
pub(super) fn run_rows(store: Store, runs: Memo<Vec<RunSummary>>) -> View {
    let rows = computed(move || {
        runs.with(|runs| {
            work_rows(runs)
                .into_iter()
                .filter(|row| matches!(row, WorkRow::Run { .. }))
                .collect::<Vec<_>>()
        })
    });
    view()
        .w_full()
        .gap_1()
        .child(each(rows, WorkRow::key, move |row, _| {
            match row.get_untracked() {
                // An agent's run alone in its request, once it replied, is
                // its message: who it is and what it said.
                WorkRow::Run { run, grouped }
                    if !grouped && run.agent.is_some() && run.result.is_some() =>
                {
                    view()
                        .gap_1()
                        .child(agent_message(store, run.id.clone(), row))
                        .child(replies(store, run.id))
                }
                WorkRow::Run { run, grouped } => view()
                    .gap_1()
                    .child(run_row(store, run.id.clone(), row, grouped))
                    .child(said_line(store, row, grouped))
                    .child(replies(store, run.id)),
                WorkRow::Group { .. } => view(),
            }
        }))
}

fn run_row(store: Store, id: String, row: ReadSignal<WorkRow>, grouped: bool) -> View {
    let run = computed(move || match row.get() {
        WorkRow::Run { run, .. } => Some(*run),
        WorkRow::Group { .. } => None,
    });
    // A run its turn waits on is stopped by the turn's own Stop (the
    // composer's); only work that outlives its turn has its own.
    let stoppable = computed(move || {
        run.with(|r| {
            r.as_ref()
                .is_some_and(|r| r.phase.is_running() && r.background)
        })
    });
    // Read again each second: its status says for how long.
    let line = computed(move || {
        let now = {
            store.tick();
            crate::store::now_ms()
        };
        run.with(|r| r.as_ref().map(|r| run_line(r, now)).unwrap_or_default())
    });
    // Quiet that long with nothing open is worth a look: its line says so
    // in the warning colour.
    let quiet = computed(move || {
        let now = {
            store.tick();
            crate::store::now_ms()
        };
        run.with(|r| r.as_ref().is_some_and(|r| r.status_line(now).quiet))
    });
    // How it ended by its mark as well as its colour: a check, a warning,
    // or the work mark while it runs.
    // A working run's mark says what it is doing (its step's typed kind);
    // any other state shows the state's own mark.
    let mark = computed(move || {
        run.with(|r| {
            let state = r
                .as_ref()
                .map_or(ui::WorkState::Working, |r| ui::WorkState::of_run(r, false));
            match (state, r) {
                (ui::WorkState::Working, Some(r)) => Err(ui::Activity::of(r.step_kind)),
                (ui::WorkState::Working, None) => Err(ui::Activity::Busy),
                (state, _) => Ok(state.mark()),
            }
        })
    });
    let open = id.clone();
    view()
        .w_full()
        .flex_row()
        .items_center()
        .gap_2()
        // A run of a group sits under its heading.
        .pl(px(if grouped { 12.0 } else { 4.0 }))
        .child(
            button()
                .flex_1()
                .min_w(px(0.0))
                .accessibility_label(move || {
                    Some(SharedString::from(format!(
                        "{}, show its steps",
                        line.get()
                    )))
                })
                .on_press(move || store.open_run(&open))
                .child(
                    view()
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
                            text(move || line.get())
                                .flex_1()
                                .min_w(px(0.0))
                                .number_of_lines(1)
                                .text_size(px(ui::fit::small()))
                                .text_color(move || {
                                    if quiet.get() {
                                        colors::WARNING
                                    } else {
                                        colors::MUTED
                                    }
                                }),
                        ),
                ),
        )
        // How long it has run (a clock tick a second), or took once it
        // ended: a short span, from its start and end times.
        .child(
            text(move || {
                store.tick();
                run.with(|r| {
                    r.as_ref()
                        .map(|r| {
                            let end = r.ended_at_ms.unwrap_or_else(crate::store::now_ms);
                            ui::time::span(end.saturating_sub(r.started_at_ms) / 1000)
                        })
                        .unwrap_or_default()
                })
            })
            .number_of_lines(1)
            .tabular_nums()
            .text_size(px(ui::fit::meta()))
            .text_color(colors::FAINT),
        )
        .child(when(
            move || stoppable.get(),
            move || {
                let id = id.clone();
                ui::btn("Stop", Variant::Outline, Size::Sm, move || {
                    store.stop_run(&id)
                })
            },
        ))
}

/// How much of an agent's reply its card shows.
const CARD_REPLY_CHARS: usize = 600;

/// The start of `text` up to about `max` characters, cut at the last line
/// break before it when there is one, with an ellipsis when cut.
fn excerpt(text: &str, max: usize) -> String {
    let text = text.trim();
    let Some((at, _)) = text.char_indices().nth(max) else {
        return text.to_owned();
    };
    let head = &text[..at];
    let cut = head.rfind('\n').filter(|&line| line > at / 2).unwrap_or(at);
    format!("{}…", head[..cut].trim_end())
}

/// Verbosity budget for direct coding-agent answers rendered inline in the
/// wide center transcript: normal answers read completely in place while
/// multi-page dumps collapse cleanly with an inline expand toggle.
const DIRECT_REPLY_BUDGET: super::run_view::CollapseBudget = super::run_view::CollapseBudget {
    trigger_chars: 1400,
    trigger_lines: 24,
    preview_chars: 650,
    preview_lines: 12,
};

/// A coding agent's reply in the conversation:
/// - In a direct coding-agent conversation (Code mode pinned to an agent),
///   the answer renders directly in the center column at full reading width
///   (collapsible when verbose, with Copy / Read aloud, checks, folded changed
///   files, and a `Steps & details` button that opens the right pane).
/// - In a delegated conversation (AIDaemon spawned a sub-agent), the answer
///   stays a compact card with an excerpt and highlights when open on the right.
fn agent_message(store: Store, id: String, row: ReadSignal<WorkRow>) -> View {
    let run = computed(move || match row.get() {
        WorkRow::Run { run, .. } => Some(*run),
        WorkRow::Group { .. } => None,
    });
    let head = computed(move || {
        let Some(r) = run.get() else {
            return String::new();
        };
        let thread = r.thread.clone().unwrap_or_else(|| r.id.clone());
        let title = store
            .participants()
            .into_iter()
            .find(|p| p.thread == thread)
            .map(|p| p.title())
            .or_else(|| r.agent.clone())
            .unwrap_or_else(|| r.label.clone());
        let state = match r.phase {
            RunPhase::Failed => " · failed",
            RunPhase::Stopped => " · stopped",
            _ => "",
        };
        format!("{title}{state}")
    });
    // What this run was for: the agent's name stays, its task changes.
    let task =
        computed(move || run.with(|r| r.as_ref().map(|r| r.label.clone()).unwrap_or_default()));
    let direct = computed(move || {
        store.selected().is_some_and(|session| {
            matches!(
                store.model_of(Some(&session)).0,
                aidaemon_client_protocol::ModelChoice::Agent { .. }
            )
        })
    });
    // Highlight the run currently open in the right pane: exact run for
    // direct inline answers (every center exchange has its own row), or any
    // run in the same thread for delegated cards (whose follow-ups live inside
    // the thread drawer).
    let open_id = id.clone();
    let selected = computed(move || {
        let Some(active) = store.open_run_id() else {
            return false;
        };
        if active == open_id {
            return true;
        }
        if direct.get() {
            return false;
        }
        let my_thread = run.with(|r| {
            r.as_ref()
                .map(|r| r.thread.clone().unwrap_or_else(|| r.id.clone()))
        });
        let Some(my_thread) = my_thread else {
            return false;
        };
        store.all_runs().iter().any(|other| {
            other.id == active && other.thread.as_deref().unwrap_or(other.id.as_str()) == my_thread
        })
    });
    view().w_full().child(dynamic(move || {
        let is_direct = direct.get();
        let id = id.clone();
        Some(untracked(move || {
            if is_direct {
                direct_agent_answer(store, id, run, head, selected)
            } else {
                delegated_agent_card(store, id, run, head, task, selected)
            }
        }))
    }))
}

/// First-class inline answer for a conversation pinned directly to a coding
/// agent: readable full-width Markdown in the center column so the right pane
/// stays free for Changes, Files, Steps and Terminal.
fn direct_agent_answer(
    store: Store,
    id: String,
    run: Memo<Option<RunSummary>>,
    head: Memo<String>,
    selected: Memo<bool>,
) -> View {
    view().w_full().gap_2().child(dynamic(move || {
        let r = run.get()?;
        let result = r.result.clone()?;
        let id = id.clone();
        Some(untracked(move || {
            let reply_text = result.text.trim().to_string();
            let preview = (!reply_text.is_empty())
                .then(|| super::run_view::markdown_preview(&reply_text, DIRECT_REPLY_BUDGET))
                .flatten();
            let is_verbose = preview.is_some();
            let expanded = signal(!is_verbose);
            let span = r
                .ended_at_ms
                .map(|end| ui::time::span(end.saturating_sub(r.started_at_ms) / 1000))
                .unwrap_or_default();

            let mut header_row = view()
                .flex_row()
                .items_center()
                .gap_2()
                // Its reply is done: the agent's own mark, not the working
                // pulse (typed: the mark its run records).
                .child(ui::icon(ui::agent_glyph(r.agent_mark.as_deref())).text_color(colors::MUTED))
                .child(
                    text(move || head.get())
                        .flex_1()
                        .min_w(px(0.0))
                        .number_of_lines(1)
                        .text_size(px(ui::fit::small()))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(colors::MUTED),
                );
            if !span.is_empty() {
                header_row = header_row.child(ui::meta(span));
            }
            header_row = header_row.child(when(
                move || is_verbose && expanded.get(),
                move || ui::row_action(ui::copy::SHOW_LESS, move || expanded.set(false)),
            ));
            let mut col = view().w_full().gap_2().child(header_row);

            if !reply_text.is_empty() {
                match preview {
                    Some((short, total_lines)) => {
                        let full = reply_text.clone();
                        let expand_label = if total_lines >= 6 {
                            format!("{} ({total_lines} lines)", ui::copy::SHOW_MORE)
                        } else {
                            ui::copy::SHOW_MORE.to_string()
                        };
                        col = col
                            .child(dynamic(move || {
                                let text = if expanded.get() {
                                    full.clone()
                                } else {
                                    short.clone()
                                };
                                Some(untracked(move || {
                                    markdown(move || text.clone().into(), || false)
                                }))
                            }))
                            .child(view().flex_row().items_center().child(dynamic(move || {
                                if expanded.get() {
                                    Some(untracked(move || {
                                        ui::action(ui::copy::SHOW_LESS, move || expanded.set(false))
                                    }))
                                } else {
                                    let label = expand_label.clone();
                                    Some(untracked(move || {
                                        ui::action(label.clone(), move || expanded.set(true))
                                    }))
                                }
                            })));
                    }
                    None => {
                        let shown = reply_text.clone();
                        col = col.child(markdown(move || shown.clone().into(), || false));
                    }
                }
            } else {
                let fallback = r.reason.clone().unwrap_or_else(|| match r.phase {
                    RunPhase::Failed => "It failed.".into(),
                    RunPhase::Stopped => "It was stopped.".into(),
                    _ => "It ended without a reply.".into(),
                });
                col = col.child(
                    text(fallback)
                        .text_size(px(ui::fit::small()))
                        .text_color(colors::MUTED),
                );
            }

            let facts = super::run_view::result_facts(&result);
            if !facts.is_empty() {
                let mut checks = view()
                    .w_full()
                    .rounded(px(ui::radius::CONTROL))
                    .bg(colors::SURFACE)
                    .border_1()
                    .border_color(colors::BORDER)
                    .px_3()
                    .py_2()
                    .gap_1();
                for (glyph, tone, words) in facts {
                    checks = checks.child(
                        view()
                            .flex_row()
                            .items_center()
                            .gap_1p5()
                            .child(ui::icon(glyph).text_color(tone.color()))
                            .child(
                                text(words)
                                    .flex_1()
                                    .min_w(px(0.0))
                                    .number_of_lines(2)
                                    .text_size(px(ui::fit::meta()))
                                    .text_color(colors::MUTED),
                            ),
                    );
                }
                col = col.child(checks);
            }

            // What it wrote (its own edits and the changed files git
            // tracks), else every changed file an older daemon reported.
            let written = if r.wrote.is_empty() {
                r.edited.clone()
            } else {
                r.wrote.clone()
            };
            if !written.is_empty() {
                let coding = store.is_coding(&r.session_id);
                col = col.child(super::run_view::edited_files(store, written, coding));
            }

            // Quiet action bar: Copy, Read aloud, Reply, and Steps & details.
            let open_id = id.clone();
            let reply_session = r.session_id.clone();
            let reply_thread = r.thread.clone().unwrap_or_else(|| r.id.clone());
            let can_reply = store
                .participants()
                .into_iter()
                .find(|p| p.thread == reply_thread)
                .is_some_and(|p| p.can_address());
            let mut actions = view().flex_row().items_center().gap_4().pt_1();
            if !reply_text.is_empty() {
                let copied = reply_text.clone();
                let spoken = reply_text.clone();
                actions = actions
                    .child(ui::icon_btn(Glyph::Copy, "Copy", Size::Sm, move || {
                        drop(set_clipboard_text(copied.clone()));
                        store.say("Copied the reply");
                    }))
                    .child(read_aloud(store, move || spoken.clone()));
            }
            if can_reply {
                let reply_head = head.get_untracked();
                actions = actions.child(
                    ui::row_action("Reply", move || {
                        store.reply_to_agent(&reply_session, &reply_thread);
                    })
                    .accessibility_label(format!("Reply to {reply_head}")),
                );
            }
            let details_btn = button()
                .accessibility_label(move || {
                    Some(SharedString::from(format!(
                        "{}, show what it did",
                        head.get()
                    )))
                })
                .on_press(move || store.open_run(&open_id))
                .child(
                    view()
                        .flex_row()
                        .items_center()
                        .gap_1()
                        .px_2()
                        .py_1()
                        .rounded(px(ui::radius::CONTROL))
                        .bg(move || {
                            if selected.get() {
                                ui::Tone::Accent.tint()
                            } else {
                                colors::TRANSPARENT
                            }
                        })
                        .hover(|s| s.bg(colors::HOVER))
                        .child(
                            text(move || {
                                if selected.get() {
                                    "Details open"
                                } else {
                                    "Steps & details"
                                }
                            })
                            .text_size(px(ui::fit::meta()))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(move || {
                                if selected.get() {
                                    colors::ACCENT
                                } else {
                                    colors::MUTED
                                }
                            }),
                        )
                        .child(ui::icon(Glyph::Chevron).text_color(move || {
                            if selected.get() {
                                colors::ACCENT
                            } else {
                                colors::FAINT
                            }
                        })),
                );
            col.child(actions.child(details_btn))
        }))
    }))
}

/// Compact summary card for a delegated sub-agent run spawned by AIDaemon.
fn delegated_agent_card(
    store: Store,
    id: String,
    run: Memo<Option<RunSummary>>,
    head: Memo<String>,
    task: Memo<String>,
    selected: Memo<bool>,
) -> View {
    let open = id.clone();
    let body = move || {
        let Some(r) = run.get() else {
            return view();
        };
        let Some(result) = r.result.clone() else {
            return view();
        };
        let mut body = view().gap_1();
        if !result.text.is_empty() {
            // The card's excerpt; its view (a press) has the whole reply.
            let reply = excerpt(&result.text, CARD_REPLY_CHARS);
            body = body.child(markdown(move || reply.clone().into(), || false));
        }
        let fact = |glyph: Glyph, tone: ui::Tone, words: String| {
            view()
                .flex_row()
                .items_center()
                .gap_1p5()
                .child(ui::icon(glyph).text_color(tone.color()))
                .child(
                    text(words)
                        .flex_1()
                        .min_w(px(0.0))
                        .number_of_lines(2)
                        .text_size(px(ui::fit::meta()))
                        .text_color(colors::MUTED),
                )
        };
        if let Some(report) = &result.report
            && !report.changed_files.is_empty()
        {
            let names: Vec<&str> = report
                .changed_files
                .iter()
                .map(|p| super::files::file_name(p))
                .collect();
            body = body.child(fact(
                Glyph::File,
                ui::Tone::Neutral,
                format!("Changed {}", names.join(", ")),
            ));
        }
        for (glyph, tone, words) in super::run_view::result_facts(&result) {
            body = body.child(fact(glyph, tone, words));
        }
        // What a press does, said on the card.
        let hint = if r.can_continue {
            "See everything it did and reply"
        } else {
            "See everything it did"
        };
        body.child(
            view()
                .flex_row()
                .items_center()
                .gap_1()
                .pt_1()
                .child(
                    text(hint)
                        .text_size(px(ui::fit::meta()))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(colors::ACCENT),
                )
                .child(ui::icon(Glyph::Chevron).text_color(colors::ACCENT))
                .accessibility_elements_hidden(true),
        )
    };
    // The agent's own mark (typed: the mark its run records).
    let mark = computed(move || {
        run.with(|r| ui::agent_glyph(r.as_ref().and_then(|r| r.agent_mark.as_deref())))
    });
    let reply_info = computed(move || {
        let r = run.get()?;
        let thread = r.thread.clone().unwrap_or_else(|| r.id.clone());
        let addressable = store
            .participants()
            .into_iter()
            .find(|p| p.thread == thread)
            .is_some_and(|p| p.can_address());
        addressable.then_some((r.session_id, thread))
    });
    view().w_full().px_1().child(
        view()
            .w_full()
            .rounded(px(ui::radius::SURFACE))
            .bg(colors::SURFACE)
            .border_1()
            .border_color(move || {
                if selected.get() {
                    colors::ACCENT
                } else {
                    colors::BORDER
                }
            })
            .child(
                button()
                    .w_full()
                    .accessibility_label(move || {
                        Some(SharedString::from(format!(
                            "{}, show what it did",
                            head.get()
                        )))
                    })
                    .on_press(move || store.open_run(&open))
                    .child(
                        view()
                            .w_full()
                            .gap_1()
                            .p_3()
                            .child(
                                view()
                                    .flex_row()
                                    .items_center()
                                    .gap_2()
                                    .child(dynamic(move || {
                                        let glyph = mark.get();
                                        Some(untracked(move || {
                                            ui::icon(glyph).text_color(colors::MUTED)
                                        }))
                                    }))
                                    .child(
                                        text(move || head.get())
                                            .flex_1()
                                            .min_w(px(0.0))
                                            .number_of_lines(1)
                                            .text_size(px(ui::fit::small()))
                                            .font_weight(FontWeight::SEMIBOLD),
                                    )
                                    .child(
                                        text(move || {
                                            run.with(|r| {
                                                r.as_ref()
                                                    .and_then(|r| {
                                                        r.ended_at_ms
                                                            .map(|end| (r.started_at_ms, end))
                                                    })
                                                    .map(|(start, end)| {
                                                        ui::time::span(
                                                            end.saturating_sub(start) / 1000,
                                                        )
                                                    })
                                                    .unwrap_or_default()
                                            })
                                        })
                                        .tabular_nums()
                                        .text_size(px(ui::fit::meta()))
                                        .text_color(colors::FAINT),
                                    ),
                            )
                            .child(ui::meta(move || task.get()).number_of_lines(1))
                            .child(dynamic(move || {
                                let _ = run.get();
                                Some(untracked(body))
                            })),
                    ),
            )
            .child(dynamic(move || {
                let (reply_session, reply_thread) = reply_info.get()?;
                let reply_head = head.get();
                Some(untracked(move || {
                    view()
                        .flex_row()
                        .items_center()
                        .justify_end()
                        .px_2()
                        .pb_2()
                        .child(
                            ui::action("Reply", move || {
                                store.reply_to_agent(&reply_session, &reply_thread);
                            })
                            .accessibility_label(format!("Reply to {reply_head}")),
                        )
                }))
            })),
    )
}

/// An older daemon's background work: its task list.
fn task_rows(store: Store, session: String) -> View {
    // While a turn runs, its own Stop stops everything it started (the
    // daemon lists the turn itself as a task too): one control at a time.
    // This is the work that outlives a turn.
    let tasks = computed(move || {
        if store.is_running(&session) {
            return Vec::new();
        }
        store
            .running()
            .into_iter()
            .filter(|t| t.session_id == session)
            .collect::<Vec<_>>()
    });
    view().items_center().px_4().child(each(
        tasks,
        |t| t.id.clone(),
        move |task, _| {
            let id = task.with_untracked(|t| t.id.clone());
            let started = task.with_untracked(|t| t.started_at_ms);
            view()
                .w_full()
                .max_w(px(size::COLUMN))
                .flex_row()
                .items_center()
                .gap_2()
                .pl_1()
                .child(ui::icon(Glyph::Work).text_color(colors::ACCENT))
                .child(
                    text(move || task.with(|t| t.description.clone()))
                        .flex_1()
                        .min_w(px(0.0))
                        .number_of_lines(1)
                        .text_size(px(ui::fit::small()))
                        .text_color(colors::MUTED),
                )
                // How long it has run: a clock tick a second.
                .child(
                    text(move || {
                        store.tick();
                        ui::time::span(crate::store::now_ms().saturating_sub(started) / 1000)
                    })
                    .tabular_nums()
                    .text_size(px(ui::fit::meta()))
                    .text_color(colors::FAINT),
                )
                .child(ui::action("Cancel", move || store.cancel(&id)))
        },
    ))
}

/// In a group conversation, instead of the composer until the owner
/// chooses: what is sent from here is posted for everyone in it.
fn group_gate(store: Store, session: String) -> View {
    let bot = untracked(|| {
        crate::store::channel_name(&store.channel(&session).unwrap_or_default(), &session)
    });
    view().items_center().px_4().pb_4().pt_2().child(
        ui::surface()
            .w_full()
            .max_w(px(size::COLUMN))
            .p_3()
            .gap_2()
            .child(
                text(format!(
                    "Other people are in this chat. A message sent from here is \
                     posted there by {bot}, for everyone in it to see."
                ))
                .text_size(px(ui::fit::small()))
                .text_color(colors::MUTED),
            )
            .child(
                view()
                    .flex_row()
                    .gap_2()
                    .child(ui::action("Post in this group", move || {
                        store.allow_posting(&session)
                    })),
            ),
    )
}

/// What the daemon offers in this conversation: features the agent asked
/// for (a card that turns one on), and prompts to press under its reply.
fn offers(store: Store, session: Option<String>) -> View {
    let Some(session) = session else {
        return view();
    };
    let for_features = session.clone();
    let for_prompts = session.clone();
    view()
        .items_center()
        .px_4()
        .child(dynamic(move || {
            let requests = store.feature_requests(&for_features);
            let for_features = for_features.clone();
            (!requests.is_empty()).then(|| {
                untracked(move || {
                    let mut list = view().w_full().items_center();
                    for (feature, reason) in requests {
                        let (what, how) = feature_words(feature);
                        let enable = if feature == aidaemon_client_protocol::Feature::Voice {
                            "Set it up"
                        } else {
                            "Turn it on"
                        };
                        list = list.child(
                            ui::banner(
                                format!("Your agent needs {what} {reason}. {how}"),
                                ui::Tone::Info,
                            )
                            .child(ui::btn(enable, Variant::Primary, ui::Size::Sm, {
                                let session = for_features.clone();
                                move || {
                                    if feature == aidaemon_client_protocol::Feature::Voice {
                                        store.ask(
                                            &session,
                                            "Set up voice-note transcription for me".into(),
                                        );
                                        store.dismiss_feature(feature);
                                    } else {
                                        store.enable_feature(feature);
                                        // macOS grants screen and input use in
                                        // System Settings.
                                        if feature
                                            == aidaemon_client_protocol::Feature::ComputerUse
                                            && cfg!(target_os = "macos")
                                        {
                                            drop(open_url( // role: a System Settings pane, not a website
                                                "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
                                            ));
                                        }
                                    }
                                }
                            }))
                            .child(ui::row_action(ui::copy::NOT_NOW, move || {
                                store.dismiss_feature(feature)
                            })),
                        );
                    }
                    list
                })
            })
        }))
        .child(dynamic(move || {
            if store.is_running(&for_prompts) {
                return None;
            }
            let prompts = store.suggestions(&for_prompts);
            (!prompts.is_empty()).then(|| {
                let session = for_prompts.clone();
                untracked(move || {
                    let mut row = view()
                        .w_full()
                        .max_w(px(size::COLUMN))
                        .flex_row()
                        .flex_wrap()
                        .gap_2()
                        .py_2();
                    for prompt in prompts {
                        let session = session.clone();
                        let text = prompt.clone();
                        row = row.child(ui::action(prompt, move || {
                            store.ask(&session, text.clone())
                        }));
                    }
                    row
                })
            })
        }))
}

/// A feature as the card names it, and what turning it on does.
fn feature_words(feature: aidaemon_client_protocol::Feature) -> (&'static str, &'static str) {
    use aidaemon_client_protocol::Feature;
    match feature {
        Feature::Browser => ("to browse websites", "Turning it on restarts the daemon."),
        Feature::ComputerUse => (
            "to see and use this computer's screen",
            "Turning it on restarts the daemon; your computer then asks to allow it.",
        ),
        Feature::Voice => (
            "to understand voice notes",
            "It needs a speech model on this computer; your agent can set it up.",
        ),
        Feature::Unknown => ("a feature", ""),
    }
}

/// What the agent's view moves say: a move offered while the owner types,
/// and a short note after one was taken.
fn notices(store: Store) -> View {
    view()
        .items_center()
        .px_4()
        .child(when(
            move || store.suggestion().is_some(),
            move || {
                ui::banner(
                    move || store.suggestion().unwrap_or_default(),
                    ui::Tone::Accent,
                )
                .child(
                    view()
                        .flex_row()
                        .items_center()
                        .gap_1()
                        .child(ui::submit("Go", move || store.take_suggestion()))
                        .child(ui::kbd(key_label("mod+g"))),
                )
                .child(ui::row_action("Dismiss", move || {
                    store.dismiss_suggestion()
                }))
            },
        ))
        // What the daemon refused or reported (a message it could not take).
        .child(when(
            move || store.notice().is_some(),
            move || {
                ui::banner(
                    move || store.notice().unwrap_or_default(),
                    ui::Tone::Neutral,
                )
                .child(ui::action("Dismiss", move || store.dismiss_notice()))
            },
        ))
}

fn header(store: Store, session: Option<String>) -> View {
    // A conversation in a project folder: its changes say whether it works
    // in its own worktree, which its line shows.
    // Once per conversation shown: the read changes the client, which an
    // effect reading the project would see and run again for.
    if session.is_some() {
        let in_folder = untracked(|| {
            store
                .current_project()
                .and_then(|id| store.project(&id))
                .is_some_and(|p| p.path.is_some())
        });
        if in_folder {
            untracked(|| store.refresh_changes_if_stale());
        }
    }
    // And again when one of the shown conversation's agent runs starts or
    // ends: a run is told once its worktree is made, and a background run
    // ends after its turn (whose end refreshes them only while Changes are
    // open). Read from the selection, not `session`: a new conversation's
    // header is built before it has an id. Only the selection and its runs
    // are read here, which a read of changes never moves.
    let was = std::cell::Cell::new(None::<(String, usize, usize)>);
    effect(move || {
        let Some(id) = store.selected() else {
            was.set(None);
            return;
        };
        let runs = store.runs_for(&id);
        let now = (
            id,
            runs.len(),
            runs.iter().filter(|run| run.phase.is_running()).count(),
        );
        let before = was.replace(Some(now.clone()));
        if before.is_some_and(|before| before.0 == now.0 && before != now) {
            untracked(|| store.refresh_changes());
        }
    });
    let title = session.clone();
    let chat = session
        .clone()
        .filter(|id| store.source(id) != crate::store::Source::App);
    view()
        .h(px(ui::fit::bar()))
        .flex_row()
        .items_center()
        .gap_1()
        .px_2()
        .border_b_1()
        .border_color(colors::LINE)
        // Narrow windows reach the panes from here; wide ones when folded.
        .child(when(
            move || store.is_compact() || !store.sidebar_open(),
            move || {
                // A phone's list is a drawer of conversations, not a pane
                // to unfold: it gets its own picture, unlike the details'.
                let glyph = if untracked(|| store.is_compact()) {
                    Glyph::Chat
                } else {
                    Glyph::Sidebar
                };
                // Something elsewhere waits on the owner (amber) or works
                // (accent): a dot on the button, so the list need not be
                // opened to know.
                let elsewhere = move |is: fn(&Store, &str) -> bool| {
                    let here = store.selected();
                    store
                        .session_ids()
                        .iter()
                        .any(|id| Some(id) != here.as_ref() && is(&store, id))
                };
                view()
                    .relative()
                    .child(ui::icon_btn(glyph, "Conversations", Size::Md, move || {
                        store.open_sidebar()
                    }))
                    .child(when(
                        move || elsewhere(Store::needs_you) || elsewhere(Store::is_working),
                        move || {
                            ui::corner_dot(move || {
                                if elsewhere(Store::needs_you) {
                                    ui::Tone::Warning
                                } else {
                                    ui::Tone::Accent
                                }
                            })
                        },
                    ))
            },
        ))
        .child(
            view()
                .flex_1()
                .min_w(px(0.0))
                .px_2()
                // A new conversation has no title yet: the bar says what
                // it is, a chat or work on code.
                .child(match title {
                    Some(id) => text(move || store.title(&id))
                        .role(AccessibilityRole::Header)
                        .number_of_lines(1)
                        .text_size(px(ui::fit::body()))
                        .font_weight(FontWeight::SEMIBOLD)
                        .into_element(),
                    None => view().items_center().child(new_kind(store)).into_element(),
                })
                // Where it lives (a chat's platform and bot) and the
                // project it works in, under its title.
                .child(when(
                    {
                        let chat = chat.clone();
                        // A new conversation's project is picked on the page.
                        let started = session.is_some();
                        move || started && (chat.is_some() || store.current_project().is_some())
                    },
                    move || {
                        let chat = chat.clone();
                        // A chat on Telegram, Discord or Slack: its mark, then
                        // the bot (and "group"), without the platform's name.
                        let glyph = chat
                            .as_deref()
                            .and_then(|id| untracked(|| store.channel(id)))
                            .and_then(|channel| ui::platform_glyph(&channel));
                        let mark = glyph.map(|glyph| {
                            ui::icon(glyph)
                                .text_color(colors::FAINT)
                                .accessibility_elements_hidden(true)
                        });
                        let line = text(move || {
                            let project = store
                                .current_project()
                                .and_then(|id| store.project(&id))
                                .map(|p| match p.path {
                                    Some(path) => format!(
                                        "{} · {}",
                                        p.name,
                                        super::sidebar::short_path(&path)
                                    ),
                                    None => p.name,
                                });
                            let place = chat.as_deref().map(|id| {
                                let place = store.place(id);
                                match glyph {
                                    Some(_) => place
                                        .split_once(" · ")
                                        .map_or(place.clone(), |(_, rest)| rest.to_owned()),
                                    None => place,
                                }
                            });
                            // Where it works, when that is its own worktree
                            // (its Changes say so).
                            let own = match store.changes() {
                                crate::store::ChangesRead::Ready(changes) => {
                                    changes.repos.iter().any(|repo| {
                                        repo.worktree.as_ref().is_some_and(|of| !of.merged)
                                    })
                                }
                                _ => false,
                            };
                            let project = project.map(|project| {
                                if own {
                                    format!("{project} · its own worktree")
                                } else {
                                    project
                                }
                            });
                            match (place, project) {
                                (Some(place), Some(project)) => format!("{place} · {project}"),
                                (Some(place), None) => place,
                                (None, project) => project.unwrap_or_default(),
                            }
                        })
                        .flex_1()
                        .min_w(px(0.0))
                        .number_of_lines(1)
                        .text_size(px(ui::fit::meta()))
                        .text_color(colors::FAINT);
                        let mut row = view().flex_row().items_center().gap_1();
                        if let Some(mark) = mark {
                            row = row.child(mark);
                        }
                        row.child(line)
                    },
                )),
        )
        .child(when(
            {
                let s = session.clone();
                move || s.is_some() && !store.is_compact()
            },
            {
                let pin = session.clone();
                move || {
                    let pin = pin.clone();
                    let label = pin.clone();
                    let id = pin.clone().unwrap_or_default();
                    view()
                        .flex_row()
                        .child(dynamic(move || {
                            let pinned = store.is_pinned(&id);
                            let pin = pin.clone();
                            Some(untracked(move || {
                                ui::icon_btn(
                                    if pinned { Glyph::Pinned } else { Glyph::Pin },
                                    if pinned { "Unpin" } else { "Pin to the top" },
                                    Size::Md,
                                    move || {
                                        if let Some(id) = &pin {
                                            store.toggle_pin(id)
                                        }
                                    },
                                )
                            }))
                        }))
                        .child(ui::icon_btn(
                            Glyph::Copy,
                            "Copy conversation as Markdown",
                            Size::Md,
                            move || {
                                let _ = &label;
                                if let Some(text) = store.transcript_markdown() {
                                    drop(set_clipboard_text(text));
                                    store.say("Copied the conversation");
                                }
                            },
                        ))
                }
            },
        ))
        .child({
            // The agent's browser in this conversation: watch it live (a
            // dot when it waits for the owner there).
            let session = session.clone();
            let screens = move || {
                session
                    .as_deref()
                    .map(|id| store.surfaces_in(id))
                    .unwrap_or_default()
            };
            view().child(dynamic(move || {
                let first = screens().into_iter().next()?;
                let waiting = first.handoff_pending;
                let desktop = first.session_id.is_none();
                let screen_name = first.title.clone();
                let id = first.id.clone();
                Some(untracked(move || {
                    let label = if waiting {
                        "The agent is waiting for you in its browser".to_owned()
                    } else if desktop {
                        format!("Watch the screen: {screen_name}")
                    } else {
                        "Watch the agent's browser".to_owned()
                    };
                    let button = view().relative().child(ui::icon_btn(
                        Glyph::Inspector,
                        label,
                        Size::Md,
                        move || store.watch_surface(&id, waiting),
                    ));
                    if waiting {
                        button.child(ui::corner_dot(|| ui::Tone::Warning))
                    } else {
                        button
                    }
                    .into_element()
                }))
            }))
        })
        // Its participants: one press to the Agents tab, the count of agent
        // sessions that worked here, how many work now.
        .child(when(
            move || store.has_participants(),
            move || {
                // An icon like the bar's others: the count of agents on
                // its corner, in the tone of the most pressing state (one
                // waits on the owner, one works, all idle). The words are
                // its label.
                // Its counts, read once per change of them: the button is
                // remade only when they change, not on every change of the
                // client.
                let counts = computed(move || {
                    let list = store.participants();
                    let working = list
                        .iter()
                        .filter(|p| p.working() && !p.waiting && !p.queued)
                        .count();
                    let lined_up = list.iter().filter(|p| p.queued && !p.waiting).count();
                    let waiting = list.iter().filter(|p| p.waiting).count();
                    (list.len(), working, lined_up, waiting)
                });
                view().child(dynamic(move || {
                    let (total, working, lined_up, waiting) = counts.get();
                    let mut label = match total {
                        1 => "1 agent".to_string(),
                        n => format!("{n} agents"),
                    };
                    if waiting > 0 {
                        label.push_str(&format!(" · {waiting} waiting on you"));
                    }
                    if working > 0 {
                        label.push_str(&format!(" · {working} working"));
                    }
                    if lined_up > 0 {
                        label.push_str(&format!(" · {lined_up} waiting to start"));
                    }
                    let tone = if waiting > 0 {
                        ui::Tone::Warning
                    } else if working > 0 {
                        ui::Tone::Accent
                    } else {
                        ui::Tone::Neutral
                    };
                    Some(untracked(move || {
                        view()
                            .relative()
                            .child(ui::icon_btn(Glyph::Work, label, Size::Md, move || {
                                store.show_detail(crate::store::AGENTS_TAB)
                            }))
                            .child(ui::corner_count_toned(move || total, move || tone))
                            .into_element()
                    }))
                }))
            },
        ))
        .child(when(
            {
                // Only a coding conversation has details: a chat's steps
                // are under each reply.
                let started = session.is_some();
                // Beside the page the details fold away and this unfolds
                // them; a drawer (no room beside the page) is always
                // opened from here.
                move || {
                    started
                        && store.coding_on_screen()
                        && (!store.details_beside() || !store.inspector_open())
                }
            },
            move || {
                view().child(dynamic(move || {
                    // A phone shows the changes themselves, the point of
                    // a coding conversation there: an icon like the bar's
                    // others, its count of files on its corner.
                    if store.is_compact() {
                        let files = store.changed_files().unwrap_or(0);
                        let label = match files {
                            0 => "Changes".to_owned(),
                            1 => "Changes, 1 file".to_owned(),
                            n => format!("Changes, {n} files"),
                        };
                        return Some(untracked(move || {
                            let button = view().relative().child(ui::icon_btn(
                                Glyph::Changes,
                                label,
                                Size::Md,
                                move || store.show_changes(),
                            ));
                            if files > 0 {
                                button.child(ui::corner_count(move || files))
                            } else {
                                button
                            }
                            .into_element()
                        }));
                    }
                    Some(untracked(move || {
                        ui::icon_btn(Glyph::Inspector, "Changes and steps", Size::Md, move || {
                            store.open_inspector()
                        })
                        .into_element()
                    }))
                }))
            },
        ))
}

/// What a new conversation is, in its header: a chat, or work on code in
/// a project's folder. Said before the first word, so the two never look
/// like the same thing.
/// A third choice, Terminal, starts one of the owner's own terminals
/// instead (not in the terminal build, which is a terminal already).
fn new_kind(store: Store) -> View {
    let kinds: &'static [&'static str] = if idiom() == nsh_core::platform::Idiom::Terminal {
        &["Chat", "Code"]
    } else {
        &["Chat", "Code", "Terminal"]
    };
    ui::segmented(
        "What to start",
        kinds,
        move || {
            if store.new_is_terminal() {
                2
            } else {
                usize::from(store.new_is_code())
            }
        },
        move |at| {
            if at == 2 {
                if !untracked(|| store.new_is_terminal()) {
                    store.place_terminal();
                }
                return;
            }
            store.leave_terminal();
            if (at == 1) != untracked(|| store.new_is_code()) {
                store.place_new(at == 1);
            }
        },
    )
}

/// A new conversation: what the header's switch chose. Both ways have
/// the same shape, a question over a room of one height (empty for a
/// chat; the project list for code), so switching changes the words and
/// nothing moves. By the composer on a phone, in the middle of a window.
/// The sidebar already lists past conversations.
fn welcome(store: Store) -> View {
    let code = computed(move || store.new_is_code());
    let terminal = computed(move || store.new_is_terminal());
    view()
        .flex_1()
        .items_center()
        .px_4()
        .py_4()
        .child(view().flex_1())
        .child(
            view()
                .w_full()
                .items_center()
                .gap_3()
                .child(
                    text(move || {
                        if terminal.get() {
                            "What do you want to run?"
                        } else if code.get() {
                            "Which project is this for?"
                        } else {
                            "What can I help you with?"
                        }
                    })
                    .role(AccessibilityRole::Header)
                    .text_center()
                    .text_size(px(ui::fit::title()))
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(colors::TEXT),
                )
                .child(
                    view()
                        .w_full()
                        .items_center()
                        .min_h(px(if ui::touch() { 72.0 } else { 56.0 }))
                        .child(
                            when(
                                move || terminal.get(),
                                move || crate::features::terminals::launcher(store),
                            )
                            .otherwise(move || {
                                view()
                                    .w_full()
                                    .items_center()
                                    .child(when(move || code.get(), move || code_start(store)))
                                    .child(when(
                                        move || {
                                            !code.get()
                                                && !store.model_connected()
                                                && store.session_ids().is_empty()
                                        },
                                        move || crate::features::connect_model::first_screen(store),
                                    ))
                            }),
                        ),
                ),
        )
        // On a phone all of it sits by the composer, under the thumb; in a
        // window it is centred.
        .child(view().style_when(!ui::touch(), |s| s.flex_1()))
}

/// Opens the sidebar's form for a new project (the drawer on a phone).
fn new_project_form(store: Store) {
    if !store.sidebar_open() {
        store.open_sidebar();
    }
    // The form is at the end of the list of projects.
    store.show_sidebar_view(crate::store::SidebarView::Projects);
    store.show_project_form(true);
}

/// Code: the project list, with a "+" for a new one, and under it the
/// chosen project's folder (or what to do). With no project yet, New
/// project in the list's place.
fn code_start(store: Store) -> View {
    let any = computed(move || !store.projects().is_empty());
    // With no model, a new code conversation starts on the first ready
    // agent, as soon as the daemon has said which are.
    effect(move || {
        let _ = store.model_options();
        let _ = store.model_connected();
        untracked(|| {
            store.apply_code_default();
        });
    });
    view().w_full().items_center().child(dynamic(move || {
        let any = any.get();
        Some(untracked(move || {
            if !any {
                return view()
                    .items_center()
                    .gap_2()
                    .child(ui::btn(
                        "New project",
                        Variant::Outline,
                        ui::Size::Sm,
                        move || new_project_form(store),
                    ))
                    .child(
                        text("A project is a folder on the daemon's computer")
                            .number_of_lines(1)
                            .text_size(px(ui::fit::meta()))
                            .text_color(colors::FAINT),
                    );
            }
            // One card names the project and its folder; a press opens the
            // projects (recent first) with New project last.
            view()
                .w_full()
                .max_w(px(420.0))
                .child(ui::pick_list(
                    ui::Picker {
                        title: "Choose a project",
                        items: move || {
                            super::sidebar::project_choices(store, store.current_project(), None)
                        },
                        pick: move |id| store.set_new_project(Some(id)),
                        action: Some(ui::PickAction {
                            label: "New project",
                            glyph: Glyph::Plus,
                            run: std::rc::Rc::new(move || new_project_form(store)),
                        }),
                    },
                    move || match store.current_project().and_then(|id| store.project(&id)) {
                        Some(p) => format!("Project: {}, change", p.name),
                        None => "Choose a project".to_owned(),
                    },
                    project_card(store),
                    true,
                ))
                .child(start_from(store))
        }))
    }))
}

/// Code: the branch the new conversation's own worktree starts from
/// (protocol 1.69), when the project's repository has more than its
/// checked-out one: that one by default, another conversation's to build on
/// its work. Nothing for a folder outside git.
fn start_from(store: Store) -> View {
    // Read whenever the project shown changes, the remembered one included;
    // the conversation is sent with where it works, as last chosen here.
    // Only when the project shown is another one: reading the branches
    // changes the client, which the project lookup reads too.
    let shown = std::cell::RefCell::new(None::<String>);
    effect(move || {
        let project = store.current_project();
        if project.is_some() && *shown.borrow() != project {
            shown.replace(project.clone());
            if let Some(project) = project {
                untracked(|| {
                    store.refresh_branches(&project);
                    store.set_new_worktree(store.new_worktree());
                });
            }
        }
    });
    let branches = computed(move || {
        store
            .current_project()
            .map(|project| store.branches(&project))
            .unwrap_or_default()
    });
    // Where it works: the project's folder, or a worktree of its own (a
    // git project only). Only its own one can start from another branch.
    let git = computed(move || branches.with(|all| !all.is_empty()));
    let own = computed(move || store.new_worktree());
    let where_it_works = view().w_full().items_center().child(when(
        move || git.get(),
        move || {
            ui::segmented(
                "Where it works",
                &["This folder", "Own worktree"],
                move || usize::from(own.get()),
                move |at| store.set_new_worktree(at == 1),
            )
        },
    ));
    let picker = view()
        .w_full()
        .max_w(px(420.0))
        .pt_2()
        .child(dynamic(move || {
            if !own.get() || branches.with(|all| all.len() < 2) {
                return Some(view());
            }
            Some(untracked(move || {
                let label = move || {
                    let all = branches.get();
                    let chosen = store.start_from();
                    let shown = match chosen.as_deref() {
                        Some(name) => {
                            branch_title(store, all.iter().find(|b| b.name == name), name)
                        }
                        None => all
                            .iter()
                            .find(|b| b.current)
                            .map_or_else(|| "its checkout".to_owned(), |b| b.name.clone()),
                    };
                    format!("Start from: {shown}")
                };
                ui::pick_list(
                    ui::Picker {
                        title: "Start from",
                        items: move || {
                            let chosen = store.start_from();
                            branches
                                .get()
                                .into_iter()
                                .map(|branch| {
                                    // The checked-out branch is the default: no
                                    // choice to send.
                                    let id = if branch.current {
                                        String::new()
                                    } else {
                                        branch.name.clone()
                                    };
                                    let checked = match &chosen {
                                        Some(name) => *name == branch.name,
                                        None => branch.current,
                                    };
                                    let detail = if branch.current {
                                        "What the checkout has out".to_owned()
                                    } else if branch.session_id.is_some() {
                                        branch.name.clone()
                                    } else {
                                        String::new()
                                    };
                                    ui::PickItem::new(
                                        id,
                                        branch_title(store, Some(&branch), &branch.name),
                                    )
                                    .detail(detail)
                                    .checked(checked)
                                })
                                .collect()
                        },
                        pick: move |id: String| {
                            store.set_start_from((!id.is_empty()).then_some(id));
                        },
                        action: None,
                    },
                    label,
                    text(label)
                        .number_of_lines(1)
                        .text_size(px(ui::fit::meta()))
                        .text_color(colors::MUTED),
                    false,
                )
            }))
        }));
    view()
        .w_full()
        .max_w(px(420.0))
        .items_center()
        .gap_2()
        .pt_2()
        .child(where_it_works)
        .child(picker)
}

/// How a branch reads in Start from: a conversation's own worktree branch
/// by its conversation ("Contact form's work"), any other by its name.
fn branch_title(
    store: Store,
    branch: Option<&aidaemon_client_protocol::BranchInfo>,
    name: &str,
) -> String {
    match branch.and_then(|b| b.session_id.as_deref()) {
        Some(session) => {
            let title = store.title(session);
            if title.trim().is_empty() {
                "Another conversation's work".to_owned()
            } else {
                format!("“{}”", title.trim())
            }
        }
        None => name.to_owned(),
    }
}

/// What the Code page's card shows: the chosen project and its folder, or
/// that one is still to be chosen.
fn project_card(store: Store) -> View {
    let chosen = computed(move || store.current_project().and_then(|id| store.project(&id)));
    view()
        .w_full()
        .min_h(px(if ui::touch() { 60.0 } else { 52.0 }))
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
            view()
                .flex_1()
                .min_w(px(0.0))
                .child(
                    text(move || {
                        chosen.with(|p| {
                            p.as_ref()
                                .map_or_else(|| "Choose a project".to_owned(), |p| p.name.clone())
                        })
                    })
                    .number_of_lines(1)
                    .text_size(px(ui::fit::body()))
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(move || {
                        if chosen.with(Option::is_some) {
                            colors::TEXT
                        } else {
                            colors::MUTED
                        }
                    }),
                )
                .child(
                    text(move || {
                        chosen.with(|p| match p {
                            Some(p) => match &p.path {
                                Some(path) => super::sidebar::short_path(path),
                                None => "No folder".to_owned(),
                            },
                            None => "The agent works in its folder".to_owned(),
                        })
                    })
                    .number_of_lines(1)
                    .text_size(px(ui::fit::meta()))
                    .text_color(colors::FAINT),
                ),
        )
        .child(
            ui::icon(Glyph::Down)
                .text_color(colors::FAINT)
                .accessibility_elements_hidden(true),
        )
}

/// The transcript, and a "Jump to latest" pill while the owner reads back.
fn transcript(store: Store, session: String) -> View {
    let id = session.clone();
    // A kept page, hidden, holds its rows as they were: they read the
    // whole client, and every hidden conversation made all its rows again
    // at each update (a step of an agent elsewhere, a streamed status).
    // Shown again, they are made fresh.
    let held = stored(Vec::<Row>::new());
    let all = computed(move || {
        if !ui::page_shown() {
            return held.get();
        }
        let now = rows(store, &id);
        held.replace(now.clone());
        now
    });
    let last_seen = signal(usize::MAX);
    let first_seen = signal(0usize);
    // The first request with agents still running, and how many run: when
    // its rows are out of view, a line over the composer says so and
    // brings them back.
    let running = {
        let session = session.clone();
        computed(move || {
            let runs: Vec<RunSummary> = store
                .runs_for(&session)
                .into_iter()
                .filter(|run| run.phase.is_running() && run.background)
                .collect();
            let at = all.with(|rows| {
                rows.iter().position(|row| {
                    matches!(row, Row::Runs { key, .. } if runs.iter().any(|run| run_key(run) == *key))
                })
            })?;
            Some((at, runs.len()))
        })
    };
    let list = element_ref();
    let unfolding = ui::Unfolding::provide();
    let loading_id = session.clone();
    // Following the end. Sending a message or a reply starting brings
    // the end into view, as any chat does; other rows added follow it
    // while the reader is at the end. The list's own follow lost the end
    // when a reply started in a long conversation: the composer changing
    // height moved it to an old reply (live 2026-11-19).
    let shown_len = std::cell::Cell::new(untracked(|| all.with(Vec::len)));
    effect(move || {
        let (len, starts) = all.with(|rows| {
            let before = shown_len.get().min(rows.len());
            (
                rows.len(),
                rows[before..]
                    .iter()
                    .any(|row| matches!(row, Row::User(..) | Row::Sending(..) | Row::Live)),
            )
        });
        let before = shown_len.replace(len);
        if before == 0 {
            // Its history came after it opened: at its end.
            if len > 0 {
                list.scroll_to_end(false);
            }
            last_seen.set(usize::MAX);
            return;
        }
        let seen = untracked(|| last_seen.get());
        let at_end = seen == usize::MAX || seen + 2 >= before;
        if len > before && (starts || at_end) {
            list.scroll_to_end(false);
            last_seen.set(usize::MAX);
        }
    });
    view()
        .flex_1()
        // Opened before its history came (a phone restoring the last
        // conversation): say so instead of showing an empty page.
        .child(when(
            move || all.with(Vec::is_empty) && store.history_pending(&loading_id),
            move || {
                // The history comes once the link is up: until then, say
                // what the link is doing, as the composer does.
                view().flex_1().items_center().justify_center().child(
                    text(move || match store.felt() {
                        Felt::Online => "Loading…",
                        Felt::Connecting | Felt::NeedsPairing | Felt::NoDaemon => "Connecting…",
                        Felt::Reconnecting => "Reconnecting…",
                        Felt::Down { .. } => "Offline",
                    })
                    .text_size(px(ui::fit::small()))
                    .text_color(colors::FAINT),
                )
            },
        ))
        .child(ui::refreshable_at_end(
            transcript_list(store, session, all, first_seen, last_seen, unfolding)
                .element_ref(&list)
                .flex_1(),
            "transcript",
            move || store.pull_refreshing(),
            move || store.pull_refresh(),
        ))
        .child(
            view()
                .absolute()
                .bottom(px(12.0))
                .left(px(0.0))
                .right(px(0.0))
                .items_center()
                .gap_2()
                .child(when(
                    move || {
                        let Some((at, _)) = running.get() else {
                            return false;
                        };
                        let last = last_seen.get();
                        last != usize::MAX && (at < first_seen.get() || at > last)
                    },
                    move || {
                        let count = computed(move || running.get().map(|(_, n)| n));
                        view().child(dynamic(move || {
                            let n = count.get()?;
                            let label = if n == 1 {
                                "1 agent running ↑".to_string()
                            } else {
                                format!("{n} agents running ↑")
                            };
                            Some(untracked(move || {
                                ui::btn(label, Variant::Secondary, Size::Sm, move || {
                                    if let Some((at, _)) = untracked(|| running.get()) {
                                        list.scroll_to_index(
                                            u32::try_from(at).unwrap_or(0),
                                            Percentage(0.3),
                                            px(0.0),
                                            true,
                                        );
                                    }
                                })
                                .shadow_md()
                            }))
                        }))
                    },
                ))
                .child(when(
                    move || {
                        let len = all.with(Vec::len);
                        let seen = last_seen.get();
                        seen != usize::MAX && len > 0 && seen + 2 < len
                    },
                    move || {
                        ui::btn(
                            "Jump to latest ↓",
                            Variant::Secondary,
                            Size::Sm,
                            move || list.scroll_to_end(true),
                        )
                        .shadow_md()
                    },
                )),
        )
}

fn transcript_list(
    store: Store,
    session: String,
    all: Memo<Vec<Row>>,
    first_seen: Signal<usize>,
    last_seen: Signal<usize>,
    unfolding: ui::Unfolding,
) -> List {
    list(
        move || all.with(Vec::len),
        move |at| {
            let row = computed(move || all.with(|r| r.get(at.index()).cloned()));
            let kind = computed(move || {
                row.with(|r| {
                    r.as_ref().map(|r| match r {
                        Row::User(..) => 0,
                        Row::Assistant(_, _, _, true, ..) => 9,
                        Row::Assistant(..) => 1,
                        Row::Note(_) => 2,
                        Row::Live => 3,
                        Row::Approval(_) => 4,
                        Row::Day(_) => 5,
                        Row::Activity(..) => 6,
                        Row::Retry => 7,
                        Row::Background => 8,
                        Row::Runs { .. } => 10,
                        Row::Sending(..) => 11,
                        Row::FromConversation(..) => 12,
                        Row::LeadChange(_) => 13,
                        Row::ToConversation(..) => 14,
                    })
                })
            });
            let session = session.clone();
            view()
                .items_center()
                // A row layout may move other cards through their ancestors.
                // Measure actual root bounds; stationary cards remain armed.
                .on_layout(move |_: &Bounds<Points>| store.measure_approval_cards())
                .child(dynamic(move || {
                    let kind = kind.get()?;
                    let session = session.clone();
                    Some(untracked(move || {
                        let column = view().w_full().max_w(px(size::COLUMN)).px_4().py_2();
                        let content = move || {
                            row.with(|r| match r {
                                Some(
                                    Row::User(t, ..)
                                    | Row::Sending(t, ..)
                                    | Row::Assistant(t, ..)
                                    | Row::Note(t)
                                    | Row::Day(t),
                                ) => t.clone(),
                                _ => String::new(),
                            })
                        };
                        let at = move || {
                            row.with(|r| match r.as_ref() {
                                Some(Row::User(_, at, ..) | Row::Assistant(_, at, ..)) => *at,
                                _ => 0,
                            })
                        };
                        let attached = move || {
                            row.with(|r| match r {
                                Some(
                                    Row::User(_, _, files, _)
                                    | Row::Sending(_, files, _)
                                    | Row::Assistant(_, _, files, ..),
                                ) => files.clone(),
                                _ => Vec::new(),
                            })
                        };
                        let thread = move || {
                            row.with(|r| match r {
                                Some(Row::User(_, _, _, thread)) => thread.clone(),
                                _ => None,
                            })
                        };
                        match kind {
                            0 => column
                                .items_end()
                                .gap_1()
                                .child(files(store, attached, true))
                                .child(when(
                                    move || !content().trim().is_empty(),
                                    move || user_bubble(content),
                                ))
                                .child(message_footer(
                                    store, session, content, attached, at, thread,
                                )),
                            11 => column
                                .items_end()
                                .gap_1()
                                .child(files(store, attached, true))
                                .child(when(
                                    move || !content().trim().is_empty(),
                                    move || user_bubble(content),
                                ))
                                .child(
                                    text(move || {
                                        let accepted = row
                                            .with(|r| matches!(r, Some(Row::Sending(_, _, true))));
                                        if accepted { "Sent" } else { "Sending…" }
                                    })
                                    .text_size(px(ui::fit::meta()))
                                    .text_color(colors::FAINT),
                                ),
                            1 => column
                                .gap_1()
                                .child(when(
                                    move || !content().trim().is_empty(),
                                    move || markdown(move || content().into(), || false),
                                ))
                                .child(files(store, attached, false))
                                .child(when(
                                    move || {
                                        row.with(|r| {
                                            matches!(r, Some(Row::Assistant(_, _, _, _, true, _)))
                                        })
                                    },
                                    move || {
                                        let served = move || {
                                            row.with(|r| match r {
                                                Some(Row::Assistant(.., served)) => served.clone(),
                                                _ => None,
                                            })
                                        };
                                        reply_footer(store, content, at, served)
                                    },
                                )),
                            9 => column.child(handed_off(content)),
                            2 => column.child(note(content)),
                            5 => column.child(day_break(content)),
                            12 => {
                                let whose = move || {
                                    row.with(|r| match r {
                                        Some(Row::FromConversation(_, _, from)) => {
                                            from_conversation_line(from)
                                        }
                                        _ => String::new(),
                                    })
                                };
                                let words = move || {
                                    row.with(|r| match r {
                                        Some(Row::FromConversation(words, ..)) => words.clone(),
                                        _ => String::new(),
                                    })
                                };
                                column.child(ui::quoted(
                                    whose,
                                    markdown(move || words().into(), || false),
                                ))
                            }
                            14 => {
                                let whose = move || {
                                    row.with(|r| match r {
                                        Some(Row::ToConversation(_, _, to)) => {
                                            to_conversation_line(to)
                                        }
                                        _ => String::new(),
                                    })
                                };
                                let words = move || {
                                    row.with(|r| match r {
                                        Some(Row::ToConversation(words, ..)) => words.clone(),
                                        _ => String::new(),
                                    })
                                };
                                column.child(ui::quoted(
                                    whose,
                                    markdown(move || words().into(), || false),
                                ))
                            }
                            13 => column.child(ui::transcript_break(move || {
                                row.with(|r| match r {
                                    Some(Row::LeadChange(change)) => format!(
                                        "{} leads from here · {} stays in the conversation",
                                        change.to, change.from
                                    ),
                                    _ => String::new(),
                                })
                            })),
                            3 => column.child(live(store, session)),
                            6 => column.child(activity(
                                store,
                                move || {
                                    row.with(|r| match r {
                                        Some(Row::Activity(tools, secs, calls)) => {
                                            (tools.clone(), *secs, calls.clone())
                                        }
                                        _ => (Vec::new(), 0, Vec::new()),
                                    })
                                },
                                false,
                            )),
                            7 => column.child(retry(store, session)),
                            8 => column.child(ui::working(
                                "Working in the background · the result comes here",
                            )),
                            10 => {
                                let key = computed(move || {
                                    row.with(|r| match r {
                                        Some(Row::Runs { key, .. }) => Some(key.clone()),
                                        _ => None,
                                    })
                                });
                                let headed = computed(move || {
                                    row.with(|r| matches!(r, Some(Row::Runs { headed: true, .. })))
                                });
                                column.py_1().child(dynamic(move || {
                                    let key = key.get()?;
                                    let session = session.clone();
                                    Some(untracked(move || {
                                        if super::team::is_exchange_key(&key) {
                                            super::team::exchange(store, session, key, headed)
                                        } else {
                                            run_group(store, session, key, headed)
                                        }
                                    }))
                                }))
                            }
                            _ => column.child(dynamic(move || {
                                let id = row.with(|r| match r {
                                    Some(Row::Approval(id)) => Some(id.clone()),
                                    _ => None,
                                })?;
                                let approval =
                                    store.approvals().into_iter().find(|a| a.id == id)?;
                                Some(untracked(|| approvals::card(store, approval)))
                            })),
                        }
                    }))
                }))
        },
    )
    .keys(move || {
        all.with(|r| {
            r.iter()
                .enumerate()
                .map(|(i, row)| row.key(i))
                .collect::<Vec<_>>()
        })
    })
    .on_viewable_items_change(move |items: &nsh_core::element::ViewableItems| {
        if let Some((first, last)) = items.viewable {
            first_seen.set(first);
            last_seen.set(last);
        }
    })
    // Scrolling moves every card on screen (`Store::transcript_moved`).
    .on_scroll(move |_: &ScrollEvent| store.transcript_moved())
    .estimated_item_size(px(96.0))
    // At the newest message, kept there while the rows in view are
    // measured: an index scroll landed by estimated heights, short of the
    // end (opened mid-conversation, live 2026-11-23).
    .initial_scroll_at_end()
    // Following the end, except while a section unfolds: the list would
    // jump to the new end in one step under the sliding region. No
    // distance is within a negative threshold, so it keeps its place.
    .follow_end(move || px(if unfolding.active() { -1.0 } else { 48.0 }))
    .content_padding_top(px(12.0))
    .content_padding_bottom(px(12.0))
}

/// What a reply's turn did: one quiet line ("Used 4 tools · 12s") that
/// opens to every tool in order, and each tool with details opens to what
/// it was given and gave back. The owner's activity mode sets whether the
/// list starts open.
fn activity(
    store: Store,
    data: impl Fn() -> (Vec<String>, u64, Vec<ToolCallInfo>) + Clone + 'static,
    live: bool,
) -> View {
    let open = signal(untracked(|| store.activity_mode()) == ActivityMode::Expanded);
    let summary = {
        let data = data.clone();
        move || {
            let (tools, secs, calls) = data();
            aidaemon_client_core::tools::summary(&tools, &calls, secs, live)
        }
    };
    view()
        .gap_1()
        // Its own words name it: what the turn did.
        .child(ui::quiet_disclosure(summary, open))
        .child(ui::unfold(open, move || tool_list(data.clone())))
}

/// Every tool of a turn, in order, each opening to what it did.
fn tool_list(data: impl Fn() -> (Vec<String>, u64, Vec<ToolCallInfo>) + 'static) -> View {
    view().pl(px(4.0)).gap(px(2.0)).child(dynamic(move || {
        let (tools, _, calls) = data();
        Some(untracked(move || {
            let mut list = view().gap(px(2.0));
            for (n, tool) in tools.iter().enumerate() {
                list = list.child(tool_call(tool, call_of(&calls, n, tool)));
            }
            list
        }))
    }))
}

/// The details recorded for the `n`th tool, when they are its and say
/// anything.
fn call_of(calls: &[ToolCallInfo], n: usize, tool: &str) -> Option<ToolCallInfo> {
    calls
        .get(n)
        .filter(|c| c.name == tool && !(c.input.is_empty() && c.output.is_empty()))
        .cloned()
}

/// One tool of the list: what it did to what, and once opened what it
/// was given and gave back.
fn tool_call(tool: &str, call: Option<ToolCallInfo>) -> View {
    let Some(call) = call else {
        // An older daemon's bare name: in words, nothing to open.
        let step = aidaemon_client_core::tools::step(&ToolCallInfo {
            name: tool.to_owned(),
            ..ToolCallInfo::default()
        });
        return ui::tool_row(step.verb, step.subject, None);
    };
    let step = aidaemon_client_core::tools::step(&call);
    let open = signal(false);
    let input = step.more_input.then(|| call.input.clone());
    let command = step.command_output;
    view()
        .child(ui::tool_row(step.verb, step.subject, Some(open)))
        .child(ui::unfold(open, move || {
            ui::call_detail(input.clone(), call.output.clone(), command)
        }))
}

/// A reply that only says the work went on in the background: one quiet
/// line, not a message to read (its report is).
fn handed_off(content: impl Fn() -> String + 'static) -> View {
    view()
        .flex_row()
        .items_start()
        .gap_2()
        .child(
            ui::icon(Glyph::Work)
                .text_color(colors::FAINT)
                .accessibility_elements_hidden(true),
        )
        .child(
            text(content)
                .flex_1()
                .min_w(px(0.0))
                .text_size(px(ui::fit::small()))
                .text_color(colors::MUTED),
        )
}

/// Under a failed or stopped turn: send its message again.
fn retry(store: Store, session: String) -> View {
    view().flex_row().child(ui::btn_icon(
        Glyph::Retry,
        ui::copy::TRY_AGAIN,
        Variant::Outline,
        Size::Sm,
        move || store.retry(&session),
    ))
}

/// When a message was said, quietly: "3:42 PM".
fn stamp(at: impl Fn() -> u64 + 'static) -> Text {
    text(move || {
        let at = at();
        if at == 0 {
            String::new()
        } else {
            ui::time::clock(at)
        }
    })
    .tabular_nums()
    .text_size(px(ui::fit::meta()))
    .text_color(colors::FAINT)
}

/// Under a reply: the provider's mark and the model that wrote it when the
/// daemon said, then its time and Copy.
fn reply_footer(
    store: Store,
    content: impl Fn() -> String + Clone + 'static,
    at: impl Fn() -> u64 + 'static,
    served: impl Fn() -> Option<ServedBy> + Clone + 'static,
) -> View {
    // What it is (model · time) and what can be done with it (Copy) are
    // two groups: a dot inside the first, a wider gap between them.
    let about = view()
        .flex_row()
        .items_center()
        .gap_1()
        .flex_shrink(1.0)
        .min_w(px(0.0))
        .child(dynamic(move || {
            let served = served()?;
            Some(untracked(move || served_by(served)))
        }))
        .child(stamp(at).flex_shrink(0.0));
    view()
        .flex_row()
        .items_center()
        .gap_4()
        .min_w(px(0.0))
        .child(about)
        // An icon, as chat apps keep it: the reply is what is read.
        .child(ui::icon_btn(Glyph::Copy, "Copy", Size::Sm, {
            let content = content.clone();
            move || {
                drop(set_clipboard_text(content()));
                store.say("Copied the reply");
            }
        }))
        .child(read_aloud(store, content))
}

/// Beside Copy: read the reply aloud, and Stop while it reads. Shown only
/// where something can speak (the browser's voice, or macOS's).
pub(crate) fn read_aloud(store: Store, content: impl Fn() -> String + 'static) -> View {
    if !crate::link::can_speak() {
        return view();
    }
    view().child(dynamic(move || {
        let text = content();
        let key = reply_key(&text);
        let on = store.speaking() == Some(key);
        Some(untracked(move || {
            let press = move || store.read_aloud(key, &text);
            if on {
                ui::icon_btn(Glyph::Stop, "Stop reading", Size::Sm, press)
                    .text_color(colors::ACCENT)
            } else {
                ui::icon_btn(Glyph::Speaker, "Read aloud", Size::Sm, press)
            }
        }))
    }))
}

/// A reply is known by its words: the key the store's one reading holds.
fn reply_key(text: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    text.hash(&mut hasher);
    hasher.finish()
}

/// Which model wrote a reply: the provider's mark when it has one, then
/// the model, cut short on a narrow screen, and the dot before the time.
fn served_by(served: ServedBy) -> View {
    let mut row = view()
        .flex_row()
        .items_center()
        .gap_1()
        .flex_shrink(1.0)
        .min_w(px(0.0));
    if let Some(glyph) = ui::provider_glyph(&served.preset) {
        row = row.child(ui::icon_inline(glyph).accessibility_elements_hidden(true));
    }
    row.child(
        text(served.model)
            .truncate()
            .min_w(px(0.0))
            .text_size(px(ui::fit::meta()))
            .text_color(colors::FAINT),
    )
    // Kept when the model is cut short, so the time never reads as part
    // of its name.
    .child(
        text("·")
            .flex_shrink(0.0)
            .text_size(px(ui::fit::meta()))
            .text_color(colors::FAINT)
            .accessibility_elements_hidden(true),
    )
}

/// Under a message of the owner's: its time, then Copy, Edit (back into
/// the composer, with its files) and Send again. Every message has them,
/// however old, and none changes the conversation above: what is sent
/// goes at the end.
fn message_footer(
    store: Store,
    session: String,
    content: impl Fn() -> String + Clone + 'static,
    attached: impl Fn() -> Vec<AttachmentRef> + Clone + 'static,
    at: impl Fn() -> u64 + 'static,
    thread: impl Fn() -> Option<String> + Clone + 'static,
) -> View {
    let (copied, edited, edited_files) = (content.clone(), content.clone(), attached.clone());
    let running = session.clone();
    view()
        .flex_row()
        .items_center()
        .gap_4()
        .child(stamp(at))
        .child(ui::icon_btn(Glyph::Copy, "Copy", Size::Sm, move || {
            drop(set_clipboard_text(copied()));
            store.say("Copied the message");
        }))
        .child(ui::icon_btn(
            Glyph::Pen,
            "Edit and send again",
            Size::Sm,
            move || store.edit_again(edited(), edited_files()),
        ))
        // While the conversation works, a message is placed from the
        // composer (into the work, or after it): Edit takes it there.
        .child(when(
            move || !store.is_running(&running),
            move || {
                let (session, content, attached, thread) = (
                    session.clone(),
                    content.clone(),
                    attached.clone(),
                    thread.clone(),
                );
                ui::icon_btn(Glyph::Retry, "Send again", Size::Sm, move || {
                    store.resend(&session, &content(), attached(), thread());
                })
            },
        ))
}

/// "Today", centred between hairlines.
fn day_break(label: impl Fn() -> String + 'static) -> View {
    ui::transcript_break(label)
}

/// Where a message to another conversation went: the line above its words.
fn to_conversation_line(to: &aidaemon_client_protocol::ConversationFrom) -> String {
    let label = if to.label.trim().is_empty() {
        "another conversation"
    } else {
        to.label.trim()
    };
    match to.in_reply_to {
        Some(_) => format!("Answer sent to {label}"),
        None => format!("Sent to {label}"),
    }
}

/// Whose a message from another conversation is: the line above its words.
fn from_conversation_line(from: &aidaemon_client_protocol::ConversationFrom) -> String {
    let label = if from.label.trim().is_empty() {
        "another conversation"
    } else {
        from.label.trim()
    };
    match from.in_reply_to {
        Some(_) => format!("Answer from {label}"),
        None => format!("Message from {label}"),
    }
}

/// The files sent with a message: pictures in place, other files as chips
/// that open them. `mine`: the owner's (shown at the right).
fn files(store: Store, attached: impl Fn() -> Vec<AttachmentRef> + 'static, mine: bool) -> View {
    view().child(dynamic(move || {
        let files = attached();
        if files.is_empty() {
            return None;
        }
        Some(untracked(move || {
            let mut list = view().flex_row().flex_wrap().gap_2();
            if mine {
                list = list.justify_end();
            }
            for file in files {
                let Some(url) = store.file_url(&file) else {
                    list = list.child(ui::file_chip(file.name.clone(), "not available"));
                    continue;
                };
                let open = url.clone();
                if file.is_image() && idiom() != Idiom::Terminal {
                    let pixels = file.width.zip(file.height);
                    let name = file.name.clone();
                    let id = file.id.clone();
                    list = list.child(ui::picture(
                        url,
                        format!("Picture: {}", file.name),
                        pixels,
                        move || {
                            store.view_picture(ui::Viewed {
                                id: id.clone(),
                                url: open.clone(),
                                name: name.clone(),
                                pixels,
                            });
                        },
                        // Its link may have expired: read the conversation
                        // again for a freshly signed one.
                        move || store.file_failed(),
                    ));
                } else {
                    list = list.child(
                        button()
                            .accessibility_label(format!("Open {}", file.name))
                            .on_press({
                                let name = file.name.clone();
                                move || crate::link::open_outside(store, open.clone(), name.clone())
                            })
                            .child(ui::file_chip(file.name.clone(), "")),
                    );
                }
            }
            list
        }))
    }))
}

/// The files attached to the message being written, each with a way to
/// take it off.
pub(crate) fn draft_files(store: Store, draft_key: Memo<DraftKey>) -> View {
    view().child(dynamic(move || {
        let files = store.draft_files(draft_key);
        if files.is_empty() {
            return None;
        }
        Some(untracked(move || {
            let mut list = view()
                .flex_row()
                .flex_wrap()
                .gap_1()
                .px(px(4.0))
                .pt(px(2.0));
            for file in files {
                let number = file.number;
                let status = match &file.state {
                    DraftFileState::Uploading => "attaching…",
                    DraftFileState::Ready(_) => "",
                    DraftFileState::Failed(_) => "failed",
                };
                list = list.child(
                    view()
                        .flex_row()
                        .items_center()
                        .child(ui::file_chip(file.name.clone(), status))
                        .child(ui::icon_btn(
                            Glyph::Close,
                            "Remove the file",
                            Size::Sm,
                            move || store.remove_draft_file(number),
                        )),
                );
            }
            list
        }))
    }))
}

fn user_bubble(content: impl Fn() -> String + 'static) -> View {
    view()
        .max_w(percentage(0.88))
        .rounded(px(radius::SURFACE))
        .bg(colors::BUBBLE)
        .px_3()
        .py_2()
        .child(
            text(content)
                .selectable(true)
                .text_size(px(ui::fit::read()))
                .line_height(px(ui::fit::read_lh())),
        )
}

fn note(content: impl Fn() -> String + 'static) -> View {
    view().flex_row().gap_2().child(
        text(content)
            .text_size(px(ui::fit::small()))
            .text_color(colors::MUTED),
    )
}

/// A reply, as the agent's Markdown. HTML in it is shown as text: what the
/// model writes never becomes markup.
pub(crate) fn markdown(
    content: impl Fn() -> SharedString + 'static,
    streaming: impl Fn() -> bool + 'static,
) -> impl IntoElement {
    // Inline code at the prose's scale and line (see `fit::read_code`).
    provide_context(TextViewParts::new().part(TextViewPart::Code, |s| {
        s.text_size(px(ui::fit::read_code()))
            .line_height(px(ui::fit::read_lh()))
            .px(px(ui::fit::read_code_pad()))
            .pt(px(ui::fit::read_code_pad()))
    }));
    text_view()
        .markdown(move || Some(content()))
        .options(move || MarkdownOptions {
            streaming: streaming(),
            html: false,
            ..MarkdownOptions::default()
        })
        .links(TextViewLinks::Report)
        .on_link_press(|press: &TextViewLinkPressEvent| {
            crate::features::links::open_document_link(&press.url)
        })
        .render_image(ui::markdown_image)
        .selectable(true)
        .gap_3()
        .text_size(px(ui::fit::read()))
        .line_height(px(ui::fit::read_lh()))
        .text_color(colors::TEXT)
}

/// Body-scale Markdown for narrower side panes (`run_view`), keeping prose and
/// inline code proportional to the inspector header and controls.
pub(crate) fn compact_markdown(
    content: impl Fn() -> SharedString + 'static,
    streaming: impl Fn() -> bool + 'static,
) -> impl IntoElement {
    provide_context(TextViewParts::new().part(TextViewPart::Code, |s| {
        s.text_size(px(ui::fit::body_code()))
            .line_height(px(ui::fit::body_lh()))
            .px(px(ui::fit::body_code_pad()))
            .pt(px(ui::fit::body_code_pad()))
    }));
    text_view()
        .markdown(move || Some(content()))
        .options(move || MarkdownOptions {
            streaming: streaming(),
            html: false,
            ..MarkdownOptions::default()
        })
        .links(TextViewLinks::Report)
        .on_link_press(|press: &TextViewLinkPressEvent| {
            crate::features::links::open_document_link(&press.url)
        })
        .render_image(ui::markdown_image)
        .selectable(true)
        .gap_2()
        .text_size(px(ui::fit::body()))
        .line_height(px(ui::fit::body_lh()))
        .text_color(colors::TEXT)
}

/// The turn running now: its streamed text and what it is doing.
fn live(store: Store, session: String) -> View {
    let streamed = {
        let session = session.clone();
        computed(move || store.streamed(&session))
    };
    let status = computed({
        let session = session.clone();
        move || {
            if store.is_stopping(&session) {
                return "Stopping…".to_string();
            }
            // Waiting on its owner is the news, not the last tool it ran.
            let waiting = store.approvals_for(&session).len();
            if waiting > 0 {
                return if waiting == 1 {
                    "Waiting for your approval".to_string()
                } else {
                    format!("Waiting for {waiting} approvals")
                };
            }
            // While agents it started run, this line heads them (their
            // rows sit under it): it says how many and how far along, not
            // the last thing one of them reported.
            if let Some(work) = store.agent_work(&session) {
                return working_with(&work);
            }
            store
                .live(&session)
                .and_then(|l| l.status)
                .unwrap_or_else(|| "Working".into())
        }
    });
    // The tools so far: a count at the row's end that opens to each, in
    // place (what the reply keeps once done).
    // One read of them, equal while they stay the same: the open list is
    // drawn again only when a tool starts or ends.
    let so_far = {
        let session = session.clone();
        let tools = computed(move || {
            store
                .live(&session)
                .map(|l| (l.tools, 0, l.calls))
                .unwrap_or_default()
        });
        move || tools.get()
    };
    let count = computed(move || so_far().0.len());
    let open = signal(untracked(|| store.activity_mode()) == ActivityMode::Expanded);
    view()
        .gap_2()
        .child(when(
            move || streamed.with(|s| !s.is_empty()),
            move || markdown(move || streamed.get().into(), || true),
        ))
        // One row under the reply so far: that it is alive and what it is
        // doing, then how many tools. Stop is the composer's button.
        .child(
            view()
                .flex_row()
                .items_center()
                .gap_2()
                .min_h(px(ui::fit::row() - 8.0))
                .child(
                    view()
                        .flex_1()
                        .min_w(px(0.0))
                        .child(working(move || status.get())),
                )
                .child(when(
                    move || count.get() > 0,
                    move || {
                        ui::count_toggle(
                            move || match count.get() {
                                1 => "1 tool".to_owned(),
                                n => format!("{n} tools"),
                            },
                            open,
                        )
                        .accessibility_label("Tools so far")
                        .flex_shrink(0.0)
                    },
                )),
        )
        .child(ui::unfold(open, move || tool_list(so_far)))
}

fn composer(store: Store, session: Option<String>) -> View {
    let draft_key = {
        let session = session.clone();
        computed(move || DraftKey::Conversation(session.clone()))
    };
    // At least one line: shorter, the browser shows a scroll bar for the
    // rest of it (a phone's line is 24 pt).
    let height = signal(ui::fit::read_lh());
    let online = move || store.is_online();
    let new_conversation = session.is_none();
    let can_send = move || {
        online()
            && !store.needs_project()
            // A new conversation is started once: Send waits for the daemon
            // to accept the first message.
            && !(new_conversation && store.is_starting())
            && (!store.draft().trim().is_empty()
                || store
                    .draft_files(draft_key)
                    .iter()
                    .any(|f| matches!(f.state, DraftFileState::Ready(_))))
    };
    let running = {
        let session = session.clone();
        computed(move || session.as_deref().is_some_and(|id| store.is_running(id)))
    };
    let is_code = {
        let session = session.clone();
        computed(move || match &session {
            Some(id) => store.is_coding(id),
            None => store.new_is_code(),
        })
    };
    let target_view = {
        let session = session.clone();
        computed(move || store.composer_target_view(session.as_deref(), is_code.get()))
    };
    let ongoing = session.is_some();
    let field = element_ref();
    let dragging = signal(false);
    // Enter's steer, held a moment so ⌘↩ can make it a queue instead.
    let steer_pending = stored(false);
    let owner = Owner::current();
    let touch = matches!(
        idiom(),
        nsh_core::platform::Idiom::Phone | nsh_core::platform::Idiom::Pad
    );
    let terminal = idiom() == nsh_core::platform::Idiom::Terminal;
    // While the conversation works, Enter adds the message to the work and
    // Mod+Enter queues it for after; Up on an empty composer brings back
    // the last message sent here. Only while its page shows: a kept
    // conversation's page, hidden, takes no keys.
    let keys = ui::while_shown(move || {
        on_key_with(
            "mod+enter",
            KeyOptions {
                when: nsh_core::keymap::When::Always,
                ..KeyOptions::default()
            },
            move |_| {
                let tv = target_view.get_untracked();
                if tv.working {
                    steer_pending.replace(false);
                    if tv.accepts_mid_run {
                        store.submit_placed(Some(MidRun::Queue));
                    } else {
                        store.submit();
                    }
                } else if running.get_untracked() {
                    // The field's own submit (see `on_submit`) does not send it.
                    steer_pending.replace(false);
                    store.submit_placed(Some(other_placement(store)));
                } else {
                    store.submit();
                }
            },
        );
        on_key_with(
            "up",
            KeyOptions {
                when: nsh_core::keymap::When::Always,
                pass_through: true,
                ..KeyOptions::default()
            },
            move |_| {
                store.recall_last();
            },
        );
    });
    // Back to the composer when a conversation is picked or a pane
    // closes: typing goes here, not to a list that is gone (a phone keeps
    // its keyboard down until the composer is tapped).
    if !touch {
        effect(move || {
            if store.composer_focus() > 0 {
                untracked(|| field.focus());
            }
        });
        // A kept page shown again: typing goes here, as on a page just
        // built (its field's auto-focus).
        let was_shown = std::cell::Cell::new(untracked(ui::page_shown));
        effect(move || {
            let shown = ui::page_shown();
            if shown && !was_shown.replace(shown) {
                untracked(|| field.focus());
            }
        });
    }
    // A new conversation the owner started: they asked to write, so the
    // keyboard comes up on a phone too. A composer built for it takes the
    // focus as it appears; one already on screen (a new conversation
    // started from a new one) when asked. A composer going away with
    // another conversation leaves the ask to the new one.
    let raise_now = session.is_none() && untracked(|| store.keyboard_wanted());
    {
        let own = session.clone();
        // Asks from before this composer was built are not its own.
        let seen = untracked(|| store.keyboard_ask());
        effect(move || {
            if store.keyboard_ask() == seen {
                return;
            }
            untracked(|| {
                if store.selected_untracked() == own && store.take_keyboard() {
                    // Not there yet (built in this same change): its
                    // auto-focus takes it.
                    field.focus();
                }
            });
        });
    }
    // A sent message put back to change: the owner asked to write, so the
    // keyboard comes up on a phone too.
    effect(move || {
        if store.composer_edit() > 0 {
            untracked(|| field.focus());
        }
    });
    let slash = computed(move || store.slash_matches());
    // A chat's messages from here also go to the chat itself.
    let chat_note = session
        .as_deref()
        .filter(|id| untracked(|| store.source(id)) != crate::store::Source::App)
        .map(|id| untracked(|| store.place(id)));
    // Telegram, Discord or Slack: its mark leads the note, which names the
    // bot without the platform.
    let chat_glyph = session
        .as_deref()
        .and_then(|id| untracked(|| store.channel(id)))
        .and_then(|channel| ui::platform_glyph(&channel))
        .filter(|_| chat_note.is_some());
    let chat_note = chat_note.map(|place| match chat_glyph {
        Some(_) => format!(
            "Also posted in {}",
            place
                .split_once(" · ")
                .map_or(place.as_str(), |(_, rest)| rest)
        ),
        None => format!("Also posted in {place}"),
    });
    let has_chat_note = chat_note.is_some();
    // A phone's composer sits close to the conversation and the screen's
    // foot: every point it takes is a point of reading gone.
    let (pad_top, pad_bottom) = if touch { (4.0, 8.0) } else { (8.0, 16.0) };
    view()
        .child(keys)
        .items_center()
        .px_4()
        .pb(px(pad_bottom))
        .pt(px(pad_top))
        .child(when(
            move || slash.with(|m| !m.is_empty()),
            move || slash_list(store, slash),
        ))
        .child(match session.clone() {
            Some(id) => queued_list(store, id),
            None => view(),
        })
        // No model to answer here: how to connect one, above the draft.
        .child(
            crate::features::connect_model::panel(store, session.clone())
                .w_full()
                .max_w(px(size::COLUMN)),
        )
        .child(
            ui::surface()
                .test_id("composer")
                // No fill of its own in dark: a box of the page's colour
                // drawn by its edge, as the field it is (a filled slab read
                // as a black block under the conversation).
                .bg(colors::COMPOSER)
                .w_full()
                .max_w(px(size::COLUMN))
                .p(px(if touch { 4.0 } else { 6.0 }))
                .gap(px(if touch { 0.0 } else { 4.0 }))
                .focus_within(|s| s.border_color(colors::ACCENT))
                // Files dragged from the desktop attach where they are let
                // go; the border says so while they are over it.
                .border_color(move || {
                    if dragging.get() {
                        colors::ACCENT
                    } else {
                        colors::EDGE
                    }
                })
                .on_file_drag_enter(move |drag: &FileDragEvent| {
                    if store.takes_files() && !drag.uris.is_empty() {
                        dragging.set(true);
                    }
                })
                .on_file_drag_leave(move || dragging.set(false))
                .on_file_drop(move |drop: &FileDropEvent| {
                    dragging.set(false);
                    if store.takes_files() {
                        attach_dropped(
                            store,
                            draft_key.get_untracked(),
                            drop.uris.clone(),
                            drop.mime_types.clone(),
                        );
                    }
                })
                .child(when(
                    move || dragging.get(),
                    || {
                        text("Drop to attach")
                            .px_1()
                            .text_size(px(ui::fit::meta()))
                            .text_color(colors::ACCENT)
                    },
                ))
                .child(draft_files(store, draft_key))
                .child(
                    input()
                        .element_ref(&field)
                        // A pasted picture (a screenshot) is attached; its
                        // text, if any, still goes in.
                        .on_paste(move |paste: &PasteEvent| {
                            if !store.takes_files() {
                                return;
                            }
                            for file in &paste.files {
                                store.attach_file(
                                    draft_key.get_untracked(),
                                    file.name.clone(),
                                    file.mime.clone(),
                                    &file.data,
                                );
                            }
                        })
                        .value(move || store.draft())
                        .on_change(move |text: &str| store.set_draft(text.to_owned()))
                        .multiline(true)
                        // Phones keep Return for new lines; Send sends.
                        .submit_behavior(if touch {
                            SubmitBehavior::Newline
                        } else {
                            SubmitBehavior::Submit
                        })
                        .on_submit(move |_: &str| {
                            let tv = target_view.get_untracked();
                            if tv.working {
                                // A browser's field submits on ⌘↩ too, before
                                // the Queue shortcut hears it: wait a moment
                                // for the shortcut to claim it.
                                steer_pending.replace(true);
                                owner.run(|| {
                                    spawn(async move {
                                        timer(std::time::Duration::from_millis(40)).await;
                                        if steer_pending.replace(false) {
                                            store.submit();
                                        }
                                    })
                                });
                            } else if running.get_untracked() {
                                // A browser's field submits on ⌘↩ too, before
                                // the Queue shortcut hears it: wait a moment
                                // for the shortcut to claim it.
                                steer_pending.replace(true);
                                owner.run(|| {
                                    spawn(async move {
                                        timer(std::time::Duration::from_millis(40)).await;
                                        if steer_pending.replace(false) {
                                            store.submit_placed(Some(enter_placement(store)));
                                        }
                                    })
                                });
                            } else {
                                store.submit();
                            }
                        })
                        // A phone would raise its keyboard over the page,
                        // unless the owner just started this conversation.
                        .auto_focus(!touch || raise_now)
                        // A drop of a few seconds is not news: the field
                        // reads as usual, and what is sent goes on reconnect.
                        .placeholder(move || match store.felt() {
                            Felt::Online if store.needs_project() => {
                                "Choose a project first".to_owned()
                            }
                            Felt::Online => {
                                // The field says what to write here (and, when
                                // addressing a coding-agent session, what
                                // sending will do).
                                let files = store.draft_files(draft_key);
                                let tv = target_view.get();
                                let ask = if files.iter().any(|f| f.marked_from.is_some()) {
                                    "Say what to do with the marked part".to_owned()
                                } else if !files.is_empty() {
                                    "Say what to do with it, or just send".to_owned()
                                } else if let Some(hint) = tv.hint {
                                    hint
                                } else if running.get() {
                                    "Add to the work or queue what's next".to_owned()
                                } else if ongoing {
                                    "Reply".to_owned()
                                } else if store.new_is_code() {
                                    "Describe the change, fix or task".to_owned()
                                } else {
                                    "Ask anything, or tell it what to do".to_owned()
                                };
                                // A phone's field is narrow: the hint about
                                // commands is the list that `/` brings.
                                if touch {
                                    ask
                                } else {
                                    format!("{ask} (/ for commands)")
                                }
                            }
                            Felt::Connecting | Felt::NeedsPairing | Felt::NoDaemon => {
                                "Connecting to the daemon…".to_owned()
                            }
                            // Short enough for a phone's field: what is
                            // written now still sends on reconnect.
                            Felt::Reconnecting => "Reconnecting…".to_owned(),
                            Felt::Down { .. } => "Offline: sends once it's back".to_owned(),
                        })
                        .placeholder_color(|| color(colors::FAINT))
                        .caret_color(|| color(colors::ACCENT))
                        .selection_color(|| color(colors::ACCENT))
                        .on_content_size_change(move |size: &nsh_core::geometry::Size<Points>| {
                            height.set(size.height.0.clamp(ui::fit::read_lh(), 180.0));
                        })
                        // A phone's line is tall already (25 pt): less
                        // padding round it keeps an empty box short.
                        .h(move || px(height.get() + if touch { 8.0 } else { 16.0 }))
                        .px(px(8.0))
                        .py(px(if touch { 4.0 } else { 8.0 }))
                        .text_size(px(ui::fit::read()))
                        .line_height(px(ui::fit::read_lh()))
                        .text_color(colors::TEXT)
                        .label("Message"),
                )
                .child(
                    view()
                        .w_full()
                        .min_w(px(0.0))
                        .flex_row()
                        .items_center()
                        .gap(px(if touch { 2.0 } else { 4.0 }))
                        .child(attach_button(store, terminal, draft_key))
                        .child(dictation(store, terminal))
                        // Recipient / model chip: keep visible on phones too
                        // whenever addressing a session so the owner always
                        // sees who gets their message.
                        .child(when(
                            move || !(touch && running.get() && !target_view.get().shows_recipient),
                            {
                                let session = session.clone();
                                move || super::model_picker::model_picker(store, session.clone())
                            },
                        ))
                        .child(when(
                            move || chat_glyph.is_some() && !running.get() && !terminal,
                            move || {
                                ui::icon(chat_glyph.unwrap_or(Glyph::Chat))
                                    .text_color(colors::FAINT)
                                    .role(AccessibilityRole::Image)
                                    .label(chat_glyph.map_or("", |g| g.platform_name()))
                            },
                        ))
                        .child(
                            text(move || {
                                let tv = target_view.get();
                                match (running.get(), touch) {
                                    // A phone's buttons say it: Stop while the
                                    // box is empty; Send and Queue once typed.
                                    (true, true) => String::new(),
                                    (true, false) if tv.working && !tv.accepts_mid_run => {
                                        let stops = if terminal {
                                            format!("Esc or {} stops", key_label("mod+c"))
                                        } else {
                                            "Esc stops".to_owned()
                                        };
                                        format!("Enter queues after it finishes · {stops}")
                                    }
                                    (true, false) => {
                                        let (enter, other) = if store.enter_queues() {
                                            ("after", "now")
                                        } else {
                                            ("now", "after")
                                        };
                                        let stops = if terminal {
                                            format!("Esc or {} stops", key_label("mod+c"))
                                        } else {
                                            "Esc stops".to_owned()
                                        };
                                        format!(
                                            "Enter sends {enter} · {} {other} · {stops}",
                                            key_label("mod+enter")
                                        )
                                    }
                                    (false, true) => chat_note.clone().unwrap_or_default(),
                                    // Terminals rarely send Shift+Enter; Alt+Enter
                                    // works in all of them.
                                    (false, false) if terminal => {
                                        format!(
                                            "Enter to send · {} for a new line",
                                            key_label("alt+enter")
                                        )
                                    }
                                    (false, false) => match &chat_note {
                                        Some(note) => format!("{note} · Enter to send"),
                                        None => {
                                            "Enter to send · Shift+Enter for a new line".to_owned()
                                        }
                                    },
                                }
                            })
                            .truncate()
                            .flex_1()
                            .min_w(px(0.0))
                            .px(px(if !touch {
                                8.0
                            } else if has_chat_note {
                                4.0
                            } else {
                                0.0
                            }))
                            .text_size(px(ui::fit::meta()))
                            .text_color(colors::FAINT),
                        )
                        .child(when(
                            // Once there is something to send (hidden when
                            // addressing a working agent that always queues).
                            move || {
                                let tv = target_view.get();
                                can_send()
                                    && ((tv.working && tv.accepts_mid_run)
                                        || (!tv.working && running.get()))
                            },
                            move || {
                                // The other way: Queue, or Now when Enter queues.
                                view().child(dynamic(move || {
                                    let tv = target_view.get();
                                    let queues = !tv.working && store.enter_queues();
                                    Some(untracked(move || {
                                        let (label, name) = if queues {
                                            ("Send now", "Send now: the running work reads it")
                                        } else {
                                            ("Queue", "Queue: send after the running work")
                                        };
                                        let btn = ui::row_action(label, move || {
                                            if tv.working {
                                                store.submit_placed(Some(MidRun::Queue));
                                            } else {
                                                store.submit_placed(Some(other_placement(store)));
                                            }
                                        })
                                        .disabled(move || !can_send())
                                        .accessibility_label(name);
                                        if touch { btn.px(px(10.0)) } else { btn }
                                    }))
                                }))
                            },
                        ))
                        // While it works and the box is empty, the round
                        // button stops it (where Send was: where the thumb
                        // is); typing turns it back into Send.
                        .child(
                            when(
                                {
                                    let session = session.clone();
                                    move || {
                                        running.get()
                                            && !can_send()
                                            && session
                                                .as_deref()
                                                .is_some_and(|id| !store.is_stopping(id))
                                    }
                                },
                                {
                                    let session = session.clone();
                                    move || {
                                        let id = session.clone().unwrap_or_default();
                                        let stop = move || {
                                            haptic(nsh_core::Haptic::Impact(
                                                nsh_core::HapticImpact::Light,
                                            ));
                                            store.stop_from_composer(&id)
                                        };
                                        if terminal {
                                            ui::btn_icon(
                                                Glyph::Stop,
                                                "Stop",
                                                Variant::Primary,
                                                ui::Size::Sm,
                                                stop,
                                            )
                                        } else {
                                            ui::icon_btn_primary(Glyph::Stop, "Stop", stop)
                                        }
                                    }
                                },
                            )
                            .otherwise(move || {
                                {
                                    let send = move || {
                                        // A phone answers the press (nothing elsewhere).
                                        haptic(nsh_core::Haptic::Impact(
                                            nsh_core::HapticImpact::Light,
                                        ));
                                        if target_view.get_untracked().working {
                                            store.submit();
                                        } else if running.get_untracked() {
                                            store.submit_placed(Some(enter_placement(store)));
                                        } else {
                                            store.submit();
                                        }
                                    };
                                    // The arrow alone says Send; a terminal's
                                    // glyph needs the word.
                                    if terminal {
                                        ui::btn_icon(
                                            Glyph::Send,
                                            "Send",
                                            Variant::Primary,
                                            ui::Size::Sm,
                                            send,
                                        )
                                    } else {
                                        ui::icon_btn_primary(Glyph::Send, "Send", send)
                                    }
                                }
                                .disabled(move || !can_send())
                                .accessibility_label(move || {
                                    Some(SharedString::from(
                                        if running.get() && store.enter_queues() {
                                            "Send after the running work"
                                        } else if running.get() {
                                            "Send now: the running work reads it"
                                        } else {
                                            "Send"
                                        },
                                    ))
                                })
                            }),
                        ),
                ),
        )
}

/// Where Enter (and Send) puts a message while the agent works.
fn enter_placement(store: Store) -> MidRun {
    if store.enter_queues() {
        MidRun::Queue
    } else {
        MidRun::Steer
    }
}

/// Where ⌘↩ (and the second button) puts it: the other way.
fn other_placement(store: Store) -> MidRun {
    if store.enter_queues() {
        MidRun::Steer
    } else {
        MidRun::Queue
    }
}

/// Messages sent to wait for the running work, above the composer: each
/// can be edited in place or taken out until the agent takes it.
fn queued_list(store: Store, session: String) -> View {
    let items = {
        let session = session.clone();
        computed(move || store.queued(&session))
    };
    let editing = signal(None::<u64>);
    let draft = signal(String::new());
    view()
        .w_full()
        .max_w(px(size::COLUMN))
        .gap_1()
        .pb_1()
        .child(when(
            move || !items.with(Vec::is_empty),
            || ui::section_label("Waiting to send"),
        ))
        .child(each(
            items,
            |m| m.id,
            move |message, _| {
                let id = message.with_untracked(|m| m.id);
                // Still on its way to the daemon: nothing there to change yet.
                let sending = aidaemon_client_core::client::is_sending_queued(id);
                let (save_session, remove_session) = (session.clone(), session.clone());
                view().child(
                    when(
                        move || editing.get() == Some(id),
                        move || {
                            let save_session = save_session.clone();
                            view()
                                .gap_1()
                                .child(ui::area("What to send", draft).label("Waiting message"))
                                .child(
                                    view()
                                        .flex_row()
                                        .gap_1()
                                        .child(ui::btn(
                                            "Save",
                                            Variant::Primary,
                                            ui::Size::Sm,
                                            move || {
                                                editing.set(None);
                                                store.edit_queued(
                                                    &save_session,
                                                    id,
                                                    Some(draft.get_untracked()),
                                                );
                                            },
                                        ))
                                        .child(ui::row_action("Cancel", move || editing.set(None))),
                                )
                        },
                    )
                    .otherwise(move || {
                        let remove_session = remove_session.clone();
                        let now_session = remove_session.clone();
                        ui::surface()
                            .flex_row()
                            .items_center()
                            .gap_2()
                            .px_3()
                            .py_1()
                            .child(ui::icon(Glyph::Clock).text_color(colors::FAINT))
                            // Read by the running work, or run after it.
                            .child(dynamic(move || {
                                let after = message.with(|m| m.after);
                                Some(untracked(move || {
                                    if sending {
                                        return ui::with_hint(
                                            "On its way to AIDaemon",
                                            ui::badge("Sending", ui::Tone::Neutral),
                                        );
                                    }
                                    ui::with_hint(
                                        if after {
                                            "Runs as its own turn when the work ends"
                                        } else {
                                            "The running work reads it at its next step"
                                        },
                                        ui::badge(
                                            if after { "After" } else { "Now" },
                                            if after {
                                                ui::Tone::Neutral
                                            } else {
                                                ui::Tone::Accent
                                            },
                                        ),
                                    )
                                }))
                            }))
                            .child(
                                text(move || message.with(|m| m.text.clone()))
                                    .flex_1()
                                    .min_w(px(0.0))
                                    .number_of_lines(2)
                                    .text_size(px(ui::fit::small()))
                                    .text_color(colors::MUTED),
                            )
                            // A message waiting for its own turn can be given
                            // to the running work instead: read at its next
                            // step, nothing it is doing interrupted.
                            .child(when(
                                move || {
                                    !sending
                                        && message.with(|m| m.after)
                                        && store.can_send_queued_now()
                                },
                                move || {
                                    let now_session = now_session.clone();
                                    ui::with_hint(
                                        "The running work reads it at its next step",
                                        ui::row_action("Send now", move || {
                                            store.send_queued_now(&now_session, id)
                                        }),
                                    )
                                },
                            ))
                            .child(when(
                                move || !sending,
                                move || {
                                    let remove_session = remove_session.clone();
                                    view()
                                        .flex_row()
                                        .items_center()
                                        .gap_2()
                                        .child(ui::row_action("Edit", move || {
                                            draft.set(message.with_untracked(|m| m.text.clone()));
                                            editing.set(Some(id));
                                        }))
                                        .child(ui::icon_btn(
                                            Glyph::Close,
                                            "Remove from the queue",
                                            ui::Size::Sm,
                                            move || store.edit_queued(&remove_session, id, None),
                                        ))
                                },
                            ))
                    }),
                )
            },
        ))
}

/// The slash commands completing what is typed. Tab takes the first.
fn slash_list(store: Store, matches: Memo<Vec<aidaemon_client_protocol::SlashCommand>>) -> View {
    let tab = ui::while_shown(move || {
        on_key_with(
            "tab",
            KeyOptions {
                when: nsh_core::keymap::When::Always,
                ..KeyOptions::default()
            },
            move |_| {
                if let Some(first) = matches.with_untracked(|m| m.first().cloned()) {
                    store.complete_slash(&first.name);
                }
            },
        );
    });
    ui::surface()
        .child(tab)
        .w_full()
        .max_w(px(size::COLUMN))
        .mb_1()
        .p_1()
        .child(each(
            move || matches.get(),
            |c: &aidaemon_client_protocol::SlashCommand| c.name.clone(),
            move |c, index| {
                let name = c.get_untracked().name.clone();
                let description = c.get_untracked().description.clone();
                let pick = name.clone();
                ui::row(|| false, move || store.complete_slash(&pick))
                    .accessibility_label(format!("/{name}: {description}"))
                    .child(ui::code(format!("/{name}")))
                    .child(
                        text(description)
                            .flex_1()
                            .number_of_lines(1)
                            .text_size(px(ui::fit::small()))
                            .text_color(colors::MUTED),
                    )
                    .child(when(move || index.get() == 0, || ui::kbd("Tab")))
            },
        ))
}

/// Attaches files dropped from the desktop: read off the engine's thread,
/// each by its name, as the paperclip's are. Directories and files that
/// cannot be read say so.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn attach_dropped(store: Store, draft: DraftKey, uris: Vec<String>, mimes: Vec<String>) {
    spawn(async move {
        let read = background(async move {
            uris.iter()
                .zip(mimes.iter().chain(std::iter::repeat(&String::new())))
                .map(|(uri, mime)| {
                    let path = file_path(uri);
                    let name = std::path::Path::new(&path)
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_else(|| path.clone());
                    let bytes = std::fs::metadata(&path)
                        .ok()
                        .filter(|m| m.is_file())
                        .and_then(|_| std::fs::read(&path).ok());
                    (name, mime.clone(), bytes)
                })
                .collect::<Vec<_>>()
        })
        .await
        .unwrap_or_default();
        for (name, mime, bytes) in read {
            match bytes {
                Some(bytes) => {
                    let mime = if mime.is_empty() {
                        "application/octet-stream".to_owned()
                    } else {
                        mime
                    };
                    store.attach_file(draft.clone(), name, mime, &bytes)
                }
                None => store.say(format!(
                    "{name} could not be attached (a folder, or unreadable)"
                )),
            }
        }
    });
}

/// Paperclip menu for attaching camera photos, pictures, or files.
pub(crate) fn attach_button(store: Store, terminal: bool, draft_key: Memo<DraftKey>) -> View {
    view().child(when(
        move || !terminal && store.takes_files(),
        move || {
            let mut ways = Vec::new();
            if untracked(|| store.takes_pictures()) {
                ways.push(ui::MenuAction::new("Take a picture", move || {
                    store.take_picture(draft_key.get_untracked())
                }));
            }
            ways.push(ui::MenuAction::new("Pictures", move || {
                store.pick_pictures(draft_key.get_untracked())
            }));
            ways.push(ui::MenuAction::new("Files", move || {
                store.pick_files(draft_key.get_untracked())
            }));
            ui::press_menu(Glyph::Attach, "Attach", ways)
        },
    ))
}

/// The browser hands no paths: nothing to read.
#[cfg(target_arch = "wasm32")]
pub(crate) fn attach_dropped(
    _store: Store,
    _draft: DraftKey,
    _uris: Vec<String>,
    _mimes: Vec<String>,
) {
}

/// The local path of a `file:` URL, its `%XX` escapes decoded.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
fn file_path(uri: &str) -> String {
    let rest = uri.strip_prefix("file://").unwrap_or(uri);
    // `file://localhost/…` and `file:///…` both name a local path.
    let rest = rest.strip_prefix("localhost").unwrap_or(rest);
    // Windows: `/C:/…` is `C:/…`.
    let rest = match rest.as_bytes() {
        [b'/', drive, b':', ..] if drive.is_ascii_alphabetic() => &rest[1..],
        _ => rest,
    };
    let bytes = rest.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let Ok(byte) = u8::from_str_radix(&rest[i + 1..i + 3], 16)
        {
            out.push(byte);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// The microphone: speaking writes into the composer, after what is
/// already there, as the platform's recognizer hears it. Pressing it again
/// stops listening (the last words are kept). Shown only where speech can
/// be recognized: the platform's recognizer, or the browser's.
fn dictation(store: Store, terminal: bool) -> View {
    dictation_for(
        store,
        terminal,
        move || store.draft(),
        move |text| store.set_draft(text),
        move || store.last_sent(),
    )
}

/// Shared speech-to-text button bound to any composer's draft reader, writer,
/// and send counter (so sending clears and stops an active dictation session).
pub(crate) fn dictation_for(
    store: Store,
    terminal: bool,
    read_draft: impl Fn() -> String + Copy + 'static,
    write_draft: impl Fn(String) + Copy + 'static,
    send_tick: impl Fn() -> u64 + Copy + 'static,
) -> View {
    use std::{
        cell::{Cell, RefCell},
        rc::Rc,
    };

    use crate::link::Listening;
    use nsh_extra::speech::{SpeechEvent, SpeechRequest};

    let available = signal(false);
    if !terminal {
        spawn(async move { available.set(crate::link::can_listen().await) });
    }
    let listening = signal(false);
    let session: Stored<Option<Rc<RefCell<Listening>>>> = stored(None);
    // Set when a send takes the draft: the session ends, and what the
    // recognizer still reports is dropped, so it never refills the cleared
    // composer.
    let sent: Stored<Option<Rc<Cell<bool>>>> = stored(None);
    let seen_send = Cell::new(untracked(send_tick));
    effect(move || {
        let at = send_tick();
        if at == seen_send.replace(at) {
            return;
        }
        untracked(|| {
            sent.with(|s| {
                if let Some(s) = s {
                    s.set(true)
                }
            });
            session.with(|s| {
                if let Some(s) = s {
                    s.borrow().stop()
                }
            });
            listening.set(false);
        });
    });
    // The session outlives the button pressed to start it (the button
    // becomes Stop): it runs under the composer.
    let owner = Owner::current();
    let press = move || {
        if listening.get_untracked() {
            // The recognizer finishes what it heard, then the session ends.
            session.with(|s| {
                if let Some(s) = s {
                    s.borrow().stop()
                }
            });
            return;
        }
        let before = read_draft();
        let lead = if before.trim().is_empty() {
            String::new()
        } else {
            format!("{} ", before.trim_end())
        };
        let running = Rc::new(RefCell::new(Listening::start(SpeechRequest::default())));
        let dropped = Rc::new(Cell::new(false));
        session.replace(Some(running.clone()));
        sent.replace(Some(dropped.clone()));
        listening.set(true);
        owner.run(|| {
            spawn(async move {
                let mut dictated = Dictated::new(lead);
                loop {
                    let event = std::future::poll_fn(|cx| running.borrow_mut().poll_next(cx)).await;
                    match event {
                        Some(SpeechEvent::Result { .. }) if dropped.get() => {}
                        Some(SpeechEvent::Result { text, .. }) => {
                            let draft = dictated.write(&read_draft(), &text);
                            write_draft(draft)
                        }
                        Some(SpeechEvent::End { error }) => {
                            if let Some(note) = error.and_then(speech_note) {
                                store.say(note);
                            }
                            break;
                        }
                        None => break,
                        Some(_) => {}
                    }
                }
                // A newer session may have started after a send ended this one.
                if session.with(|s| s.as_ref().is_some_and(|s| Rc::ptr_eq(s, &running))) {
                    session.replace(None);
                    sent.replace(None);
                    listening.set(false);
                }
            })
        });
    };
    view().child(when(
        move || available.get(),
        move || {
            view().child(dynamic(move || {
                let on = listening.get();
                let mic_size = if ui::touch() { Size::Sm } else { Size::Md };
                Some(untracked(move || {
                    if on {
                        ui::icon_btn(Glyph::Stop, "Stop listening", mic_size, press)
                            .text_color(colors::ACCENT)
                    } else {
                        ui::icon_btn(Glyph::Mic, "Speak instead of typing", mic_size, press)
                    }
                }))
            }))
        },
    ))
}

/// What dictation writes into the composer: the text that was there, then
/// what has been heard. The recognizer always reports the whole transcript
/// of the session, so when the draft is no longer what dictation last wrote
/// (the message was sent, or the owner typed) the draft as it is becomes the
/// new start and only words heard after that are added: a sent message never
/// comes back, and edits are kept.
struct Dictated {
    /// The draft before the words dictation adds.
    lead: String,
    /// How much of the transcript is already in `lead` (or was sent).
    heard: String,
    /// The draft dictation last wrote, and the transcript it wrote it from.
    written: Option<String>,
    written_transcript: String,
}

impl Dictated {
    fn new(lead: String) -> Self {
        Self {
            lead,
            heard: String::new(),
            written: None,
            written_transcript: String::new(),
        }
    }

    /// The draft once `transcript` (the whole session's, so far) is heard,
    /// given the draft as it is now.
    fn write(&mut self, draft: &str, transcript: &str) -> String {
        if self.written.as_deref().is_some_and(|w| w != draft) {
            // Changed outside dictation: keep it, and start after it.
            self.lead = if draft.trim().is_empty() {
                String::new()
            } else {
                format!("{} ", draft.trim_end())
            };
            self.heard = self.written_transcript.clone();
        }
        let new = after_heard(transcript, &self.heard);
        let text = format!("{}{}", self.lead, new.trim_start());
        self.written_transcript = transcript.to_string();
        self.written = Some(text.clone());
        text
    }
}

/// The words of `transcript` after `heard`, an earlier transcript of the
/// same session: as many words are skipped as `heard` had (the recognizer
/// may still revise words it had not settled, so their text can differ).
fn after_heard(transcript: &str, heard: &str) -> String {
    let skip = heard.split_whitespace().count();
    if skip == 0 {
        return transcript.to_string();
    }
    transcript
        .split_whitespace()
        .skip(skip)
        .collect::<Vec<_>>()
        .join(" ")
}

/// What to tell the owner when listening failed; nothing when it only
/// heard nothing.
fn speech_note(error: nsh_extra::speech::SpeechError) -> Option<&'static str> {
    use nsh_extra::speech::SpeechError;
    match error {
        SpeechError::NoSpeech => None,
        SpeechError::NotAllowed => Some(
            "The microphone or speech recognition is not allowed for AIDaemon in the system's settings",
        ),
        SpeechError::AudioCapture => Some("No microphone could be used"),
        SpeechError::LanguageNotSupported => Some("Speech in this language is not recognized here"),
        SpeechError::Network => {
            Some("Listening stopped: speech recognition could not reach its service")
        }
        _ => Some("Listening stopped: speech recognition failed"),
    }
}

#[cfg(test)]
mod dictation_tests {
    use super::Dictated;

    #[test]
    fn a_card_shows_an_excerpt_cut_at_a_line() {
        assert_eq!(super::excerpt("short", 600), "short");
        let long = format!("{}\n{}", "a".repeat(400), "b".repeat(400));
        assert_eq!(super::excerpt(&long, 600), format!("{}…", "a".repeat(400)));
    }

    #[test]
    fn words_follow_what_was_typed() {
        let mut d = Dictated::new("Note: ".into());
        assert_eq!(d.write("Note:", "buy"), "Note: buy");
        assert_eq!(d.write("Note: buy", "buy milk"), "Note: buy milk");
    }

    #[test]
    fn a_sent_message_does_not_come_back() {
        let mut d = Dictated::new(String::new());
        assert_eq!(d.write("", "commit the change"), "commit the change");
        // Sent: the composer is empty, the recognizer still has it all.
        assert_eq!(d.write("", "commit the change continue"), "continue");
        assert_eq!(
            d.write("continue", "commit the change continue please"),
            "continue please"
        );
    }

    #[test]
    fn the_last_result_after_sending_leaves_the_composer_empty() {
        let mut d = Dictated::new(String::new());
        d.write("", "hello there");
        // Stop after sending: the recognizer reports what it heard once more.
        assert_eq!(d.write("", "hello there"), "");
    }

    #[test]
    fn typing_while_listening_is_kept() {
        let mut d = Dictated::new(String::new());
        d.write("", "fix the");
        assert_eq!(d.write("fix the bug", "fix the mic"), "fix the bug mic");
    }

    #[test]
    fn a_revised_word_skips_by_words() {
        let mut d = Dictated::new(String::new());
        d.write("", "hello word");
        assert_eq!(d.write("", "hello world again"), "again");
    }
}

#[cfg(test)]
mod drop_tests {
    use super::file_path;

    #[test]
    fn file_urls_become_paths() {
        assert_eq!(file_path("file:///tmp/a%20b.png"), "/tmp/a b.png");
        assert_eq!(file_path("file://localhost/tmp/x"), "/tmp/x");
        assert_eq!(
            file_path("file:///C:/Users/synthetic/n%C3%A9.txt"),
            "C:/Users/synthetic/né.txt"
        );
        assert_eq!(file_path("file:///tmp/100%"), "/tmp/100%");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(id: &str, group: Option<&str>, started_at_ms: u64) -> RunSummary {
        serde_json::from_value(serde_json::json!({
            "id": id,
            "session_id": "app:synthetic",
            "label": id,
            "phase": "succeeded",
            "background": true,
            "started_at_ms": started_at_ms,
            "group": group,
        }))
        .expect("a run")
    }

    fn reply(at: u64) -> Row {
        Row::Assistant(format!("reply {at}"), at, Vec::new(), false, false, None)
    }

    /// Requests its agents answered (no reply of their own) sit before the
    /// owner's next message in the order they started, however many.
    #[test]
    fn answered_requests_before_one_message_keep_their_order() {
        let runs = [run("a", Some("task-a"), 110), run("b", Some("task-b"), 120)];
        let mut rows = vec![
            Row::User("first".into(), 100, Vec::new(), None),
            Row::User("next".into(), 300, Vec::new(), None),
        ];
        let tail = place_runs(&mut rows, &runs);
        assert!(tail.is_empty());
        let keys: Vec<&str> = rows
            .iter()
            .filter_map(|row| match row {
                Row::Runs { key, .. } => Some(key.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(keys, vec!["task-a", "task-b"]);
        assert!(matches!(rows.last(), Some(Row::User(text, ..)) if text == "next"));
    }

    /// A team's runs (the lead and the agents it delegated to) are one
    /// group, whatever request started each.
    #[test]
    fn a_teams_runs_are_one_group() {
        let member = |id: &str, peer: &str| {
            let mut run = run(id, None, 100);
            run.team = Some(aidaemon_client_protocol::RunTeam {
                tree: "tree-1".into(),
                peer: peer.into(),
                lead_run: Some("lead".into()),
            });
            run
        };
        let lead = member("lead", aidaemon_client_protocol::TEAM_LEAD);
        let peer = member("peer", "peer-1");
        assert_eq!(run_key(&lead), run_key(&peer));
        assert!(super::super::team::is_exchange_key(&run_key(&lead)));
        assert_eq!(run_key(&run("alone", None, 1)), "alone");
    }

    /// An exchange the owner had with an agent directly lives in its
    /// thread: its message, its activity line and its run's row leave the
    /// conversation, which counts the thread's replies; aidaemon's own
    /// delegation stays.
    #[test]
    fn an_owner_follow_up_lives_in_its_agents_thread() {
        let mut follow = run("follow", Some("task-2"), 310);
        follow.thread = Some("first".into());
        follow.asked = Some(aidaemon_client_protocol::RunAsked {
            text: "explain it".into(),
            by_owner: true,
        });
        let runs = [run("first", Some("task-1"), 110), follow];
        let activity = || Row::Activity(vec!["cli_agent".into()], 6, Vec::new());
        let first = Row::Runs {
            key: "task-1".into(),
            headed: true,
        };
        let rows = vec![
            Row::User("fix it".into(), 100, Vec::new(), None),
            activity(),
            first.clone(),
            Row::User("explain it".into(), 300, Vec::new(), None),
            activity(),
            Row::Runs {
                key: "task-2".into(),
                headed: true,
            },
            Row::User("and you, aidaemon?".into(), 400, Vec::new(), None),
        ];
        assert_eq!(
            threaded(rows, &runs),
            vec![
                Row::User("fix it".into(), 100, Vec::new(), None),
                activity(),
                first,
                Row::User("and you, aidaemon?".into(), 400, Vec::new(), None),
            ]
        );
        let (count, working, _, newest) = replies_of(&runs, "first").expect("a reply");
        assert_eq!((count, working, newest.as_str()), (1, None, "follow"));
        assert_eq!(replies_of(&runs, "follow"), None);
    }

    #[test]
    fn a_requests_runs_sit_under_the_reply_that_started_them() {
        let mut rows = vec![
            Row::User("first".into(), 100, Vec::new(), None),
            reply(200),
            Row::User("second".into(), 300, Vec::new(), None),
            reply(400),
            Row::User("third".into(), 500, Vec::new(), None),
        ];
        let tail = place_runs(
            &mut rows,
            &[
                run("a", Some("task-1"), 150),
                run("b", Some("task-1"), 160),
                run("c", None, 350),
                run("d", Some("task-3"), 550),
            ],
        );
        let runs = |key: &str| Row::Runs {
            key: key.into(),
            headed: true,
        };
        assert_eq!(rows[2], runs("task-1"));
        assert_eq!(rows[5], runs("c"));
        // The third request has no reply yet: its runs come at the end.
        assert_eq!(tail, vec!["task-3".to_string()]);
        assert_eq!(rows.len(), 7);
    }

    /// A request its agent answered has no reply: its runs sit before the
    /// owner's next message, not at the conversation's end.
    #[test]
    fn an_answer_only_request_s_runs_sit_before_the_next_message() {
        let mut rows = vec![
            Row::User("first".into(), 100, Vec::new(), None),
            Row::User("second".into(), 300, Vec::new(), None),
            reply(400),
        ];
        let tail = place_runs(&mut rows, &[run("a", Some("task-1"), 150)]);
        assert!(tail.is_empty());
        assert_eq!(
            rows[1],
            Row::Runs {
                key: "task-1".into(),
                headed: true,
            }
        );
        assert_eq!(rows[2], Row::User("second".into(), 300, Vec::new(), None));
    }

    /// Messages between conversations a run sent or got while it worked
    /// sit before its row, which ends with its answer, and its launch line
    /// still gives way to the row; one after the run ended stays after it.
    #[test]
    fn messages_between_conversations_sit_before_the_run_that_sent_them() {
        let launch = Row::Assistant(
            "Started in the background: x".into(),
            110,
            Vec::new(),
            true,
            false,
            None,
        );
        let other = || aidaemon_client_protocol::ConversationFrom {
            conversation: "app:synthetic-other".into(),
            label: "Other".into(),
            message: "cmsg-1".into(),
            in_reply_to: None,
        };
        let mut ran = run("a", Some("task-1"), 105);
        ran.ended_at_ms = Some(400);
        let mut rows = vec![
            Row::User("ask".into(), 100, Vec::new(), None),
            launch,
            Row::ToConversation("question".into(), 200, other()),
            Row::FromConversation("answer".into(), 300, other()),
            Row::FromConversation("later".into(), 500, other()),
        ];
        let tail = place_runs(&mut rows, &[ran]);
        assert!(tail.is_empty());
        let rows = without_launch_lines(rows);
        let shown: Vec<String> = rows
            .iter()
            .map(|row| match row {
                Row::User(text, ..)
                | Row::ToConversation(text, ..)
                | Row::FromConversation(text, ..)
                | Row::Assistant(text, ..) => text.clone(),
                Row::Runs { key, .. } => format!("runs:{key}"),
                _ => "other".into(),
            })
            .collect();
        assert_eq!(shown, ["ask", "question", "answer", "runs:task-1", "later"]);
    }

    #[test]
    fn a_launch_line_over_its_runs_gives_way_to_them() {
        let launch = Row::Assistant(
            "Started in the background: x".into(),
            200,
            Vec::new(),
            true,
            false,
            None,
        );
        let runs = Row::Runs {
            key: "task-1".into(),
            headed: true,
        };
        let rows = without_launch_lines(vec![
            Row::User("go".into(), 100, Vec::new(), None),
            launch.clone(),
            runs.clone(),
            // A launch line whose runs are not on record stays.
            launch.clone(),
            reply(300),
        ]);
        assert_eq!(
            rows,
            vec![
                Row::User("go".into(), 100, Vec::new(), None),
                runs,
                launch,
                reply(300)
            ]
        );
    }
}

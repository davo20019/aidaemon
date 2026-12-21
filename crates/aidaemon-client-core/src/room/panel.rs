//! The room's control panel: the conversation the owner is in (its messages,
//! to read), all of their conversations, and their Memory, Automations,
//! Settings and System, as a console's pages, with no rendering. Each page is what the
//! app's own page reads ([`Client::refresh_memories`] and the rest), shaped
//! as rows a console draws: a title, a line or two, a tone, a switch, and
//! the few things that may be done from a headset ([`PanelIntent`]).
//!
//! What may be done is narrow on purpose: open, archive or restore a
//! conversation, switch a yes/no setting, apply a
//! reload, pause, resume or run an automation, archive, restore or forget a
//! memory. Anything that needs typing (a key, a model, an instruction) is
//! the app's: a headset has no keyboard worth trusting with it. Every
//! intent is checked against what the page holds now, so the page can only
//! ask for what it was shown.

use aidaemon_client_protocol::{
    ApplyHow, AutomationChange, CheckStatus, PermissionLevel, RunOutcome, SettingKind,
    SettingsChange,
};
use serde::{Deserialize, Serialize};

use crate::Client;
use crate::client::{Read, SystemRead};
use crate::state::Line;

/// The most messages a conversation's page shows (the newest).
pub const MESSAGE_ROWS: usize = 40;

/// The most conversations listed (the most recent).
pub const CONVERSATION_ROWS: usize = 200;

/// The most memories a page lists (the newest first); the app lists all.
pub const MEMORY_ROWS: usize = 300;

/// A page of the panel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Tab {
    /// The conversation brought close, its messages newest first.
    Conversation,
    /// All of them.
    Conversations,
    Memory,
    Automations,
    Settings,
    System,
}

/// How a row, a stat or a page reads at a glance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Tone {
    Plain,
    Good,
    Busy,
    Warn,
    Bad,
    Muted,
}

/// Whether the page's read has come.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum Status {
    Loading,
    Ready,
    Failed { error: String },
}

/// A number or word at the top of a page.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Stat {
    pub label: String,
    pub value: String,
    pub tone: Tone,
}

/// One thing a row lets the owner do.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Action {
    pub label: String,
    pub intent: PanelIntent,
    /// It cannot be undone: the console asks for a second press.
    #[serde(skip_serializing_if = "is_false")]
    pub danger: bool,
}

/// One line of a page.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Row {
    pub id: String,
    pub title: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    /// Its detail is to be read whole, however long.
    #[serde(skip_serializing_if = "is_false")]
    pub whole: bool,
    /// Small print: where it came from, when, how it applies.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub meta: Option<String>,
    pub tone: Tone,
    /// A yes/no switch: its state now (pressing it asks for the other).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub switch: Option<Switch>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub actions: Vec<Action>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Switch {
    pub on: bool,
    pub intent: PanelIntent,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Section {
    pub title: String,
    pub rows: Vec<Row>,
}

/// A page as the console draws it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Page {
    pub tab: Tab,
    pub title: String,
    #[serde(flatten)]
    pub status: Status,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub stats: Vec<Stat>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub actions: Vec<Action>,
    pub sections: Vec<Section>,
}

/// What an automation may be asked from the panel (cancelling ends it for
/// good: that is asked in a conversation).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Run {
    Pause,
    Resume,
    RunNow,
}

/// What the owner's hand asks of the panel.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PanelIntent {
    /// Bring a conversation close, whether or not it has a place in the
    /// room now (the room's owner sees to that).
    Open {
        session: String,
    },
    /// Archive a conversation, or bring it back.
    Shelve {
        session: String,
        archived: bool,
    },
    Archive {
        memory: String,
    },
    Restore {
        memory: String,
    },
    Forget {
        memory: String,
    },
    Automation {
        id: String,
        run: Run,
    },
    Switch {
        key: String,
        on: bool,
    },
    Reload,
}

fn is_false(b: &bool) -> bool {
    !*b
}

/// Ask for a page's read (again): when it is opened, and now and then while
/// it shows.
pub fn open(client: &mut Client, tab: Tab) {
    match tab {
        // Kept up to date as they change.
        Tab::Conversation | Tab::Conversations => {}
        Tab::Memory => client.refresh_memories(),
        Tab::Automations => client.refresh_automations(),
        Tab::Settings => client.refresh_settings(),
        Tab::System => client.refresh_system(),
    }
}

/// The page as it is now; `close`: the conversation brought close.
pub fn page(client: &Client, tab: Tab, close: Option<&str>, now_ms: u64) -> Page {
    match tab {
        Tab::Conversation => conversation(client, close, now_ms),
        Tab::Conversations => conversations(client, now_ms),
        Tab::Memory => memory(client, now_ms),
        Tab::Automations => automations(client, now_ms),
        Tab::Settings => settings(client),
        Tab::System => system(client, now_ms),
    }
}

fn blank(tab: Tab, title: &str, status: Status) -> Page {
    Page {
        tab,
        title: title.into(),
        status,
        note: None,
        stats: Vec::new(),
        actions: Vec::new(),
        sections: Vec::new(),
    }
}

fn status_of<T>(read: &Read<T>) -> Status {
    match read {
        Read::Ready(_) => Status::Ready,
        Read::Failed(error) => Status::Failed {
            error: error.clone(),
        },
        _ => Status::Loading,
    }
}

/// "3 min ago", "2 h ago", "5 d ago".
pub fn ago(then_ms: u64, now_ms: u64) -> String {
    let s = now_ms.saturating_sub(then_ms) / 1000;
    match s {
        0..60 => "just now".into(),
        60..3600 => format!("{} min ago", s / 60),
        3600..86_400 => format!("{} h ago", s / 3600),
        _ => format!("{} d ago", s / 86_400),
    }
}

/// "in 3 min", "in 2 h", "in 5 d".
fn until(then_ms: u64, now_ms: u64) -> String {
    let s = then_ms.saturating_sub(now_ms) / 1000;
    match s {
        0..60 => "in under a minute".into(),
        60..3600 => format!("in {} min", s / 60),
        3600..86_400 => format!("in {} h", s / 3600),
        _ => format!("in {} d", s / 86_400),
    }
}

/// A key as words: `preferred_name` → "Preferred name".
fn words(key: &str) -> String {
    let spaced = key.replace(['_', '-', '.'], " ");
    let mut chars = spaced.trim().chars();
    match chars.next() {
        Some(first) => first.to_uppercase().chain(chars).collect(),
        None => String::new(),
    }
}

fn conversation(client: &Client, close: Option<&str>, now_ms: u64) -> Page {
    let Some(session) = close else {
        let mut page = blank(Tab::Conversation, "Conversation", Status::Ready);
        page.note = Some("Bring a conversation close to read it here.".into());
        return page;
    };
    let mut page = blank(Tab::Conversation, &client.title(session), Status::Ready);
    let rows = client
        .lines(session)
        .iter()
        .enumerate()
        .rev()
        .filter_map(|(n, line)| {
            let (who, text, at_ms, tone) = match line {
                Line::User { text, at_ms, .. } => ("You", text, *at_ms, Tone::Good),
                Line::Assistant { text, at_ms, .. } => ("AIDaemon", text, *at_ms, Tone::Plain),
                Line::FromConversation { text, at_ms, from } => {
                    (from.label.as_str(), text, *at_ms, Tone::Busy)
                }
                Line::Note { text, .. } => ("Note", text, 0, Tone::Muted),
                _ => return None,
            };
            Some(Row {
                id: format!("line:{n}"),
                title: who.to_string(),
                detail: Some(text.trim().to_string()).filter(|t| !t.is_empty()),
                whole: true,
                meta: (at_ms > 0).then(|| ago(at_ms, now_ms)),
                tone,
                switch: None,
                actions: Vec::new(),
            })
        })
        .filter(|row| row.detail.is_some())
        .take(MESSAGE_ROWS)
        .collect();
    page.sections = vec![Section {
        title: String::new(),
        rows,
    }];
    page
}

fn conversations(client: &Client, now_ms: u64) -> Page {
    let mut page = blank(Tab::Conversations, "Conversations", Status::Ready);
    let row = |id: String, archived: bool| {
        let working = client.is_turn_running(&id);
        let needs = client.needs_you(&id);
        let state = if needs {
            Some("needs you".to_string())
        } else {
            working.then(|| "working".to_string())
        };
        let open = Action {
            label: "Open".into(),
            intent: PanelIntent::Open {
                session: id.clone(),
            },
            danger: false,
        };
        let shelve = Action {
            label: if archived { "Restore" } else { "Archive" }.into(),
            intent: PanelIntent::Shelve {
                session: id.clone(),
                archived: !archived,
            },
            danger: false,
        };
        Row {
            title: client.title(&id),
            detail: None,
            whole: false,
            meta: Some(
                [state, client.last_activity(&id).map(|at| ago(at, now_ms))]
                    .into_iter()
                    .flatten()
                    .collect::<Vec<_>>()
                    .join(" · "),
            ),
            tone: if needs {
                Tone::Warn
            } else if working {
                Tone::Busy
            } else {
                Tone::Muted
            },
            switch: None,
            actions: if archived {
                vec![shelve]
            } else {
                vec![open, shelve]
            },
            id,
        }
    };
    let (archived, here): (Vec<String>, Vec<String>) = client
        .session_ids()
        .into_iter()
        .take(CONVERSATION_ROWS)
        .partition(|id| client.is_archived(id));
    for (title, ids, shelved) in [("", here, false), ("Archived", archived, true)] {
        if !ids.is_empty() {
            page.sections.push(Section {
                title: title.into(),
                rows: ids.into_iter().map(|id| row(id, shelved)).collect(),
            });
        }
    }
    page
}

fn memory(client: &Client, now_ms: u64) -> Page {
    let mut page = blank(Tab::Memory, "Memory", status_of(&client.memories));
    let Some(state) = client.memories.ready() else {
        return page;
    };
    let manage = client.can_manage_memories();
    let total = state.total.unwrap_or(state.items.len() as u64);
    page.stats = vec![
        Stat {
            label: "Remembered".into(),
            value: total.to_string(),
            tone: Tone::Plain,
        },
        Stat {
            label: "Archived".into(),
            value: state.archived.len().to_string(),
            tone: Tone::Muted,
        },
    ];
    let mut items: Vec<_> = state.items.iter().filter(|m| !m.archived).collect();
    items.sort_by_key(|m| std::cmp::Reverse(m.updated_ms));
    if items.len() > MEMORY_ROWS {
        page.note = Some(format!(
            "The newest {MEMORY_ROWS} of {}; the app shows them all.",
            items.len()
        ));
        items.truncate(MEMORY_ROWS);
    }
    // Grouped by category, the categories in the order of their newest.
    let mut sections: Vec<Section> = Vec::new();
    for item in items {
        let title = words(&item.category);
        let row = Row {
            id: item.id.clone(),
            title: words(&item.key),
            detail: Some(item.value.clone()),
            meta: Some(
                [item.source.clone(), ago(item.updated_ms, now_ms)]
                    .into_iter()
                    .filter(|s| !s.is_empty())
                    .collect::<Vec<_>>()
                    .join(" · "),
            ),
            tone: if item.overlaps_with.is_some() {
                Tone::Warn
            } else {
                Tone::Plain
            },
            whole: false,
            switch: None,
            actions: [
                manage.then(|| Action {
                    label: "Archive".into(),
                    intent: PanelIntent::Archive {
                        memory: item.id.clone(),
                    },
                    danger: false,
                }),
                Some(Action {
                    label: "Forget".into(),
                    intent: PanelIntent::Forget {
                        memory: item.id.clone(),
                    },
                    danger: true,
                }),
            ]
            .into_iter()
            .flatten()
            .collect(),
        };
        match sections.iter_mut().find(|s| s.title == title) {
            Some(section) => section.rows.push(row),
            None => sections.push(Section {
                title,
                rows: vec![row],
            }),
        }
    }
    if manage && !state.archived.is_empty() {
        sections.push(Section {
            title: "Archived".into(),
            rows: state
                .archived
                .iter()
                .map(|item| Row {
                    id: item.id.clone(),
                    title: words(&item.key),
                    detail: Some(item.value.clone()),
                    meta: Some(ago(item.updated_ms, now_ms)),
                    tone: Tone::Muted,
                    whole: false,
                    switch: None,
                    actions: vec![Action {
                        label: "Restore".into(),
                        intent: PanelIntent::Restore {
                            memory: item.id.clone(),
                        },
                        danger: false,
                    }],
                })
                .collect(),
        });
    }
    page.sections = sections;
    page
}

fn automations(client: &Client, now_ms: u64) -> Page {
    let mut page = blank(
        Tab::Automations,
        "Automations",
        status_of(&client.automations),
    );
    let Some(all) = client.automations.ready() else {
        return page;
    };
    let active = all.iter().filter(|a| a.status == "active").count();
    // A status is the daemon's own word for the automation's state (a
    // machine format, not prose).
    let failing = all
        .iter()
        .filter(|a| {
            a.status == "failed"
                || a.recent_runs
                    .first()
                    .is_some_and(|r| r.outcome == RunOutcome::Failed)
        })
        .count();
    page.stats = vec![
        Stat {
            label: "Active".into(),
            value: active.to_string(),
            tone: Tone::Good,
        },
        Stat {
            label: "Paused".into(),
            value: all
                .iter()
                .filter(|a| a.status == "paused")
                .count()
                .to_string(),
            tone: Tone::Muted,
        },
        Stat {
            label: "Failing".into(),
            value: failing.to_string(),
            tone: if failing > 0 { Tone::Bad } else { Tone::Muted },
        },
    ];
    let busy = client.automation_busy.as_deref();
    let rows = all
        .iter()
        .map(|a| {
            let last = a.recent_runs.first();
            let tone = match (a.status.as_str(), last.map(|r| r.outcome)) {
                (_, Some(RunOutcome::Running)) => Tone::Busy,
                ("failed", _) | (_, Some(RunOutcome::Failed)) => Tone::Bad,
                ("paused", _) => Tone::Muted,
                ("awaiting_input" | "pending_confirmation", _) => Tone::Warn,
                _ => Tone::Good,
            };
            let mut meta = vec![a.how_often.clone()];
            if let Some(next) = a.next_run_ms.filter(|_| a.status == "active") {
                meta.push(format!("next {}", until(next, now_ms)));
            }
            if let Some(run) = last {
                meta.push(format!(
                    "last {}",
                    ago(run.finished_ms.unwrap_or(run.started_ms), now_ms)
                ));
            }
            let mut actions = Vec::new();
            if busy != Some(a.id.as_str()) {
                let pause = match a.status.as_str() {
                    "paused" => Some(("Resume", Run::Resume)),
                    "active" => Some(("Pause", Run::Pause)),
                    _ => None,
                };
                if let Some((label, run)) = pause {
                    actions.push(Action {
                        label: label.into(),
                        intent: PanelIntent::Automation {
                            id: a.id.clone(),
                            run,
                        },
                        danger: false,
                    });
                }
                if a.status == "active" && last.map(|r| r.outcome) != Some(RunOutcome::Running) {
                    actions.push(Action {
                        label: "Run now".into(),
                        intent: PanelIntent::Automation {
                            id: a.id.clone(),
                            run: Run::RunNow,
                        },
                        danger: false,
                    });
                }
            }
            Row {
                id: a.id.clone(),
                title: a.name.clone().unwrap_or_else(|| a.what.clone()),
                detail: last
                    .and_then(|r| r.summary.clone())
                    .or_else(|| a.name.as_ref().map(|_| a.what.clone())),
                meta: Some(meta.join(" · ")),
                tone,
                whole: false,
                switch: None,
                actions,
            }
        })
        .collect();
    page.sections = vec![Section {
        title: String::new(),
        rows,
    }];
    if all.is_empty() {
        page.note = Some("Nothing runs on its own yet. Ask any agent to set one up.".into());
    }
    page
}

fn settings(client: &Client) -> Page {
    let mut page = blank(Tab::Settings, "Settings", status_of(&client.settings));
    let Some(settings) = client.settings.ready() else {
        return page;
    };
    if let Some(level) = settings.permission_level {
        page.stats.push(Stat {
            label: "Agents may".into(),
            value: match level {
                PermissionLevel::ReadOnly => "Only read",
                PermissionLevel::Standard => "Ask first",
                PermissionLevel::FullAccess => "Do anything",
                PermissionLevel::Unknown => "—",
            }
            .into(),
            tone: match level {
                PermissionLevel::FullAccess => Tone::Warn,
                _ => Tone::Plain,
            },
        });
    }
    if let Some(updates) = &settings.updates {
        page.stats.push(Stat {
            label: "Version".into(),
            value: updates.current.clone(),
            tone: Tone::Plain,
        });
        if updates.available
            && let Some(latest) = &updates.latest
        {
            page.stats.push(Stat {
                label: "Update".into(),
                value: latest.clone(),
                tone: Tone::Good,
            });
        }
    }
    if settings.reload_pending {
        page.note = Some("Some changes take effect on a reload.".into());
        page.actions.push(Action {
            label: "Reload now".into(),
            intent: PanelIntent::Reload,
            danger: false,
        });
    } else if settings.restart_pending {
        page.note = Some("Some changes take effect when AIDaemon restarts (from the app).".into());
    }
    if let Some(error) = &client.settings_error {
        page.note = Some(error.clone());
    }
    page.sections = settings
        .groups
        .iter()
        .filter(|g| !g.settings.is_empty())
        .map(|group| Section {
            title: words(&group.name),
            rows: group
                .settings
                .iter()
                .map(|s| {
                    let name = s.key.rsplit('.').next().unwrap_or(&s.key);
                    let on = s.value.as_deref() == Some("true")
                        || (s.value.is_none() && s.example.as_deref() == Some("true"));
                    let mut meta = Vec::new();
                    if s.guarded {
                        meta.push("asks for your OK".to_string());
                    }
                    let (detail, switch, tone) = match s.kind {
                        SettingKind::Bool => (
                            None,
                            Some(Switch {
                                on,
                                intent: PanelIntent::Switch {
                                    key: s.key.clone(),
                                    on: !on,
                                },
                            }),
                            Tone::Plain,
                        ),
                        SettingKind::Secret => (
                            Some(if s.secret_set { "Set" } else { "Not set" }.into()),
                            None,
                            if s.secret_set {
                                Tone::Good
                            } else {
                                Tone::Muted
                            },
                        ),
                        SettingKind::Table => (Some("Edit in the app".into()), None, Tone::Muted),
                        _ => (
                            Some(
                                s.value
                                    .clone()
                                    .map(|v| v.trim_matches('"').to_string())
                                    .unwrap_or_else(|| {
                                        s.example.clone().map_or("Default".into(), |e| {
                                            format!("Default ({})", e.trim_matches('"'))
                                        })
                                    }),
                            ),
                            None,
                            Tone::Plain,
                        ),
                    };
                    if !s.description.is_empty() {
                        meta.insert(0, s.description.clone());
                    }
                    Row {
                        id: s.key.clone(),
                        title: words(name),
                        detail,
                        meta: (!meta.is_empty()).then(|| meta.join(" · ")),
                        tone,
                        whole: false,
                        switch,
                        actions: Vec::new(),
                    }
                })
                .collect(),
        })
        .collect();
    page
}

/// `YYYY-MM-DD` of `ms` since the epoch, in UTC (usage days are UTC).
pub fn utc_day(ms: u64) -> String {
    // Days to a civil date (H. Hinnant's algorithm).
    let z = (ms / 86_400_000) as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}")
}

fn compact(n: u64) -> String {
    match n {
        0..1_000 => n.to_string(),
        1_000..1_000_000 => format!("{:.1}k", n as f64 / 1e3),
        _ => format!("{:.1}M", n as f64 / 1e6),
    }
}

fn uptime(secs: u64) -> String {
    match secs {
        0..3600 => format!("{} min", secs / 60),
        3600..86_400 => format!("{} h {} min", secs / 3600, secs % 3600 / 60),
        _ => format!("{} d {} h", secs / 86_400, secs % 86_400 / 3600),
    }
}

fn system(client: &Client, now_ms: u64) -> Page {
    let status = match &client.system {
        SystemRead::Ready { .. } => Status::Ready,
        SystemRead::Failed(error) => Status::Failed {
            error: error.clone(),
        },
        _ => Status::Loading,
    };
    let mut page = blank(Tab::System, "System", status);
    let SystemRead::Ready { status, .. } = &client.system else {
        return page;
    };
    let tokens = client.tokens_on(&utc_day(now_ms)).unwrap_or(0);
    page.stats = vec![
        Stat {
            label: "Model".into(),
            value: status.model.clone().unwrap_or_else(|| "None".into()),
            tone: if status.model.is_some() {
                Tone::Plain
            } else {
                Tone::Warn
            },
        },
        Stat {
            label: "Tokens today".into(),
            value: compact(tokens),
            tone: Tone::Plain,
        },
        Stat {
            label: "Up".into(),
            value: uptime(status.uptime_secs),
            tone: Tone::Good,
        },
        Stat {
            label: "Version".into(),
            value: status.version.clone(),
            tone: if status.newer_version.is_some() {
                Tone::Warn
            } else {
                Tone::Plain
            },
        },
    ];
    if let Some(calls) = &status.model_calls {
        page.stats.push(Stat {
            label: "Model calls".into(),
            value: format!(
                "{} · p95 {:.1}s",
                compact(calls.total),
                calls.p95_ms as f64 / 1e3
            ),
            tone: if calls.failed > 0 {
                Tone::Warn
            } else {
                Tone::Plain
            },
        });
    }
    let mut sections = Vec::new();
    if !status.checks.is_empty() {
        sections.push(Section {
            title: "Health checks".into(),
            rows: status
                .checks
                .iter()
                .map(|c| Row {
                    id: format!("check:{}", c.name),
                    title: c.name.clone(),
                    detail: c.error.clone().or_else(|| Some(c.target.clone())),
                    meta: c.checked_ms.map(|at| {
                        let latency = c
                            .latency_ms
                            .map(|l| format!(" · {l} ms"))
                            .unwrap_or_default();
                        format!("checked {}{latency}", ago(at, now_ms))
                    }),
                    tone: if c.paused {
                        Tone::Muted
                    } else {
                        match c.status {
                            CheckStatus::Healthy => Tone::Good,
                            CheckStatus::Degraded => Tone::Warn,
                            CheckStatus::Unhealthy => Tone::Bad,
                            CheckStatus::Unknown => Tone::Muted,
                        }
                    },
                    whole: false,
                    switch: None,
                    actions: Vec::new(),
                })
                .collect(),
        });
    }
    if !status.runs.is_empty() {
        sections.push(Section {
            title: "Goal runs".into(),
            rows: status
                .runs
                .iter()
                .map(|r| Row {
                    id: format!("run:{}:{}", r.goal_id, r.started_ms),
                    title: r.description.clone(),
                    detail: r.outcome.clone(),
                    meta: Some(ago(r.finished_ms.unwrap_or(r.started_ms), now_ms)),
                    // The daemon's own status word (a machine format).
                    tone: match r.status.as_str() {
                        "running" => Tone::Busy,
                        "completed" => Tone::Good,
                        "failed" => Tone::Bad,
                        _ => Tone::Muted,
                    },
                    whole: false,
                    switch: None,
                    actions: Vec::new(),
                })
                .collect(),
        });
    }
    if !status.jobs.is_empty() {
        sections.push(Section {
            title: "Background jobs".into(),
            rows: status
                .jobs
                .iter()
                .map(|j| Row {
                    id: format!("job:{}", j.name),
                    title: words(&j.name),
                    detail: j.last_error.clone(),
                    meta: Some(match j.last_success_ms {
                        Some(at) => format!("ok {}", ago(at, now_ms)),
                        None => "not run yet".into(),
                    }),
                    tone: if j.running {
                        Tone::Busy
                    } else if j.consecutive_failures > 0 {
                        Tone::Bad
                    } else {
                        Tone::Good
                    },
                    whole: false,
                    switch: None,
                    actions: Vec::new(),
                })
                .collect(),
        });
    }
    page.sections = sections;
    page
}

/// Do what the owner's hand asked; a few words of what was done.
pub fn act(client: &mut Client, intent: PanelIntent) -> Result<String, String> {
    match intent {
        PanelIntent::Open { session } | PanelIntent::Shelve { session, .. }
            if !client.session_ids().contains(&session) =>
        {
            Err("That conversation is gone".into())
        }
        PanelIntent::Open { session } => Ok(client.title(&session)),
        PanelIntent::Shelve { session, archived } => {
            client.archive_session(&session, archived);
            Ok(if archived { "Archived" } else { "Restored" }.into())
        }
        PanelIntent::Archive { memory }
        | PanelIntent::Forget { memory }
        | PanelIntent::Restore { memory }
            if !memory_shown(client, &memory) =>
        {
            Err("That memory is not on the panel".into())
        }
        PanelIntent::Archive { memory } => {
            if !client.can_manage_memories() {
                return Err("This AIDaemon cannot archive memories; update it".into());
            }
            client.archive_memory(&memory);
            client.refresh_memories();
            Ok("Archived".into())
        }
        PanelIntent::Restore { memory } => {
            if !client.can_manage_memories() {
                return Err("This AIDaemon cannot restore memories; update it".into());
            }
            client.restore_memory(&memory);
            client.refresh_memories();
            Ok("Restored".into())
        }
        PanelIntent::Forget { memory } => {
            client.forget_memory(&memory);
            client.refresh_memories();
            Ok("Forgotten".into())
        }
        PanelIntent::Automation { id, run } => {
            let shown = client
                .automations
                .ready()
                .is_some_and(|all| all.iter().any(|a| a.id == id));
            if !shown {
                return Err("That automation is not on the panel".into());
            }
            // One change at a time: a press while another is out would
            // otherwise be dropped and still read as done.
            if client.automation_busy.is_some() {
                return Err("Still changing it".into());
            }
            let (change, done) = match run {
                Run::Pause => (AutomationChange::Pause, "Paused"),
                Run::Resume => (AutomationChange::Resume, "Resumed"),
                Run::RunNow => (AutomationChange::RunNow, "Running now"),
            };
            client.change_automation(&id, change);
            Ok(done.into())
        }
        PanelIntent::Switch { key, on } => {
            let is_switch = client.settings.ready().is_some_and(|s| {
                s.groups
                    .iter()
                    .flat_map(|g| g.settings.iter())
                    .any(|s| s.key == key && s.kind == SettingKind::Bool)
            });
            if !is_switch {
                return Err("That is not a switch on the panel".into());
            }
            client.change_settings(SettingsChange::Set {
                key,
                value: Some(on.to_string()),
            });
            Ok(if on { "Turned on" } else { "Turned off" }.into())
        }
        PanelIntent::Reload => {
            if !client.settings.ready().is_some_and(|s| s.reload_pending) {
                return Err("Nothing waits for a reload".into());
            }
            client.change_settings(SettingsChange::Apply {
                how: ApplyHow::Reload,
            });
            Ok("Reloading".into())
        }
    }
}

fn memory_shown(client: &Client, id: &str) -> bool {
    client.memories.ready().is_some_and(|state| {
        state
            .items
            .iter()
            .chain(state.archived.iter())
            .any(|m| m.id == id)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::MemoriesState;
    use aidaemon_client_protocol::{AutomationSummary, Command, MemoryItem, Settings};
    use serde_json::json;

    fn memory_item(id: &str, category: &str, key: &str, at: u64) -> MemoryItem {
        serde_json::from_value(json!({"id": id, "category": category, "key": key,
            "value": "Synthetic value", "source": "chat", "updated_ms": at}))
        .unwrap()
    }

    fn automation(id: &str, status: &str) -> AutomationSummary {
        serde_json::from_value(
            json!({"id": id, "kind": "scheduled", "what": "Summarize Acme Corp news",
            "how_often": "Every weekday at 9:00 AM ET", "status": status,
            "next_run_ms": 4_000_000u64,
            "recent_runs": [{"started_ms": 1_000, "finished_ms": 2_000, "outcome": "done",
                             "summary": "Three synthetic items"}]}),
        )
        .unwrap()
    }

    fn settings(reload: bool) -> Box<Settings> {
        Box::new(
            serde_json::from_value(json!({"config_path": "/synthetic/config.toml", "reload_pending": reload,
                "groups": [{"name": "memory", "settings": [
                    {"key": "memory.consolidate", "value": "true", "kind": "bool", "applies": "now"},
                    {"key": "memory.model", "value": "\"synthetic-small\"", "kind": "text", "applies": "reload"},
                    {"key": "memory.api_key", "kind": "secret", "secret_set": true, "applies": "now"}
                ]}]}))
            .unwrap(),
        )
    }

    fn sent(client: &mut Client) -> Vec<Command> {
        client.take_outgoing().into_iter().map(|(_, c)| c).collect()
    }

    #[test]
    fn conversations_are_read_opened_and_archived() {
        let mut client = Client::new();
        client.state.apply(
            serde_json::from_value(serde_json::json!({
                "type": "ack", "request_id": "r0",
                "result": {"type": "sessions", "sessions": [
                    {"id": "app:a", "channel": "app", "title": "Parser", "last_activity_ms": 1_000, "writable": true},
                    {"id": "app:b", "channel": "app", "title": "Old one", "last_activity_ms": 500, "writable": true, "archived": true},
                ]}
            }))
            .unwrap(),
        );
        let p = page(&client, Tab::Conversations, None, 61_000);
        let titles: Vec<_> = p
            .sections
            .iter()
            .map(|s| (s.title.as_str(), s.rows[0].title.as_str()))
            .collect();
        assert_eq!(titles, [("", "Parser"), ("Archived", "Old one")]);
        assert_eq!(
            p.sections[0].rows[0].actions[0].intent,
            PanelIntent::Open {
                session: "app:a".into()
            }
        );

        // The one brought close, its newest message first and whole.
        client.state.sessions.get_mut("app:a").unwrap().lines = vec![
            Line::User {
                text: "Hello".into(),
                origin: String::new(),
                at_ms: 1_000,
                attachments: vec![],
                thread: None,
            },
            Line::Assistant {
                text: "Hi.\n\nIt is done.".into(),
                at_ms: 2_000,
                attachments: vec![],
                handed_off: false,
                outcome: None,
                served_by: None,
            },
        ];
        let p = page(&client, Tab::Conversation, Some("app:a"), 61_000);
        let said: Vec<_> = p.sections[0]
            .rows
            .iter()
            .map(|r| (r.title.as_str(), r.detail.as_deref().unwrap(), r.whole))
            .collect();
        assert_eq!(
            said,
            [
                ("AIDaemon", "Hi.\n\nIt is done.", true),
                ("You", "Hello", true)
            ]
        );
        assert!(page(&client, Tab::Conversation, None, 0).note.is_some());

        let shelve = PanelIntent::Shelve {
            session: "app:a".into(),
            archived: true,
        };
        assert_eq!(act(&mut client, shelve), Ok("Archived".into()));
        let open = PanelIntent::Open {
            session: "app:nowhere".into(),
        };
        assert!(act(&mut client, open).is_err());
    }

    #[test]
    fn opening_a_page_asks_for_its_read_and_it_loads_until_it_comes() {
        let mut client = Client::new();
        open(&mut client, Tab::Memory);
        assert!(matches!(sent(&mut client)[..], [Command::ListMemories]));
        assert_eq!(page(&client, Tab::Memory, None, 0).status, Status::Loading);
        open(&mut client, Tab::System);
        assert!(matches!(sent(&mut client)[..], [Command::GetSystem]));
    }

    #[test]
    fn memories_are_grouped_newest_first_and_forgetting_asks_twice() {
        let mut client = Client::new();
        client.memories = Read::Ready(MemoriesState {
            items: vec![
                memory_item("m1", "preference", "coffee_order", 1_000),
                memory_item("m2", "project", "acme_launch", 3_000),
                memory_item("m3", "preference", "editor_theme", 2_000),
            ],
            total: Some(3),
            archived: Vec::new(),
        });
        let p = page(&client, Tab::Memory, None, 120_000);
        assert_eq!(p.status, Status::Ready);
        let titles: Vec<_> = p.sections.iter().map(|s| s.title.as_str()).collect();
        assert_eq!(titles, ["Project", "Preference"]);
        let prefs = &p.sections[1].rows;
        assert_eq!(prefs[0].title, "Editor theme");
        assert_eq!(prefs[1].meta.as_deref(), Some("chat · 1 min ago"));
        let forget = prefs[0]
            .actions
            .iter()
            .find(|a| a.label == "Forget")
            .unwrap();
        assert!(forget.danger);
        assert_eq!(
            act(&mut client, forget.intent.clone()),
            Ok("Forgotten".into())
        );
        assert!(
            sent(&mut client)
                .iter()
                .any(|c| matches!(c, Command::ForgetMemory { memory_id } if memory_id == "m3"))
        );
        // Only what the panel shows.
        assert!(
            act(
                &mut client,
                PanelIntent::Forget {
                    memory: "m9".into()
                }
            )
            .is_err()
        );
        assert!(sent(&mut client).is_empty());
    }

    #[test]
    fn automations_pause_resume_and_run_only_as_their_state_allows() {
        let mut client = Client::new();
        client.automations =
            Read::Ready(vec![automation("a1", "active"), automation("a2", "paused")]);
        let p = page(&client, Tab::Automations, None, 3_000_000);
        let rows = &p.sections[0].rows;
        let labels = |r: &Row| {
            r.actions
                .iter()
                .map(|a| a.label.clone())
                .collect::<Vec<_>>()
        };
        assert_eq!(labels(&rows[0]), ["Pause", "Run now"]);
        assert_eq!(labels(&rows[1]), ["Resume"]);
        assert_eq!(rows[0].tone, Tone::Good);
        assert_eq!(rows[1].tone, Tone::Muted);
        assert!(rows[0].meta.as_deref().unwrap().contains("next in 16 min"));
        assert_eq!(rows[0].detail.as_deref(), Some("Three synthetic items"));
        assert_eq!(
            act(&mut client, rows[0].actions[0].intent.clone()),
            Ok("Paused".into())
        );
        // While it changes, it is not asked again.
        assert!(act(&mut client, rows[0].actions[1].intent.clone()).is_err());
        assert!(
            act(
                &mut client,
                PanelIntent::Automation {
                    id: "zz".into(),
                    run: Run::Pause
                }
            )
            .is_err()
        );
    }

    #[test]
    fn settings_switch_only_yes_no_settings_and_never_show_secrets() {
        let mut client = Client::new();
        client.settings = Read::Ready(settings(true));
        let p = page(&client, Tab::Settings, None, 0);
        let rows = &p.sections[0].rows;
        assert_eq!(p.sections[0].title, "Memory");
        let switch = rows[0].switch.as_ref().unwrap();
        assert!(switch.on);
        assert_eq!(rows[1].detail.as_deref(), Some("synthetic-small"));
        assert_eq!(rows[2].detail.as_deref(), Some("Set"));
        assert!(rows[1].switch.is_none() && rows[2].switch.is_none());
        assert_eq!(p.actions[0].intent, PanelIntent::Reload);
        assert_eq!(
            act(&mut client, switch.intent.clone()),
            Ok("Turned off".into())
        );
        assert!(sent(&mut client).iter().any(|c| matches!(c,
            Command::ChangeSettings { change: SettingsChange::Set { key, value } }
                if key == "memory.consolidate" && value.as_deref() == Some("false"))));
        // A text setting is not a switch, whatever the page asks.
        assert!(
            act(
                &mut client,
                PanelIntent::Switch {
                    key: "memory.model".into(),
                    on: true
                }
            )
            .is_err()
        );
        assert!(act(&mut client, PanelIntent::Reload).is_ok());
        client.settings = Read::Ready(settings(false));
        assert!(act(&mut client, PanelIntent::Reload).is_err());
    }

    #[test]
    fn utc_days_and_times_read_plainly() {
        assert_eq!(utc_day(0), "1970-01-01");
        assert_eq!(utc_day(1_796_688_000_000), "2026-12-08");
        assert_eq!(ago(0, 7_200_000), "2 h ago");
        assert_eq!(words("preferred_name"), "Preferred name");
        assert_eq!(uptime(90_061), "1 d 1 h");
    }
}

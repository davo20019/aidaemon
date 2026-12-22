//! The Settings page's everyday parts: the General tab (a short list of the
//! settings most owners change, each with a real control) and the decision
//! model on the Models tab. Every change is a `SettingsChange::Set` of the
//! config key, so it takes the same path, approvals and refusals as the
//! full list on the Advanced tab; AIDaemon's permission level and a coding
//! agent's mode, model and thinking level are
//! `SettingsChange::SetPermissionLevel`, `SetAgentMode`,
//! `AgentSameAsAidaemon`, `SetAgentModel` and `SetAgentEffort` on that same
//! path.

use aidaemon_client_core::client::{agent_effort_in_effect, agent_runs_model};
use aidaemon_client_protocol::{
    AgentMode, AgentReadiness, AgentSignIn, AgentSignInNote, AgentUsageWindow, CodingAgent,
    PermissionLevel, SecretText, Setting, Settings, SettingsChange, UpdateHow, UpdateStatus,
};
use nsh_core::prelude::*;

use crate::store::Store;
use crate::ui::{self, Tone, colors, section_label};

fn muted(words: impl Into<SharedString>) -> Text {
    text(words.into())
        .text_size(px(ui::fit::small()))
        .text_color(colors::MUTED)
}

fn faint(words: impl Into<SharedString>) -> Text {
    ui::meta(words.into())
}

/// Where each key for a coding agent or decision backend is made.
const GEMINI_KEY_URL: &str = "https://aistudio.google.com/apikey";
const SUBQ_KEY_URL: &str = "https://console.subq.ai/";
const TYPESAFE_KEY_URL: &str = "https://console.typesafe.ai/";

/// The setting at `key`, as the daemon sent it.
fn find<'a>(settings: &'a Settings, key: &str) -> Option<&'a Setting> {
    settings
        .groups
        .iter()
        .flat_map(|g| &g.settings)
        .find(|s| s.key == key)
}

/// A TOML value as plain text: a quoted string without its quotes.
fn plain(toml: &str) -> String {
    let toml = toml.trim();
    toml.strip_prefix('"')
        .and_then(|t| t.strip_suffix('"'))
        .map(|t| t.replace("\\\"", "\"").replace("\\\\", "\\"))
        .unwrap_or_else(|| toml.to_string())
}

/// `text` as a TOML string.
fn quoted(text: &str) -> String {
    format!(
        "\"{}\"",
        text.trim().replace('\\', "\\\\").replace('"', "\\\"")
    )
}

/// What `key` is now: its value, else its documented default, else
/// `fallback`.
fn current(settings: &Settings, key: &str, fallback: &str) -> String {
    find(settings, key)
        .and_then(|s| s.value.clone().or_else(|| s.example.clone()))
        .map(|v| plain(&v))
        .unwrap_or_else(|| fallback.to_string())
}

fn set(store: Store, key: &str, toml: String) {
    store.change_settings(SettingsChange::Set {
        key: key.to_string(),
        value: Some(toml),
    });
}

/// How a General setting is changed.
#[derive(Clone, Copy)]
enum Control {
    Switch,
    /// One of (value, title).
    Pick(&'static [(&'static str, &'static str)]),
    Text(&'static str),
    Number(&'static str),
}

struct Item {
    key: &'static str,
    title: &'static str,
    help: &'static str,
    control: Control,
    /// What it is when neither the file nor the example says.
    default: &'static str,
}

const fn item(
    key: &'static str,
    title: &'static str,
    help: &'static str,
    control: Control,
    default: &'static str,
) -> Item {
    Item {
        key,
        title,
        help,
        control,
        default,
    }
}

const TRUST: &[(&str, &str)] = &[
    ("auto", "Decide by model"),
    ("guided", "Guided: checks its work more"),
    ("autonomous", "Autonomous: fewer checks"),
];

const UPDATE_MODES: &[(&str, &str)] = &[
    ("check_only", "Ask before installing"),
    ("enable", "Install automatically"),
    ("disable", "Don't check"),
];

/// The General tab, by section.
const GENERAL: &[(&str, &[Item])] = &[
    (
        "Assistant",
        &[
            item(
                "agent.name",
                "Name",
                "What the assistant calls itself.",
                Control::Text("aidaemon"),
                "aidaemon",
            ),
            item(
                "policy.trust_tier",
                "How closely it checks itself",
                "Decide by model picks for you; frontier models get fewer checks.",
                Control::Pick(TRUST),
                "auto",
            ),
        ],
    ),
    (
        "What it can do",
        &[
            item(
                "browser.enabled",
                "Browse websites",
                "Open pages, click and fill forms in its own browser.",
                Control::Switch,
                "true",
            ),
            item(
                "browser.headless",
                "Keep the browser hidden",
                "Off shows its browser window on the daemon's computer.",
                Control::Switch,
                "true",
            ),
            item(
                "computer_use.enabled",
                "Use this computer's screen",
                "Operate desktop apps on macOS (needs Accessibility and Screen Recording).",
                Control::Switch,
                "false",
            ),
            item(
                "cli_agents.enabled",
                "Coding agents",
                "Hand coding work to Claude Code, Codex, Antigravity or Gemini CLI when installed.",
                Control::Switch,
                "false",
            ),
            item(
                "subagents.enabled",
                "Helper agents",
                "Split big tasks between helper agents that work in parallel.",
                Control::Switch,
                "true",
            ),
            item(
                "skills.enabled",
                "Skills",
                "Reusable instructions it learns and follows.",
                Control::Switch,
                "true",
            ),
        ],
    ),
    (
        "Files and history",
        &[
            item(
                "execution.workspace_root",
                "Workspace folder",
                "Where relative paths and commands start.",
                Control::Text("/path/to/folder"),
                "",
            ),
            item(
                "execution.allow_outside_workspace",
                "Reach outside the workspace",
                "Off keeps file tools and commands inside the workspace folder.",
                Control::Switch,
                "true",
            ),
            item(
                "state.retention.messages_days",
                "Keep chat history (days)",
                "0 keeps it forever.",
                Control::Number("90"),
                "90",
            ),
        ],
    ),
    (
        "Updates",
        &[
            item(
                "updates.mode",
                "New versions",
                "Checks a minute after starting, then once a day.",
                Control::Pick(UPDATE_MODES),
                "check_only",
            ),
            item(
                "updates.count_install",
                "Count this install",
                "Update checks go to aidaemon.ai, which counts this AIDaemon's version, OS and \
                 CPU type once a day. No IP address or ID is kept. Off asks GitHub instead.",
                Control::Switch,
                "true",
            ),
        ],
    ),
];

/// The General tab.
pub fn general(store: Store, settings: &Settings) -> View {
    let mut page = view().gap_5().child(muted(
        "The settings most people change. Every setting is on the Advanced tab.",
    ));
    for (title, items) in GENERAL {
        let mut list = ui::surface().gap_0();
        // Which version runs and whether a newer one is out, above how
        // updates come.
        let status = (*title == "Updates")
            .then_some(settings.updates.as_ref())
            .flatten();
        if let Some(status) = status {
            list = list.child(update_status(store, status));
        }
        for (at, item) in items.iter().enumerate() {
            if at > 0 || status.is_some() {
                list = list.child(ui::separator());
            }
            list = list.child(row(store, settings, item));
            if item.key == "computer_use.enabled"
                && current(settings, item.key, item.default) == "true"
                && let Some(locked_use) = &settings.locked_use
            {
                list = list
                    .child(ui::separator())
                    .child(super::unlock::locked_use_row(store, locked_use));
            }
        }
        page = page.child(view().gap_2().child(section_label(*title)).child(list));
    }
    if let Some(level) = settings.permission_level {
        page = page.child(permission_level(store, level));
    }
    if !settings.coding_agents.is_empty() {
        page = page.child(coding_agents(
            store,
            &settings.coding_agents,
            settings.permission_level,
        ));
    }
    page.child(this_device(store))
}

/// The daemon's version, what its last update check found, and what to
/// do about a newer one where this install can take it.
fn update_status(store: Store, status: &UpdateStatus) -> View {
    let now = crate::store::now_ms();
    let headline = match (&status.latest, status.available) {
        (Some(latest), true) => format!("AIDaemon v{latest} is out"),
        (Some(_), false) => "Up to date".to_string(),
        (None, _) if status.error.is_some() => "Couldn't check for updates".to_string(),
        (None, _) => "Not checked yet".to_string(),
    };
    let mut detail = format!("This is v{}.", status.current);
    if let Some(at) = status.checked_at_ms {
        detail.push_str(&format!(
            " Checked {}.",
            crate::ui::time::ago_words(at, now)
        ));
    }
    if let Some(error) = &status.error {
        detail.push_str(&format!(" The last check failed: {error}"));
    }
    let mut title = view().flex_row().flex_wrap().items_center().gap_2().child(
        text(headline)
            .text_size(px(ui::fit::body()))
            .font_weight(FontWeight::MEDIUM),
    );
    if status.available {
        title = title.child(ui::status("Update available", Tone::Info));
    }
    let mut actions = view().flex_row().flex_wrap().items_center().gap_2();
    if status.available {
        let url = status.release_url.clone();
        match status.how {
            UpdateHow::Itself if !status.busy => {
                actions = actions.child(ui::submit("Update now", move || {
                    store.install_update();
                }));
            }
            UpdateHow::AppDownload => {
                if let Some(url) = &url {
                    actions = actions.child(ui::web_link("Download the new app", url.clone()));
                }
            }
            UpdateHow::Download => {
                if let Some(url) = &url {
                    actions = actions.child(ui::web_link("Download it", url.clone()));
                }
            }
            UpdateHow::Homebrew | UpdateHow::Itself => {}
        }
        if let Some(url) = url {
            actions = actions.child(ui::web_link("What's new", url));
        }
    }
    actions = actions.child(if status.busy {
        ui::action("Checking…", || {}).disabled(true)
    } else {
        ui::action("Check now", move || store.check_for_update())
    });
    let mut row = view()
        .p_3()
        .gap_2()
        .child(title)
        .child(faint(detail).number_of_lines(3));
    if status.available && status.how == UpdateHow::Homebrew {
        row = row.child(faint("Homebrew installed it: run brew upgrade aidaemon."));
    }
    row.child(actions)
}

/// AIDaemon's permission levels: id, title and what each means, safest
/// first.
const LEVELS: &[(PermissionLevel, &str, &str, &str)] = &[
    (
        PermissionLevel::ReadOnly,
        "read_only",
        "Read only",
        "Reads and searches. Anything that changes something is refused.",
    ),
    (
        PermissionLevel::Standard,
        "standard",
        "Standard",
        "Works on its own; risky commands ask you first.",
    ),
    (
        PermissionLevel::FullAccess,
        "full_access",
        "Full access",
        "Every command runs without asking. Same as /trustall on.",
    ),
];

fn level_title(level: PermissionLevel) -> &'static str {
    LEVELS
        .iter()
        .find(|(l, ..)| *l == level)
        .map(|(_, _, title, _)| *title)
        .unwrap_or("Unknown")
}

/// AIDaemon's own permission level: the most it, its sub-agents and every
/// coding agent may do. Full access asks first, like any guarded change.
fn permission_level(store: Store, level: PermissionLevel) -> View {
    let mut key = view().gap_1();
    for (_, _, title, words) in LEVELS {
        key = key.child(faint(format!("{title}: {words}")));
    }
    let items: Vec<(String, String)> = LEVELS
        .iter()
        .map(|(_, id, title, _)| (id.to_string(), title.to_string()))
        .collect();
    let current = LEVELS
        .iter()
        .find(|(l, ..)| *l == level)
        .map(|(_, id, ..)| *id);
    let control = ui::choice(
        "AIDaemon permission level",
        "Choose a level",
        items,
        move || current.map(str::to_owned),
        move |next: Option<String>| {
            if let Some((level, ..)) = next
                .as_deref()
                .and_then(|id| LEVELS.iter().find(|(_, l, ..)| *l == id))
            {
                store.set_permission_level(*level);
            }
        },
    )
    .flex_1()
    .max_w(px(if ui::touch() { f32::MAX } else { 360.0 }));
    view()
        .gap_2()
        .child(section_label("AIDaemon permissions"))
        .child(key)
        .child(
            ui::surface()
                .p_3()
                .gap_2()
                .child(view().flex_row().child(control))
                .child(faint(
                    "The most AIDaemon, its sub-agents and every coding agent may do. \
                     A coding agent can be stricter, never looser.",
                )),
        )
}

/// Each mode a coding agent can run in: its id on the wire, its title and
/// what it means, safest first.
const AGENT_MODES: &[(AgentMode, &str, &str, &str)] = &[
    (
        AgentMode::Checked,
        "checked",
        "Checked by AIDaemon",
        "Works freely in the project folder. Anything beyond it is checked by your rules first.",
    ),
    (
        AgentMode::EveryCommand,
        "every_command",
        "Every command checked",
        "Runs on this machine. Every command and file change is checked by your rules first.",
    ),
    (
        AgentMode::FullAccess,
        "full_access",
        "Full access",
        "Runs on this machine with nothing checked. Fastest; your rules don't see what it does.",
    ),
];

fn agent_mode_id(mode: AgentMode) -> Option<&'static str> {
    AGENT_MODES
        .iter()
        .find(|(m, ..)| *m == mode)
        .map(|(_, id, ..)| *id)
}

/// The coding agents the daemon hands work to, each with a pick of the
/// modes it supports. Full access asks first, like any guarded change.
fn coding_agents(store: Store, agents: &[CodingAgent], level: Option<PermissionLevel>) -> View {
    let mut key = view().gap_1();
    for (_, _, title, words) in AGENT_MODES {
        key = key.child(faint(format!("{title}: {words}")));
    }
    let mut list = ui::surface().gap_0();
    for (at, agent) in agents.iter().enumerate() {
        if at > 0 {
            list = list.child(ui::separator());
        }
        list = list.child(coding_agent(store, agent, level));
    }
    let head = view()
        .flex_row()
        .flex_wrap()
        .items_center()
        .justify_between()
        .gap_2()
        .child(section_label("Coding agent permissions"))
        .child(ui::action("Check again", move || {
            store.check_agents();
        }));
    view().gap_2().child(head).child(key).child(list)
}

/// The choice that follows AIDaemon's level.
const SAME: &str = "same";

fn coding_agent(store: Store, agent: &CodingAgent, level: Option<PermissionLevel>) -> View {
    // One that is unavailable looks it: its name, mode and note dimmed and
    // its mode not to be changed; its reason stays clear.
    let available = agent.readiness != AgentReadiness::NotUsable;
    let shown = move |content: View| {
        if available {
            content
        } else {
            ui::inactive(content)
        }
    };
    let mut title = view().flex_row().flex_wrap().items_center().gap_2().child(
        text(agent.program.clone())
            .text_size(px(ui::fit::body()))
            .font_weight(FontWeight::MEDIUM),
    );
    if agent.name != agent.program {
        title = title.child(faint(agent.name.clone()));
    }
    let title = view().gap_1().child(shown(title)).child(readiness(agent));
    let mode_title = |mode: AgentMode| {
        AGENT_MODES
            .iter()
            .find(|(m, ..)| *m == mode)
            .map(|(_, _, title, _)| *title)
    };
    // A daemon that caps agents by its level lists what may be picked
    // under it; an older one, every mode the agent has.
    let pickable: &[AgentMode] = if level.is_some() {
        &agent.within_level
    } else {
        &agent.modes
    };
    let mut items: Vec<(String, String)> = Vec::new();
    if level.is_some() {
        let runs = agent
            .within_level
            .last()
            .and_then(|mode| mode_title(*mode))
            .unwrap_or("not allowed");
        items.push((SAME.to_owned(), format!("Same as AIDaemon ({runs})")));
    }
    items.extend(pickable.iter().filter_map(|mode| {
        AGENT_MODES
            .iter()
            .find(|(m, ..)| m == mode)
            .map(|(_, id, title, _)| (id.to_string(), title.to_string()))
    }));
    let current = if agent.same_as_aidaemon {
        Some(SAME)
    } else {
        agent.mode.and_then(agent_mode_id)
    };
    let name = agent.name.clone();
    let label = format!("{} permission mode", agent.program);
    let mut row = view().p_3().gap_2().child(title).child(shown(
        view().flex_row().child(
            ui::choice(
                label,
                "Choose a mode",
                items,
                move || current.map(str::to_owned),
                move |next: Option<String>| {
                    if next.as_deref() == Some(SAME) {
                        store.set_agent_same(name.clone());
                        return;
                    }
                    let mode = next.as_deref().and_then(|id| {
                        AGENT_MODES
                            .iter()
                            .find(|(_, m, ..)| *m == id)
                            .map(|(mode, ..)| *mode)
                    });
                    if let Some(mode) = mode {
                        store.set_agent_mode(name.clone(), mode);
                    }
                },
            )
            .disabled(!available)
            .flex_1()
            .max_w(px(if ui::touch() { f32::MAX } else { 360.0 })),
        ),
    ));
    if agent.mode.is_none() {
        row = row.child(muted("Not allowed to run delegated work yet."));
    }

    if let Some(level) = level {
        if agent.capped {
            row = row.child(muted(format!(
                "Runs as {} while AIDaemon is on {}.",
                agent.mode.and_then(mode_title).unwrap_or("nothing"),
                level_title(level)
            )));
        }
        let hidden: Vec<&str> = agent
            .modes
            .iter()
            .filter(|mode| !agent.within_level.contains(mode))
            .filter_map(|mode| mode_title(*mode))
            .collect();
        if !hidden.is_empty() {
            row = row.child(shown(view().child(faint(format!(
                "{} needs AIDaemon on a higher permission level.",
                hidden.join(" and ")
            )))));
        }
    }
    if !agent.note.is_empty() {
        row = row.child(shown(
            view().child(faint(agent.note.clone()).number_of_lines(3)),
        ));
    }
    row
}

/// The coding agents' models, for the Models tab: each works with its own
/// sign-in, not AIDaemon's providers, so each picks among its own models.
pub fn agent_models(store: Store, agents: &[CodingAgent]) -> View {
    let mut list = ui::surface().gap_0();
    let mut first = true;
    for agent in agents.iter().filter(|agent| agent.takes_model) {
        if !first {
            list = list.child(ui::separator());
        }
        first = false;
        let available = agent.readiness != AgentReadiness::NotUsable;
        let mut title = view().flex_row().flex_wrap().items_center().gap_2().child(
            text(agent.program.clone())
                .text_size(px(ui::fit::body()))
                .font_weight(FontWeight::MEDIUM),
        );
        if agent.readiness == AgentReadiness::NotUsable {
            title = title.child(ui::status("Unavailable", Tone::Danger));
        } else if agent
            .usage
            .iter()
            .any(|window| window.remaining_percent == 0)
        {
            title = title.child(ui::status("Out of usage", Tone::Warning));
        }
        let mut row = view().p_3().gap_2().child(title);
        if !agent.account.is_empty() {
            row = row.child(faint(agent.account.clone()));
        }
        if !agent.usage.is_empty() {
            row = row.child(agent_usage(&agent.usage));
        }
        let picker = agent_model(store, agent, available);
        row = row.child(if available {
            picker
        } else {
            ui::inactive(picker)
        });
        // Only for a model that lists levels; it follows the model, since
        // the page is built again from the settings read after a change.
        if let Some(picker) = agent_effort(store, agent, available) {
            row = row.child(if available {
                picker
            } else {
                ui::inactive(picker)
            });
        }
        // Offered only to one that can sign in another way; usable or
        // not, since a sign-in is how one becomes usable.
        if !agent.sign_ins.is_empty() {
            row = row.child(agent_sign_in(store, agent));
        } else if let Some(note) = agent.sign_in_note.clone() {
            // One with only its own sign-in still says what its maker's
            // terms allow there.
            row = row.child(sign_in_note(note));
        }
        list = list.child(row);
    }
    view()
        .gap_2()
        .child(section_label("Coding agents"))
        .child(muted(
            "AIDaemon hands coding work to these. Each runs on its own sign-in, not on \
             AIDaemon's providers above, so each offers its own models. Their permissions \
             are on the General tab.",
        ))
        .child(list)
}

/// How much of each usage window an agent's account has left, one line
/// each, as it said when Settings was opened.
fn agent_usage(windows: &[AgentUsageWindow]) -> View {
    let now = crate::store::now_ms();
    let mut list = view().gap_1().child(ui::caption("Usage left"));
    for window in windows {
        list = list.child(faint(usage_line(window, now)));
    }
    list
}

/// "Gemini Models · Weekly: 64% left, resets Tuesday 11:01 AM"; a window
/// not started yet has no reset ("… · 5-hour: 100% left").
fn usage_line(window: &AgentUsageWindow, now_ms: u64) -> String {
    let mut line = if window.group.is_empty() {
        String::new()
    } else {
        format!("{} · ", window.group)
    };
    line.push_str(&format!(
        "{}: {}% left",
        window.window, window.remaining_percent
    ));
    if let Some(at) = window.resets_at_ms.filter(|at| *at > now_ms) {
        let day = ui::time::day_label(at, now_ms);
        if day == "Today" {
            line.push_str(&format!(", resets {}", ui::time::clock(at)));
        } else {
            line.push_str(&format!(", resets {day} {}", ui::time::clock(at)));
        }
    }
    line
}

/// A sign-in's id in the picker, and its words (`None`: one this app
/// doesn't know).
fn sign_in_choice(way: AgentSignIn) -> Option<(&'static str, &'static str)> {
    match way {
        AgentSignIn::Own => Some(("own", "Its own sign-in")),
        AgentSignIn::GeminiApiKey => Some(("gemini_api_key", "Gemini API key")),
        AgentSignIn::Unknown => None,
    }
}

/// A word about an agent's own sign-in, with where to read more. Stacked:
/// a row would keep the note on one line, wider than a phone.
fn sign_in_note(note: AgentSignInNote) -> View {
    view()
        .items_start()
        .gap_1()
        .child(faint(note.text))
        .child(ui::web_link("Learn more", note.link))
}

/// How an agent that can be given a key signs in: its own sign-in, with
/// its note, or a key AIDaemon keeps and hands it at launch. A key way is
/// sent once a key is saved or pasted.
fn agent_sign_in(store: Store, agent: &CodingAgent) -> View {
    let ways: Vec<AgentSignIn> = std::iter::once(AgentSignIn::Own)
        .chain(agent.sign_ins.iter().copied())
        .filter(|way| sign_in_choice(*way).is_some())
        .collect();
    let items = ways
        .iter()
        .filter_map(|way| sign_in_choice(*way))
        .map(|(id, words)| (id.to_owned(), words.to_owned()))
        .collect();
    let way_of = move |id: &str| {
        ways.iter()
            .copied()
            .find(|way| sign_in_choice(*way).is_some_and(|(known, _)| known == id))
            .unwrap_or(AgentSignIn::Own)
    };
    let chosen = signal(agent.sign_in);
    let saved = agent.sign_in_key_saved;
    let name = agent.name.clone();
    let picker = {
        let name = name.clone();
        let way_of = way_of.clone();
        ui::choice(
            format!("{} sign-in", agent.program),
            "Choose how it signs in",
            items,
            move || sign_in_choice(chosen.get()).map(|(id, _)| id.to_owned()),
            move |next: Option<String>| {
                let way = next.as_deref().map(&way_of).unwrap_or(AgentSignIn::Own);
                chosen.set(way);
                // A key way waits for a key unless one is saved.
                if way == AgentSignIn::Own || saved {
                    store.set_agent_sign_in(name.clone(), way, None);
                }
            },
        )
        .flex_1()
        .max_w(px(if ui::touch() { f32::MAX } else { 360.0 }))
    };
    let note = agent.sign_in_note.clone();
    let details = dynamic(move || {
        let way = chosen.get();
        let note = note.clone();
        let name = name.clone();
        Some(untracked(move || {
            if way == AgentSignIn::Own {
                let Some(note) = note else {
                    return view();
                };
                return sign_in_note(note);
            }
            let key = signal(String::new());
            let save = {
                let name = name.clone();
                move || {
                    let value = key.get_untracked();
                    if value.trim().is_empty() {
                        return;
                    }
                    store.set_agent_sign_in(name.clone(), way, Some(value));
                    key.set(String::new());
                }
            };
            let status = if saved {
                ui::status("Key in the keychain", Tone::Success)
            } else {
                ui::status("No key saved yet", Tone::Neutral)
            };
            view()
                .gap_2()
                .child(status)
                .child(
                    ui::secret_field(
                        if saved {
                            "Paste a new key to replace it"
                        } else {
                            "Paste its API key"
                        },
                        key,
                    )
                    .label("Gemini API key")
                    .w_full(),
                )
                .child(
                    view()
                        .flex_row()
                        .flex_wrap()
                        .items_center()
                        .gap_2()
                        .child(ui::submit_when(
                            "Save key",
                            move || key.with(|k| !k.trim().is_empty()),
                            save,
                        ))
                        .child(ui::web_link("Get a key", GEMINI_KEY_URL)),
                )
        }))
    });
    view()
        .gap_1()
        .child(ui::caption("Sign-in"))
        .child(view().flex_row().child(picker))
        .child(details)
}

/// The pick that leaves an agent on its own default model (no model id
/// has parentheses).
const OWN_MODEL: &str = "(default)";

/// The model an agent works with: one of those it listed, or any id typed
/// for one that lists none. Its own default is always a choice, named
/// when it said which it is.
fn agent_model(store: Store, agent: &CodingAgent, available: bool) -> View {
    let name_of = |id: &str| {
        agent
            .models
            .iter()
            .find(|model| model.id == id)
            .map_or_else(|| id.to_owned(), |model| model.name.clone())
    };
    let own = match &agent.default_model {
        Some(id) => format!("Its default ({})", name_of(id)),
        None => "Its default".to_owned(),
    };
    let label = format!("{} model", agent.program);
    let name = agent.name.clone();
    let picker = if agent.models.is_empty() {
        // It lists none: any id it knows, typed; empty is its own.
        let typed = signal(agent.model.clone().unwrap_or_default());
        let saved = agent.model.clone().unwrap_or_default();
        let save = {
            let name = name.clone();
            move || store.set_agent_model(name.clone(), Some(typed.get_untracked()))
        };
        view()
            .flex_row()
            .flex_wrap()
            .items_center()
            .gap_2()
            .child(
                ui::field("Its default", typed)
                    .label(label)
                    .flex_1()
                    .max_w(px(if ui::touch() { f32::MAX } else { 360.0 })),
            )
            // Save shows once there is a change.
            .child(when(
                move || typed.with(|t| t.trim() != saved.trim()),
                move || ui::submit("Save", save.clone()).disabled(!available),
            ))
    } else {
        let mut items = vec![(OWN_MODEL.to_owned(), own.clone())];
        items.extend(
            agent
                .models
                .iter()
                .map(|model| (model.id.clone(), model.name.clone())),
        );
        // A choice it no longer lists still shows as chosen.
        if let Some(chosen) = &agent.model
            && !agent.models.iter().any(|model| &model.id == chosen)
        {
            items.push((chosen.clone(), chosen.clone()));
        }
        // The choice closure must be `Copy`: the chosen id in a signal.
        let current = signal(agent.model.clone().unwrap_or_else(|| OWN_MODEL.to_owned()));
        view().flex_row().child(
            ui::choice(
                label,
                "Choose a model",
                items,
                move || Some(current.get()),
                move |next: Option<String>| {
                    let model = next.filter(|id| id != OWN_MODEL);
                    store.set_agent_model(name.clone(), model);
                },
            )
            .disabled(!available)
            .flex_1()
            .max_w(px(if ui::touch() { f32::MAX } else { 360.0 })),
        )
    };
    let mut part = view().gap_1().child(ui::caption("Model")).child(picker);
    if agent.models.is_empty() {
        part = part.child(faint(
            "It doesn't list its models: type an id it knows, or leave it empty for its own.",
        ));
    }
    part
}

/// The pick that leaves an agent's model at its own thinking level (no
/// level id has parentheses).
const OWN_EFFORT: &str = "(default)";

/// How hard an agent's model thinks: its own default, named when it said
/// which, or one of the levels the model it runs lists. `None` for a model
/// that lists none. A saved level that model doesn't list shows as its
/// default, since that is what runs.
fn agent_effort(store: Store, agent: &CodingAgent, available: bool) -> Option<View> {
    let model = agent_runs_model(agent).filter(|model| !model.efforts.is_empty())?;
    let own = match &model.default_effort {
        Some(id) => format!(
            "Its default ({})",
            model
                .efforts
                .iter()
                .find(|effort| &effort.id == id)
                .map_or(id.as_str(), |effort| effort.name.as_str())
        ),
        None => "Its default".to_owned(),
    };
    let mut items = vec![(OWN_EFFORT.to_owned(), own)];
    items.extend(
        model
            .efforts
            .iter()
            .map(|effort| (effort.id.clone(), effort.name.clone())),
    );
    // The choice closure must be `Copy`: the chosen id in a signal.
    let current = signal(
        agent_effort_in_effect(agent)
            .unwrap_or(OWN_EFFORT)
            .to_owned(),
    );
    let name = agent.name.clone();
    let picker = ui::choice(
        format!("{} thinking", agent.program),
        "Choose a thinking level",
        items,
        move || Some(current.get()),
        move |next: Option<String>| {
            let effort = next.filter(|id| id != OWN_EFFORT);
            store.set_agent_effort(name.clone(), effort);
        },
    )
    .disabled(!available)
    .flex_1()
    .max_w(px(if ui::touch() { f32::MAX } else { 360.0 }));
    Some(
        view()
            .gap_1()
            .child(ui::caption("Thinking"))
            .child(view().flex_row().child(picker)),
    )
}

/// Whether an agent can do work now, as it last answered; one that cannot
/// says why and how to fix it.
fn readiness(agent: &CodingAgent) -> View {
    match agent.readiness {
        AgentReadiness::Ready => ui::status("Ready", Tone::Success),
        AgentReadiness::NotUsable => {
            let why = if agent.readiness_reason.is_empty() {
                "Unavailable".to_owned()
            } else {
                format!("Unavailable: {}", agent.readiness_reason)
            };
            let mut lines = view().gap_1().child(ui::status_message(why, Tone::Danger));
            if !agent.readiness_fix.is_empty() {
                lines = lines.child(muted(agent.readiness_fix.clone()).selectable(true));
            }
            lines
        }
        AgentReadiness::Unchecked | AgentReadiness::Unknown => {
            ui::status("Not checked yet", Tone::Neutral)
        }
    }
}

/// How this device's composer behaves: kept on the device, not the daemon.
pub(super) fn this_device(store: Store) -> View {
    view().gap_2().child(section_label("On this device")).child(
        ui::surface()
            .p_3()
            .gap_2()
            .child(ui::labeled(
                "While the agent works, Enter",
                ui::choice(
                    "While the agent works, Enter",
                    "Tells it now",
                    vec![
                        ("now".to_owned(), "Tells it now (⌘↩ sends after)".to_owned()),
                        (
                            "after".to_owned(),
                            "Sends after it (⌘↩ tells it now)".to_owned(),
                        ),
                    ],
                    move || Some(if store.enter_queues() { "after" } else { "now" }.to_owned()),
                    move |chosen| store.set_enter_queues(chosen.as_deref() == Some("after")),
                ),
            ))
            .child(faint(
                "Telling it now: the running work reads your message at its next step. Sending \
                 after: it waits under \"Waiting to send\" and runs as its own turn.",
            )),
    )
}

fn row(store: Store, settings: &Settings, item: &Item) -> View {
    let key = item.key;
    let now = current(settings, key, item.default);
    let setting = find(settings, key);
    let asks = setting.is_some_and(|s| s.guarded);
    let mut title = view().flex_row().flex_wrap().items_center().gap_2().child(
        text(item.title)
            .text_size(px(ui::fit::body()))
            .font_weight(FontWeight::MEDIUM),
    );
    if asks {
        title = title.child(ui::badge("asks", Tone::Warning));
    }
    let words = view()
        .flex_1()
        .min_w(px(0.0))
        .gap_1()
        .child(title)
        .child(faint(item.help).number_of_lines(3));
    let head = view().flex_row().items_center().gap_3().child(words);
    let body = match item.control {
        Control::Switch => {
            let on = now == "true";
            return view().p_3().child(head.child(ui::switch_only(
                item.title,
                move || on,
                move |next: bool| set(store, key, next.to_string()),
            )));
        }
        Control::Pick(options) => {
            let chosen = signal(now);
            let items = options
                .iter()
                .map(|(v, t)| (v.to_string(), t.to_string()))
                .collect();
            // A phone's list fills the row, as a form's does; a window's
            // stops at a readable width.
            view().flex_row().child(
                ui::choice(
                    item.title,
                    "Choose an option",
                    items,
                    move || Some(chosen.get()),
                    move |next: Option<String>| {
                        if let Some(next) = next {
                            chosen.set(next.clone());
                            set(store, key, quoted(&next));
                        }
                    },
                )
                .flex_1()
                .max_w(px(if ui::touch() { f32::MAX } else { 360.0 })),
            )
        }
        Control::Text(placeholder) | Control::Number(placeholder) => {
            let number = matches!(item.control, Control::Number(_));
            let draft = signal(now.clone());
            let saved = now;
            let save = move || {
                let value = draft.get_untracked();
                let value = value.trim();
                if number {
                    if value.parse::<i64>().is_err() {
                        return;
                    }
                    set(store, key, value.to_string());
                } else {
                    set(store, key, quoted(value));
                }
            };
            view()
                .flex_row()
                .items_center()
                .gap_2()
                .child(
                    ui::field(placeholder, draft)
                        .label(item.title)
                        .flex_1()
                        .min_w(px(0.0)),
                )
                // Save shows once there is a change, so an untouched
                // field is not followed by a dead button.
                .child(when(
                    {
                        let saved = saved.clone();
                        move || draft.with(|d| d.trim() != saved.trim())
                    },
                    move || {
                        let saved = saved.clone();
                        ui::submit("Save", save).disabled(move || {
                            draft.with(|d| {
                                d.trim() == saved.trim()
                                    || d.trim().is_empty()
                                    || (number && d.trim().parse::<i64>().is_err())
                            })
                        })
                    },
                ))
        }
    };
    view().p_3().gap_2().child(head).child(body)
}

const BACKENDS: &[(&str, &str)] = &[
    ("off", "Off"),
    ("provider", "Your chat model"),
    ("gemini", "Google Gemini decisions"),
    ("typesafe", "TypeSafe Jev"),
    ("subq", "SubQ Snap"),
];

const MODES: &[(&str, &str)] = &[("off", "Off"), ("shadow", "Watch only"), ("on", "On")];

/// Each decision: its key under `decisions.mode`, what it decides, and its
/// mode when unset.
const DECISIONS: &[(&str, &str, &str)] = &[
    (
        "turn_digest",
        "How a message fits the conversation",
        "shadow",
    ),
    ("resume", "Whether to pick up unfinished work", "shadow"),
    (
        "recall_filter",
        "Which memories matter to a message",
        "shadow",
    ),
    ("model_route", "Which model tier a request needs", "off"),
    (
        "command_risk_second",
        "A second opinion on risky commands",
        "off",
    ),
    (
        "command_risk_clear",
        "A fast pass on plainly harmless commands",
        "off",
    ),
    (
        "untrusted_egress_clear",
        "A fast pass on safe calls after reading outside content",
        "on",
    ),
];

/// What a decision backend is, in a sentence.
fn backend_words(backend: &str) -> &'static str {
    match backend {
        "provider" => {
            "Your main provider's fast model answers. Its confidence is its own guess, so \
             decisions that need an honest one stay on Watch only."
        }
        "gemini" => {
            "Google's Decisions API: fast, with calibrated confidence. What it decides on is \
             sent to Google. Empty key: your Google Gemini provider's key."
        }
        "typesafe" => {
            "TypeSafe's Jev, a System One model: typed answers with calibrated probabilities \
             in well under a second. What it decides on is sent to TypeSafe (early access)."
        }
        "subq" => {
            "SubQ's Snap decision model: typed answers with calibrated probabilities, billed \
             for input only. What it decides on is sent to SubQ. Empty key: your SubQ \
             provider's key."
        }
        _ => "The assistant decides these itself, as it would without a decision model.",
    }
}

/// The decision model, for the Models tab.
pub fn decisions(store: Store, settings: &Settings) -> View {
    let backend = signal(current(settings, "decisions.backend", "off"));
    let model_now = current(settings, "decisions.model", "");
    let model = signal(model_now.clone());
    let key = signal(String::new());
    let key_set = find(settings, "decisions.api_key").is_some_and(|s| s.secret_set);
    let mut section = view()
        .gap_2()
        .child(section_label("Decision model"))
        .child(muted(
            "A fast model that answers small yes-or-which questions with a confidence, so \
             the assistant routes and recalls without a full model call. It never answers \
             you.",
        ));
    let mut card = ui::surface().p_3().gap_3().child(
        view()
            .flex_row()
            .items_center()
            .gap_3()
            .child(ui::caption("Backend").flex_1())
            .child(ui::choice(
                "Decision backend",
                "Choose a backend",
                BACKENDS
                    .iter()
                    .map(|(v, t)| (v.to_string(), t.to_string()))
                    .collect(),
                move || Some(backend.get()),
                move |next: Option<String>| {
                    if let Some(next) = next {
                        backend.set(next.clone());
                        set(store, "decisions.backend", quoted(&next));
                    }
                },
            )),
    );
    card =
        card.child(dynamic(move || {
            let chosen = backend.get();
            let model_now = model_now.clone();
            Some(untracked(move || {
                let mut more = view().gap_3().child(faint(backend_words(&chosen)));
                if chosen == "off" {
                    return more;
                }
                let placeholder = match chosen.as_str() {
                    "gemini" => "gemini-decision-1",
                    "typesafe" => "jev-latest",
                    "subq" => "subq-snap-latest",
                    _ => "Your fast model",
                };
                let saved = model_now.clone();
                more = more
                    .child(ui::caption(format!("Model (empty: {placeholder})")))
                    .child(
                        view()
                            .flex_row()
                            .items_center()
                            .gap_2()
                            .child(
                                ui::field(placeholder, model)
                                    .label("Decision model name")
                                    .flex_1()
                                    .min_w(px(0.0)),
                            )
                            // Save shows once there is a change.
                            .child(when(
                                {
                                    let saved = saved.clone();
                                    move || model.with(|m| m.trim() != saved.trim())
                                },
                                move || {
                                    ui::submit("Save", move || {
                                        let value = model.get_untracked();
                                        if value.trim().is_empty() {
                                            store.change_settings(SettingsChange::Set {
                                                key: "decisions.model".into(),
                                                value: None,
                                            });
                                        } else {
                                            set(store, "decisions.model", quoted(&value));
                                        }
                                    })
                                },
                            )),
                    );
                if chosen != "provider" {
                    let status = if key_set {
                        ui::status("Key in the keychain", Tone::Success)
                    } else if chosen == "gemini" {
                        ui::status("Uses your Google Gemini provider's key", Tone::Neutral)
                    } else if chosen == "subq" {
                        ui::status("Uses your SubQ provider's key", Tone::Neutral)
                    } else {
                        ui::status("No key: it cannot answer", Tone::Danger)
                    };
                    let mut keys = view().flex_row().flex_wrap().items_center().gap_2().child(
                        ui::submit_when(
                            "Save key",
                            move || key.with(|k| !k.trim().is_empty()),
                            move || {
                                let value = key.get_untracked();
                                if value.trim().is_empty() {
                                    return;
                                }
                                store.change_settings(SettingsChange::Secret {
                                    key: "decisions.api_key".into(),
                                    value: SecretText(value.trim().to_string()),
                                });
                                key.set(String::new());
                            },
                        ),
                    );
                    let url = match chosen.as_str() {
                        "gemini" => GEMINI_KEY_URL,
                        "subq" => SUBQ_KEY_URL,
                        _ => TYPESAFE_KEY_URL,
                    };
                    keys = keys.child(ui::web_link("Get a key", url));
                    more = more
                        .child(status)
                        .child(
                            ui::secret_field("Paste its API key", key)
                                .label("Decision API key")
                                .w_full(),
                        )
                        .child(keys);
                }
                more
            }))
        }));
    // What each decision may do.
    let rows: Vec<(String, &'static str, Signal<String>)> = DECISIONS
        .iter()
        .map(|(name, words, default)| {
            let full = format!("decisions.mode.{name}");
            let chosen = signal(current(settings, &full, default));
            (full, *words, chosen)
        })
        .collect();
    card = card.child(when(
        move || backend.get() != "off",
        move || {
            let mut modes = view().gap_0();
            for (at, (full, words, chosen)) in rows.iter().cloned().enumerate() {
                if at > 0 {
                    modes = modes.child(ui::separator());
                }
                modes = modes.child(
                    view()
                        .flex_row()
                        .items_center()
                        .gap_3()
                        .py_2()
                        .child(
                            text(words)
                                .flex_1()
                                .min_w(px(0.0))
                                .number_of_lines(2)
                                .text_size(px(ui::fit::small())),
                        )
                        .child(ui::choice(
                            words,
                            "Choose a mode",
                            MODES
                                .iter()
                                .map(|(v, t)| (v.to_string(), t.to_string()))
                                .collect(),
                            move || Some(chosen.get()),
                            move |next: Option<String>| {
                                if let Some(next) = next {
                                    chosen.set(next.clone());
                                    set(store, &full, quoted(&next));
                                }
                            },
                        )),
                );
            }
            view()
                .gap_1()
                .child(ui::card_title("What it decides"))
                .child(faint(
                    "Watch only asks and records the answer without acting on it, to see \
                     how it does first.",
                ))
                .child(modes)
        },
    ));
    section = section.child(card);
    section
}

/// A config table's name in plain words.
pub fn group_title(name: &str) -> String {
    let known = match name {
        "agent" => "Assistant",
        "provider" => "Model providers",
        "decisions" => "Decision model",
        "execution" => "Files and commands",
        "terminal" => "Terminal",
        "state" => "Storage and history",
        "memory" => "Memory",
        "browser" => "Browser",
        "computer_use" => "Using this computer",
        "subagents" => "Helper agents",
        "cli_agents" => "Coding agents",
        "skills" => "Skills",
        "policy" => "Checks and limits",
        "telegram" | "telegram_bots" => "Telegram",
        "slack" | "slack_bots" => "Slack",
        "discord" | "discord_bots" => "Discord",
        "client_gateway" => "Apps",
        "daemon" => "Daemon",
        "files" => "Files and voice notes",
        "search" => "Web search",
        "nodes" => "Devices",
        "mcp" => "MCP servers",
        "diagnostics" => "Diagnostics",
        "checkpoints" => "Checkpoints",
        "triggers" => "Triggers",
        "health" => "Health checks",
        "tools" => "Tools",
        "behavior" => "Behavior",
        _ => "",
    };
    if known.is_empty() {
        human(name)
    } else {
        known.to_string()
    }
}

/// `snake_case` as words, first letter upper-case.
pub fn human(name: &str) -> String {
    let words = name.replace(['_', '-'], " ");
    let mut chars = words.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().chain(chars).collect(),
        None => String::new(),
    }
}

/// A setting's own name in plain words: its last part of the key.
pub fn setting_title(key: &str) -> String {
    let last = key.rsplit('.').next().unwrap_or(key);
    // A list entry (`fallbacks[0]`) reads as its table.
    human(last.split('[').next().unwrap_or(last))
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_usage_window_reads_as_what_is_left_and_when_it_resets() {
        use aidaemon_client_protocol::AgentUsageWindow;
        let now = 1_796_000_000_000;
        let mut window = AgentUsageWindow {
            group: "Gemini Models".into(),
            window: "5-hour".into(),
            remaining_percent: 93,
            resets_at_ms: Some(now + 60_000),
        };
        assert_eq!(
            super::usage_line(&window, now),
            format!(
                "Gemini Models · 5-hour: 93% left, resets {}",
                crate::ui::time::clock(now + 60_000)
            )
        );
        // Not started (or already past): no reset to show.
        window.resets_at_ms = None;
        window.group = String::new();
        assert_eq!(super::usage_line(&window, now), "5-hour: 93% left");
        window.resets_at_ms = Some(now - 1);
        assert_eq!(super::usage_line(&window, now), "5-hour: 93% left");
    }

    use super::*;

    #[test]
    fn toml_text_reads_plain_and_writes_back_quoted() {
        assert_eq!(plain("\"gpt-x\""), "gpt-x");
        assert_eq!(plain("90"), "90");
        assert_eq!(quoted("say \"hi\""), "\"say \\\"hi\\\"\"");
        assert_eq!(plain(&quoted("a\\b \"c\"")), "a\\b \"c\"");
    }

    #[test]
    fn keys_read_as_words() {
        assert_eq!(
            setting_title("state.retention.messages_days"),
            "Messages days"
        );
        assert_eq!(group_title("computer_use"), "Using this computer");
        assert_eq!(group_title("some_table"), "Some table");
    }
}

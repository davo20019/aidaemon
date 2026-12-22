//! AIDaemon's app: chat, approvals and the agent's running work, on the
//! desktops, the web and a terminal, from one Rust crate.

use nsh_core::prelude::*;

pub mod features;
pub mod link;
pub mod shell;
pub mod store;
pub mod ui;

/// The app's UI set (`nsh.json` `"rust"`).
#[native_module("aidaemon/native")]
fn native(registry: &mut Registry) {
    registry.register::<App>();
    registry.register::<Offline>();
}

/// What the terminal prints to its normal scrollback after the app leaves
/// the alternate screen: the open conversation, so it is still there to
/// scroll, search and copy.
static PARTING: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

/// Keep `text` to print once the terminal app has quit. It goes to the
/// real terminal, outside the app's drawing, and holds what the model and
/// its tools wrote: escape sequences in it (a title, the clipboard, links,
/// cursor moves over the scrollback) are taken out first.
pub fn set_parting_words(text: String) {
    if let Ok(mut parting) = PARTING.lock() {
        *parting = Some(aidaemon_client_core::text::plain_output(&text));
    }
}

/// What [`set_parting_words`] kept, once.
pub fn take_parting_words() -> Option<String> {
    PARTING.lock().ok().and_then(|mut p| p.take())
}

/// The folder the app was started in, when that means something (the
/// terminal app, run in a project's folder).
static WORKING_FOLDER: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

/// Start new conversations in the project of `folder`.
pub fn set_working_folder(folder: String) {
    if let Ok(mut here) = WORKING_FOLDER.lock() {
        *here = Some(folder);
    }
}

/// Frames waiting for an [`Offline`] root, from any thread.
static FEED: std::sync::Mutex<Vec<aidaemon_client_core::Update>> =
    std::sync::Mutex::new(Vec::new());

/// Whether the [`Offline`] root has taken everything [`feed`] handed it.
pub fn fed() -> bool {
    FEED.lock().is_ok_and(|f| f.is_empty())
}

/// The commands whose ids [`sent`] gives.
const LOGGED: &[&str] = &[
    "get_changes",
    "get_history",
    "get_settings",
    "list_models",
    "get_session_model",
    "set_session_model",
    "edit_queued",
    "list_queued",
    "archive_session",
    "delete_session",
    "revert_file",
    "set_session_project",
    "delete_project",
    "open_surface",
    "send_message",
    "list_project_files",
    "read_project_file",
    "list_folders",
    "make_folder",
    "list_devices",
    "pair_eink_device",
    "set_eink_access",
    "set_eink_terminal",
    "revoke_device",
    "get_system",
    "cancel_task",
    "get_run",
    "resolve_approval",
    "resolve_elicitation",
    "answer_unlock",
    "rename_agent",
    "list_memories",
    "edit_memory",
    "archive_memory",
    "restore_memory",
    "merge_memory",
    "dismiss_memory_overlap",
    "confirm_memory",
    "forget_memory",
    "model_setup",
    "close_shell",
    "open_shell",
    "list_automations",
    "change_automation",
    "edit_automation",
];

/// Hand `updates` to the [`Offline`] root, as the link would.
pub fn feed(updates: impl IntoIterator<Item = aidaemon_client_core::Update>) {
    if let Ok(mut feed) = FEED.lock() {
        feed.extend(updates);
    }
}

/// The ids of commands an [`Offline`] root queued, newest last, with their
/// `type`: tests answer them as the daemon would.
static SENT: std::sync::Mutex<Vec<(String, String)>> = std::sync::Mutex::new(Vec::new());
static SETTINGS_SENT: std::sync::Mutex<Vec<(String, String)>> = std::sync::Mutex::new(Vec::new());
static SETUP_SENT: std::sync::Mutex<Vec<(String, String)>> = std::sync::Mutex::new(Vec::new());

/// Every setup step an [`Offline`] root queued, as its request id and
/// JSON, oldest first.
pub fn setup_sent() -> Vec<(String, String)> {
    SETUP_SENT.lock().map(|s| s.clone()).unwrap_or_default()
}

/// Every settings change an [`Offline`] root queued, as JSON, oldest first.
pub fn settings_sent() -> Vec<String> {
    settings_sent_ids()
        .into_iter()
        .map(|(_, json)| json)
        .collect()
}

/// [`settings_sent`] with each change's request id.
pub fn settings_sent_ids() -> Vec<(String, String)> {
    SETTINGS_SENT.lock().map(|s| s.clone()).unwrap_or_default()
}

/// The id of the last command of `kind` (its `type`, as `get_changes`) an
/// [`Offline`] root queued.
pub fn sent(kind: &str) -> Option<String> {
    SENT.lock()
        .ok()?
        .iter()
        .rev()
        .find(|(_, k)| k == kind)
        .map(|(id, _)| id.clone())
}

/// How many commands of `kind` the app has sent (of the [`LOGGED`] ones).
pub fn sent_count(kind: &str) -> usize {
    SENT.lock()
        .map(|s| s.iter().filter(|(_, k)| k == kind).count())
        .unwrap_or(0)
}

/// The shell over a store fed by [`feed`] instead of a link: tests and
/// previews drive it with gateway frames.
#[component]
pub fn Offline() -> impl IntoElement {
    let store = store::Store::new();
    provide_context(store);
    // The commands seen already: each is read once, not every tick (the
    // queue only grows here, with nothing to answer it).
    let seen = std::rc::Rc::new(std::cell::RefCell::new(std::collections::HashSet::new()));
    set_interval(std::time::Duration::from_millis(20), move || {
        let updates = FEED
            .lock()
            .map(|mut f| std::mem::take(&mut *f))
            .unwrap_or_default();
        store.update_all(updates);
        for (id, kind, json) in store.queued_new(&mut seen.borrow_mut()) {
            let log = match kind.as_str() {
                "change_settings" => &SETTINGS_SENT,
                "setup" => &SETUP_SENT,
                kind if LOGGED.contains(&kind) => {
                    if let Ok(mut sent) = SENT.lock() {
                        sent.push((id, kind.to_owned()));
                    }
                    continue;
                }
                _ => continue,
            };
            if let Ok(mut sent) = log.lock() {
                sent.push((id, json));
            }
        }
    });
    main_window(store)
}

/// The root: the store, the link, the shell.
#[component]
pub fn App() -> impl IntoElement {
    let store = store::Store::new();
    provide_context(store);
    if let Some(folder) = WORKING_FOLDER.lock().ok().and_then(|mut f| f.take()) {
        store.set_here(folder);
    }
    store.restore();
    ui::face::load();
    link::start(store);
    main_window(store)
}

/// The app's one window (NSH draws nothing on a desktop outside a
/// window), holding the shell; its content is the whole screen elsewhere.
/// Closing it quits, as the app has no other window to keep running for.
fn main_window(store: store::Store) -> impl IntoElement {
    nsh_core::element::desktop::set_quit_mode(nsh_core::desktop::QuitMode::LastWindowClosed);
    nsh_core::element::desktop::window()
        .id("main")
        .content(move || {
            view()
                .flex_1()
                .bg(ui::colors::BACKGROUND)
                .text_color(ui::colors::TEXT)
                .child(shell::shell(store))
        })
}

#[cfg(test)]
mod parting_tests {
    #[test]
    fn the_quit_transcript_carries_no_escape_sequences() {
        super::set_parting_words(
            "Reply\u{1b}]52;c;ZXZpbA==\u{7} done\u{1b}]0;title\u{7}\n\u{9b}2J\u{1b}[2Jend".into(),
        );
        let text = super::take_parting_words().unwrap();
        assert!(
            !text.chars().any(|c| c.is_control() && c != '\n'),
            "{text:?}"
        );
        assert!(text.starts_with("Reply done"), "{text:?}");
    }
}

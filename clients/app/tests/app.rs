//! The app on the real engine, headless, fed gateway frames as the link
//! would deliver them.

use aidaemon_client_core::Update;
use aidaemon_client_protocol::ServerFrame;
use nsh_app_aidaemon::{Offline, fed, feed, sent, sent_count};
use nsh_engine::{EngineConfig, Points, Root, Size};
use nsh_testing::Headless;

fn frame(json: &str) -> Update {
    Update::Frame(serde_json::from_str::<ServerFrame>(json).expect("a frame"))
}

/// `json`, a reply, answering the command the app sent as `id`: the app
/// takes only the answer to its own request.
fn answer(id: &str, json: &str) -> Update {
    let mut reply: serde_json::Value = serde_json::from_str(json).expect("a frame");
    reply["request_id"] = serde_json::Value::String(id.to_owned());
    frame(&reply.to_string())
}

/// The id of the last command of `kind` the app sent, once it has.
fn wait_sent(kind: &str) -> Result<String, String> {
    for _ in 0..100 {
        if let Some(id) = sent(kind) {
            return Ok(id);
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    Err(format!("no {kind} was sent"))
}

/// The id of a command of `kind` sent after `before` (the last such id
/// when the step began): earlier tests' commands stay in the list.
fn wait_sent_new(kind: &str, before: Option<String>) -> Result<String, String> {
    for _ in 0..100 {
        if let Some(id) = sent(kind).filter(|id| Some(id) != before.as_ref()) {
            return Ok(id);
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    Err(format!("no new {kind} was sent"))
}

/// Waits until the app has taken what was fed and drawn what it changed:
/// a press steps to a view by its id, and one the update is about to
/// rebuild takes the press and goes (on a loaded machine the update can
/// land between the look and the press).
fn settle(app: &mut Headless) -> Result<(), String> {
    for _ in 0..250 {
        if fed() {
            break;
        }
        app.next_change(std::time::Duration::from_millis(20))?;
    }
    if !fed() {
        return Err("the app never took what was fed".into());
    }
    // Then what it changed, until nothing more comes for a while.
    for _ in 0..50 {
        let before = app.screen().texts().join("\u{1}");
        app.next_change(std::time::Duration::from_millis(60))?;
        if app.screen().texts().join("\u{1}") == before {
            return Ok(());
        }
    }
    Ok(())
}

/// A press as a finger makes it once nothing is over its target. A menu or
/// sheet just chosen from still covers the page while its exit motion runs
/// (longer on a loaded machine: CI's runners, the full suite), and nsh
/// fails a press that something covers. So a covered press waits for the
/// cover to go, 5 s at most, as a browser test's actions wait for their
/// target to take events; a cover that stays still fails the step.
trait PressWhenClear {
    fn press_clear(&mut self, selector: &str) -> Result<(), String>;
}

impl PressWhenClear for Headless {
    fn press_clear(&mut self, selector: &str) -> Result<(), String> {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            match self.press(selector) {
                // nsh-testing's own failure format for a covered target
                // (machine format: its `failure::covered` message).
                Err(e) if e.contains("` is covered: ") && std::time::Instant::now() < deadline => {
                    self.next_frame(std::time::Duration::from_millis(50))?;
                }
                done => return done,
            }
        }
    }
}

/// The feed is one per process: tests take turns.
static TURN: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn start() -> Headless {
    start_at(1280.0, 820.0)
}

/// The tests never reach a daemon on this machine: owner pairing (the
/// phone step's QR code) signs in with the local token, so point it at a
/// file that does not exist.
fn no_local_daemon() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        // SAFETY: set once, before any test starts an engine that reads it.
        unsafe {
            std::env::remove_var("AIDAEMON_CLIENT_TOKEN");
            std::env::set_var(
                "AIDAEMON_CLIENT_TOKEN_FILE",
                std::env::temp_dir().join("aidaemon-app-tests-no-daemon/client-token"),
            );
        }
    });
}

fn start_at(width: f32, height: f32) -> Headless {
    no_local_daemon();
    let mut config = EngineConfig::new(Root::of::<Offline>());
    config.viewport = Size::new(Points(width), Points(height));
    Headless::start(config).unwrap()
}

/// A desktop window, with a mouse to hover with.
fn start_desktop() -> Headless {
    no_local_daemon();
    let mut config = EngineConfig::new(Root::of::<Offline>());
    config.viewport = Size::new(Points(1280.0), Points(820.0));
    config.environment.os = nsh_core::platform::Os::MacOs;
    config.environment.idiom = nsh_core::platform::Idiom::Desktop;
    Headless::start(config).unwrap()
}

/// How wide the conversation page was laid out.
fn conversation_width(app: &Headless) -> f32 {
    app.screen()
        .layout_nodes()
        .iter()
        .find(|n| n.test_id.as_deref() == Some("conversation") && !n.hidden)
        .map(|n| n.bounds.size.width.0)
        .unwrap_or(0.0)
}

#[test]
fn the_conversation_fills_a_phone_and_the_room_beside_the_panes() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    // A phone: the page alone, as wide as the screen.
    let mut app = start_at(390.0, 844.0);
    app.wait_for("What can I help you with?")?;
    let phone = conversation_width(&app);
    assert!(
        phone > 380.0,
        "conversation is {phone} pt wide on a 390 pt screen"
    );
    // A roomy window: the page takes what the panes leave.
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    let desk = conversation_width(&app);
    assert!(
        desk > 600.0,
        "conversation is {desk} pt wide in a 1280 pt window"
    );
    Ok(())
}

#[test]
fn a_streamed_reply_an_approval_and_the_turn_s_activity() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([
        Update::Connected,
        frame(
            r#"{"type":"ack","request_id":"r0","result":{"type":"sessions","sessions":[{"id":"app:synthetic-1","channel":"app","title":"Fix the flaky test","writable":true}]}}"#,
        ),
    ]);
    app.wait_for("Fix the flaky test")?;
    app.press_clear("Fix the flaky test >> nth=0")?;
    // A conversation away from code has no details pane: its steps are
    // in the chat, as they run and under the reply after.
    assert!(app.press_clear("Steps").is_err());
    feed([
        frame(
            r#"{"type":"event","seq":1,"at_ms":1,"session_id":"app:synthetic-1","event":{"type":"user_message","session_id":"app:synthetic-1","text":"Why does it fail on CI?","origin":"app"}}"#,
        ),
        frame(
            r#"{"type":"event","seq":2,"at_ms":2,"session_id":"app:synthetic-1","event":{"type":"turn_started","turn_id":"t1","session_id":"app:synthetic-1","origin":"app"}}"#,
        ),
        frame(
            r#"{"type":"event","at_ms":3,"session_id":"app:synthetic-1","event":{"type":"turn_status","turn_id":"t1","status":{"kind":"tool_started","name":"terminal","summary":"cargo test -q","activity":"run"}}}"#,
        ),
        // The command's output, its colours a terminal's.
        frame(
            r#"{"type":"event","at_ms":3,"session_id":"app:synthetic-1","event":{"type":"turn_status","turn_id":"t1","status":{"kind":"tool_progress","name":"terminal","chunk":"running 3 tests\n\u001b[31mtest port_race ... FAILED\u001b[0m\n"}}}"#,
        ),
        frame(
            r#"{"type":"event","at_ms":4,"session_id":"app:synthetic-1","event":{"type":"turn_delta","turn_id":"t1","text":"It races on the **shared** port."}}"#,
        ),
        frame(
            r#"{"type":"event","seq":3,"at_ms":5,"session_id":"app:synthetic-1","event":{"type":"approval_requested","approval":{"id":"ap1","session_id":"app:synthetic-1","kind":"command","risk":"medium","summary":"Run a command","options":["approve_once","deny"],"requested_at_ms":5,"card":{"action":{"kind":"command","line":"git push origin fix-port"}}}}}"#,
        ),
    ]);
    app.wait_for("Why does it fail on CI?")?;
    app.wait_for("label:Tools so far")?;
    app.wait_for("1 tool")?;
    app.wait_for("git push origin fix-port")?;
    app.wait_for("Allow once")?;
    // The conversation waits on its owner: it leads the list.
    app.wait_for("Needs you")?;
    // Waiting on its owner, the working line says so, not the last tool.
    app.wait_for("text:Waiting for your approval")?;
    feed([frame(
        r#"{"type":"event","seq":4,"at_ms":6,"session_id":"app:synthetic-1","event":{"type":"turn_completed","turn_id":"t1","text":"It races on the shared port.","state":"completed","outcome":"partial"}}"#,
    )]);
    app.wait_for("Partial · Review what remains before continuing")?;
    // The reply keeps a line of what its turn did, in words; opened, each
    // call reads as what it did to what.
    app.wait_for("Ran 1 command")?;
    app.press_clear("Ran 1 command")?;
    app.wait_for("text:Ran")?;
    app.wait_for("text:cargo test -q")?;
    Ok(())
}

#[test]
fn a_site_scoped_click_card_names_the_site_and_the_button() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([
        Update::Connected,
        frame(
            r#"{"type":"ack","request_id":"r0","result":{"type":"sessions","sessions":[{"id":"app:synthetic-2","channel":"app","title":"Order the synthetic parts","writable":true}]}}"#,
        ),
    ]);
    app.wait_for("Order the synthetic parts")?;
    app.press_clear("Order the synthetic parts >> nth=0")?;
    feed([frame(
        r#"{"type":"event","seq":1,"at_ms":5,"session_id":"app:synthetic-2","event":{"type":"approval_requested","approval":{"id":"ap-click","session_id":"app:synthetic-2","kind":"command","risk":"medium","summary":"Your assistant wants to click a button on https://shop.acme.example in the browser.","detail":"button#checkout","options":["approve_once","approve_session","deny"],"requested_at_ms":5,"card":{"action":{"kind":"click_on_site","site":"https://shop.acme.example","target":"button#checkout"}}}}}"#,
    )]);
    app.wait_for("text:Click buttons on https://shop.acme.example")?;
    app.wait_for("button#checkout")?;
    app.wait_for("Allow this session")?;
    Ok(())
}

#[test]
fn offline_says_why() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    feed([Update::Disconnected(aidaemon_client_core::Disconnect {
        kind: aidaemon_client_core::DropKind::DaemonNotRunning,
        reason: "refused".into(),
        retry_in: std::time::Duration::from_secs(2),
    })]);
    app.wait_for("Can't reach the daemon")?;
    Ok(())
}

#[test]
fn a_dropped_connection_does_not_keep_a_turn_spinning() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    feed([
        Update::Connected,
        frame(
            r#"{"type":"ack","request_id":"r0","result":{"type":"sessions","sessions":[{"id":"app:synthetic-12","channel":"app","title":"Check the backups","writable":true}]}}"#,
        ),
        frame(
            r#"{"type":"event","seq":1,"at_ms":1,"session_id":"app:synthetic-12","event":{"type":"turn_started","turn_id":"t12","session_id":"app:synthetic-12","origin":"app"}}"#,
        ),
    ]);
    app.wait_for("label:Working")?;
    // Offline past the quiet few seconds: the app no longer knows.
    feed([Update::Disconnected(aidaemon_client_core::Disconnect {
        kind: aidaemon_client_core::DropKind::Dropped,
        reason: "the socket ended".into(),
        retry_in: std::time::Duration::from_secs(2),
    })]);
    app.wait_for_within(
        "label:Was working when the connection dropped",
        std::time::Duration::from_secs(10),
    )?;
    // Back, with the finish it missed: the ring goes.
    feed([
        Update::Connected,
        frame(
            r#"{"type":"event","seq":2,"at_ms":2,"session_id":"app:synthetic-12","event":{"type":"turn_completed","turn_id":"t12","text":"The backups ran.","state":"completed"}}"#,
        ),
    ]);
    app.wait_for_gone(
        "label:Was working when the connection dropped",
        std::time::Duration::from_secs(5),
    )?;
    Ok(())
}

#[test]
fn the_name_carries_the_connection_as_a_dot_only_when_something_is_wrong() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    // Connected: the name stands alone.
    feed([Update::Connected]);
    app.wait_for("AIDaemon")?;
    assert!(
        app.wait_for("label:Connected to the daemon, open System")
            .is_err()
    );
    // The daemon refuses the app (down at once; a brief drop reads as
    // connected for a few seconds): the dot says so and opens System.
    feed([Update::Disconnected(aidaemon_client_core::Disconnect {
        kind: aidaemon_client_core::DropKind::Unauthorized,
        reason: "synthetic key revoked".into(),
        retry_in: std::time::Duration::from_secs(30),
    })]);
    let dot = "label:The daemon refused this app: synthetic key revoked, open System";
    app.wait_for(dot)?;
    app.press_clear(dot)?;
    app.wait_for("Reading the daemon's status")?;
    Ok(())
}

#[test]
fn the_name_goes_home() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    feed([
        Update::Connected,
        frame(
            r#"{"type":"ack","request_id":"r0","result":{"type":"sessions","sessions":[{"id":"app:synthetic-9","channel":"app","title":"Garden notes","writable":true}]}}"#,
        ),
    ]);
    app.wait_for("Garden notes")?;
    app.press_clear("Garden notes >> nth=0")?;
    app.wait_for_gone(
        "What can I help you with?",
        std::time::Duration::from_secs(5),
    )?;
    app.press_clear("AIDaemon, home")?;
    app.wait_for("What can I help you with?")?;
    Ok(())
}

#[test]
fn a_long_sidebar_makes_its_rows_as_scrolling_reaches_them() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start_desktop();
    let sessions: Vec<String> = (0..150)
        .map(|i| {
            format!(
                r#"{{"id":"app:synthetic-long-{i}","channel":"app","title":"Synthetic row {i:03}","writable":true,"last_activity_ms":{}}}"#,
                1_000_000 - i
            )
        })
        .collect();
    feed([
        Update::Connected,
        frame(&format!(
            r#"{{"type":"ack","request_id":"r0","result":{{"type":"sessions","sessions":[{}]}}}}"#,
            sessions.join(",")
        )),
    ]);
    app.wait_for("Synthetic row 000")?;
    // The first page only: the web lays out every row it makes, so making
    // all of them each time Home shows was a long frame (Back from a
    // project, live 2026-12-06).
    assert!(
        !app.shows("Synthetic row 149"),
        "every row was made at once"
    );
    // Scrolling reaches every one.
    for _ in 0..40 {
        if app.shows("Synthetic row 149") {
            return Ok(());
        }
        app.scroll("Synthetic row 000", Points(1500.0))?;
    }
    Err("scrolling never reached the last conversation".into())
}

#[test]
fn the_agent_moves_the_view_and_says_why() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    feed([
        Update::Connected,
        frame(
            r#"{"type":"ack","request_id":"r0","result":{"type":"sessions","sessions":[{"id":"app:synthetic-2","channel":"app","title":"Plan for Acme Corp","writable":true}]}}"#,
        ),
        frame(
            r#"{"type":"event","seq":1,"at_ms":1,"event":{"type":"view_action","action":{"kind":"open_session","session_id":"app:synthetic-2"},"reason":"the plan is ready"}}"#,
        ),
    ]);
    app.wait_for("Moved to Plan for Acme Corp")?;
    app.wait_for("the plan is ready")?;
    Ok(())
}

/// A daemon's settings, as `get_settings` answers.
const SETTINGS: &str = r#"{"settings": {"bots": [{"allowed_user_ids": ["telegram:synthetic-user-1"], "created_at": "2026-01-01 00:00:00", "id": 3, "platform": "telegram"}], "chatgpt_signed_in": true, "checked": {"models": ["gpt-x", "gpt-y"], "preset": "openai", "suggested": "gpt-x"}, "config_path": "/home/synthetic/.aidaemon/config.toml", "connected": [{"credential": "signed_in", "models": ["synthetic-model-1"], "hard_model": "synthetic-strong", "quick_model": "synthetic-quick", "name": "OpenAI (ChatGPT subscription)", "preset": "openai_chatgpt", "usage": {"plan": "plus", "windows": [{"minutes": 300, "used_percent": 42}, {"minutes": 10080, "used_percent": 18}], "read_at_ms": 1700000000000}}, {"base_url": "https://api.example.com/v1", "credential": "key_in_file", "failover": 0, "key_setting": "provider.fallbacks[0].api_key", "models": ["gpt-x"], "offered_models": ["gpt-x", "gpt-astra-synthetic"], "quick_model": "gpt-x", "name": "OpenAI", "preset": "openai"}, {"credential": "key_stored", "failover": 1, "key_setting": "provider.fallbacks[1].api_key", "models": ["synthetic-a"], "name": "Anthropic", "preset": "anthropic", "usage": {"balance": {"used_cents": 350, "limit_cents": 1000, "remaining_cents": 650}, "read_at_ms": 1700000000000}}], "database_encrypted": true, "database_path": "/home/synthetic/.aidaemon/aidaemon.db", "groups": [{"name": "provider", "settings": [{"applies": "reload", "description": "The model most turns use.", "example": "\"openai/gpt-4o\"", "guarded": false, "key": "provider.models.default", "kind": "text", "secret_set": false, "value": "\"synthetic-model-1\""}, {"applies": "reload", "guarded": true, "key": "provider.api_key", "kind": "secret", "secret_set": true}]}], "mcp_servers": [{"command": "synthetic-mcp --root /tmp", "enabled": true, "from_config": false, "name": "files", "tools": ["read_file"]}], "notices": ["The database moves to /data/aidaemon.db at the next restart."], "providers": [{"billing": "per_token", "key_url": "https://platform.openai.com/api-keys", "model": "gpt-x", "name": "OpenAI", "needs_base_url": false, "needs_key": true, "preset": "openai"}], "reload_pending": true, "restart_pending": false, "updates": {"current": "0.29.2", "latest": "0.29.3", "available": true, "checked_at_ms": 1700000000000, "release_url": "https://github.com/davo20019/aidaemon/releases/tag/v0.29.3", "how": "itself"}}, "type": "settings"}"#;

#[test]
fn the_terminal_settings_are_one_page_of_models_reached_by_keyboard() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    no_local_daemon();
    let mut config = EngineConfig::new(Root::of::<Offline>());
    config.viewport = Size::new(Points(1280.0), Points(820.0));
    config.environment.idiom = nsh_core::platform::Idiom::Terminal;
    let mut app = Headless::start(config).unwrap();
    app.wait_for("What can I help you with?")?;
    let before = sent("get_settings");
    feed([Update::Connected]);
    // From the keyboard: the command palette, then Settings.
    app.press_key("mod+k")?;
    app.wait_for("Settings: change how the daemon runs")?;
    app.type_text("label:Commands", "settings")?;
    app.press_key("Enter")?;
    let id = wait_sent_new("get_settings", before)?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{SETTINGS}}}"#
    ))]);
    // No tabs to reach: the models per job are the page.
    app.wait_for("synthetic-strong")?;
    app.wait_for("synthetic-quick")?;
    // What each account has used, where its provider says.
    app.wait_for("Signed in to ChatGPT · Plus plan")?;
    app.wait_for("5-hour limit")?;
    app.wait_for("42% used")?;
    app.wait_for("Weekly limit")?;
    app.wait_for("$6.50 left of $10.00")?;
    app.wait_for("On this device")?;
    if app.shows("Connections") || app.shows("Advanced") {
        return Err("the terminal shows the settings tabs".into());
    }
    // Failovers are tried in order: the last moves up, not down.
    if app.shows("label:Move Anthropic down") || app.shows("label:Move OpenAI up") {
        return Err("a failover offers a move past an end".into());
    }
    app.press_clear("label:Move Anthropic up")?;
    let mut moved = false;
    for _ in 0..100 {
        moved = nsh_app_aidaemon::settings_sent().iter().any(|c| {
            serde_json::from_str::<serde_json::Value>(c).is_ok_and(|c| {
                c["change"]
                    == serde_json::json!({"kind": "move_failover", "index": 1, "to": 0, "expect": "Anthropic"})
            })
        });
        if moved {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    if !moved {
        return Err("no move_failover was sent".into());
    }
    for (id, json) in nsh_app_aidaemon::settings_sent_ids() {
        if json.contains("move_failover") {
            feed([frame(&format!(
                r#"{{"type":"ack","request_id":"{id}","result":{{"type":"settings_changed","outcome":{{"kind":"done","message":"Moved"}}}}}}"#
            ))]);
        }
    }
    // Answered, the cards take presses again.
    let mut pressed = Err(String::new());
    for _ in 0..100 {
        pressed = app.press_clear("label:Change the models OpenAI uses");
        if pressed.is_ok() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    pressed?;
    app.wait_for("label:Hard work model")?;
    // A backup turns off without being removed.
    app.press_clear("label:Turn Anthropic off without removing it")?;
    let mut turned = false;
    for _ in 0..100 {
        turned = nsh_app_aidaemon::settings_sent().iter().any(|c| {
            serde_json::from_str::<serde_json::Value>(c).is_ok_and(|c| {
                c["change"]
                    == serde_json::json!({"kind": "turn_failover", "index": 1, "on": false, "expect": "Anthropic"})
            })
        });
        if turned {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    if !turned {
        return Err("no turn_failover was sent".into());
    }
    Ok(())
}

/// Waits for a settings change of `kind` to be sent, and acks it.
fn sent_settings_change(kind: &str) -> Result<(), String> {
    let wanted = format!("\"kind\":\"{kind}\"");
    for _ in 0..100 {
        if let Some((id, _)) = nsh_app_aidaemon::settings_sent_ids()
            .into_iter()
            .rev()
            .find(|(_, change)| change.contains(&wanted))
        {
            feed([frame(&format!(
                r#"{{"type":"ack","request_id":"{id}","result":{{"type":"settings_changed","outcome":{{"kind":"done","message":"Done"}}}}}}"#
            ))]);
            return Ok(());
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    Err(format!("no {kind} was sent"))
}

#[test]
fn settings_shows_a_newer_version_and_installs_it() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([Update::Connected]);
    let before = sent("get_settings");
    app.press_clear("Settings: change how the daemon runs")?;
    let id = wait_sent_new("get_settings", before)?;
    let result = SETTINGS;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{result}}}"#
    ))]);
    app.wait_for("AIDaemon v0.29.3 is out")?;
    app.wait_for("Update available")?;
    app.press_clear("Check now")?;
    sent_settings_change("check_for_update")?;
    app.press_clear("Update now")?;
    sent_settings_change("install_update")
}

#[test]
fn the_settings_page_reads_the_settings_and_says_what_changed() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([Update::Connected]);
    // Earlier tests' requests stay in the sent list: wait for this one's.
    let before = sent("get_settings");
    app.press_clear("Settings: change how the daemon runs")?;
    app.wait_for("Reading settings")?;
    feed([frame(
        r#"{"type":"event","at_ms":1,"event":{"type":"settings_updated","ok":true,"message":"Updated memory.retention_days = 30"}}"#,
    )]);
    app.wait_for("Updated memory.retention_days = 30")?;
    // The settings arrive: a value edits as TOML in a code editor, and
    // another key is typed with the known keys suggested.
    let id = wait_sent_new("get_settings", before)?;
    let result = SETTINGS;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{result}}}"#
    ))]);
    // What Enter does while the agent works is this device's choice.
    app.wait_for("On this device")?;
    app.wait_for("While the agent works, Enter >> nth=0")?;
    // Update checks, and whether they count this install, are on General.
    app.wait_for("Count this install")?;
    app.wait_for("Ask before installing")?;
    // What the daemon's update check found, and what to do about it.
    app.wait_for("AIDaemon v0.29.3 is out")?;
    app.wait_for("What's new")?;
    // On a touch screen the note comes in under the top bar, over the
    // tabs: it leaves by itself before a tab is pressed.
    app.wait_for_gone(
        "Updated memory.retention_days = 30",
        std::time::Duration::from_secs(10),
    )?;
    // Providers name a model per job; a key in the file offers the keychain,
    // and a failover never offers the provider already in use.
    app.press_clear("Models")?;
    app.wait_for("synthetic-strong")?;
    app.wait_for("synthetic-quick")?;
    app.wait_for("Key in config.toml")?;
    app.wait_for("Move to keychain")?;
    // Each provider's models per job are the owner's to pick, failovers
    // included; an emptied job goes back to the catalog's model.
    app.press_clear("label:Change the models OpenAI uses")?;
    app.wait_for("label:Hard work model")?;
    // The provider's catalog models are a tap away; free text still wins.
    app.press_clear("label:Use gpt-astra-synthetic for hard work")?;
    app.clear("label:Hard work model")?;
    app.type_text("label:Hard work model", "gpt-strong-synthetic")?;
    // The current model is shown; emptied, the catalog's returns.
    app.clear("label:Quick jobs model")?;
    app.press_clear("Save models")?;
    app.wait_for_gone("label:Hard work model", std::time::Duration::from_secs(5))?;
    let mut changes = Vec::new();
    for _ in 0..100 {
        changes = nsh_app_aidaemon::settings_sent();
        if changes.len() >= 2 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    for (id, _) in nsh_app_aidaemon::settings_sent_ids() {
        feed([frame(&format!(
            r#"{{"type":"ack","request_id":"{id}","result":{{"type":"settings_changed","outcome":{{"kind":"done","message":"Saved"}}}}}}"#
        ))]);
    }
    let changes: Vec<serde_json::Value> = changes
        .iter()
        .filter_map(|c| serde_json::from_str::<serde_json::Value>(c).ok())
        .map(|c| c["change"].clone())
        .collect();
    let hard = serde_json::json!({"kind": "set", "key": "provider.fallbacks[0].models.smart", "value": "\"gpt-strong-synthetic\""});
    let reset = serde_json::json!({"kind": "set", "key": "provider.fallbacks[0].models.fast"});
    if !changes.contains(&hard) || !changes.contains(&reset) {
        return Err(format!("the model changes sent: {changes:?}"));
    }
    feed([frame(
        r#"{"type":"event","at_ms":2,"event":{"type":"settings_updated","ok":true,"message":"Updated provider.fallbacks[0].models.smart"}}"#,
    )]);
    app.wait_for("Updated provider.fallbacks[0].models.smart")?;
    app.press_clear("Add a backup")?;
    app.wait_for("Tried when the providers before it fail.")?;
    app.wait_for("Every provider here is already in use.")?;
    if app.shows("Billed per use") {
        return Err("the failover list offers OpenAI again".into());
    }
    app.wait_for_gone(
        "Updated provider.fallbacks[0].models.smart",
        std::time::Duration::from_secs(10),
    )?;
    app.press_clear("Advanced")?;
    app.wait_for("Another setting")?;
    app.type_text("label:Setting key", "provider.mo")?;
    app.wait_for("provider.models.default")?;
    app.press_clear("provider.models.default")?;
    // A value opens in the code editor.
    app.press_clear("Model providers · 2 changed")?;
    app.press_clear("Edit >> nth=0")?;
    app.wait_for("label:Value of provider.models.default")?;
    Ok(())
}

#[test]
fn a_coding_agent_s_mode_is_picked_and_full_access_waits_for_approval() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    let before = sent("get_settings");
    feed([Update::Connected]);
    app.press_clear("Settings: change how the daemon runs")?;
    let id = wait_sent_new("get_settings", before)?;
    let result = SETTINGS.replace(
        r#""restart_pending": false, "#,
        r#""restart_pending": false, "coding_agents": [{"name": "claude", "program": "Claude Code", "mode": "checked", "modes": ["checked", "every_command", "full_access"]}, {"name": "synthetic-agent", "program": "Acme Coder", "modes": ["full_access"], "note": "Acme Coder's requests cannot be checked."}], "#,
    );
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{result}}}"#
    ))]);
    app.wait_for("Full access: Runs on this machine with nothing checked. Fastest; your rules don't see what it does.")?;
    app.wait_for("Claude Code")?;
    app.wait_for("synthetic-agent")?;
    // An agent with no mode yet says it may not run, and why it offers
    // fewer modes.
    app.wait_for("Not allowed to run delegated work yet.")?;
    app.wait_for("Acme Coder's requests cannot be checked.")?;
    app.wait_for("Checked by AIDaemon >> nth=0")?;
    // Full access goes to the daemon, which asks first.
    let before = nsh_app_aidaemon::settings_sent_ids().len();
    app.press_clear("label:Claude Code permission mode")?;
    app.press_clear("Full access")?;
    let mut change = None;
    for _ in 0..100 {
        change = nsh_app_aidaemon::settings_sent_ids()
            .into_iter()
            .skip(before)
            .find(|(_, c)| c.contains("set_agent_mode"));
        if change.is_some() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    let (id, json) = change.ok_or("no set_agent_mode was sent")?;
    let sent: serde_json::Value = serde_json::from_str(&json).map_err(|e| e.to_string())?;
    if sent["change"]
        != serde_json::json!({"kind": "set_agent_mode", "agent": "claude", "mode": "full_access"})
    {
        return Err(format!("the change sent: {}", sent["change"]));
    }
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{{"type":"settings_changed","outcome":{{"kind":"awaiting_approval","approval_id":"ap-synthetic-1"}}}}}}"#
    ))]);
    app.wait_for("Waiting for your approval")?;
    Ok(())
}

#[test]
fn a_coding_agents_usage_left_shows_under_it_on_the_models_tab() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    let before = sent("get_settings");
    feed([Update::Connected]);
    app.press_clear("Settings: change how the daemon runs")?;
    let id = wait_sent_new("get_settings", before)?;
    let result = SETTINGS.replace(
        r#""restart_pending": false, "#,
        r#""restart_pending": false, "coding_agents": [{"name": "agy", "program": "Antigravity CLI", "mode": "every_command", "modes": ["every_command", "full_access"], "readiness": "ready", "takes_model": true, "usage": [{"group": "Synthetic Models", "window": "Weekly", "remaining_percent": 64}, {"group": "Synthetic Models", "window": "5-hour", "remaining_percent": 0}]}], "#,
    );
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{result}}}"#
    ))]);
    app.wait_for("On this device")?;
    app.press_clear("Models")?;
    app.wait_for("Usage left")?;
    app.wait_for("Synthetic Models · Weekly: 64% left")?;
    app.wait_for("Synthetic Models · 5-hour: 0% left")?;
    app.wait_for("Out of usage")?;
    Ok(())
}

#[test]
fn a_coding_agents_thinking_level_follows_the_model_it_runs() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    let before = sent("get_settings");
    feed([Update::Connected]);
    app.press_clear("Settings: change how the daemon runs")?;
    let id = wait_sent_new("get_settings", before)?;
    let agent = |model: &str| {
        format!(
            r#""restart_pending": false, "coding_agents": [{{"name": "claude", "program": "Claude Code", "mode": "checked", "modes": ["checked"], "readiness": "ready", "takes_model": true, "default_model": "synthetic-large",{model} "effort": "xhigh", "models": [{{"id": "synthetic-large", "name": "Synthetic Large", "efforts": [{{"id": "low", "name": "Low"}}, {{"id": "high", "name": "High"}}, {{"id": "max", "name": "Max"}}], "default_effort": "high"}}, {{"id": "synthetic-small", "name": "Synthetic Small"}}]}}], "#
        )
    };
    let result = SETTINGS.replace(r#""restart_pending": false, "#, &agent(""));
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{result}}}"#
    ))]);
    app.wait_for("On this device")?;
    app.press_clear("Models")?;
    // Its default model lists levels; a saved level it doesn't list runs
    // as its default, and shows so.
    app.wait_for("Thinking")?;
    app.wait_for("Its default (High)")?;
    let before = nsh_app_aidaemon::settings_sent_ids().len();
    app.press_clear("label:Claude Code thinking")?;
    app.press_clear("Max")?;
    let mut change = None;
    for _ in 0..100 {
        change = nsh_app_aidaemon::settings_sent_ids()
            .into_iter()
            .skip(before)
            .find(|(_, c)| c.contains("set_agent_effort"));
        if change.is_some() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    let (_, json) = change.ok_or("no set_agent_effort was sent")?;
    let sent_change: serde_json::Value = serde_json::from_str(&json).map_err(|e| e.to_string())?;
    if sent_change["change"]
        != serde_json::json!({"kind": "set_agent_effort", "agent": "claude", "effort": "max"})
    {
        return Err(format!("the change sent: {}", sent_change["change"]));
    }
    // The owner picks a model that lists no levels: once settings are read
    // again, the Thinking picker is gone.
    let before = sent("get_settings");
    feed([frame(
        r#"{"type":"event","at_ms":3,"event":{"type":"settings_updated","ok":true,"message":"Claude Code now works with synthetic-small"}}"#,
    )]);
    let id = wait_sent_new("get_settings", before)?;
    let result = SETTINGS.replace(
        r#""restart_pending": false, "#,
        &agent(r#" "model": "synthetic-small","#),
    );
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{result}}}"#
    ))]);
    app.wait_for("Synthetic Small")?;
    app.wait_for_gone(
        "label:Claude Code thinking",
        std::time::Duration::from_secs(5),
    )?;
    Ok(())
}

#[test]
fn agy_s_sign_in_is_picked_in_the_app_and_a_key_is_pasted_there() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    let before = sent("get_settings");
    feed([Update::Connected]);
    app.press_clear("Settings: change how the daemon runs")?;
    let id = wait_sent_new("get_settings", before)?;
    let result = SETTINGS.replace(
        r#""restart_pending": false, "#,
        r#""restart_pending": false, "coding_agents": [{"name": "agy", "program": "Antigravity CLI", "mode": "every_command", "modes": ["every_command", "full_access"], "readiness": "ready", "takes_model": true, "sign_ins": ["gemini_api_key"], "sign_in_note": {"text": "Google prefers third-party apps to use agy with a Gemini API key.", "link": "https://antigravity.google/docs/faq"}}], "#,
    );
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{result}}}"#
    ))]);
    app.wait_for("On this device")?;
    app.press_clear("Models")?;
    // Its own sign-in, with the note while that is the choice.
    app.wait_for("Google prefers third-party apps to use agy with a Gemini API key.")?;
    app.wait_for("Learn more")?;
    // A key sign-in with no key saved waits for the key: nothing is sent
    // until it is pasted and saved.
    let before = nsh_app_aidaemon::settings_sent_ids().len();
    app.press_clear("label:Antigravity CLI sign-in")?;
    app.press_clear("Gemini API key")?;
    app.wait_for("No key saved yet")?;
    app.wait_for_gone(
        "Google prefers third-party apps to use agy with a Gemini API key.",
        std::time::Duration::from_secs(5),
    )?;
    app.type_text("label:Gemini API key", "synthetic-gemini-key")?;
    app.press_clear("Save key")?;
    let mut change = None;
    for _ in 0..100 {
        change = nsh_app_aidaemon::settings_sent_ids()
            .into_iter()
            .skip(before)
            .find(|(_, c)| c.contains("set_agent_sign_in"));
        if change.is_some() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    let (_, json) = change.ok_or("no set_agent_sign_in was sent")?;
    let sent: serde_json::Value = serde_json::from_str(&json).map_err(|e| e.to_string())?;
    if sent["change"]
        != serde_json::json!({"kind": "set_agent_sign_in", "agent": "agy", "sign_in": "gemini_api_key", "key": "synthetic-gemini-key"})
    {
        return Err(format!("the change sent: {}", sent["change"]));
    }
    Ok(())
}

#[test]
fn each_coding_agent_says_whether_it_is_ready_and_check_again_asks() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    let before = sent("get_settings");
    feed([Update::Connected]);
    app.press_clear("Settings: change how the daemon runs")?;
    let id = wait_sent_new("get_settings", before)?;
    let result = SETTINGS.replace(
        r#""restart_pending": false, "#,
        r#""restart_pending": false, "coding_agents": [{"name": "claude", "program": "Claude Code", "mode": "checked", "modes": ["checked", "every_command", "full_access"], "readiness": "ready"}, {"name": "synthetic-agent", "program": "Acme Coder", "mode": "full_access", "modes": ["full_access"], "readiness": "not_usable", "readiness_reason": "Acme Coder is not signed in.", "readiness_fix": "Run acme-coder login, then check again."}, {"name": "other-agent", "program": "Other Coder", "modes": ["full_access"]}], "#,
    );
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{result}}}"#
    ))]);
    app.wait_for("Ready")?;
    app.wait_for("Unavailable: Acme Coder is not signed in.")?;
    app.wait_for("Run acme-coder login, then check again.")?;
    app.wait_for("Not checked yet")?;
    let before = nsh_app_aidaemon::settings_sent_ids().len();
    app.press_clear("Check again")?;
    let mut change = None;
    for _ in 0..100 {
        change = nsh_app_aidaemon::settings_sent_ids()
            .into_iter()
            .skip(before)
            .find(|(_, c)| c.contains("check_agents"));
        if change.is_some() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    let (_, json) = change.ok_or("no check_agents was sent")?;
    let sent: serde_json::Value = serde_json::from_str(&json).map_err(|e| e.to_string())?;
    if sent["change"] != serde_json::json!({"kind": "check_agents"}) {
        return Err(format!("the change sent: {}", sent["change"]));
    }
    Ok(())
}

/// Wait for a setup step naming `what`, sent after the first `before`;
/// its request id.
fn wait_setup_sent(before: usize, what: &str) -> Result<String, String> {
    for _ in 0..150 {
        if let Some((id, _)) = nsh_app_aidaemon::setup_sent()
            .into_iter()
            .skip(before)
            .find(|(_, step)| step.contains(what))
        {
            return Ok(id);
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    Err(format!("no setup step `{what}` was sent"))
}

#[test]
fn settings_opens_the_phone_step_and_not_now_leaves_it() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([Update::Connected]);
    // Earlier tests' requests stay in the sent list: wait for this one's.
    let before = sent("get_settings");
    app.press_clear("Settings: change how the daemon runs")?;
    let id = wait_sent_new("get_settings", before)?;
    let result = SETTINGS;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{result}}}"#
    ))]);
    app.wait_for("On this device")?;
    // A daemon with no coding agents shows no modes to pick for them.
    if app.shows("Full access: Runs on this machine with nothing checked. Fastest; your rules don't see what it does.") {
        return Err("coding agent modes show with no agent to pick for".into());
    }
    app.press_clear("Connections")?;
    let before = nsh_app_aidaemon::setup_sent().len();
    app.press_clear("Reach it from your phone")?;
    let id = wait_setup_sent(before, "detect")?;
    // The daemon opens its chat step again.
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{{"type":"setup","setup":{{"step":"channel","channels":[{{"platform":"telegram","name":"Telegram","help_url":"https://t.me/BotFather"}}]}}}}}}"#
    ))]);
    app.wait_for("Telegram")?;
    app.press_clear("Telegram")?;
    app.wait_for("Make a Telegram bot")?;
    app.press_clear("Not now")?;
    let id = wait_setup_sent(before, "skip_channel")?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{{"type":"setup","setup":{{"step":"done"}}}}}}"#
    ))]);
    app.wait_for_gone("Make a Telegram bot", std::time::Duration::from_secs(5))?;
    Ok(())
}

#[test]
fn first_run_connects_a_model_then_greets_with_the_phone_step_left_for_later() -> Result<(), String>
{
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    let before = nsh_app_aidaemon::setup_sent().len();
    feed([
        Update::Connected,
        frame(
            r#"{"type":"welcome","version":{"major":1,"minor":5},"owner":{},"latest_seq":0,"setup":{"step":"model","found":[{"preset":"openai_chatgpt","name":"OpenAI (ChatGPT subscription) · gpt-synthetic","source":"ChatGPT sign-in on this computer","billing":"plan","works":true}],"providers":[{"preset":"openrouter","name":"OpenRouter","billing":"per_token","needs_key":true,"model":"synthetic/model-1"},{"preset":"ollama","name":"Ollama (local)","billing":"local","needs_key":false}]}}"#,
        ),
    ]);
    app.wait_for("Connect a model")?;
    // The model found here is one click; the rest wait.
    app.wait_for("Found: OpenAI (ChatGPT subscription) · gpt-synthetic")?;
    app.wait_for("Continue")?;
    app.wait_for(
        "ChatGPT sign-in on this computer · uses your subscription. It answered a test just now.",
    )?;
    if app.shows("Billed per use") {
        return Err("every provider shows before Use something else".into());
    }
    app.press_clear("Use something else")?;
    app.wait_for("Billed per use")?;
    // A model server on this machine takes no key and no sign-in.
    app.wait_for("Runs on your own machine")?;
    app.press_clear("Use it")?;
    app.wait_for("Find its models")?;
    if app.shows("label:API key") || app.shows("Paste the key") {
        return Err("a local server is asked for a key".into());
    }
    // A key provider opens its form.
    app.press_clear("Use a key")?;
    app.wait_for("Check key")?;
    // The key checks out: the account's own models, the usual one chosen.
    feed([frame(
        r#"{"type":"event","at_ms":1,"event":{"type":"setup_updated","setup":{"step":"model","providers":[{"preset":"openrouter","name":"OpenRouter","billing":"per_token","needs_key":true,"model":"synthetic/model-1"}],"checked":{"preset":"openrouter","models":["synthetic/model-1","synthetic/model-2"],"suggested":"synthetic/model-1"}}}}"#,
    )]);
    app.wait_for("The key works. 2 models to pick from.")?;
    // The usual model is chosen in the picker.
    app.wait_for("synthetic/model-1")?;
    app.wait_for("Test and connect")?;
    // The daemon starts with the model; the chat step waits for Settings,
    // so the first conversation opens next.
    feed([frame(
        r#"{"type":"event","at_ms":1,"event":{"type":"setup_updated","setup":{"step":"starting","model":"OpenRouter · synthetic/model-1"}}}"#,
    )]);
    app.wait_for(
        "OpenRouter · synthetic/model-1 answered its test. AIDaemon is starting with it…",
    )?;
    feed([frame(
        r#"{"type":"event","at_ms":2,"event":{"type":"setup_updated","setup":{"step":"channel","model":"OpenRouter · synthetic/model-1","channels":[{"platform":"telegram","name":"Telegram","help_url":"https://t.me/BotFather"}]}}}"#,
    )]);
    app.wait_for("Opening your first conversation")?;
    if app.shows("Reach it from your phone") {
        return Err("first run asks for a bot token".into());
    }
    wait_setup_sent(before, "skip_channel")?;
    // Done: the greeting's conversation opens, with prompts to press.
    feed([
        frame(
            r#"{"type":"event","at_ms":4,"event":{"type":"setup_updated","setup":{"step":"done"}}}"#,
        ),
        frame(
            r#"{"type":"event","seq":1,"at_ms":5,"session_id":"app:welcome","event":{"type":"session_created","session":{"id":"app:welcome","channel":"app","title":"Welcome","writable":true}}}"#,
        ),
        frame(
            r#"{"type":"event","seq":2,"at_ms":6,"session_id":"app:welcome","event":{"type":"assistant_message","session_id":"app:welcome","text":"Hi, I'm AIDaemon.","suggestions":["What can you do on this computer?"]}}"#,
        ),
    ]);
    app.wait_for("Hi, I'm AIDaemon.")?;
    app.wait_for("What can you do on this computer?")?;
    Ok(())
}

#[test]
fn a_snapshot_mid_turn_shows_what_the_turn_is_doing() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([
        Update::Connected,
        frame(
            r#"{"type":"snapshot","seq":7,"state":{"sessions":[{"id":"app:synthetic-3","channel":"app","title":"Count the files","writable":true}],"running_tasks":[{"id":"b:app:synthetic-3#1","session_id":"app:synthetic-3","number":1,"description":"Count the files","state":"running","started_at_ms":1}],"pending_approvals":[],"live_turns":[{"session_id":"app:synthetic-3","turn_id":"t9","started_at_ms":1,"status":{"kind":"tool_started","name":"terminal","summary":"find . -name '*.rs'"},"tools":["read_file","terminal"]}]}}"#,
        ),
    ]);
    app.wait_for("Count the files")?;
    app.press_clear("Count the files >> nth=0")?;
    // The working line says what it is doing; the tools so far are a
    // line over it. The turn is also a running task: Stop alone stops it,
    // no Cancel beside it.
    app.wait_for("text:terminal: find . -name '*.rs'...")?;
    // The count of tools ends the line and opens them in place.
    app.press_clear("label:Tools so far")?;
    // A tool the daemon gave no kind for reads as its name in words.
    app.wait_for("Read file")?;
    // Stop is the composer's round button while it is empty.
    app.wait_for("label:Stop")?;
    assert!(app.press_clear("Cancel").is_err());
    Ok(())
}

/// Work handed to the background is never silent: a launched agent's run
/// shows over the composer with what it is doing and how long it has run,
/// Stop stops it, and once it ends the row says how it ended.
#[test]
fn a_background_run_shows_its_step_and_its_end() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([
        Update::Connected,
        frame(
            r#"{"type":"snapshot","seq":7,"state":{"sessions":[{"id":"app:synthetic-runs","channel":"app","title":"Prepare the synthetic release","writable":true}],"running_tasks":[],"pending_approvals":[],"runs":[{"id":"cli-agent-r1","session_id":"app:synthetic-runs","label":"Prepare the release","agent":"Claude Code","phase":"running","background":true,"started_at_ms":1}]}}"#,
        ),
    ]);
    settle(&mut app)?;
    app.press_clear("Prepare the synthetic release >> nth=0")?;
    app.wait_for("text:Claude Code · Prepare the release")?;
    feed([frame(
        // A step started just now (its time is the event's): no clock yet.
        r#"{"type":"event","seq":null,"at_ms":9999999998000,"session_id":"app:synthetic-runs","event":{"type":"run_step","run_id":"cli-agent-r1","session_id":"app:synthetic-runs","step":"Running a command","at_ms":9999999998000}}"#,
    )]);
    app.wait_for("text:Claude Code · Running a command")?;
    let before = sent("cancel_task");
    app.press_clear("text:Stop")?;
    wait_sent_new("cancel_task", before)?;
    feed([frame(
        r#"{"type":"event","seq":8,"at_ms":3,"session_id":"app:synthetic-runs","event":{"type":"run_updated","run":{"id":"cli-agent-r1","session_id":"app:synthetic-runs","label":"Prepare the release","agent":"Claude Code","phase":"stopped","background":true,"started_at_ms":9999999757999,"ended_at_ms":9999999999999,"took":"Took 4m 2s (synthetic)","stopped_by_owner":true}}}"#,
    )]);
    app.wait_for("text:Claude Code · Stopped by you")?;
    // How long it took, short, from its start and end times.
    app.wait_for("text:4m 2s")?;
    Ok(())
}

/// Agents one request started together sit under one heading; the drawer
/// lists what runs now and counts a conversation's agents; a run's row
/// opens what it did, step by step.
#[test]
fn a_team_of_agents_shows_as_one_card_with_its_lanes_and_board() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    let team = |lead: &str, review: &str, docs: &str| {
        format!(
            r#"{{"tree":"tree-syn","session_id":"app:synthetic-team","lead_agent":"claude","posts":2,"members":[{{"peer":"peer-root","agent":"claude","title":"claude coding agent","state":"{lead}","run":"cli-agent-lead","workspace":"scoped","started_at_ms":9999999950000}},{{"peer":"peer-1","parent":"peer-root","agent":"codex","title":"Review the synthetic parser","state":"{review}","run":"cli-agent-p1","workspace":"read_only","started_at_ms":9999999951000}},{{"peer":"peer-2","parent":"peer-root","agent":"gemini","title":"Draft the synthetic docs","state":"{docs}","run":"cli-agent-p2","workspace":"isolated","started_at_ms":9999999952000}}]}}"#
        )
    };
    let run = |id: &str, peer: &str, agent: &str, phase: &str, step: &str| {
        format!(
            r#"{{"id":"{id}","session_id":"app:synthetic-team","label":"{agent} task","agent":"{agent}","phase":"{phase}","background":true,"step":"{step}","started_at_ms":9999999950000,"team":{{"tree":"tree-syn","peer":"{peer}","lead_run":"cli-agent-lead"}}}}"#
        )
    };
    feed([
        Update::Connected,
        frame(&format!(
            r#"{{"type":"snapshot","seq":7,"state":{{"sessions":[{{"id":"app:synthetic-team","channel":"app","title":"Harden the synthetic parser","writable":true}}],"running_tasks":[],"pending_approvals":[],"runs":[{},{},{}],"teams":[{}]}}}}"#,
            run(
                "cli-agent-lead",
                "peer-root",
                "Claude Code",
                "running",
                "Waiting on its agents"
            ),
            run(
                "cli-agent-p1",
                "peer-1",
                "Codex",
                "running",
                "Reading parser.rs"
            ),
            run(
                "cli-agent-p2",
                "peer-2",
                "Gemini",
                "running",
                "Writing docs.md"
            ),
            team("running", "running", "running"),
        )),
    ]);
    settle(&mut app)?;
    app.press_clear("Harden the synthetic parser >> nth=0")?;
    app.wait_for("text:Claude Code + 2 agents · 3 working")?;
    // A lane per agent: what it was given or is doing now, a reviewer's
    // led by "read only" so a narrow row cuts it short as one line.
    app.wait_for("text:read only · Reading parser.rs")?;
    app.wait_for("text:Writing docs.md")?;
    // Posts between them, newest last: who to whom, and the topic.
    feed([
        frame(
            r#"{"type":"event","seq":8,"at_ms":2,"session_id":"app:synthetic-team","event":{"type":"board_posted","post":{"tree":"tree-syn","session_id":"app:synthetic-team","seq":1,"from":"peer-1","to":"peer-root","topic":"Parser review findings","body":"OSPREY: two edge cases are unhandled.","untrusted":true,"at_ms":9999999960000,"lead_run":"cli-agent-lead"}}}"#,
        ),
        frame(
            r#"{"type":"event","seq":9,"at_ms":3,"session_id":"app:synthetic-team","event":{"type":"board_posted","post":{"tree":"tree-syn","session_id":"app:synthetic-team","seq":2,"from":"peer-root","topic":"Plan","body":"Fix both, then re-check.","at_ms":9999999961000,"lead_run":"cli-agent-lead"}}}"#,
        ),
    ]);
    // The card keeps to what needs the owner and a line an agent; the
    // history is in the Agents tab, folded.
    app.wait_for("text:2 posts")?;
    app.press_clear("Open agents")?;
    app.press_clear("History · 4 events")?;
    // A row is one line: who to whom by mark, then what the post says
    // first (not its topic); the names are in its label.
    app.wait_for("text:OSPREY: two edge cases are unhandled.")?;
    app.wait_for("text:Fix both, then re-check.")?;
    // A member's work is one row that opens its run.
    app.wait_for(
        "label:Claude Code gave Gemini: Draft the synthetic docs, Working, show its steps",
    )?;
    // A post opens to what it says.
    app.press_clear(
        "Codex to Claude Code: OSPREY: two edge cases are unhandled., show what it says",
    )?;
    app.wait_for(
        "label:Codex to Claude Code: OSPREY: two edge cases are unhandled., hide what it says",
    )?;
    // An agent waiting on the owner's approval says so on its lane and in
    // the heading.
    feed([frame(
        r#"{"type":"event","seq":10,"at_ms":4,"session_id":"app:synthetic-team","event":{"type":"approval_requested","approval":{"id":"ap-team","session_id":"app:synthetic-team","kind":"command","risk":"medium","summary":"Write /w/synthetic/docs.md","options":["approve_once","deny"],"requested_at_ms":4,"card":{"asked_by":"Gemini","run":"cli-agent-p2","action":{"kind":"command","line":"write"}}}}}"#,
    )]);
    app.wait_for("text:Waiting for your approval")?;
    app.wait_for("text:Claude Code + 2 agents · 2 working")?;
    app.wait_for("text:1 needs you · 2 posts")?;
    app.wait_for("text:Gemini is waiting for your approval")?;
    // A member asks the owner a question (typed, through its coordination
    // tool): it stays in sight with its options until the owner answers.
    let asked = team("running", "running", "running").replacen(
        r#""members":"#,
        r#""questions":[{"seq":3,"from":"peer-1","question":"Keep the old parse API?","options":["Keep it","Drop it"],"lead_run":"cli-agent-lead"}],"members":"#,
        1,
    );
    feed([frame(&format!(
        r#"{{"type":"event","seq":11,"at_ms":5,"session_id":"app:synthetic-team","event":{{"type":"team_updated","team":{asked}}}}}"#
    ))]);
    app.wait_for("text:Codex asks you: Keep the old parse API? (Keep it / Drop it)")?;
    app.wait_for("text:Claude Code + 2 agents · a question for you")?;
    // Its offered answers are one press each, sent to the member that asked.
    let before = sent("send_message");
    app.press_clear("Keep it >> nth=0")?;
    wait_sent_new("send_message", before)?;
    // Stop all stops every agent still running.
    let before = sent("cancel_task");
    app.press_clear("Stop all")?;
    wait_sent_new("cancel_task", before)?;
    Ok(())
}

#[test]
fn agents_started_together_are_shown_together_and_open_their_steps() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([
        Update::Connected,
        frame(
            r#"{"type":"snapshot","seq":7,"state":{"sessions":[{"id":"app:synthetic-pair","channel":"app","title":"Truncate the synthetic slugs","writable":true}],"running_tasks":[],"pending_approvals":[],"runs":[{"id":"cli-agent-a","session_id":"app:synthetic-pair","label":"Truncate on branch a","agent":"Claude Code","phase":"running","background":true,"step":"Editing slug.py","started_at_ms":9999999950000,"group":"task-1"},{"id":"cli-agent-b","session_id":"app:synthetic-pair","label":"Truncate on branch b","agent":"Codex","phase":"running","background":true,"step":"Running pytest","started_at_ms":9999999950000,"group":"task-1"}]}}"#,
        ),
    ]);
    settle(&mut app)?;
    // The drawer's row counts its agents and how far along they are.
    app.wait_for("label:0 of 2 done · Claude Code, Codex, open its agents")?;
    // What waits on the owner takes the line, answered from the drawer.
    feed([frame(
        r#"{"type":"event","seq":8,"at_ms":2,"session_id":"app:synthetic-pair","event":{"type":"approval_requested","approval":{"id":"ap-pair","session_id":"app:synthetic-pair","kind":"command","risk":"medium","summary":"Write /w/synthetic/reviews/codex.md","options":["approve_once","deny"],"requested_at_ms":2,"card":{"asked_by":"Codex","action":{"kind":"command","line":"write"}}}}}"#,
    )]);
    app.wait_for("text:Codex: Write /w/synthetic/reviews/codex.md")?;
    let before = sent("resolve_approval");
    // A click the moment the line appears answers nothing: it may have
    // been aimed at what was there before.
    app.press_clear("Allow once")?;
    settle(&mut app)?;
    if sent("resolve_approval") != before {
        return Err("an approval answered the moment it appeared".into());
    }
    std::thread::sleep(std::time::Duration::from_millis(1_100));
    app.press_clear("Allow once")?;
    wait_sent_new("resolve_approval", before)?;
    feed([frame(
        r#"{"type":"event","seq":9,"at_ms":3,"session_id":"app:synthetic-pair","event":{"type":"approval_resolved","approval_id":"ap-pair","outcome":"approved"}}"#,
    )]);
    app.wait_for("label:0 of 2 done · Claude Code, Codex, open its agents")?;
    app.press_clear("Truncate the synthetic slugs >> nth=0")?;
    app.wait_for("text:2 agents working together")?;
    // Two agents running in the background: one press stops both.
    let before = sent("cancel_task");
    app.press_clear("Stop all")?;
    wait_sent_new("cancel_task", before)?;
    feed([frame(
        r#"{"type":"event","seq":10,"at_ms":3,"session_id":"app:synthetic-pair","event":{"type":"run_updated","run":{"id":"cli-agent-a","session_id":"app:synthetic-pair","label":"Truncate on branch a","agent":"Claude Code","phase":"succeeded","background":true,"started_at_ms":9999999950000,"ended_at_ms":9999999990000,"group":"task-1","edited":["/w/synthetic/slug.py","/w/synthetic/test_slug.py"]}}}"#,
    )]);
    app.wait_for("text:2 agents working together · 1 done")?;
    app.wait_for("label:1 of 2 done · Claude Code, Codex, open its agents")?;
    app.wait_for("text:Claude Code · Finished · changed 2 files")?;
    app.press_clear("Claude Code · Finished · changed 2 files, show its steps")?;
    let id = wait_sent("get_run")?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{{"type":"run","run":{{"run_id":"cli-agent-a","task":"Add truncate_slug on branch a","steps":[{{"words":"Reading slug.py","state":"done","kind":"read","path":"/w/synthetic/slug.py"}},{{"words":"Reading test_slug.py","state":"done","kind":"read","path":"/w/synthetic/test_slug.py"}},{{"words":"Running ls","state":"done","kind":"run"}},{{"words":"Editing slug.py","state":"done","kind":"edit","path":"/w/synthetic/slug.py"}},{{"words":"Editing slug.py","state":"done","kind":"edit","path":"/w/synthetic/slug.py"}},{{"words":"Editing test_slug.py","state":"done","kind":"edit","path":"/w/synthetic/test_slug.py"}},{{"words":"Running pytest","state":"failed","kind":"run"}},{{"words":"Checking on another agent","state":"done","kind":"coordinate"}},{{"words":"Handed work to Claude Code","state":"done","kind":"hand_off","run":"cli-agent-a","agent":"Claude Code"}},{{"words":"Handed work to Codex","state":"done","kind":"hand_off","run":"cli-agent-b","agent":"Codex"}}],"permissions":[{{"label":"write: /w/synthetic/slug.py","outcome":"allowed"}},{{"label":"write: /w/synthetic/test_slug.py","outcome":"allowed"}},{{"label":"command: rm -rf /w/synthetic/build","outcome":"refused","reason":"outside its folder"}}]}}}}}}"#
    ))]);
    app.wait_for("text:Add truncate_slug on branch a")?;
    // Finished work between milestones folds into one line that opens it:
    // the changed files first (one row each), then the rest; a failure the
    // agent went on past folds with it, counted.
    let fold = "Changed 2 files · read 2 files · ran a command · coordinated once · 1 failed";
    app.wait_for(&format!("text:{fold}"))?;
    // Hand-offs in a row are one row naming each agent, which opens its
    // run.
    app.wait_for("text:Handed work to")?;
    app.wait_for("label:Claude Code, open its run")?;
    app.wait_for("label:Codex, open its run")?;
    app.press_clear(fold)?;
    app.wait_for("text:Changed slug.py · 2 edits")?;
    app.wait_for("text:Changed test_slug.py")?;
    app.wait_for("text:Running pytest")?;
    app.wait_for("text:Checking on another agent")?;
    app.wait_for("text:Reading test_slug.py")?;
    // The run moves and its steps are read again: the fold the owner
    // opened stays open (live 2026-11-27: each update closed it).
    let before = sent("get_run");
    feed([frame(
        r#"{"type":"event","seq":11,"at_ms":3,"session_id":"app:synthetic-pair","event":{"type":"run_updated","run":{"id":"cli-agent-a","session_id":"app:synthetic-pair","label":"Truncate on branch a","agent":"Claude Code","phase":"succeeded","background":true,"started_at_ms":9999999950000,"ended_at_ms":9999999991000,"group":"task-1","edited":["/w/synthetic/slug.py","/w/synthetic/test_slug.py"]}}}"#,
    )]);
    let id = wait_sent_new("get_run", before)?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{{"type":"run","run":{{"run_id":"cli-agent-a","task":"Add truncate_slug on branch a","steps":[{{"words":"Reading slug.py","state":"done","kind":"read","path":"/w/synthetic/slug.py"}},{{"words":"Reading test_slug.py","state":"done","kind":"read","path":"/w/synthetic/test_slug.py"}},{{"words":"Running ls","state":"done","kind":"run"}},{{"words":"Editing slug.py","state":"done","kind":"edit","path":"/w/synthetic/slug.py"}},{{"words":"Editing slug.py","state":"done","kind":"edit","path":"/w/synthetic/slug.py"}},{{"words":"Editing test_slug.py","state":"done","kind":"edit","path":"/w/synthetic/test_slug.py"}},{{"words":"Running pytest","state":"failed","kind":"run"}},{{"words":"Checking on another agent","state":"done","kind":"coordinate"}},{{"words":"Reading notes.md","state":"done","kind":"read","path":"/w/synthetic/notes.md"}}],"permissions":[{{"label":"write: /w/synthetic/slug.py","outcome":"allowed"}},{{"label":"write: /w/synthetic/test_slug.py","outcome":"allowed"}},{{"label":"command: rm -rf /w/synthetic/build","outcome":"refused","reason":"outside its folder"}}]}}}}}}"#
    ))]);
    app.wait_for("text:Reading notes.md")?;
    app.wait_for("text:Changed slug.py · 2 edits")?;
    // Only what was not simply allowed gets a line; the rest is a count.
    app.wait_for("text:command: rm -rf /w/synthetic/build · refused: outside its folder")?;
    app.wait_for("text:2 other actions allowed")?;
    // What it changed (a conversation with no Changes tab names them).
    app.wait_for("text:test_slug.py")?;
    app.press_clear("Back")?;
    app.wait_for("text:2 agents working together · 1 done")?;
    // Both ended: their line says how, what they changed and how long,
    // and stays in the conversation, folded, its rows a press away.
    feed([frame(
        r#"{"type":"event","seq":12,"at_ms":4,"session_id":"app:synthetic-pair","event":{"type":"run_updated","run":{"id":"cli-agent-b","session_id":"app:synthetic-pair","label":"Truncate on branch b","agent":"Codex","phase":"succeeded","background":true,"started_at_ms":9999999950000,"ended_at_ms":9999999995000,"group":"task-1"}}}"#,
    )]);
    app.wait_for("text:2 agents finished · changed 2 files · 45s")?;
    app.press_clear("2 agents finished · changed 2 files · 45s")?;
    app.wait_for("text:Codex · Finished")?;
    Ok(())
}

/// A stopped run is no dead end: it says why, the owner's message can be
/// copied or edited into the composer, and Try again sends it again
/// (live 2026-11-27).
#[test]
fn a_stopped_run_offers_try_again_and_its_prompt_copy_and_edit() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([
        Update::Connected,
        frame(
            r#"{"type":"snapshot","seq":7,"state":{"sessions":[{"id":"app:synthetic-retry","channel":"app","title":"Tidy the synthetic notes","writable":true}],"running_tasks":[],"pending_approvals":[],"runs":[{"id":"cli-agent-r1","session_id":"app:synthetic-retry","label":"Tidy the notes","agent":"Codex","phase":"stopped","background":true,"started_at_ms":9999999950000,"ended_at_ms":9999999990000,"group":"task-r","can_continue":true,"reason":"aidaemon stopped it because it ran `rm aidaemon.db`.","asked":{"text":"Tidy the notes in notes.md"}}]}}"#,
        ),
    ]);
    settle(&mut app)?;
    let before = sent("get_history");
    app.press_clear("Tidy the synthetic notes >> nth=0")?;
    let id = wait_sent_new("get_history", before)?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{{"type":"history","session_id":"app:synthetic-retry","messages":[]}}}}"#
    ))]);
    let line = "Codex · Stopped: aidaemon stopped it because it ran `rm aidaemon.db`.";
    app.wait_for(&format!("text:{line}"))?;
    let before = sent("get_run");
    app.press_clear(&format!("{line}, show its steps"))?;
    let id = wait_sent_new("get_run", before)?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{{"type":"run","run":{{"run_id":"cli-agent-r1","can_continue":true,"task":"Tidy the notes","steps":[]}}}}}}"#
    ))]);
    app.wait_for("text:Stopped · can continue")?;
    app.wait_for("text:Tidy the notes in notes.md")?;
    app.press_clear("label:Copy >> nth=0")?;
    app.press_clear("Edit and send again")?;
    app.wait_for("label:Follow-up for the agent")?;
    let before = sent("send_message");
    app.press_clear("Try again")?;
    wait_sent_new("send_message", before)?;
    app.wait_for("text:Sending to Codex")?;
    Ok(())
}

/// What another conversation's lead wrote shows in the transcript as that
/// conversation's words, under a line saying whose, and a change of lead
/// as a line across it; neither reads as this conversation's reply.
#[test]
fn another_conversations_message_and_a_new_lead_show_in_the_transcript() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([
        Update::Connected,
        frame(
            r#"{"type":"snapshot","seq":7,"state":{"sessions":[{"id":"app:synthetic-release","channel":"app","title":"Release synthetic notes","writable":true}],"running_tasks":[],"pending_approvals":[],"runs":[]}}"#,
        ),
    ]);
    settle(&mut app)?;
    let before = sent("get_history");
    app.press_clear("Release synthetic notes >> nth=0")?;
    let id = wait_sent_new("get_history", before)?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{{"type":"history","session_id":"app:synthetic-release","messages":[{{"id":"m1","role":"user","text":"Ship the notes release","at_ms":9999999900000}},{{"id":"m2","role":"assistant","text":"Please take branch heron-fix into the release.","at_ms":9999999910000,"from_conversation":{{"conversation":"app:synthetic-build","label":"Fix the parser","message":"cmsg-1"}}}},{{"id":"m3","role":"assistant","text":"The owner made Claude Code this conversation's lead.","at_ms":9999999920000,"lead_change":{{"from":"Codex","to":"Claude Code"}}}},{{"id":"m4","role":"assistant","text":"Merged; it is in the release.","at_ms":9999999930000,"to_conversation":{{"conversation":"app:synthetic-build","label":"Fix the parser","message":"cmsg-2","in_reply_to":"cmsg-1"}}}}]}}}}"#
    ))]);
    app.wait_for("text:Message from Fix the parser")?;
    app.wait_for("text:Please take branch heron-fix into the release.")?;
    app.wait_for("text:Claude Code leads from here · Codex stays in the conversation")?;
    app.wait_for("text:Answer sent to Fix the parser")?;
    app.wait_for("text:Merged; it is in the release.")?;
    Ok(())
}

/// A lead that could not go on (its run stopped: its plan ran out) is no
/// dead end: beside Try again, the run offers to continue with each other
/// ready agent (not one out of usage), which leads the conversation from
/// then on and is sent the owner's request again.
#[test]
fn a_stopped_lead_offers_to_continue_with_another_agent() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    let before_models = sent("list_models");
    feed([
        Update::Connected,
        frame(
            r#"{"type":"snapshot","seq":7,"state":{"sessions":[{"id":"app:synthetic-lead","channel":"app","title":"Lead synthetic notes","writable":true,"agent":"codex"}],"running_tasks":[],"pending_approvals":[],"runs":[{"id":"cli-agent-l1","session_id":"app:synthetic-lead","label":"Tidy the notes","agent":"Codex","phase":"stopped","background":true,"started_at_ms":9999999950000,"ended_at_ms":9999999990000,"can_continue":true,"out_of_usage":{},"asked":{"text":"Tidy the notes in notes.md"}}]}}"#,
        ),
    ]);
    let models_id = wait_sent_new("list_models", before_models)?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{models_id}","result":{{"type":"models","options":{{"providers":[],"agents":[{{"id":"claude","name":"Claude Code"}},{{"id":"codex","name":"Codex","out_of_usage":{{}}}},{{"id":"agy","name":"Antigravity CLI","out_of_usage":{{}}}}]}}}}}}"#
    ))]);
    settle(&mut app)?;
    let before_history = sent("get_history");
    let before_model = sent("get_session_model");
    app.press_clear("Lead synthetic notes >> nth=0")?;
    let id = wait_sent_new("get_history", before_history)?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{{"type":"history","session_id":"app:synthetic-lead","messages":[]}}}}"#
    ))]);
    let sm_id = wait_sent_new("get_session_model", before_model)?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{sm_id}","result":{{"type":"session_model","session_model":{{"session_id":"app:synthetic-lead","model":{{"mode":"agent","agent":"codex"}},"effort":"auto"}}}}}}"#
    ))]);
    settle(&mut app)?;
    let line = "Codex · Stopped";
    app.wait_for(&format!("text:{line}"))?;
    let before = sent("get_run");
    app.press_clear(&format!("{line}, show its steps"))?;
    let id = wait_sent_new("get_run", before)?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{{"type":"run","run":{{"run_id":"cli-agent-l1","can_continue":true,"task":"Tidy the notes","steps":[]}}}}}}"#
    ))]);
    app.wait_for("Try again")?;
    app.wait_for("Continue with Claude Code")?;
    if app.shows("Continue with Antigravity CLI") {
        return Err("an agent out of usage is offered to continue".into());
    }
    settle(&mut app)?;
    let before = sent("send_message");
    app.press_clear("Continue with Claude Code")?;
    // Claude Code leads from this message on.
    app.wait_for("text:To: Claude Code")?;
    wait_sent_new("send_message", before)?;
    Ok(())
}

/// A finished agent whose session was kept takes a follow-up from its
/// view; the view moves to the run that takes it, the two listed as one
/// thread, and the first run's row counts it.
#[test]
fn a_finished_agent_takes_a_follow_up_in_its_own_thread() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([
        Update::Connected,
        frame(
            r#"{"type":"snapshot","seq":7,"state":{"sessions":[{"id":"app:synthetic-thread","channel":"app","title":"Fix the synthetic slug","writable":true}],"running_tasks":[],"pending_approvals":[],"runs":[{"id":"cli-agent-t1","session_id":"app:synthetic-thread","label":"Fix the slug","agent":"Codex","phase":"succeeded","background":true,"started_at_ms":9999999950000,"ended_at_ms":9999999990000,"group":"task-t","can_continue":true,"asked":{"text":"Fix the slug in slug.py"},"result":{"text":"Fixed the slug."}}]}}"#,
        ),
    ]);
    settle(&mut app)?;
    app.press_clear("Fix the synthetic slug >> nth=0")?;
    app.wait_for("text:Codex")?;
    // The agent is named by its kind; its run's task heads the card's body.
    app.wait_for("text:Fix the slug")?;
    // The card says what a press does.
    app.wait_for("text:See everything it did and reply")?;
    app.press_clear("Codex, show what it did")?;
    let id = wait_sent("get_run")?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{{"type":"run","run":{{"run_id":"cli-agent-t1","can_continue":true,"task":"Fix the slug","steps":[{{"words":"Editing slug.py","state":"done"}}]}}}}}}"#
    ))]);
    // The agent's view is the owner's thread with it: aidaemon's ask, the
    // agent's reply, its steps folded.
    app.wait_for("text:AIDaemon asked")?;
    app.wait_for("text:Fix the slug in slug.py")?;
    app.wait_for("text:Fixed the slug.")?;
    // The reply can be copied, as a model's can.
    app.press_clear("label:Copy >> nth=0")?;
    app.wait_for("text:1 step")?;
    app.wait_for("text:Finished · can continue")?;
    app.type_text("label:Follow-up for the agent", "Also add a test")?;
    let before = sent("send_message");
    app.press_clear("Send to the agent")?;
    wait_sent_new("send_message", before)?;
    app.wait_for("text:Also add a test")?;
    app.wait_for("text:Sending to Codex")?;
    // The run that takes it starts: the view moves to it.
    let before = sent("get_run");
    feed([frame(
        r#"{"type":"event","seq":8,"at_ms":3,"session_id":"app:synthetic-thread","event":{"type":"run_updated","run":{"id":"cli-agent-t2","session_id":"app:synthetic-thread","label":"Add a test","agent":"Codex","phase":"running","background":true,"started_at_ms":9999999995000,"group":"task-u","continues":"cli-agent-t1","thread":"cli-agent-t1","asked":{"text":"Also add a test","by_owner":true}}}}"#,
    )]);
    wait_sent_new("get_run", before)?;
    // Both exchanges, the owner's message on the newest, which works.
    app.wait_for("text:Fixed the slug.")?;
    app.wait_for("text:Also add a test")?;
    app.wait_for("text:Working")?;
    app.press_clear("Back")?;
    app.wait_for("text:Fixed the slug.")?;
    // Its participants: one agent session, working, its two runs.
    app.wait_for("label:1 agent · 1 working")?;
    app.press_clear("label:1 agent · 1 working")?;
    app.wait_for("text:Codex >> nth=0")?;
    app.wait_for("text:Working · 2 runs")?;
    // Its agent asks for an approval: the card names its run, and its row
    // says it waits on the owner until answered.
    feed([frame(
        r#"{"type":"event","seq":9,"at_ms":4,"session_id":"app:synthetic-thread","event":{"type":"approval_requested","approval":{"id":"ap-thread","session_id":"app:synthetic-thread","kind":"command","risk":"medium","summary":"Run pytest","options":["approve_once","deny"],"requested_at_ms":4,"card":{"asked_by":"Codex","run":"cli-agent-t2","action":{"kind":"command","line":"pytest"}}}}}"#,
    )]);
    app.wait_for("text:Needs you · 2 runs")?;
    app.wait_for("label:1 agent · 1 waiting on you")?;
    feed([frame(
        r#"{"type":"event","seq":10,"at_ms":4,"session_id":"app:synthetic-thread","event":{"type":"approval_resolved","approval_id":"ap-thread","outcome":"approved"}}"#,
    )]);
    app.wait_for("text:Working · 2 runs")?;
    feed([frame(
        r#"{"type":"event","seq":11,"at_ms":4,"session_id":"app:synthetic-thread","event":{"type":"run_updated","run":{"id":"cli-agent-t2","session_id":"app:synthetic-thread","label":"Add a test","agent":"Codex","phase":"succeeded","background":true,"started_at_ms":9999999995000,"ended_at_ms":9999999999000,"group":"task-u","continues":"cli-agent-t1","thread":"cli-agent-t1","can_continue":true,"asked":{"text":"Also add a test","by_owner":true},"result":{"text":"Added a test for the slug.","report":{"summary":"Added a test for the slug.","changed_files":["tests/test_slug.py"],"checks":[{"command":"pytest -q","passed":true}]},"mismatches":[{"kind":"check_not_run","command":"pytest -q"}]}}}}"#,
    )]);
    app.wait_for("text:Finished · can continue · 2 runs · just now")?;
    // The owner's exchange with it lives in its thread: the conversation
    // shows the first run's message and its reply count, which opens the
    // thread at the newest reply (what it said, its checks, and the claim
    // the record doesn't bear out).
    app.wait_for("text:Fixed the slug.")?;
    assert!(app.wait_for("text:Added a test for the slug.").is_err());
    let before = sent("get_run");
    app.press_clear("1 follow-up, open the thread")?;
    wait_sent_new("get_run", before)?;
    app.wait_for("text:Added a test for the slug.")?;
    // Its check the record doesn't show run: one warning, not a pass.
    app.wait_for("text:pytest -q: said passed, but no run of it was seen")?;
    assert!(app.wait_for("text:pytest -q passed").is_err());
    app.press_clear("Back")?;
    app.press_clear("label:1 agent")?;
    // The owner names it; the daemon keeps the name and every client shows it.
    app.press_clear("Rename this agent")?;
    app.type_text("label:Agent name", "Designer")?;
    let before = sent("rename_agent");
    app.press_clear("Save")?;
    wait_sent_new("rename_agent", before)?;
    feed([frame(
        r#"{"type":"event","seq":12,"at_ms":5,"session_id":"app:synthetic-thread","event":{"type":"agent_renamed","session_id":"app:synthetic-thread","thread":"cli-agent-t1","name":"Designer"}}"#,
    )]);
    app.wait_for("text:Designer · Codex")?;
    // Its row opens its latest run, where a follow-up goes to it.
    let before = sent("get_run");
    app.press_clear(
        "Designer · Codex, Finished · can continue · 2 runs · just now, open its thread",
    )?;
    wait_sent_new("get_run", before)?;
    // It opens on the latest exchange; the earlier one is folded above it,
    // a press away.
    app.wait_for("1 earlier exchange")?;
    app.press_clear("1 earlier exchange")?;
    app.wait_for_gone("1 earlier exchange", std::time::Duration::from_secs(2))?;
    app.wait_for("Hide earlier exchanges")?;
    // Its plan runs out: its row says until when, as a pause, not a
    // failure, and offers nothing until then.
    app.press_clear("Back")?;
    app.press_clear("label:1 agent")?;
    feed([frame(
        r#"{"type":"event","seq":13,"at_ms":6,"session_id":"app:synthetic-thread","event":{"type":"run_updated","run":{"id":"cli-agent-t2","session_id":"app:synthetic-thread","label":"Add a test","agent":"Codex","phase":"stopped","background":true,"started_at_ms":9999999995000,"ended_at_ms":9999999999000,"group":"task-u","continues":"cli-agent-t1","thread":"cli-agent-t1","can_continue":true,"out_of_usage":{"resets_at_ms":99999999999000}}}}"#,
    )]);
    // The reset time in this machine's zone, by the app's own clock format.
    let until = nsh_app_aidaemon::ui::time::clock(99_999_999_999_000);
    app.wait_for(&format!(
        "text:Out of usage until {until} · 2 runs · just now"
    ))?;
    assert!(app.wait_for("Continue").is_err());
    // Once its usage reset, one press has it go on where it stopped.
    feed([frame(
        r#"{"type":"event","seq":14,"at_ms":7,"session_id":"app:synthetic-thread","event":{"type":"run_updated","run":{"id":"cli-agent-t2","session_id":"app:synthetic-thread","label":"Add a test","agent":"Codex","phase":"stopped","background":true,"started_at_ms":9999999995000,"ended_at_ms":9999999999000,"group":"task-u","continues":"cli-agent-t1","thread":"cli-agent-t1","can_continue":true,"out_of_usage":{"resets_at_ms":1000}}}}"#,
    )]);
    app.wait_for("text:Usage reset · can continue · 2 runs · just now")?;
    let before = sent("send_message");
    app.press_clear("Continue")?;
    wait_sent_new("send_message", before)?;
    Ok(())
}

/// In a direct coding-agent conversation: the owner's prompts show under
/// "You" (never "aidaemon asked"), verbose replies start collapsed with a
/// toggle to expand/collapse, and a multi-exchange thread steps directly
/// between exchanges without scrolling through long responses.
#[test]
fn a_direct_agent_thread_marks_owner_prompts_collapses_verbose_replies_and_steps_exchanges()
-> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    let mut verbose = String::from("Opening summary of the synthetic review.");
    for i in 1..=24 {
        verbose.push_str(&format!("\n- Finding {i}: synthetic detail line {i}."));
    }
    verbose.push_str("\n\nFinal synthetic conclusion.");
    let verbose_json = serde_json::to_string(&verbose).unwrap();
    let before_models = sent("list_models");
    feed([
        Update::Connected,
        frame(&format!(
            r#"{{"type":"snapshot","seq":7,"state":{{"sessions":[{{"id":"app:synthetic-direct","channel":"app","title":"Review synthetic CLI","writable":true,"project_id":"project-acme"}}],"projects":[{{"id":"project-acme","name":"Acme site","path":"/home/synthetic/acme-site"}}],"running_tasks":[],"pending_approvals":[],"runs":[{{"id":"cli-agent-d1","session_id":"app:synthetic-direct","label":"Review synthetic CLI","agent":"Antigravity CLI","phase":"succeeded","background":true,"started_at_ms":9999999950000,"ended_at_ms":9999999960000,"can_continue":true,"asked":{{"text":"Review how synthetic coordination works","by_owner":false}},"result":{{"text":{verbose_json}}}}},{{"id":"cli-agent-d2","session_id":"app:synthetic-direct","label":"Follow-up check","agent":"Antigravity CLI","phase":"succeeded","background":true,"started_at_ms":9999999970000,"ended_at_ms":9999999980000,"continues":"cli-agent-d1","thread":"cli-agent-d1","can_continue":true,"asked":{{"text":"Summarize the top fix","by_owner":true}},"result":{{"text":"Top fix: collapse verbose replies."}}}}]}}}}"#
        )),
    ]);
    let models_id = wait_sent_new("list_models", before_models)?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{models_id}","result":{{"type":"models","options":{{"providers":[],"agents":[{{"id":"agy","name":"Antigravity CLI"}}]}}}}}}"#
    ))]);
    settle(&mut app)?;
    let before_session_model = sent("get_session_model");
    app.press_clear("Review synthetic CLI >> nth=0")?;
    let sm_id = wait_sent_new("get_session_model", before_session_model)?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{sm_id}","result":{{"type":"session_model","session_model":{{"session_id":"app:synthetic-direct","model":{{"mode":"agent","agent":"agy"}},"effort":"auto"}}}}}}"#
    ))]);
    settle(&mut app)?;
    // Direct coding-agent answer renders inline in the wide center column
    // (verbose replies collapsed cleanly in place, with Steps & details on the
    // side rather than hiding the whole reply behind a stub card).
    app.wait_for("text:Opening summary of the synthetic review.")?;
    app.wait_for("Show more (27 lines)")?;
    assert!(app.wait_for("text:Final synthetic conclusion.").is_err());
    app.press_clear("Show more (27 lines)")?;
    app.wait_for("text:Final synthetic conclusion.")?;
    app.press_clear("Show less >> nth=0")?;
    app.wait_for("Show more (27 lines)")?;
    let before_run = sent("get_run");
    app.press_clear("Antigravity CLI, show what it did >> nth=0")?;
    let run_id = wait_sent_new("get_run", before_run)?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{run_id}","result":{{"type":"run","run":{{"run_id":"cli-agent-d1","can_continue":true,"task":"Review how synthetic coordination works","steps":[{{"words":"Reading files","state":"done"}}]}}}}}}"#
    ))]);
    // Direct coding-agent prompt is attributed to "You", never "aidaemon asked".
    app.wait_for("text:You >> nth=0")?;
    assert!(app.wait_for("text:AIDaemon asked").is_err());
    // Desktop direct-agent mode keeps one composer (in the center) and offers
    // a Wider/Narrower toggle on the right pane.
    assert!(app.wait_for("label:Follow-up for the agent").is_err());
    app.wait_for("label:Wider pane")?;
    app.press_clear("Wider pane")?;
    app.wait_for("label:Narrower pane")?;
    app.press_clear("Narrower pane")?;
    app.wait_for("label:Wider pane")?;
    // Multi-exchange stepper is visible right under the header.
    app.wait_for("text:Exchange 1 of 2")?;
    // Next exchange jumps directly to exchange 2 without scrolling.
    let before_next = sent("get_run");
    app.press_clear("Next exchange")?;
    let next_id = wait_sent_new("get_run", before_next)?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{next_id}","result":{{"type":"run","run":{{"run_id":"cli-agent-d2","can_continue":true,"task":"Summarize the top fix"}}}}}}"#
    ))]);
    app.wait_for("text:Exchange 2 of 2")?;
    app.wait_for("text:Top fix: collapse verbose replies.")?;
    Ok(())
}

/// On a phone: the drawer's row counts the agents under the conversation,
/// the working line heads them, and a run's row opens its view in the
/// details drawer, Back returning to the conversation.
#[test]
fn a_phone_shows_agents_under_their_conversation_and_opens_a_run() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start_at(390.0, 844.0);
    app.wait_for("What can I help you with?")?;
    feed([
        Update::Connected,
        frame(
            r#"{"type":"snapshot","seq":7,"state":{"sessions":[{"id":"app:synthetic-phone","channel":"app","title":"Review the synthetic slugs","writable":true}],"running_tasks":[],"pending_approvals":[],"runs":[{"id":"cli-agent-p1","session_id":"app:synthetic-phone","label":"Review on a","agent":"Claude Code","phase":"running","background":true,"step":"Reading slug.py","started_at_ms":9999999950000,"group":"task-p"},{"id":"cli-agent-p2","session_id":"app:synthetic-phone","label":"Review on b","agent":"Codex","phase":"running","background":true,"step":"Running pytest","started_at_ms":9999999950000,"group":"task-p"}]}}"#,
        ),
    ]);
    settle(&mut app)?;
    app.press_clear("Conversations")?;
    app.wait_for("label:0 of 2 done · Claude Code, Codex, open its agents")?;
    assert!(app.wait_for("text:Running now").is_err());
    app.press_clear("Review the synthetic slugs >> nth=0")?;
    app.wait_for("text:Codex · Running pytest")?;
    app.press_clear("Codex · Running pytest, show its steps")?;
    let id = wait_sent("get_run")?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{{"type":"run","run":{{"run_id":"cli-agent-p2","task":"Review slug.py on branch b","steps":[{{"words":"Running pytest","state":"started"}}]}}}}}}"#
    ))]);
    app.wait_for("text:Review slug.py on branch b")?;
    app.press_clear("Back")?;
    app.wait_for("text:Codex · Running pytest")?;
    Ok(())
}

/// A window too narrow for the details beside the page (but not a phone)
/// opens a run's view from the right, over the page.
#[test]
fn a_medium_window_opens_a_run_over_the_page() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start_at(1000.0, 800.0);
    app.wait_for("What can I help you with?")?;
    feed([
        Update::Connected,
        frame(
            r#"{"type":"snapshot","seq":7,"state":{"sessions":[{"id":"app:synthetic-mid","channel":"app","title":"Review the synthetic notes","writable":true}],"running_tasks":[],"pending_approvals":[],"runs":[{"id":"cli-agent-m1","session_id":"app:synthetic-mid","label":"Review the notes","agent":"Codex","phase":"running","background":true,"step":"Reading notes.md","started_at_ms":9999999950000}]}}"#,
        ),
    ]);
    settle(&mut app)?;
    app.press_clear("Review the synthetic notes >> nth=0")?;
    app.press_clear("Codex · Reading notes.md, show its steps")?;
    let id = wait_sent("get_run")?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{{"type":"run","run":{{"run_id":"cli-agent-m1","task":"Review notes.md for typos","steps":[{{"words":"Reading notes.md","state":"started"}}]}}}}}}"#
    ))]);
    app.wait_for("text:Review notes.md for typos")?;
    app.press_clear("Back")?;
    app.wait_for("text:Codex · Reading notes.md")?;
    Ok(())
}

/// Where the details drawer (the right one) is laid out while it is in
/// sight, as `(x, width)`: a window with no room for the details beside the
/// page slides them in over it.
fn details_drawer(app: &Headless, window: f32) -> Option<(f32, f32)> {
    app.screen()
        .layout_nodes()
        .iter()
        .filter(|n| n.test_id.as_deref() == Some("drawer") && !n.hidden)
        .map(|n| (n.bounds.origin.x.0, n.bounds.size.width.0))
        // The right one ends at the window's right edge; the list's starts
        // at its left.
        .find(|(x, w)| *x > 0.0 && (x + w - window).abs() < 1.0)
}

fn wait_details_drawer(app: &mut Headless, window: f32, open: bool) -> Result<(), String> {
    for _ in 0..100 {
        if details_drawer(app, window).is_some() == open {
            return Ok(());
        }
        app.next_change(std::time::Duration::from_millis(20))?;
    }
    Err(format!(
        "the details drawer of a {window} pt window never {}",
        if open { "opened" } else { "closed" }
    ))
}

/// A window with no room for the details beside the page (a small laptop,
/// a tablet, a phone) reaches them from the conversation's header: they
/// open whole inside the window, their tabs work, and Close, Esc and the
/// same key go back to the conversation, where the button waits again.
#[test]
fn the_details_open_inside_a_window_of_any_width() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    for (width, height) in [(1024.0, 768.0), (768.0, 1024.0), (375.0, 812.0)] {
        let phone = width < 760.0;
        let mut app = start_at(width, height);
        app.wait_for("What can I help you with?")?;
        feed([
            Update::Connected,
            frame(
                r#"{"type":"ack","request_id":"rp","result":{"type":"projects","projects":[{"id":"p-acme","name":"Acme site","path":"/home/synthetic/acme-site"}]}}"#,
            ),
            frame(
                r#"{"type":"ack","request_id":"r0","result":{"type":"sessions","sessions":[{"id":"app:synthetic-width","channel":"app","title":"Tidy the synthetic forms","writable":true,"project_id":"p-acme"}]}}"#,
            ),
        ]);
        settle(&mut app)?;
        if phone {
            app.press_clear("Conversations")?;
        }
        app.wait_for("Tidy the synthetic forms")?;
        app.press_clear("Tidy the synthetic forms >> nth=0")?;
        settle(&mut app)?;
        // The conversation first: nothing over it until asked.
        if phone {
            wait_details_drawer(&mut app, width, false)?;
        }
        if let Some(at) = details_drawer(&app, width) {
            return Err(format!("the details cover a {width} pt window at {at:?}"));
        }
        let open = if phone {
            "label:Changes"
        } else {
            "label:Changes and steps"
        };
        // The conversation's page is up (a slow machine can still be
        // building it once the screen has held still for a moment).
        app.wait_for(open)
            .map_err(|e| format!("no way to the details at {width} pt: {e}"))?;
        for round in 0..2 {
            app.press_clear(open)
                .map_err(|e| format!("no way to the details at {width} pt: {e}"))?;
            wait_details_drawer(&mut app, width, true)?;
            let (x, w) = details_drawer(&app, width).ok_or("no drawer")?;
            if x < 0.0 || x + w > width + 0.5 || w < 300.0 {
                return Err(format!(
                    "the details of a {width} pt window are {w} pt wide at x {x}"
                ));
            }
            // Its tabs work: Files reads the project's folder (once; it
            // keeps what it read).
            let before = sent("list_project_files");
            app.press_clear("label:Files")?;
            if round == 0 {
                wait_sent_new("list_project_files", before)
                    .map_err(|e| format!("at {width} pt: {e}"))?;
            }
            // Back to the conversation: its Close, then Esc.
            if round == 0 {
                app.press_clear("label:Close")?;
            } else {
                app.press_key("escape")?;
            }
            wait_details_drawer(&mut app, width, false)?;
        }
        // The details' key opens and closes them too.
        if !phone {
            app.press_key("mod+i")?;
            wait_details_drawer(&mut app, width, true)?;
            app.press_key("mod+i")?;
            wait_details_drawer(&mut app, width, false)?;
        }
    }
    Ok(())
}

/// Dragged narrower, a window's details leave the page's side (they do not
/// cover it), and the header's button brings them back as a drawer; wide
/// again, they are beside the page as before.
#[test]
fn a_window_dragged_narrower_keeps_the_details_in_reach() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([
        Update::Connected,
        frame(
            r#"{"type":"ack","request_id":"rp","result":{"type":"projects","projects":[{"id":"p-acme","name":"Acme site","path":"/home/synthetic/acme-site"}]}}"#,
        ),
        frame(
            r#"{"type":"ack","request_id":"r0","result":{"type":"sessions","sessions":[{"id":"app:synthetic-drag","channel":"app","title":"Tidy the synthetic forms","writable":true,"project_id":"p-acme"}]}}"#,
        ),
    ]);
    app.wait_for("Tidy the synthetic forms")?;
    app.press_clear("Tidy the synthetic forms >> nth=0")?;
    // Wide: the details are beside the page, with nothing to open.
    app.wait_for("label:More sections")?;
    app.wait_for("label:Files")?;
    assert!(app.press_clear("label:Changes and steps").is_err());
    let beside = conversation_width(&app);
    app.set_viewport(Size::new(Points(1024.0), Points(768.0)))?;
    settle(&mut app)?;
    if let Some(at) = details_drawer(&app, 1024.0) {
        return Err(format!("the details cover the narrowed window at {at:?}"));
    }
    let alone = conversation_width(&app);
    if alone < 600.0 || alone > 1024.0 {
        return Err(format!("the page is {alone} pt wide in a 1024 pt window"));
    }
    app.press_clear("label:Changes and steps")?;
    wait_details_drawer(&mut app, 1024.0, true)?;
    app.press_clear("label:Close")?;
    wait_details_drawer(&mut app, 1024.0, false)?;
    // Wide again: beside the page.
    app.set_viewport(Size::new(Points(1280.0), Points(820.0)))?;
    settle(&mut app)?;
    app.wait_for("label:Files")?;
    let again = conversation_width(&app);
    if (again - beside).abs() > 1.0 {
        return Err(format!("the page was {beside} pt wide, now {again}"));
    }
    Ok(())
}

#[test]
fn a_file_write_in_a_code_conversation_opens_its_changes() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([
        Update::Connected,
        frame(
            r#"{"type":"event","seq":0,"at_ms":0,"event":{"type":"project_updated","project":{"id":"project-acme","name":"Acme site","path":"/home/synthetic/acme-site"}}}"#,
        ),
        frame(
            r#"{"type":"ack","request_id":"r0","result":{"type":"sessions","sessions":[{"id":"app:synthetic-2","channel":"app","title":"Add the contact form","writable":true,"project_id":"project-acme"},{"id":"app:synthetic-team","channel":"app","title":"Review the form","writable":true,"project_id":"project-acme","run_agents":[{"name":"Codex","mark":"openai_chatgpt"},{"name":"Claude Code","mark":"anthropic"},{"name":"Antigravity CLI","mark":"gemini"},{"name":"OpenCode","mark":"opencode"}]},{"id":"app:synthetic-chat","channel":"app","title":"Plan the trip","writable":true}]}}"#,
        ),
    ]);
    // A chat has no details pane.
    app.wait_for("Plan the trip")?;
    app.press_clear("Plan the trip >> nth=0")?;
    assert!(app.press_clear("Changes and steps").is_err());
    // A Code conversation (in a project's folder) names who works there;
    // one several worked in shows their marks (three, then how many more),
    // its label naming them all.
    app.wait_for("label:AIDaemon")?;
    app.wait_for("label:AIDaemon, Codex, Claude Code, Antigravity CLI, OpenCode")?;
    app.wait_for("text:+2")?;
    app.press_clear("Add the contact form >> nth=0")?;
    // Opening it reads its changes; the write below reads them again.
    let opened = wait_sent("get_changes").ok();
    // The turn's first file write opens its Changes.
    feed([
        frame(
            r#"{"type":"event","seq":1,"at_ms":1,"session_id":"app:synthetic-2","event":{"type":"turn_started","turn_id":"t2","session_id":"app:synthetic-2","origin":"app"}}"#,
        ),
        frame(
            r#"{"type":"event","at_ms":2,"session_id":"app:synthetic-2","event":{"type":"turn_status","turn_id":"t2","status":{"kind":"tool_completed","name":"edit_file","summary":"src/contact.rs"}}}"#,
        ),
    ]);
    app.wait_for("Reading changes")?;
    // The changes arrive; a file opens on its diff, which fills the pane.
    let patch = r#"diff --git a/src/contact.rs b/src/contact.rs\n--- a/src/contact.rs\n+++ b/src/contact.rs\n@@ -1,2 +1,3 @@\n-fn send() {}\n+fn send() {\n+}\n fn main() {}\n"#;
    let changes = |id: &str| {
        frame(&format!(
            r#"{{"type":"ack","request_id":"{id}","result":{{"type":"changes","changes":{{"repos":[{{"root":"/home/synthetic/acme-site","branch":"main","files":[{{"path":"src/contact.rs","status":"modified","added":2,"removed":1,"by_session":true}}],"patch":"{patch}"}}]}}}}}}"#
        ))
    };
    // The read the opening started answers first; the one the write asked
    // for while it was out follows it.
    let id = opened.ok_or("no get_changes was sent")?;
    feed([changes(&id)]);
    let again = wait_sent_new("get_changes", Some(id))?;
    feed([changes(&again)]);
    app.wait_for("acme-site")?;
    app.press_clear("src/contact.rs, modified, written in this conversation")?;
    app.wait_for("All files")?;
    app.wait_for("fn main() {}")?;
    // Undo asks first; Cancel leaves the file as it is.
    app.answer_dialogs_myself();
    app.press_clear("Undo changes")?;
    let asked = app.pending_dialog().and_then(|d| d.title.clone());
    assert_eq!(
        asked.as_deref(),
        Some("Undo the changes to src/contact.rs?")
    );
    app.answer_dialog(nsh_testing::DialogAnswer::Press("Cancel".into()))?;
    assert!(sent("revert_file").is_none());
    app.press_clear("Side by side")?;
    app.press_clear("Next change")?;
    app.press_clear("All files")?;
    app.wait_for("acme-site")?;
    Ok(())
}

#[test]
fn a_project_conversation_browses_its_files_read_only() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([
        Update::Connected,
        frame(
            r#"{"type":"ack","request_id":"rp","result":{"type":"projects","projects":[{"id":"p-acme","name":"Acme site","path":"/home/synthetic/acme-site"}]}}"#,
        ),
        frame(
            r#"{"type":"ack","request_id":"r0","result":{"type":"sessions","sessions":[{"id":"app:synthetic-files","channel":"app","title":"Tidy the forms","writable":true,"project_id":"p-acme"}]}}"#,
        ),
    ]);
    app.wait_for("Tidy the forms")?;
    app.press_clear("Tidy the forms >> nth=0")?;
    // A conversation in a project with a folder works on code: its details
    // have Files beside Changes.
    app.wait_for("label:Files")?;
    let before = sent("list_project_files");
    app.press_clear("label:Files")?;
    let id = wait_sent_new("list_project_files", before)?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{{"type":"project_dir","dir":{{"project_id":"p-acme","branch":"main","entries":[{{"name":"src","kind":"folder","changed":true}},{{"name":".env","kind":"file","size_bytes":64,"secret":true}},{{"name":"README.md","kind":"file","size_bytes":1229}}]}}}}}}"#
    ))]);
    app.wait_for("README.md")?;
    app.wait_for("1.2 KB")?;
    app.wait_for("label:.env, holds secrets")?;
    // A folder opens in place; the path above goes back.
    app.press_clear("label:src, folder, has changes")?;
    let id = wait_sent_new("list_project_files", Some(id))?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{{"type":"project_dir","dir":{{"project_id":"p-acme","path":"src","entries":[{{"name":"contact.rs","kind":"file","size_bytes":26,"status":"modified"}}]}}}}}}"#
    ))]);
    app.wait_for("contact.rs")?;
    // A file opens filling the pane, its text read-only.
    let before = sent("read_project_file");
    app.press_clear("label:contact.rs, modified")?;
    let id = wait_sent_new("read_project_file", before)?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{{"type":"project_file","file":{{"project_id":"p-acme","path":"src/contact.rs","size_bytes":26,"version":"sha256:00","text":"fn send() {{}}\nfn main() {{}}\n","status":"modified"}}}}}}"#
    ))]);
    app.wait_for("src/contact.rs")?;
    app.wait_for("Copy path")?;
    // The answer is in (the path and Copy show while loading): the same read
    // still unanswered is not sent again.
    app.wait_for("fn main() {}")?;
    // Full screen: the file fills the window, read again; Exit puts it
    // back in the details pane, still open.
    let before = sent("read_project_file");
    app.press_clear("label:Full screen")?;
    let id = wait_sent_new("read_project_file", before)?;
    app.wait_for("Acme site files")?;
    app.wait_for("label:Exit full screen")?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{{"type":"project_file","file":{{"project_id":"p-acme","path":"src/contact.rs","size_bytes":26,"version":"sha256:00","text":"fn send() {{}}\nfn main() {{}}\n","status":"modified"}}}}}}"#
    ))]);
    app.wait_for("fn main() {}")?;
    app.press_clear("label:Exit full screen")?;
    wait_sent_new("read_project_file", Some(id))?;
    app.wait_for("label:Full screen")?;
    app.wait_for_gone("Acme site files", std::time::Duration::from_secs(5))?;
    app.press_clear("label:src")?;
    app.wait_for("contact.rs")?;
    Ok(())
}

#[test]
fn a_projects_files_open_from_its_page_without_a_conversation() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([
        Update::Connected,
        frame(
            r#"{"type":"ack","request_id":"rp","result":{"type":"projects","projects":[{"id":"p-docs","name":"Docs site","path":"/home/synthetic/docs-site"}]}}"#,
        ),
        frame(r#"{"type":"ack","request_id":"r0","result":{"type":"sessions","sessions":[]}}"#),
    ]);
    app.wait_for("Docs site")?;
    app.press_clear("Project Docs site, 0 conversations")?;
    app.wait_for("label:This project's files")?;
    let before = sent("list_project_files");
    app.press_clear("label:This project's files")?;
    let id = wait_sent_new("list_project_files", before)?;
    app.wait_for("Docs site files")?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{{"type":"project_dir","dir":{{"project_id":"p-docs","branch":"main","entries":[{{"name":"index.md","kind":"file","size_bytes":12}}]}}}}}}"#
    ))]);
    app.wait_for("index.md")?;
    Ok(())
}

#[test]
fn chats_filter_by_source_and_a_group_asks_before_posting() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([
        Update::Connected,
        frame(
            r#"{"type":"ack","request_id":"r0","result":{"type":"sessions","sessions":[{"id":"app:synthetic-5","channel":"app","title":"Weekend plan","writable":true},{"id":"synthetic_coding_bot:7","channel":"telegram:synthetic_coding_bot","title":"Fix the footer","writable":true},{"id":"synthetic_coding_bot:-9","channel":"telegram:synthetic_coding_bot","title":"Team release notes","writable":true,"group":true}]}}"#,
        ),
    ]);
    app.wait_for("Weekend plan")?;
    // Search is an icon until pressed: then the line is the field, and
    // Cancel clears it and brings the name back.
    app.wait_for("AIDaemon")?;
    app.press_clear("Search conversations")?;
    app.type_text("label:Search conversations", "footer")?;
    app.wait_for_gone("Weekend plan", std::time::Duration::from_secs(5))?;
    app.wait_for("Fix the footer")?;
    app.press_clear("Cancel")?;
    app.wait_for("Weekend plan")?;
    app.wait_for("AIDaemon")?;
    // Each says where it came from; one filter narrows the list.
    app.wait_for("Telegram group")?;
    app.press_clear("Show conversations from: All")?;
    app.wait_for("Groups")?;
    app.press_clear("Groups")?;
    app.wait_for_gone("Weekend plan", std::time::Duration::from_secs(5))?;
    app.wait_for("Team release notes")?;
    // A group: posting from here is the owner's explicit choice.
    app.press_clear("Team release notes >> nth=0")?;
    app.wait_for("Post in this group")?;
    app.press_clear("Post in this group")?;
    app.wait_for("Also posted in synthetic_coding_bot · group")?;
    app.wait_for("label:Telegram")?;
    // A direct chat posts there too, and says so.
    app.press_clear("Show conversations from: Groups")?;
    app.press_clear("All")?;
    app.press_clear("Fix the footer >> nth=0")?;
    app.wait_for("Also posted in synthetic_coding_bot")?;
    Ok(())
}

#[test]
fn projects_group_their_conversations_and_start_new_ones_in_their_folder() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    // Code before any project exists says how to make the first.
    app.press_clear("Code")?;
    app.wait_for("Which project is this for?")?;
    app.wait_for("New project")?;
    app.press_clear("Chat")?;
    app.wait_for("What can I help you with?")?;
    feed([
        Update::Connected,
        frame(
            r#"{"type":"ack","request_id":"r0","result":{"type":"projects","projects":[{"id":"project-acme","name":"Acme site","path":"/home/synthetic/acme-site"},{"id":"project-notes","name":"Design notes"}]}}"#,
        ),
        frame(
            r#"{"type":"ack","request_id":"r1","result":{"type":"sessions","sessions":[{"id":"app:synthetic-3","channel":"app","title":"Contact form copy","writable":true,"project_id":"project-acme"},{"id":"app:synthetic-5","channel":"app","title":"Old landing page","writable":true,"archived":true,"project_id":"project-acme"},{"id":"app:synthetic-4","channel":"app","title":"Grocery list","writable":true}]}}"#,
        ),
    ]);
    app.wait_for("Acme site")?;
    app.wait_for("Design notes")?;
    // Every conversation is listed, one in a project tagged with it.
    app.wait_for("Grocery list")?;
    app.wait_for("Contact form copy")?;
    // A press goes inside a project: its folder and its conversations.
    app.press_clear("Project Acme site, 1 conversations")?;
    app.wait_for("Back to all conversations")?;
    app.wait_for_gone("Grocery list", std::time::Duration::from_secs(5))?;
    app.wait_for("Contact form copy")?;
    // Its archived conversations are a press away at the top of its page,
    // and Back returns to the project.
    app.press_clear("Archived conversations in this project")?;
    app.wait_for("Archived in Acme site")?;
    app.wait_for("Old landing page")?;
    app.press_clear("Back to the project")?;
    app.wait_for_gone("Old landing page", std::time::Duration::from_secs(5))?;
    app.wait_for("Contact form copy")?;
    // New conversation, inside a project, starts one there.
    app.press_clear("New conversation >> nth=0")?;
    app.wait_for("Which project is this for?")?;
    app.wait_for("/home/synthetic/acme-site")?;
    // The header's switch says what a new conversation is: Chat leaves
    // the project and brings the question; Code shows the project on a
    // card, the one this device last worked in.
    app.press_clear("Chat")?;
    app.wait_for("What can I help you with?")?;
    app.press_clear("Code")?;
    app.wait_for("Which project is this for?")?;
    app.wait_for("/home/synthetic/acme-site")?;
    // The card opens the projects with New project last; a press picks
    // one, and the card names it.
    app.press_clear("Project: Acme site, change")?;
    app.wait_for("New project")?;
    app.press_clear("Design notes >> nth=0")?;
    app.wait_for("Project: Design notes, change")?;
    // New project opens the form for one.
    app.press_clear("Project: Design notes, change")?;
    app.press_clear("New project >> nth=0")?;
    app.wait_for("Project name")?;
    // A conversation's menu moves it with the same picker; No project
    // takes it out of one.
    app.press_key("escape")?;
    app.press_clear("Back to all conversations >> nth=0")?;
    // The sheet says which conversation it is about: another may be the
    // one marked as open.
    open_menu(&mut app, "Grocery list >> nth=0", "Move to project…")?;
    assert!(
        app.screen()
            .layout_nodes()
            .iter()
            .any(|n| n.test_id.as_deref() == Some("menu-title") && !n.hidden),
        "the menu names its conversation"
    );
    let before = sent("set_session_project");
    app.press_clear("Move to project…")?;
    app.wait_for("Move to project")?;
    app.press_clear("Acme site")?;
    wait_sent_new("set_session_project", before)?;
    // A new conversation from the keyboard, in a project's conversation,
    // stays in that project.
    app.press_clear("Contact form copy >> nth=0")?;
    app.wait_for("Acme site · /home/synthetic/acme-site")?;
    app.press_key("mod+n")?;
    app.wait_for("Which project is this for?")?;
    // The paperclip offers pictures and files (and the camera, where a
    // phone's browser has one).
    app.press_clear("Attach")?;
    app.wait_for("Pictures")?;
    app.wait_for("Files")?;
    Ok(())
}

/// Whether `first` comes before `second` among the texts on screen.
fn above(screen: &nsh_testing::Screen, first: &str, second: &str) -> bool {
    let texts = screen.texts();
    let at = |name: &str| texts.iter().position(|t| *t == name);
    matches!((at(first), at(second)), (Some(a), Some(b)) if a < b)
}

/// Long-presses `target` until its menu shows `item`. On a loaded
/// runner a press landing while a just-reordered list redraws can be
/// lost, and the menu opens a frame or more later.
fn open_menu(app: &mut Headless, target: &str, item: &str) -> Result<(), String> {
    for _ in 0..3 {
        app.long_press(target)?;
        if app
            .wait_until(item, std::time::Duration::from_secs(3), |s| s.shows(item))
            .is_ok()
        {
            return Ok(());
        }
    }
    app.wait_for(item)
}

#[test]
fn projects_can_be_pinned_dragged_into_order_and_deleted() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([
        Update::Connected,
        frame(
            r#"{"type":"ack","request_id":"r0","result":{"type":"projects","projects":[{"id":"project-acme","name":"Acme site","path":"/home/synthetic/acme-site"},{"id":"project-beta","name":"Beta app"},{"id":"project-charlie","name":"Charlie docs"},{"id":"project-delta","name":"Delta api"},{"id":"project-echo","name":"Echo blog"}]}}"#,
        ),
        frame(
            r#"{"type":"ack","request_id":"r1","result":{"type":"sessions","sessions":[{"id":"app:synthetic-6","channel":"app","title":"Contact form copy","writable":true,"project_id":"project-acme"}]}}"#,
        ),
    ]);
    // Home has room for three and All projects: Echo blog is left out.
    app.wait_for("Acme site")?;
    app.wait_for("All projects")?;
    assert!(!app.screen().shows("Echo blog"));
    // The Projects heading's plus opens the new project form right there,
    // and pressed again puts it away.
    app.press_clear("label:New project")?;
    app.wait_for("Project name")?;
    app.press_clear("label:New project")?;
    app.wait_until(
        "the form put away",
        std::time::Duration::from_secs(5),
        |s| !s.shows("Project name"),
    )?;
    // Pinned from the list of every project, it is first there and on Home.
    app.press_clear("All projects")?;
    app.wait_for("Echo blog")?;
    open_menu(
        &mut app,
        "Project Echo blog, 0 conversations",
        "Pin to the top",
    )?;
    app.press_clear("Pin to the top")?;
    app.wait_for("label:Project Echo blog, pinned, 0 conversations")?;
    assert!(above(app.screen(), "Echo blog", "Acme site"));
    // On touch the handles show only once Reorder is on, so they never
    // take the list's scrolls; one then drags a project a place up.
    assert!(!app.screen().matches("id:drag:project-delta")?);
    app.press_clear("Reorder")?;
    app.wait_for("id:drag:project-delta")?;
    assert!(above(app.screen(), "Charlie docs", "Delta api"));
    app.drag(
        "id:drag:project-delta",
        nsh_engine::Point {
            x: Points(0.0),
            y: Points(-45.0),
        },
        nsh_testing::DragOptions::default(),
    )?;
    app.wait_until(
        "Delta api above Charlie docs",
        std::time::Duration::from_secs(5),
        |s| above(s, "Delta api", "Charlie docs"),
    )?;
    // The menu moves one too, for the keyboard.
    open_menu(&mut app, "Project Delta api, 0 conversations", "Move down")?;
    app.press_clear("Move down")?;
    app.wait_until(
        "Charlie docs above Delta api",
        std::time::Duration::from_secs(5),
        |s| above(s, "Charlie docs", "Delta api"),
    )?;
    app.press_clear("Back to all conversations >> nth=0")?;
    app.wait_for("label:Project Echo blog, pinned, 0 conversations")?;
    // Home's projects have no handles on touch; a finger moves one from
    // its menu.
    assert!(above(app.screen(), "Acme site", "Beta app"));
    assert!(!app.screen().matches("id:drag:project-beta")?);
    open_menu(&mut app, "Project Beta app, 0 conversations", "Move up")?;
    app.press_clear("Move up")?;
    app.wait_until(
        "Beta app above Acme site",
        std::time::Duration::from_secs(5),
        |s| above(s, "Beta app", "Acme site"),
    )?;
    assert!(above(app.screen(), "Echo blog", "Beta app"));
    // Delete asks first and says what happens to its conversations and
    // folder.
    open_menu(
        &mut app,
        "Project Acme site, 1 conversations",
        "Delete project…",
    )?;
    app.answer_dialogs_myself();
    let before = sent("delete_project");
    app.press_clear("Delete project…")?;
    let asked = app
        .pending_dialog()
        .map(|d| (d.title.clone(), d.message.clone()));
    assert_eq!(
        asked,
        Some((
            Some("Delete Acme site?".to_owned()),
            Some(
                "Its conversation moves to No project. The folder /home/synthetic/acme-site stays as it is."
                    .to_owned()
            )
        ))
    );
    app.answer_dialog(nsh_testing::DialogAnswer::Press("Delete".into()))?;
    let id = wait_sent_new("delete_project", before)?;
    feed([
        frame(
            r#"{"type":"event","seq":1,"at_ms":1,"event":{"type":"project_deleted","project_id":"project-acme"}}"#,
        ),
        frame(&format!(
            r#"{{"type":"ack","request_id":"{id}","result":{{"type":"projects","projects":[{{"id":"project-beta","name":"Beta app"}},{{"id":"project-charlie","name":"Charlie docs"}},{{"id":"project-delta","name":"Delta api"}},{{"id":"project-echo","name":"Echo blog"}}]}}}}"#
        )),
    ]);
    app.wait_for("Deleted Acme site")?;
    app.wait_for_gone("Acme site", std::time::Duration::from_secs(5))?;
    app.wait_for("Contact form copy")?;
    Ok(())
}

#[test]
fn a_conversation_is_deleted_with_undo_and_only_on_a_daemon_that_deletes() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    let sessions = r#"{"type":"ack","request_id":"r0","result":{"type":"sessions","sessions":[{"id":"app:synthetic-21","channel":"app","title":"HERON plan","writable":true},{"id":"app:synthetic-22","channel":"app","title":"Kept notes","writable":true}]}}"#;
    // A daemon older than 1.59 does not delete: no Delete in the menu.
    feed([
        Update::Connected,
        frame(r#"{"type":"welcome","version":{"major":1,"minor":58},"owner":{},"latest_seq":0}"#),
        frame(sessions),
    ]);
    app.wait_for("HERON plan")?;
    open_menu(&mut app, "HERON plan >> nth=0", "Rename")?;
    assert!(!app.screen().shows("Delete"), "no Delete on a 1.58 daemon");
    app.press_key("Escape")?;
    feed([
        frame(r#"{"type":"welcome","version":{"major":1,"minor":59},"owner":{},"latest_seq":0}"#),
        frame(sessions),
    ]);
    // Delete takes it off the list at once, asks nothing (nothing of it
    // runs), and its note's Undo brings it back: nothing went out.
    let sent_before = sent_count("delete_session");
    open_menu(&mut app, "HERON plan >> nth=0", "Delete")?;
    app.press_clear("Delete")?;
    app.wait_for("Deleted")?;
    app.wait_for_gone("label:/^HERON plan/", std::time::Duration::from_secs(5))?;
    app.press_clear("Undo")?;
    app.wait_for("HERON plan")?;
    assert_eq!(
        sent_count("delete_session"),
        sent_before,
        "an undone delete sends nothing"
    );
    // Deleted again: the delete goes out when the next one comes. Deleting
    // the open one leaves it at once.
    open_menu(&mut app, "HERON plan >> nth=0", "Delete")?;
    app.press_clear("Delete")?;
    app.wait_for_gone("label:/^HERON plan/", std::time::Duration::from_secs(5))?;
    feed([frame(
        r#"{"type":"event","seq":4,"at_ms":4,"event":{"type":"session_created","session":{"id":"app:synthetic-23","channel":"app","title":"Open plan","writable":true}}}"#,
    )]);
    app.wait_for("Open plan")?;
    app.press_clear("Open plan >> nth=0")?;
    app.wait_for_gone(
        "What can I help you with?",
        std::time::Duration::from_secs(5),
    )?;
    open_menu(&mut app, "Open plan >> nth=0", "Delete")?;
    app.press_clear("Delete")?;
    wait_sent_count("delete_session", sent_before + 1)?;
    app.wait_for("What can I help you with?")?;
    // Left alone, the waiting one goes out when its note's time is up.
    wait_sent_count_for(
        "delete_session",
        sent_before + 2,
        std::time::Duration::from_secs(30),
    )?;
    // Erased while open (a `/wipe` sent in it, or deleted from another
    // device): the screen leaves it for a new conversation.
    app.press_clear("Kept notes >> nth=0")?;
    app.wait_for_gone(
        "What can I help you with?",
        std::time::Duration::from_secs(5),
    )?;
    feed([frame(
        r#"{"type":"event","seq":5,"at_ms":5,"event":{"type":"session_deleted","session_id":"app:synthetic-22"}}"#,
    )]);
    app.wait_for("What can I help you with?")?;
    app.wait_for_gone("Kept notes", std::time::Duration::from_secs(5))?;
    Ok(())
}

#[test]
fn a_file_the_agent_sends_shows_with_its_reply() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([
        Update::Connected,
        frame(
            r#"{"type":"ack","request_id":"r0","result":{"type":"sessions","sessions":[{"id":"app:synthetic-files","channel":"app","title":"Quarterly numbers","writable":true}]}}"#,
        ),
    ]);
    app.wait_for("Quarterly numbers")?;
    app.press_clear("Quarterly numbers")?;
    feed([frame(
        r#"{"type":"event","seq":1,"at_ms":1,"session_id":"app:synthetic-files","event":{"type":"assistant_message","session_id":"app:synthetic-files","text":"Here is the report.","attachments":[{"id":"0123456789abcdef01234567","name":"synthetic-report.pdf","mime":"application/pdf","size_bytes":4,"url":"/client/v1/files/0123456789abcdef01234567/sig/synthetic-report.pdf"}]}}"#,
    )]);
    app.wait_for("Here is the report.")?;
    app.wait_for("synthetic-report.pdf")?;
    Ok(())
}

#[test]
fn a_sent_picture_shows_at_its_size_before_it_loads() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([
        Update::Connected,
        frame(
            r#"{"type":"ack","request_id":"r0","result":{"type":"sessions","sessions":[{"id":"app:synthetic-pic","channel":"app","title":"Look at this","writable":true}]}}"#,
        ),
    ]);
    app.wait_for("Look at this")?;
    app.press_clear("Look at this")?;
    feed([frame(
        r#"{"type":"event","seq":1,"at_ms":1,"session_id":"app:synthetic-pic","event":{"type":"user_message","session_id":"app:synthetic-pic","text":"What is in it?","origin":"app","attachments":[{"id":"0123456789abcdef01234567","name":"shot.png","mime":"image/png","size_bytes":4,"url":"/client/v1/files/0123456789abcdef01234567/sig/shot.png","width":800,"height":400}]}}"#,
    )]);
    app.wait_for("What is in it?")?;
    let picture = app
        .screen()
        .layout_nodes()
        .into_iter()
        .find(|n| n.test_id.as_deref() == Some("picture"))
        .ok_or("no picture on screen")?;
    let (w, h) = (picture.bounds.size.width.0, picture.bounds.size.height.0);
    // Laid out before it loads: its 2:1 shape, at most 320 wide.
    assert!(w > 100.0 && w <= 320.0, "{w} x {h}");
    assert!((w / h - 2.0).abs() < 0.01, "{w} x {h}");
    // A press opens it over the page (not a browser tab); Close closes it.
    app.press_clear("Picture: shot.png")?;
    app.wait_for("Open in browser")?;
    app.wait_for("Close")?;
    app.press_clear("Close")?;
    app.wait_for_gone("Open in browser", std::time::Duration::from_secs(5))?;
    Ok(())
}

/// A run that was due while the daemon was off reads as missed, in plain
/// words, in the last-run line and in History; not as failed.
#[test]
fn a_missed_run_reads_as_missed_in_the_last_run_line_and_history() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    let before = sent("list_automations");
    feed([Update::Connected]);
    app.press_clear("Settings: change how the daemon runs")?;
    app.wait_for("Automations: what runs on its own")?;
    app.press_clear("Automations: what runs on its own")?;
    app.wait_for("Reading your automations")?;
    let read = wait_sent_new("list_automations", before.clone())?;
    feed([answer(
        &read,
        r#"{"type":"ack","request_id":"r9","result":{"type":"automations","automations":[{"id":"goal-1","kind":"scheduled","name":"Inbox digest","what":"Summarize the synthetic inbox","how_often":"Every day at 9:00 AM ET","status":"active","edit":{"when":"every day at 9am","instructions":"Summarize the synthetic inbox"},"recent_runs":[{"started_ms":1767088800000,"finished_ms":1767092400000,"outcome":"missed","summary":"The daemon wasn't running when this was due."},{"started_ms":1767002400000,"finished_ms":1767002460000,"outcome":"done","summary":"3 new messages, 1 needs a reply."}]}]}}"#,
    )]);
    app.wait_for(r"text:/^Last run due /")?;
    app.wait_for("The daemon wasn't running when this was due.")?;
    // Its recent runs, under Details, say the same.
    app.press_clear("Details")?;
    app.wait_for("Recent runs")?;
    app.wait_for("Missed")?;
    app.wait_for("3 new messages, 1 needs a reply.")?;
    Ok(())
}

#[test]
fn automations_list_and_ask_before_cancelling() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    let before = sent("list_automations");
    feed([Update::Connected]);
    app.press_clear("Settings: change how the daemon runs")?;
    app.wait_for("Automations: what runs on its own")?;
    app.press_clear("Automations: what runs on its own")?;
    app.wait_for("Reading your automations")?;
    let read = wait_sent_new("list_automations", before.clone())?;
    feed([answer(
        &read,
        r#"{"type":"ack","request_id":"r9","result":{"type":"automations","automations":[{"id":"goal-1","kind":"scheduled","name":"Inbox digest","what":"Summarize the synthetic inbox","how_often":"Every weekday at 9:00 AM ET","status":"active","details":["Can do: Read only – makes no changes"],"edit":{"when":"every weekday at 9am","instructions":"Summarize the synthetic inbox"}},{"id":"mandate-1","kind":"watching","name":"Status watch","what":"Watch the synthetic status page","how_often":"Every hour","status":"paused","recent_runs":[{"started_ms":1767002400000,"finished_ms":1767002460000,"outcome":"done","summary":"No change on the synthetic status page."}]},{"id":"goal-2","kind":"scheduled","name":"Repo check","what":"Check the synthetic repo","how_often":"Every day at 8:00 AM ET","status":"held_after_failures","edit":{"when":"every day at 8am","instructions":"Check the synthetic repo"},"recent_runs":[{"started_ms":1767002400000,"outcome":"failed","summary":"The synthetic token expired."},{"started_ms":1766916000000,"outcome":"done","summary":"2 open PRs."}]}]}}"#,
    )]);
    // What each one did, not only what it will do.
    app.wait_for("It hasn't run yet.")?;
    // Runs that reported something since the last look are marked.
    app.wait_for("New since you last looked")?;
    app.wait_for("The synthetic token expired.")?;
    // Paused after its runs kept failing: the way back is a good run.
    app.wait_for("Paused after failures")?;
    app.wait_for("Try again")?;
    app.press_clear("Details >> nth=2")?;
    app.wait_for("2 open PRs.")?;
    app.wait_for("Recent runs")?;
    app.press_clear("Details >> nth=2")?;
    app.wait_for_gone("2 open PRs.", std::time::Duration::from_secs(5))?;
    // A watching automation changes by asking; scheduled work in place.
    app.wait_for("Edit in chat")?;
    app.press_clear("Edit >> nth=0")?;
    app.wait_for("Changes apply from its next run")?;
    app.wait_for("label:When it runs")?;
    app.press_clear("Discard")?;
    app.wait_for_gone(
        "Changes apply from its next run",
        std::time::Duration::from_secs(5),
    )?;
    app.wait_for("Inbox digest")?;
    app.wait_for("Every weekday at 9:00 AM ET")?;
    // A paused one resumes; only scheduled work runs now.
    app.wait_for("Paused")?;
    app.wait_for("Resume")?;
    app.wait_for("Run now")?;
    // Cancelling sits under Details, and asks first.
    app.press_clear("Details >> nth=0")?;
    app.answer_dialogs_myself();
    app.press_clear("Cancel automation")?;
    // The platform's alert asks first, naming it; Cancel keeps it.
    let asked = app.pending_dialog().map(|d| d.title.clone());
    let Some(Some(title)) = asked else {
        return Err(format!("no confirm dialog: {asked:?}"));
    };
    assert!(title.contains("Inbox digest"), "{title}");
    let before = sent("change_automation");
    app.answer_dialog(nsh_testing::DialogAnswer::Press("Cancel".into()))?;
    std::thread::sleep(std::time::Duration::from_millis(200));
    assert_eq!(sent("change_automation"), before, "Cancel keeps it");
    // Asked again and confirmed, it goes; the change's answer brings the
    // list back, and says what happened.
    app.press_clear("Cancel automation")?;
    app.answer_dialog(nsh_testing::DialogAnswer::Press("Cancel it".into()))?;
    let change = wait_sent_new("change_automation", before)?;
    feed([answer(
        &change,
        r#"{"type":"ack","request_id":"r10","result":{"type":"automations","automations":[],"note":"Cancelled \"Inbox digest\" (scheduled). It won't run again.","changed":true}}"#,
    )]);
    app.wait_for("Nothing runs on its own yet")?;
    Ok(())
}

/// Editing scheduled work in place: Save waits for a change, sends it, and
/// the answer brings the list back as the daemon now has it.
#[test]
fn an_automation_is_edited_in_place_and_saved() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    let before = sent("list_automations");
    feed([Update::Connected]);
    app.press_clear("Settings: change how the daemon runs")?;
    app.wait_for("Automations: what runs on its own")?;
    app.press_clear("Automations: what runs on its own")?;
    app.wait_for("Reading your automations")?;
    let read = wait_sent_new("list_automations", before.clone())?;
    feed([answer(
        &read,
        r#"{"type":"ack","request_id":"r9","result":{"type":"automations","automations":[{"id":"goal-1","kind":"scheduled","name":"Inbox digest","what":"Summarize the synthetic inbox","how_often":"Every weekday at 9:00 AM ET","status":"active","edit":{"when":"every weekday at 9am","instructions":"Summarize the synthetic inbox","notify":"every_run"}}]}}"#,
    )]);
    app.wait_for("Inbox digest")?;
    app.press_clear("Edit")?;
    app.wait_for("Changes apply from its next run")?;
    // What its runs tell you is part of it.
    app.wait_for("Every run")?;
    app.type_text("label:When it runs", " and saturdays")?;
    let before = sent("edit_automation");
    app.press_clear("Save")?;
    // The form closes; the answer brings the list as it is now.
    app.wait_for_gone(
        "Changes apply from its next run",
        std::time::Duration::from_secs(5),
    )?;
    let edit = wait_sent_new("edit_automation", before)?;
    feed([answer(
        &edit,
        r#"{"type":"ack","request_id":"r10","result":{"type":"automations","automations":[{"id":"goal-1","kind":"scheduled","name":"Inbox digest","what":"Summarize the synthetic inbox","how_often":"Every weekday and Saturday at 9:00 AM ET","status":"active","edit":{"when":"every weekday at 9am and saturdays","instructions":"Summarize the synthetic inbox"}}],"note":"Rescheduled \"Inbox digest\".","changed":true}}"#,
    )]);
    app.wait_for("Every weekday and Saturday at 9:00 AM ET")?;
    Ok(())
}

#[test]
fn resting_the_pointer_on_a_conversation_previews_it() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start_desktop();
    app.wait_for("What can I help you with?")?;
    feed([
        Update::Connected,
        frame(
            r#"{"type":"ack","request_id":"r0","result":{"type":"sessions","sessions":[{"id":"app:synthetic-6","channel":"app","title":"Weekend plan","writable":true}]}}"#,
        ),
    ]);
    app.wait_for("Weekend plan")?;
    app.hover("Weekend plan >> nth=0")?;
    app.wait_for("Open it to read it.")?;
    Ok(())
}

/// A recognizer that hears one sentence and ends when stopped.
struct Hears;

struct Session(nsh_extra::speech::SpeechSink);

impl nsh_extra::speech::SpeechControl for Session {
    fn stop(&mut self) {
        self.0.result("and add a test", true);
        self.0.end(None);
    }
    fn abort(&mut self) {}
}

impl nsh_extra::speech::SpeechBackend for Hears {
    fn start(
        &self,
        _: nsh_extra::speech::SpeechRequest,
        events: nsh_extra::speech::SpeechSink,
    ) -> Box<dyn nsh_extra::speech::SpeechControl> {
        events.start();
        events.result("and add", false);
        Box::new(Session(events))
    }
}

#[test]
fn speaking_writes_into_the_composer() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    no_local_daemon();
    let mut config = EngineConfig::new(Root::of::<Offline>());
    config.viewport = Size::new(Points(1280.0), Points(820.0));
    config.environment.os = nsh_core::platform::Os::MacOs;
    config.environment.idiom = nsh_core::platform::Idiom::Desktop;
    // Process-wide in nsh-extra: put the platform's back when done, so
    // later tests see no recognizer where the host has none.
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            nsh_extra::speech::set_backend(None);
        }
    }
    let _restore = Restore;
    nsh_extra::speech::set_backend(Some(std::sync::Arc::new(Hears)));
    let mut app = Headless::start(config).unwrap();
    app.wait_for("What can I help you with?")?;
    app.type_text("label:Message", "Fix the footer")?;
    app.press_clear("Speak instead of typing")?;
    app.wait_for("Stop listening")?;
    app.press_clear("Stop listening")?;
    app.wait_for("Speak instead of typing")?;
    app.wait_for("Fix the footer and add a test")?;
    Ok(())
}

#[test]
fn a_reply_finishing_elsewhere_raises_no_toast_in_the_app() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([
        Update::Connected,
        frame(
            r#"{"type":"ack","request_id":"r0","result":{"type":"sessions","sessions":[{"id":"app:synthetic-7","channel":"app","title":"Draft the invoice","writable":true},{"id":"app:synthetic-8","channel":"app","title":"Plan the trip","writable":true}]}}"#,
        ),
    ]);
    app.wait_for("Plan the trip")?;
    app.press_clear("Plan the trip >> nth=0")?;
    feed([frame(
        r#"{"type":"event","seq":1,"at_ms":1,"session_id":"app:synthetic-7","event":{"type":"turn_started","turn_id":"t7","session_id":"app:synthetic-7","origin":"app"}}"#,
    )]);
    // Working elsewhere: its row turns a ring where its time was, in its
    // place in the list (no section of its own).
    app.wait_for("label:Working")?;
    feed([frame(
        r#"{"type":"event","seq":2,"at_ms":2,"session_id":"app:synthetic-7","event":{"type":"turn_completed","turn_id":"t7","text":"The invoice is drafted.","state":"completed"}}"#,
    )]);
    // While the app is in front, a finished reply says nothing over the
    // page: its row's unread dot is the news, and opening it shows the reply.
    settle(&mut app)?;
    let texts = app.screen().texts().join("\n");
    assert!(!texts.contains("Done: Draft the invoice"), "{texts}");
    app.press_clear("Draft the invoice >> nth=0")?;
    app.wait_for("The invoice is drafted.")?;
    Ok(())
}

#[test]
fn the_composer_picks_a_model_and_an_effort_on_a_phone() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start_at(390.0, 844.0);
    app.wait_for("What can I help you with?")?;
    let before = sent("list_models");
    feed([Update::Connected]);
    let id = wait_sent_new("list_models", before)?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{{"type":"models","options":{{"providers":[
            {{"id":"main","name":"Anthropic","billing":"per_token","models":[{{"id":"synthetic-claude","efforts":["low","medium","high"]}}]}},
            {{"id":"failover-0","name":"Google Gemini","billing":"per_token","models":[{{"id":"synthetic-gemini"}}]}}
        ]}}}}}}"#
    ))]);
    app.wait_for("Model and effort: Auto")?;
    // The picker's row stays on the screen, beside nothing that wraps it.
    let row = app
        .screen()
        .layout_nodes()
        .into_iter()
        .find(|n| n.test_id.as_deref() == Some("model-picker") && !n.hidden)
        .ok_or("no model picker on screen")?;
    let right = row.bounds.origin.x.0 + row.bounds.size.width.0;
    assert!(
        right <= 390.0,
        "the picker ends at {right} pt on a 390 pt screen"
    );
    // One picker holds the models (their providers under them) and the
    // efforts of the model in effect.
    app.press_clear("Model and effort: Auto")?;
    app.wait_for("Google Gemini")?;
    app.wait_for("Low")?;
    app.press_clear("synthetic-gemini")?;
    app.wait_for("Model and effort: synthetic-gemini")?;
    // Gemini takes no effort: the picker drops the efforts.
    app.press_clear("Model and effort: synthetic-gemini")?;
    app.wait_for("Google Gemini")?;
    app.wait_for_gone("Low", std::time::Duration::from_secs(2))?;
    // An existing conversation's pick goes to the daemon at once (in a
    // window, where the list of conversations shows).
    drop(app);
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([Update::Connected]);
    let id = wait_sent_new("list_models", Some(id))?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{{"type":"models","options":{{"providers":[
            {{"id":"main","name":"Anthropic","billing":"per_token","models":[{{"id":"synthetic-claude","efforts":["low","medium","high"]}}]}},
            {{"id":"failover-0","name":"Google Gemini","billing":"per_token","models":[{{"id":"synthetic-gemini"}}]}}
        ]}}}}}}"#
    ))]);
    feed([frame(
        r#"{"type":"ack","request_id":"r0","result":{"type":"sessions","sessions":[{"id":"app:synthetic-m","channel":"app","title":"Pick a model","writable":true}]}}"#,
    )]);
    app.wait_for("Pick a model")?;
    app.press_clear("Pick a model >> nth=0")?;
    app.wait_for("Model and effort: Auto")?;
    app.press_clear("Model and effort: Auto")?;
    app.press_clear("synthetic-claude")?;
    app.wait_for("Model and effort: synthetic-claude")?;
    wait_sent_new("set_session_model", None)?;
    app.press_clear("Model and effort: synthetic-claude")?;
    app.press_clear("High")?;
    app.wait_for("Model and effort: synthetic-claude · High")?;
    Ok(())
}

#[test]
fn a_code_conversation_picks_who_does_the_work() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    let before = sent("list_models");
    feed([Update::Connected]);
    let id = wait_sent_new("list_models", before)?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{{"type":"models","options":{{"providers":[
            {{"id":"main","name":"Anthropic","billing":"per_token","models":[{{"id":"synthetic-claude"}},{{"id":"synthetic-claude-small"}}]}}
        ],"agents":[{{"id":"claude","name":"Claude Code"}},{{"id":"codex","name":"Codex"}}]}}}}}}"#
    ))]);
    app.wait_for("Model and effort: Auto")?;
    // On code the composer lists who does the work (AIDaemon or a ready
    // coding agent) and keeps AIDaemon's model choices while AIDaemon is
    // selected; picking a coding agent hides model choices.
    app.press_clear("Code")?;
    app.wait_for("Send to: AIDaemon")?;
    app.press_clear("Send to: AIDaemon")?;
    app.wait_for("New Claude Code")?;
    app.wait_for("synthetic-claude-small")?;
    app.press_clear("New Codex")?;
    app.wait_for("Send to: New Codex")?;
    app.press_clear("Send to: New Codex")?;
    app.wait_for_gone("synthetic-claude-small", std::time::Duration::from_secs(2))?;
    app.press_clear("New Codex")?;
    // A chat has no folder for an agent: it goes back to AIDaemon's model.
    app.press_clear("Chat")?;
    app.wait_for("Model and effort: Auto")?;
    // Code again starts with the agent this device picked last.
    app.press_clear("Code")?;
    app.wait_for("Send to: New Codex")?;
    // AIDaemon picked is remembered too, and restores model choices in Code.
    app.press_clear("Send to: New Codex")?;
    app.press_clear("AIDaemon")?;
    app.wait_for("Send to: AIDaemon")?;
    app.press_clear("Send to: AIDaemon")?;
    app.wait_for("synthetic-claude-small")?;
    app.press_clear("synthetic-claude-small")?;
    app.wait_for("Send to: AIDaemon · synthetic-claude-small")?;
    app.press_clear("Chat")?;
    app.wait_for("Model and effort: synthetic-claude-small")?;
    app.press_clear("Code")?;
    app.wait_for("Send to: AIDaemon · synthetic-claude-small")?;
    Ok(())
}

#[test]
fn a_phone_starts_a_new_conversation_in_the_project_on_screen() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start_at(390.0, 844.0);
    app.wait_for("What can I help you with?")?;
    feed([
        Update::Connected,
        frame(
            r#"{"type":"ack","request_id":"r0","result":{"type":"projects","projects":[{"id":"project-acme","name":"Acme site","path":"/home/synthetic/acme-site"}]}}"#,
        ),
        frame(
            r#"{"type":"ack","request_id":"r1","result":{"type":"sessions","sessions":[{"id":"app:synthetic-p1","channel":"app","title":"Contact form copy","writable":true,"project_id":"project-acme"}]}}"#,
        ),
    ]);
    app.press_clear("label:Conversations")?;
    app.wait_for("Contact form copy")?;
    app.press_clear("Contact form copy >> nth=0")?;
    app.wait_for_gone("Search conversations", std::time::Duration::from_secs(2))?;
    app.wait_for("Acme site · /home/synthetic/acme-site")?;
    // The drawer's pencil, from a conversation in a project: a new one on
    // code in that project's folder.
    app.press_clear("label:Conversations")?;
    app.press_clear("label:New conversation >> nth=0")?;
    app.wait_for("Which project is this for?")?;
    app.wait_for("/home/synthetic/acme-site")?;
    Ok(())
}

#[test]
fn a_phone_project_page_starts_one_from_its_conversations_header() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start_at(390.0, 844.0);
    app.wait_for("What can I help you with?")?;
    feed([
        Update::Connected,
        frame(
            r#"{"type":"ack","request_id":"r0","result":{"type":"projects","projects":[{"id":"project-acme","name":"Acme site","path":"/home/synthetic/acme-site"},{"id":"project-notes","name":"Design notes","path":"/home/synthetic/notes"}]}}"#,
        ),
        frame(
            r#"{"type":"ack","request_id":"r1","result":{"type":"sessions","sessions":[{"id":"app:synthetic-p2","channel":"app","title":"Contact form copy","writable":true,"project_id":"project-acme"}]}}"#,
        ),
    ]);
    app.press_clear("label:Conversations")?;
    app.press_clear("Project Acme site, 1 conversations")?;
    app.wait_for("Contact form copy")?;
    // No standing row: the Conversations header's plus starts one here.
    if app.shows("text:New conversation") {
        return Err("the project page still has a New conversation row".into());
    }
    app.press_clear("label:New conversation in this project")?;
    app.wait_for("Which project is this for?")?;
    app.wait_for("/home/synthetic/acme-site")?;
    // A project with none yet shows the way as a labelled row.
    app.press_clear("label:Conversations")?;
    app.press_clear("Back to all conversations")?;
    app.press_clear("Project Design notes, 0 conversations")?;
    app.wait_for("New conversation")?;
    app.press_clear("label:New conversation in this project")?;
    app.wait_for("/home/synthetic/notes")?;
    Ok(())
}

#[test]
fn archived_conversations_wait_under_archived_and_queued_messages_can_be_removed()
-> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([
        Update::Connected,
        frame(
            r#"{"type":"ack","request_id":"r0","result":{"type":"sessions","sessions":[{"id":"app:synthetic-9","channel":"app","title":"Old receipts","writable":true,"archived":true},{"id":"app:synthetic-10","channel":"app","title":"Write the newsletter","writable":true}]}}"#,
        ),
    ]);
    app.wait_for("Write the newsletter")?;
    // An archived conversation is not in the list: the filter by Recent
    // offers the archived, which open as their own page.
    app.wait_for_gone("Old receipts", std::time::Duration::from_secs(2))?;
    app.press_clear("Show conversations from: All")?;
    app.press_clear("Archived")?;
    app.wait_for("Hold a conversation to bring it back.")?;
    app.wait_for("Old receipts")?;
    app.press_clear("Back to all conversations")?;
    app.wait_for_gone("Old receipts", std::time::Duration::from_secs(2))?;
    // A search finds it among the others, and says it was put away.
    app.press_clear("Search conversations")?;
    app.type_text("label:Search conversations", "receipts")?;
    app.wait_for("Old receipts")?;
    app.wait_for("Archived")?;
    app.press_clear("Cancel")?;
    // Archiving says so, and Undo on the note takes it back.
    open_menu(&mut app, "Write the newsletter >> nth=0", "Archive")?;
    let before = sent("archive_session");
    app.press_clear("Archive")?;
    wait_sent_new("archive_session", before)?;
    app.wait_for("Undo")?;
    let before = sent("archive_session");
    app.press_clear("Undo")?;
    wait_sent_new("archive_session", before)?;
    // A message waiting for the running work shows above the composer.
    app.press_clear("Write the newsletter >> nth=0")?;
    feed([frame(
        r#"{"type":"ack","request_id":"q1","result":{"type":"queued","session_id":"app:synthetic-10","messages":[{"id":4,"text":"Then add the event dates","queued_at_ms":1,"after":true}]}}"#,
    )]);
    app.wait_for("Waiting to send")?;
    app.wait_for("Then add the event dates")?;
    // Sent with Queue: it says it runs after.
    app.wait_for("After")?;
    app.press_clear("Remove from the queue")?;
    wait_sent("edit_queued")?;
    feed([frame(
        r#"{"type":"ack","request_id":"q2","result":{"type":"queued","session_id":"app:synthetic-10","messages":[]}}"#,
    )]);
    app.wait_for_gone(
        "Then add the event dates",
        std::time::Duration::from_secs(2),
    )?;
    // One sent with Queue while the work runs is listed at once, as sending,
    // with nothing to edit yet; the daemon's list takes its place.
    feed([frame(
        r#"{"type":"event","seq":31,"at_ms":31,"session_id":"app:synthetic-10","event":{"type":"turn_started","turn_id":"t-news","session_id":"app:synthetic-10","origin":"app"}}"#,
    )]);
    settle(&mut app)?;
    app.type_text("label:Message", "Then proofread it")?;
    let before = sent("send_message");
    app.press_clear("label:Queue: send after the running work")?;
    let send_id = wait_sent_new("send_message", before)?;
    app.wait_for("Then proofread it")?;
    app.wait_for("Sending")?;
    app.wait_for_gone("Remove from the queue", std::time::Duration::from_secs(2))?;
    let before = sent("list_queued");
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{send_id}","result":{{"type":"message_accepted","session_id":"app:synthetic-10"}}}}"#
    ))]);
    let list_id = wait_sent_new("list_queued", before)?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{list_id}","result":{{"type":"queued","session_id":"app:synthetic-10","messages":[{{"id":5,"text":"Then proofread it","queued_at_ms":2,"after":true}}]}}}}"#
    ))]);
    app.wait_for("Remove from the queue")?;
    app.wait_for_gone("Sending", std::time::Duration::from_secs(2))?;
    Ok(())
}

/// Waits until `kind` has been sent `want` times in all.
fn wait_sent_count(kind: &str, want: usize) -> Result<(), String> {
    wait_sent_count_for(kind, want, std::time::Duration::from_secs(2))
}

/// [`wait_sent_count`] for up to `limit`.
fn wait_sent_count_for(kind: &str, want: usize, limit: std::time::Duration) -> Result<(), String> {
    let end = std::time::Instant::now() + limit;
    while std::time::Instant::now() < end {
        if sent_count(kind) >= want {
            return Ok(());
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    Err(format!(
        "{kind} was sent {} times, not {want}",
        sent_count(kind)
    ))
}

#[test]
fn several_conversations_are_picked_and_archived_together() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([
        Update::Connected,
        frame(r#"{"type":"welcome","version":{"major":1,"minor":59},"owner":{},"latest_seq":0}"#),
        frame(
            r#"{"type":"ack","request_id":"r0","result":{"type":"sessions","sessions":[{"id":"app:synthetic-21","channel":"app","title":"Plan the garden","writable":true},{"id":"app:synthetic-22","channel":"app","title":"Draft the invite","writable":true},{"id":"app:synthetic-23","channel":"app","title":"Sort the receipts","writable":true}]}}"#,
        ),
    ]);
    app.wait_for("Sort the receipts")?;
    // A row's menu starts the selection with that row picked.
    open_menu(&mut app, "Plan the garden >> nth=0", "Select")?;
    app.press_clear("Select")?;
    app.wait_for("1 selected")?;
    // A press picks another; nothing opens meanwhile.
    app.press_clear("Draft the invite >> nth=0")?;
    app.wait_for("2 selected")?;
    // Select all takes every conversation listed, and then offers none.
    app.press_clear("Select all 3")?;
    app.wait_for("3 selected")?;
    app.press_clear("Select none")?;
    app.wait_for("0 selected")?;
    app.press_clear("Plan the garden >> nth=0")?;
    app.press_clear("Sort the receipts >> nth=0")?;
    app.wait_for("2 selected")?;
    // Archive acts on both, leaves the selection, and one Undo takes
    // both back.
    let before = sent_count("archive_session");
    app.press_clear("Archive")?;
    wait_sent_count("archive_session", before + 2)?;
    app.wait_for("Archived 2 conversations")?;
    app.wait_for_gone("2 selected", std::time::Duration::from_secs(2))?;
    let before = sent_count("archive_session");
    app.press_clear("Undo")?;
    wait_sent_count("archive_session", before + 2)?;
    // The header's Select starts with none picked; Cancel leaves.
    app.press_clear("Select conversations")?;
    app.wait_for("Select all 3")?;
    app.press_clear("Cancel")?;
    app.wait_for_gone("Select all 3", std::time::Duration::from_secs(2))?;
    // Search, then Select: Select all takes the search's matches.
    app.press_clear("Search conversations")?;
    app.type_text("label:Search conversations", "receipts")?;
    app.wait_for_gone("Plan the garden", std::time::Duration::from_secs(5))?;
    app.press_clear("Select conversations")?;
    app.press_clear("Select 1")?;
    app.wait_for("1 selected")?;
    // Delete asks nothing (none works): it leaves the list at once, and
    // Undo brings it back with nothing sent.
    let before = sent_count("delete_session");
    app.press_clear("Delete")?;
    app.wait_for("Deleted")?;
    app.wait_for_gone(
        "label:/^Sort the receipts/",
        std::time::Duration::from_secs(5),
    )?;
    app.press_clear("Undo")?;
    app.wait_for("label:/^Sort the receipts/")?;
    assert_eq!(sent_count("delete_session"), before);
    Ok(())
}

#[test]
fn the_terminal_build_shows_tool_output_as_text() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    no_local_daemon();
    let mut config = EngineConfig::new(Root::of::<Offline>());
    config.viewport = Size::new(Points(1280.0), Points(820.0));
    config.environment.idiom = nsh_core::platform::Idiom::Terminal;
    let mut app = Headless::start(config).unwrap();
    app.wait_for("What can I help you with?")?;
    feed([
        Update::Connected,
        frame(
            r#"{"type":"event","seq":0,"at_ms":0,"event":{"type":"project_updated","project":{"id":"project-acme","name":"Acme site","path":"/home/synthetic/acme-site"}}}"#,
        ),
        frame(
            r#"{"type":"ack","request_id":"r0","result":{"type":"sessions","sessions":[{"id":"app:synthetic-11","channel":"app","title":"Run the build","writable":true,"project_id":"project-acme"}]}}"#,
        ),
    ]);
    // The terminal starts on the conversation; the list is a key away.
    app.press_clear("label:Conversations")?;
    app.wait_for("Run the build")?;
    app.press_clear("Run the build >> nth=0")?;
    // Work on code has the details pane; its Steps tab shows the output.
    feed([
        frame(
            r#"{"type":"event","seq":1,"at_ms":1,"session_id":"app:synthetic-11","event":{"type":"turn_started","turn_id":"t11","session_id":"app:synthetic-11","origin":"app"}}"#,
        ),
        frame(
            r#"{"type":"event","at_ms":2,"session_id":"app:synthetic-11","event":{"type":"turn_status","turn_id":"t11","status":{"kind":"tool_completed","name":"edit_file","summary":"build.rs"}}}"#,
        ),
    ]);
    // Work on code gets the details; Steps is the tab beside Changes.
    // A terminal sends Ctrl+I as Tab: the steps' key there is O.
    app.wait_for(r"text:/O steps/")?;
    app.wait_for("label:Changes and steps")?;
    app.press_clear("label:Changes and steps")?;
    app.press_clear("label:More sections")?;
    app.press_clear("Steps")?;
    feed([
        // Colours, a redrawn progress line and a wide character.
        frame(
            r#"{"type":"event","at_ms":2,"session_id":"app:synthetic-11","event":{"type":"turn_status","turn_id":"t11","status":{"kind":"tool_progress","name":"terminal","chunk":"\u001b[32mCompiling\u001b[0m 10%\rCompiling 100%\n✅ 漢字 build ok\n"}}}"#,
        ),
    ]);
    // The working line says the output's latest line, without escapes.
    app.wait_for("text:terminal: ✅ 漢字 build ok")?;
    // Steps shows it as text: the progress line at its last state.
    app.wait_for("Compiling 100%\n✅ 漢字 build ok")?;
    Ok(())
}

#[test]
fn a_handoff_card_opens_the_live_view_and_watching_needs_no_card() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([
        Update::Connected,
        frame(
            r#"{"type":"ack","request_id":"r0","result":{"type":"sessions","sessions":[{"id":"app:synthetic-live","channel":"app","title":"Book the synthetic table","writable":true}]}}"#,
        ),
    ]);
    app.wait_for("Book the synthetic table")?;
    app.press_clear("Book the synthetic table >> nth=0")?;
    feed([
        frame(
            r#"{"type":"event","at_ms":1,"event":{"type":"surface_updated","surface":{"id":"srf_live_1","kind":"browser_tab","session_id":"app:synthetic-live","title":"Sign in","site":"login.acme.example","width":1280,"height":720,"controller":{"kind":"agent"},"handoff_pending":true,"interactive":true}}}"#,
        ),
        frame(
            r#"{"type":"event","seq":1,"at_ms":2,"session_id":"app:synthetic-live","event":{"type":"approval_requested","approval":{"id":"ap-live","session_id":"app:synthetic-live","kind":"handoff","risk":"low","summary":"Sign in to your Acme account on login.acme.example, then press Done.","options":["approve_once","deny"],"requested_at_ms":2,"card":{"action":{"kind":"take_over","surface_id":"srf_live_1","what":"Sign in to your Acme account","site":"login.acme.example","keeps_sign_in":true}}}}}"#,
        ),
    ]);
    // The step is the heading; the site and how to do it come under it.
    app.wait_for("Sign in to your Acme account")?;
    app.wait_for("On login.acme.example. Do it in the live view or at the computer, then press Done. The agent waits and never sees what you type. A sign-in here is kept for later tasks.")?;
    app.wait_for("Not now")?;
    let before = sent("open_surface");
    app.press_clear("Open the live view")?;
    wait_sent_new("open_surface", before)?;
    app.wait_for("Connecting to the screen…")?;
    app.wait_for("Done")?;
    // The X hides the view; the agent keeps waiting.
    app.press_clear("label:Hide the live view")?;
    app.wait_for("Still waiting for you: open the live view again from the card")?;
    // Watching needs no card: the header offers the browser while it is
    // open in the conversation.
    let before = sent("open_surface");
    app.press_clear("label:The agent is waiting for you in its browser")?;
    wait_sent_new("open_surface", before)?;
    app.wait_for("Connecting to the screen…")?;
    // Watching, a tap can point the agent at something.
    app.press_clear("Point")?;
    app.wait_for("Tap what you mean")?;
    // The view is built once per opening: the client's other changes (the
    // page's new title here) keep its state (a zoom, the keyboard, Point).
    feed([frame(
        r#"{"type":"event","at_ms":3,"event":{"type":"surface_updated","surface":{"id":"srf_live_1","kind":"browser_tab","session_id":"app:synthetic-live","title":"Secure area","site":"login.acme.example","width":1280,"height":720,"controller":{"kind":"agent"},"handoff_pending":true,"interactive":true}}}"#,
    )]);
    app.wait_for("Secure area · login.acme.example")?;
    app.wait_for("Tap what you mean")?;
    Ok(())
}

/// A scheduled run waiting on a sign-in says so on its automation's card,
/// with the way to do it.
#[test]
fn an_automation_waiting_on_a_sign_in_says_so_on_its_card() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    let before = sent("list_automations");
    feed([
        Update::Connected,
        frame(
            r#"{"type":"event","at_ms":1,"event":{"type":"surface_updated","surface":{"id":"srf_auto_1","kind":"browser_tab","session_id":"telegram:synthetic-user-1","title":"Sign in","site":"bank.acme.example","width":1280,"height":720,"controller":{"kind":"agent"},"handoff_pending":true,"interactive":true}}}"#,
        ),
    ]);
    app.press_clear("Settings: change how the daemon runs")?;
    app.wait_for("Automations: what runs on its own")?;
    app.press_clear("Automations: what runs on its own")?;
    app.wait_for("Reading your automations")?;
    let read = wait_sent_new("list_automations", before.clone())?;
    feed([answer(
        &read,
        r#"{"type":"ack","request_id":"r9","result":{"type":"automations","automations":[{"id":"goal-7","kind":"scheduled","name":"Statement download","what":"Download the synthetic statement","how_often":"Every month on the 1st","status":"active","session_id":"telegram:synthetic-user-1","recent_runs":[{"started_ms":1767002400000,"outcome":"running"}]}]}}"#,
    )]);
    app.wait_for("Waiting for you on bank.acme.example")?;
    let before = sent("open_surface");
    app.press_clear("Open the live view")?;
    wait_sent_new("open_surface", before)?;
    Ok(())
}

#[test]
fn a_sent_message_can_be_sent_again_or_edited_first() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([
        Update::Connected,
        frame(
            r#"{"type":"ack","request_id":"r0","result":{"type":"sessions","sessions":[{"id":"app:synthetic-again","channel":"app","title":"Open the sign-in page","writable":true}]}}"#,
        ),
    ]);
    app.wait_for("Open the sign-in page")?;
    app.press_clear("Open the sign-in page >> nth=0")?;
    // A message no reply came to: nothing failed, so there is no Retry,
    // and the message itself can go again.
    feed([frame(
        r#"{"type":"event","seq":1,"at_ms":1,"session_id":"app:synthetic-again","event":{"type":"user_message","session_id":"app:synthetic-again","text":"Open login.acme.example and hand it over","origin":"app"}}"#,
    )]);
    app.wait_for("Open login.acme.example and hand it over")?;
    let before = sent("send_message");
    app.press_clear("Send again")?;
    let again = wait_sent_new("send_message", before)?;
    // Edit puts it in the composer; Send sends what is there.
    app.press_clear("Edit and send again")?;
    app.press_clear("Send")?;
    wait_sent_new("send_message", Some(again))?;
    // While the conversation works, a message goes from the composer.
    feed([frame(
        r#"{"type":"event","seq":2,"at_ms":2,"session_id":"app:synthetic-again","event":{"type":"turn_started","turn_id":"t1","session_id":"app:synthetic-again","origin":"app"}}"#,
    )]);
    app.wait_for_gone("Send again", std::time::Duration::from_secs(2))?;
    assert!(app.press_clear("Edit and send again").is_ok());
    Ok(())
}

#[test]
fn a_reply_starting_in_a_long_conversation_is_in_view() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([
        Update::Connected,
        frame(
            r#"{"type":"ack","request_id":"r0","result":{"type":"sessions","sessions":[{"id":"app:synthetic-long","channel":"app","title":"A long synthetic chat","writable":true}]}}"#,
        ),
    ]);
    app.wait_for("A long synthetic chat")?;
    let before = sent("get_history");
    app.press_clear("A long synthetic chat >> nth=0")?;
    let id = wait_sent_new("get_history", before)?;
    let messages = (0..120)
        .map(|i| {
            let role = if i % 2 == 0 { "user" } else { "assistant" };
            serde_json::json!({"id": format!("m{i}"), "role": role, "text": format!("Synthetic message {i}.\n\nWith a second paragraph."), "at_ms": 1000 + i})
                .to_string()
        })
        .collect::<Vec<_>>()
        .join(",");
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{{"type":"history","session_id":"app:synthetic-long","messages":[{messages}]}}}}"#
    ))]);
    app.wait_for("Synthetic message 119.")?;
    feed([frame(
        r#"{"type":"event","seq":1,"at_ms":5000,"session_id":"app:synthetic-long","event":{"type":"turn_started","turn_id":"t1","session_id":"app:synthetic-long","origin":"app"}}"#,
    )]);
    // The reply's working line, at the end, in view: not an old message.
    app.wait_for("Working")?;
    Ok(())
}

/// "Pair a phone" answers the press: it shows the code, or here (no
/// daemon at the address) why not. Its task ran under the button that
/// setting the phase rebuilds, so it ended before it sent anything and the
/// press did nothing.
#[test]
fn pair_a_phone_answers_the_press() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    // A port nothing listens on, and a token: this computer runs the daemon.
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .and_then(|l| l.local_addr())
        .map_err(|e| e.to_string())?
        .port();
    // SAFETY: the tests take turns (TURN), and no other thread reads these.
    unsafe {
        std::env::set_var("AIDAEMON_CLIENT_TOKEN", "acg_synthetic");
        std::env::set_var("AIDAEMON_GATEWAY_URL", format!("http://127.0.0.1:{port}"));
    }
    let mut app = start_desktop();
    app.wait_for("What can I help you with?")?;
    feed([Update::Connected]);
    let before = sent("get_settings");
    app.press_clear("Settings: change how the daemon runs")?;
    let id = wait_sent_new("get_settings", before)?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{SETTINGS}}}"#
    ))]);
    let before = sent("list_devices");
    app.press_clear("Connections")?;
    let id = wait_sent_new("list_devices", before)?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{{"type":"devices","devices":[],"can_change":true}}}}"#
    ))]);
    app.wait_for("Pair a phone")?;
    app.press_clear("Pair a phone")?;
    let answered = app.wait_for("text:/^Could not reach AIDaemon/");
    // SAFETY: as above.
    unsafe {
        std::env::remove_var("AIDAEMON_CLIENT_TOKEN");
        std::env::remove_var("AIDAEMON_GATEWAY_URL");
    }
    answered?;
    Ok(())
}

/// The System page lists the owner's devices with how each reaches the
/// daemon, from the protocol's own golden reply.
#[test]
fn the_system_page_lists_devices_and_how_they_connect() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start_desktop();
    app.wait_for("What can I help you with?")?;
    feed([Update::Connected]);
    let before = sent("get_system");
    app.press_clear("Settings: change how the daemon runs")?;
    app.wait_for("System")?;
    app.press_clear("System")?;
    let id = wait_sent_new("get_system", before)?;
    let fixture =
        include_str!("../../../crates/client-protocol/tests/fixtures/server_ack_system.golden");
    let mut reply: serde_json::Value = serde_json::from_str(fixture).map_err(|e| e.to_string())?;
    reply["request_id"] = serde_json::Value::String(id);
    feed([frame(&reply.to_string())]);
    app.wait_for("Devices")?;
    app.wait_for("Synthetic Companion")?;
    app.wait_for("text:/Local network · direct/")?;
    app.wait_for("Online")?;
    Ok(())
}

#[test]
fn a_new_conversation_on_a_phone_raises_the_keyboard() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    no_local_daemon();
    let mut config = EngineConfig::new(Root::of::<Offline>());
    config.viewport = Size::new(Points(390.0), Points(844.0));
    config.environment.idiom = nsh_core::platform::Idiom::Phone;
    let mut app = Headless::start(config).unwrap();
    app.wait_for("What can I help you with?")?;
    // Opening the app reads: no keyboard over the page.
    app.press_keys(&["z", "q"])?;
    if app.shows("zq") {
        return Err("the phone's composer took the keyboard on opening".into());
    }
    feed([
        Update::Connected,
        frame(
            r#"{"type":"ack","request_id":"r0","result":{"type":"sessions","sessions":[{"id":"app:synthetic-1","channel":"app","title":"Plan the trip","writable":true}]}}"#,
        ),
    ]);
    settle(&mut app)?;
    let open = |app: &mut Headless| -> Result<(), String> {
        app.press_clear("label:Conversations")?;
        app.wait_for("Plan the trip")?;
        app.press_clear("Plan the trip >> nth=0")?;
        app.wait_for_gone("Search conversations", std::time::Duration::from_secs(2))?;
        // Opening it reads its history: let that redraw the page first.
        settle(app)
    };
    // Opening a conversation reads it: no keyboard either.
    open(&mut app)?;
    app.press_keys(&["z", "q"])?;
    if app.shows("zq") {
        return Err("opening a conversation raised the phone's keyboard".into());
    }
    // Starting a new one from the list of conversations asks to write:
    // typing goes in at once.
    app.press_clear("label:Conversations")?;
    app.press_clear("label:New conversation >> nth=0")?;
    app.wait_for("What can I help you with?")?;
    app.press_keys(&["a", "b"])?;
    app.wait_for("ab")?;
    // The header has no New conversation of its own: the list has it.
    open(&mut app)?;
    if app.shows("label:New conversation") {
        return Err("the conversation's header still offers New conversation".into());
    }
    Ok(())
}

/// The composer names the exact coding-agent session with its state, keeps the
/// chosen target sticky across other sessions finishing, shows what sending
/// will do ("Added to Codex's work", "Sent when Antigravity CLI 2 finishes",
/// "Reply"), and lets an agent card's "Reply" action point the composer at
/// that session.
#[test]
fn composer_addresses_specific_agent_sessions_and_card_reply_sets_target() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    let before_models = sent("list_models");
    feed([
        Update::Connected,
        frame(
            r#"{"type":"snapshot","seq":10,"state":{"sessions":[{"id":"app:synthetic-multi","channel":"app","title":"Multi-agent synthetic task","writable":true,"project_id":"project-acme"}],"projects":[{"id":"project-acme","name":"Acme site","path":"/home/synthetic/acme-site"}],"running_tasks":[],"pending_approvals":[],"runs":[{"id":"cli-agent-a1","session_id":"app:synthetic-multi","label":"First pass","agent":"Antigravity CLI","phase":"succeeded","background":true,"started_at_ms":9999999950000,"ended_at_ms":9999999960000,"can_continue":true,"result":{"text":"First synthetic pass done."}},{"id":"cli-agent-a2","session_id":"app:synthetic-multi","label":"Second pass","agent":"Antigravity CLI","phase":"running","background":true,"started_at_ms":9999999970000},{"id":"cli-agent-c1","session_id":"app:synthetic-multi","label":"Write synthetic tests","agent":"Codex","phase":"running","background":true,"started_at_ms":9999999980000,"accepts_mid_run":true}]}}"#,
        ),
    ]);
    let models_id = wait_sent_new("list_models", before_models)?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{models_id}","result":{{"type":"models","options":{{"providers":[],"agents":[{{"id":"claude","name":"Claude Code"}},{{"id":"codex","name":"Codex"}},{{"id":"agy","name":"Antigravity CLI"}}]}}}}}}"#
    ))]);
    settle(&mut app)?;
    app.press_clear("Multi-agent synthetic task >> nth=0")?;
    app.wait_for("text:First synthetic pass done.")?;

    // Card's "Reply" button points the composer at Antigravity CLI (idle).
    app.press_clear("Reply to Antigravity CLI")?;
    app.wait_for("text:To: Antigravity CLI · idle")?;

    // Tap the recipient chip to switch to working Codex (accepts_mid_run: true).
    app.press_clear("Send to: Antigravity CLI · idle")?;
    app.wait_for("text:Antigravity CLI 2")?;
    app.wait_for("text:New Claude Code")?;
    app.wait_for("text:New Codex")?;
    app.wait_for("text:New Antigravity CLI")?;
    app.press_clear("Codex >> nth=0")?;
    app.wait_for("text:To: Codex · working")?;

    // Sending routes directly to Codex's thread.
    app.type_text("label:Message", "Check empty input too")?;
    let before_send = sent("send_message");
    app.press_clear("label:Send")?;
    wait_sent_new("send_message", before_send)?;

    // Switch to working Antigravity CLI 2 (no mid-run steer): chip reflects it.
    app.press_clear("Send to: Codex · working")?;
    app.press_clear("Antigravity CLI 2")?;
    app.wait_for("text:To: Antigravity CLI 2 · working")?;
    Ok(())
}

/// Another coding agent is made a conversation's lead from the composer's
/// picker, without leaving it: the other ready agents are offered as "Make
/// … the lead" (the one leading now stays; one out of usage says so), the
/// conversation's own as a new session, and the composer then says who
/// leads.
#[test]
fn a_code_conversation_switches_to_another_coding_agent() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    let before_models = sent("list_models");
    feed([
        Update::Connected,
        frame(
            r#"{"type":"snapshot","seq":10,"state":{"sessions":[{"id":"app:synthetic-switch","channel":"app","title":"Switch synthetic agents","writable":true,"project_id":"project-acme","agent":"agy"}],"projects":[{"id":"project-acme","name":"Acme site","path":"/home/synthetic/acme-site"}],"running_tasks":[],"pending_approvals":[],"runs":[{"id":"cli-agent-s1","session_id":"app:synthetic-switch","label":"First pass","agent":"Antigravity CLI","phase":"stopped","background":true,"started_at_ms":9999999950000,"ended_at_ms":9999999960000,"can_continue":true,"out_of_usage":{},"result":{"text":"Synthetic quota reached."}}]}}"#,
        ),
    ]);
    let models_id = wait_sent_new("list_models", before_models)?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{models_id}","result":{{"type":"models","options":{{"providers":[],"agents":[{{"id":"claude","name":"Claude Code"}},{{"id":"codex","name":"Codex","out_of_usage":{{}}}},{{"id":"agy","name":"Antigravity CLI"}}]}}}}}}"#
    ))]);
    settle(&mut app)?;
    let before_session_model = sent("get_session_model");
    app.press_clear("Switch synthetic agents >> nth=0")?;
    let sm_id = wait_sent_new("get_session_model", before_session_model)?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{sm_id}","result":{{"type":"session_model","session_model":{{"session_id":"app:synthetic-switch","model":{{"mode":"agent","agent":"agy"}},"effort":"auto"}}}}}}"#
    ))]);
    settle(&mut app)?;
    app.wait_for("text:To: Antigravity CLI · idle")?;
    app.press_clear("Send to: Antigravity CLI · idle")?;
    app.wait_for("text:Make Claude Code the lead")?;
    app.wait_for("text:Antigravity CLI stays in the conversation")?;
    app.wait_for("text:Make Codex the lead")?;
    app.wait_for("text:Out of usage")?;
    // One out of usage cannot be picked: its row is disabled.
    match app.press_clear("Make Codex the lead") {
        Err(why) if why.contains("is disabled") => {}
        other => return Err(format!("an agent out of usage could be picked: {other:?}")),
    }
    // The conversation's own agent starts a new session; the others are
    // not offered as one.
    app.wait_for("text:New Antigravity CLI")?;
    if app.shows("text:New Claude Code") {
        return Err("another agent is still offered only as a new session".into());
    }
    app.press_clear("Make Claude Code the lead")?;
    app.wait_for("text:To: Claude Code")?;
    app.type_text("label:Message", "Go on from there")?;
    let before_send = sent("send_message");
    app.press_clear("label:Send")?;
    wait_sent_new("send_message", before_send)?;
    Ok(())
}

#[test]
fn the_changed_files_tree_takes_presses_on_folders_and_files() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([
        Update::Connected,
        frame(
            r#"{"type":"event","seq":0,"at_ms":0,"event":{"type":"project_updated","project":{"id":"project-acme","name":"Acme site","path":"/home/synthetic/acme-site"}}}"#,
        ),
        frame(
            r#"{"type":"ack","request_id":"r0","result":{"type":"sessions","sessions":[{"id":"app:synthetic-3","channel":"app","title":"Tidy the bots","writable":true,"project_id":"project-acme"}]}}"#,
        ),
    ]);
    app.wait_for("Tidy the bots")?;
    app.press_clear("Tidy the bots >> nth=0")?;
    feed([
        frame(
            r#"{"type":"event","seq":1,"at_ms":1,"session_id":"app:synthetic-3","event":{"type":"turn_started","turn_id":"t3","session_id":"app:synthetic-3","origin":"app"}}"#,
        ),
        frame(
            r#"{"type":"event","at_ms":2,"session_id":"app:synthetic-3","event":{"type":"turn_status","turn_id":"t3","status":{"kind":"tool_completed","name":"edit_file","summary":"crates/a/src/bot.rs"}}}"#,
        ),
    ]);
    let id = wait_sent("get_changes")?;
    let file = |p: &str| {
        format!(r#"{{"path":"{p}","status":"modified","added":1,"removed":0,"by_session":true}}"#)
    };
    let files = [
        "app/src/one.rs",
        "app/tests/app.rs",
        "crates/a/src/bot.rs",
        "crates/b/src/bot.rs",
        "crates/c/src/bot.rs",
        "crates/d/src/lib.rs",
    ]
    .map(file)
    .join(",");
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{{"type":"changes","changes":{{"repos":[{{"root":"/home/synthetic/acme","branch":"main","files":[{files}],"patch":""}}]}}}}}}"#
    ))]);
    app.wait_for("acme")?;
    // Folders close and open again, many presses in a row (nsh's
    // virtualized tree panicked here and the page stopped answering).
    for _ in 0..3 {
        app.press_clear("crates")?;
        app.press_clear("app")?;
        settle(&mut app)?;
        assert!(!app.screen().texts().contains(&"b/src"));
        app.press_clear("crates")?;
        app.press_clear("app")?;
        settle(&mut app)?;
        assert!(app.screen().texts().contains(&"b/src"));
    }
    app.press_clear("b/src")?;
    app.press_clear("a/src")?;
    app.press_clear("b/src")?;
    app.press_clear("a/src")?;
    app.press_clear("crates/a/src/bot.rs, modified, written in this conversation")?;
    app.wait_for("All files")?;
    app.press_clear("All files")?;
    app.wait_for("acme")?;
    app.press_clear("app/tests/app.rs, modified, written in this conversation")?;
    app.wait_for("All files")?;
    Ok(())
}

/// On a phone the drawer closes with a swipe toward its edge (past a third
/// of its width, or a flick), so it has no close button.
#[test]
fn the_drawer_closes_with_a_swipe_and_has_no_close_button() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start_at(390.0, 844.0);
    app.wait_for("What can I help you with?")?;
    feed([Update::Connected]);
    app.press_clear("label:Conversations")?;
    app.wait_for("Search conversations")?;
    assert!(app.wait_for("label:Close").is_err());
    let left = nsh_engine::Point {
        x: Points(-220.0),
        y: Points(0.0),
    };
    app.drag("id:drawer", left, nsh_testing::DragOptions::default())?;
    app.wait_for_gone("Search conversations", std::time::Duration::from_secs(3))?;
    Ok(())
}

/// On a narrow phone (360 pt) with attach, dictation, a long recipient chip
/// ("To: Antigravity CLI · idle"), and the mid-run Queue button all shown in
/// the composer's bottom row, the recipient chip shrinks so Send stays wholly
/// inside the composer frame and viewport.
#[test]
fn the_composer_keeps_send_inside_the_box_on_a_narrow_phone() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    no_local_daemon();
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            nsh_extra::speech::set_backend(None);
        }
    }
    let _restore = Restore;
    nsh_extra::speech::set_backend(Some(std::sync::Arc::new(Hears)));

    for viewport_w in [360.0f32, 390.0f32] {
        let mut config = EngineConfig::new(Root::of::<Offline>());
        config.viewport = Size::new(Points(viewport_w), Points(780.0));
        config.environment.idiom = nsh_core::platform::Idiom::Phone;
        let mut app = Headless::start(config).unwrap();
        app.wait_for("What can I help you with?")?;
        let before_models = sent("list_models");
        feed([
            Update::Connected,
            frame(
                r#"{"type":"snapshot","seq":20,"state":{"sessions":[{"id":"app:synthetic-narrow","channel":"app","title":"Narrow phone layout","writable":true,"project_id":"project-acme"}],"projects":[{"id":"project-acme","name":"Acme site","path":"/home/synthetic/acme-site"}],"running_tasks":[],"pending_approvals":[],"runs":[{"id":"cli-agent-a1","session_id":"app:synthetic-narrow","label":"First pass","agent":"Antigravity CLI","phase":"succeeded","background":true,"started_at_ms":9999999950000,"ended_at_ms":9999999960000,"can_continue":true,"result":{"text":"First synthetic pass done."}},{"id":"cli-agent-c1","session_id":"app:synthetic-narrow","label":"Second pass","agent":"Codex","phase":"running","background":true,"started_at_ms":9999999980000,"accepts_mid_run":true}]}}"#,
            ),
        ]);
        let models_id = wait_sent_new("list_models", before_models)?;
        feed([frame(&format!(
            r#"{{"type":"ack","request_id":"{models_id}","result":{{"type":"models","options":{{"providers":[],"agents":[{{"id":"agy","name":"Antigravity CLI"}},{{"id":"codex","name":"Codex"}}]}}}}}}"#
        ))]);
        settle(&mut app)?;

        // Open the conversation from the phone drawer.
        app.press_clear("label:Conversations")?;
        app.wait_for("Narrow phone layout")?;
        app.press_clear("Narrow phone layout >> nth=0")?;
        app.wait_for("text:First synthetic pass done.")?;

        // Target the idle Antigravity CLI session while the conversation is
        // actively running a turn, and type a draft so Queue + Send both appear.
        app.press_clear("Reply to Antigravity CLI")?;
        app.wait_for("label:Send to: Antigravity CLI · idle")?;
        feed([frame(
            r#"{"type":"event","seq":21,"at_ms":21,"session_id":"app:synthetic-narrow","event":{"type":"turn_started","turn_id":"t-narrow","session_id":"app:synthetic-narrow","origin":"app"}}"#,
        )]);
        settle(&mut app)?;
        app.wait_for("label:Speak instead of typing")?;
        app.type_text("label:Message", "Commit all changes and test")?;
        app.wait_for("label:Queue: send after the running work")?;
        app.wait_for("label:Send now: the running work reads it")?;

        let screen = app.screen();
        let queue_id = screen.id("label:Queue: send after the running work")?;
        let send_id = screen.id("label:Send now: the running work reads it")?;
        let nodes = screen.layout_nodes();
        let composer = nodes
            .iter()
            .find(|n| n.test_id.as_deref() == Some("composer") && !n.hidden)
            .ok_or("no composer surface on screen")?;
        let picker = nodes
            .iter()
            .find(|n| n.test_id.as_deref() == Some("model-picker") && !n.hidden)
            .ok_or("no model-picker on screen")?;
        let queue = nodes
            .iter()
            .find(|n| n.id == queue_id && !n.hidden)
            .ok_or("no Queue button on screen")?;
        let send = nodes
            .iter()
            .find(|n| n.id == send_id && !n.hidden)
            .ok_or("no Send button on screen")?;

        let composer_right = composer.bounds.origin.x.0 + composer.bounds.size.width.0;
        let picker_right = picker.bounds.origin.x.0 + picker.bounds.size.width.0;
        let queue_right = queue.bounds.origin.x.0 + queue.bounds.size.width.0;
        let send_right = send.bounds.origin.x.0 + send.bounds.size.width.0;

        assert!(
            send.bounds.size.width.0 >= 38.0,
            "at {viewport_w} pt, Send width shrank to {}",
            send.bounds.size.width.0
        );
        assert!(
            send_right <= composer_right + 0.5 && send_right <= viewport_w,
            "at {viewport_w} pt, Send right ({send_right}) overflowed composer ({composer_right}) / viewport ({viewport_w}); picker=({}..{picker_right}), queue=({}..{queue_right}), send=({}..{send_right})",
            picker.bounds.origin.x.0,
            queue.bounds.origin.x.0,
            send.bounds.origin.x.0
        );
        assert!(
            picker_right <= queue.bounds.origin.x.0 + 0.5,
            "at {viewport_w} pt, picker ({picker_right}) overlapped Queue ({})",
            queue.bounds.origin.x.0
        );
        assert!(
            queue_right <= send.bounds.origin.x.0 + 0.5,
            "at {viewport_w} pt, Queue ({queue_right}) overlapped Send ({})",
            send.bounds.origin.x.0
        );
        assert!(
            picker.bounds.size.width.0 >= 40.0,
            "at {viewport_w} pt, recipient chip collapsed to {} pt",
            picker.bounds.size.width.0
        );

        let before_send = sent("send_message");
        app.press_clear("label:Send now: the running work reads it")?;
        wait_sent_new("send_message", before_send)?;
    }
    Ok(())
}

#[test]
fn the_memory_page_shows_duplicates_edits_archives_and_restores() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    let before_list = sent("list_memories");
    feed([
        Update::Connected,
        frame(r#"{"type":"welcome","version":{"major":1,"minor":61},"owner":{},"latest_seq":0}"#),
    ]);
    // Open Memory from the settings navigation strip.
    app.press_clear("Settings: change how the daemon runs")?;
    app.wait_for("Memory: what the daemon remembers")?;
    app.press_clear("Memory: what the daemon remembers")?;
    let list_id = wait_sent_new("list_memories", before_list)?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{list_id}","result":{{"type":"memories","total":2,"memories":[{{"id":"-10","category":"user","key":"preferred_name","value":"Alice","source":"canonical:user_stated","updated_ms":1700000000000,"editable":true,"kind":"canonical","excerpt":"Call me Alice"}},{{"id":"42","category":"preference","key":"address_as","value":"Call owner Alice, not Al","source":"inferred","updated_ms":1699999000000,"editable":true,"kind":"fact","overlaps_with":"-10"}}],"archived":[{{"id":"7","category":"project","key":"staging_host","value":"staging.acme.example","source":"derived","updated_ms":1699990000000,"archived":true,"editable":true,"kind":"fact"}}]}}}}"#
    ))]);

    app.wait_for("2 memories · 1 to review")?;
    app.wait_for("Duplicate?")?;
    app.wait_for("Similar to Preferred name: Alice")?;
    app.wait_for("“Call me Alice”")?;

    // Review tab isolates inferred / duplicate items.
    app.press_clear("Needs review")?;
    app.wait_for("1 memory to review")?;
    app.wait_for("Call owner Alice, not Al")?;
    if app.shows("“Call me Alice”") {
        return Err("clean user_stated memory appeared under Needs review".into());
    }

    // Back to All: inline edit Alice -> Alicia.
    app.press_clear("All")?;
    app.wait_for("2 memories · 1 to review")?;
    let before_edit = sent("edit_memory");
    app.press_clear("label:Edit: Alice")?;
    app.wait_for("label:Memory value")?;
    app.clear("label:Memory value")?;
    app.type_text("label:Memory value", "Alicia")?;
    app.press_clear("Save")?;
    let edit_id = wait_sent_new("edit_memory", before_edit)?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{edit_id}","result":{{"type":"memory_updated","memory":{{"id":"-10","category":"user","key":"preferred_name","value":"Alicia","source":"canonical:user_stated","updated_ms":1700000001000,"editable":true,"kind":"canonical","excerpt":"Call me Alice"}}}}}}"#
    ))]);
    app.wait_for("Alicia")?;

    // Archive the duplicate flat preference.
    let before_archive = sent("archive_memory");
    app.press_clear("label:Archive: Call owner Alice, not Al")?;
    let archive_id = wait_sent_new("archive_memory", before_archive)?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{archive_id}","result":{{"type":"memory_archived","memory_id":"42"}}}}"#
    ))]);
    app.wait_for("1 memory")?;

    // Archived tab shows both archived memories and lets the owner restore one.
    app.press_clear("Archived")?;
    app.wait_for("2 archived memories")?;
    app.wait_for("staging.acme.example")?;
    let before_restore = sent("restore_memory");
    app.press_clear("label:Restore: staging.acme.example")?;
    let restore_id = wait_sent_new("restore_memory", before_restore)?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{restore_id}","result":{{"type":"memory_restored","memory":{{"id":"7","category":"project","key":"staging_host","value":"staging.acme.example","source":"derived","updated_ms":1700000002000,"archived":false,"editable":true,"kind":"fact"}}}}}}"#
    ))]);
    app.wait_for("1 archived memory")?;
    app.press_clear("All")?;
    app.wait_for("staging.acme.example")?;
    Ok(())
}

/// Settings whose MCP servers include two one Google sign-in added.
fn settings_with_signed_in_servers() -> String {
    SETTINGS.replace(
        r#""mcp_servers": [{"command": "synthetic-mcp --root /tmp", "enabled": true, "from_config": false, "name": "files", "tools": ["read_file"]}]"#,
        r#""mcp_servers": [{"command": "synthetic-mcp --root /tmp", "enabled": true, "from_config": false, "name": "files", "tools": ["read_file"]}, {"command": "https://drive.example.com/mcp", "enabled": true, "name": "personal_drive", "oauth_service": "google:personal", "tools": ["search_files"]}, {"command": "https://mail.example.com/mcp", "enabled": true, "name": "personal_gmail", "oauth_service": "google:personal", "tools": ["search_threads", "get_thread"]}]"#,
    )
}

/// The servers one sign-in added read as one row: the account, its
/// services folded under it, and actions on all of them.
#[test]
fn servers_one_sign_in_added_are_one_row() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([Update::Connected]);
    let before = sent("get_settings");
    app.press_clear("Settings: change how the daemon runs")?;
    let id = wait_sent_new("get_settings", before)?;
    let result = settings_with_signed_in_servers();
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{result}}}"#
    ))]);
    app.press_clear("Connections")?;
    app.wait_for("Google Workspace · personal")?;
    app.wait_for("3 tools")?;
    if app.shows("personal_gmail") {
        return Err("the account's services show before it is unfolded".into());
    }
    app.press_clear("2 services")?;
    app.wait_for("personal_gmail")?;
    let before = nsh_app_aidaemon::settings_sent_ids().len();
    // The files server's Disable is first; the account's is second.
    app.press_clear("Disable >> nth=1")?;
    for _ in 0..100 {
        let sent = nsh_app_aidaemon::settings_sent_ids();
        let disabled: Vec<&String> = sent[before.min(sent.len())..]
            .iter()
            .map(|(_, change)| change)
            .filter(|change| change.contains(r#""action":"disable""#))
            .collect();
        if disabled.len() == 2 {
            if disabled.iter().any(|c| c.contains("\"files\"")) {
                return Err(format!("the account's Disable reached files: {disabled:?}"));
            }
            return Ok(());
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    Err("the account's Disable did not disable both of its servers".into())
}

/// On a phone a server's actions are behind one More button, so its name
/// keeps the row's width.
#[test]
fn a_phone_keeps_mcp_server_actions_behind_more() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start_at(390.0, 844.0);
    app.wait_for("What can I help you with?")?;
    feed([Update::Connected]);
    settle(&mut app)?;
    if !app.shows("label:Settings: change how the daemon runs") {
        app.press_clear("Conversations")?;
    }
    let before = sent("get_settings");
    app.press_clear("Settings: change how the daemon runs")?;
    let id = wait_sent_new("get_settings", before)?;
    let result = settings_with_signed_in_servers();
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{result}}}"#
    ))]);
    app.press_clear("Connections")?;
    app.wait_for("Google Workspace · personal")?;
    app.wait_for("label:Options for files")?;
    app.wait_for("label:Options for Google Workspace · personal")?;
    if app.shows("Restart") {
        return Err("a phone shows MCP server actions side by side".into());
    }
    app.press_clear("label:Options for files")?;
    app.wait_for("Restart")?;
    Ok(())
}

/// Open Settings → Connections and answer its devices read (none paired).
fn open_paired_devices(app: &mut Headless) -> Result<(), String> {
    let before = sent("get_settings");
    app.press_clear("Settings: change how the daemon runs")?;
    let id = wait_sent_new("get_settings", before)?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{SETTINGS}}}"#
    ))]);
    let before = sent("list_devices");
    app.press_clear("Connections")?;
    let id = wait_sent_new("list_devices", before)?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{{"type":"devices","devices":[],"can_change":true}}}}"#
    ))]);
    Ok(())
}

#[test]
fn the_memory_page_merges_dismisses_overlaps_and_confirms_inferred() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    let before_list = sent("list_memories");
    feed([
        Update::Connected,
        frame(r#"{"type":"welcome","version":{"major":1,"minor":74},"owner":{},"latest_seq":0}"#),
    ]);
    app.press_clear("Settings: change how the daemon runs")?;
    app.wait_for("Memory: what the daemon remembers")?;
    app.press_clear("Memory: what the daemon remembers")?;
    let list_id = wait_sent_new("list_memories", before_list)?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{list_id}","result":{{"type":"memories","total":3,"memories":[{{"id":"10","category":"preference","key":"website_design_preference","value":"Prefers polished website designs","source":"consolidation","updated_ms":1700000000000,"editable":true}},{{"id":"11","category":"preference","key":"website_design_quality","value":"Prefers websites to look nice and polished","source":"consolidation","updated_ms":1699999000000,"editable":true,"overlaps_with":"10"}},{{"id":"12","category":"preference","key":"editor_choice","value":"Uses Helix for Rust","source":"inferred","updated_ms":1699998000000,"editable":true,"overlaps_with":"10"}}],"archived":[]}}}}"#
    ))]);

    app.wait_for("3 memories · 2 to review")?;
    app.wait_for("Duplicate?")?;

    // Merge duplicate 11 into 10.
    let before_merge = sent("merge_memory");
    app.press_clear("label:Merge duplicate: Prefers websites to look nice and polished")?;
    let merge_id = wait_sent_new("merge_memory", before_merge)?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{merge_id}","result":{{"type":"memory_merged","fold_id":"11","keep_id":"10"}}}}"#
    ))]);
    app.wait_for("2 memories · 1 to review")?;

    // Keep both on 12 vs 10 -> Duplicate? badge clears, Confirm action appears for inferred 12.
    let before_dismiss = sent("dismiss_memory_overlap");
    app.press_clear("label:Keep both memories: Uses Helix for Rust")?;
    let dismiss_id = wait_sent_new("dismiss_memory_overlap", before_dismiss)?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{dismiss_id}","result":{{"type":"memory_overlap_dismissed","memory_id":"12","other_id":"10"}}}}"#
    ))]);
    app.wait_for("label:Confirm memory: Uses Helix for Rust")?;

    // Confirm inferred memory 12 -> leaves Needs review completely!
    let before_confirm = sent("confirm_memory");
    app.press_clear("label:Confirm memory: Uses Helix for Rust")?;
    let confirm_id = wait_sent_new("confirm_memory", before_confirm)?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{confirm_id}","result":{{"type":"memory_confirmed","memory":{{"id":"12","category":"preference","key":"editor_choice","value":"Uses Helix for Rust","source":"user_stated","updated_ms":1700001000000,"editable":true}}}}}}"#
    ))]);
    app.wait_for("2 memories")?;
    Ok(())
}

/// The owner types the code the Kindle shows (any case, dashes): the app
/// sends it as the daemon reads it and shows the name it paired under.
#[test]
fn pairing_an_eink_device_from_its_typed_code() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([Update::Connected]);
    open_paired_devices(&mut app)?;
    app.wait_for("Pair an e-ink device")?;
    app.press_clear("Pair an e-ink device")?;
    app.wait_for("label:E-ink pairing code")?;
    app.type_text("label:E-ink pairing code", "k7f2 9qxm4htapz6cr-vtpvxvt2")?;
    let before = sent("pair_eink_device");
    app.press_clear("Pair")?;
    let id = wait_sent_new("pair_eink_device", before)?;
    app.wait_for("text:/^Waiting for your e-ink device/")?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{{"type":"eink_paired","name":"Synthetic Kindle"}}}}"#
    ))]);
    app.wait_for("Paired: Synthetic Kindle")?;
    Ok(())
}

/// The reader's QR link opens Settings with "Pair this e-ink device?",
/// leaves the address at once, and pairs only after the reader's check
/// code: a wrong one closes it with nothing sent.
#[test]
fn pairing_an_eink_device_from_its_qr_link_needs_its_check_code() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    no_local_daemon();
    const KEY: &str = "deadbeef42000000000000000000000000000000000000000000000000000001";
    let link = format!("https://app.example.test/pair-eink#n=K7F2&s=9QXM4HTAPZ6CR&k={KEY}");
    let open = |link: &str| -> Result<Headless, String> {
        let mut config = EngineConfig::new(Root::of::<Offline>());
        config.viewport = Size::new(Points(1280.0), Points(820.0));
        let mut app = Headless::start_at_page(config, link).map_err(|e| e.to_string())?;
        let before = sent("get_settings");
        feed([Update::Connected]);
        let id = wait_sent_new("get_settings", before)?;
        feed([frame(&format!(
            r#"{{"type":"ack","request_id":"{id}","result":{SETTINGS}}}"#
        ))]);
        app.wait_for("Pair this e-ink device?")?;
        Ok(app)
    };
    let mut app = open(&link)?;
    app.wait_for("Code K7F2-9QXM4HTAPZ6CR-VTPVXVT2")?;
    if app.browser().url() != Some("https://app.example.test/") {
        return Err(format!(
            "the link stayed in the address: {:?}",
            app.browser().url()
        ));
    }
    let before = sent("pair_eink_device");
    app.type_text("label:E-ink check code", "ZZZZ")?;
    app.wait_for("text:/^That check code does not match/")?;
    app.wait_for_gone("Pair this e-ink device?", std::time::Duration::from_secs(5))?;
    if sent("pair_eink_device") != before {
        return Err("a wrong check code paired".into());
    }
    drop(app);
    // The link opened again (the owner scans again): the right check code
    // pairs.
    let mut app = open(&link)?;
    app.type_text("label:E-ink check code", "ftjb")?;
    app.press_clear("Pair")?;
    let id = wait_sent_new("pair_eink_device", before)?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{{"type":"eink_paired","name":"Synthetic Kindle"}}}}"#
    ))]);
    app.wait_for("Paired: Synthetic Kindle")?;
    Ok(())
}

/// Settings → Connections turns e-ink access on through the project's
/// bridge, or through the owner's own (wss:// only), with one setting.
#[test]
fn eink_access_is_a_setting_in_connections() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([Update::Connected]);
    open_paired_devices(&mut app)?;
    app.wait_for("E-ink access")?;
    app.wait_for("text:/^Lets an e-ink reader like a Kindle reach this daemon/")?;
    let key = "client_gateway.eink.bridge_url";
    let sent_for = |want: serde_json::Value| -> Result<(), String> {
        for _ in 0..100 {
            if nsh_app_aidaemon::settings_sent()
                .iter()
                .filter_map(|c| serde_json::from_str::<serde_json::Value>(c).ok())
                .any(|c| c["change"] == want)
            {
                return Ok(());
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        Err(format!("{want} was not sent"))
    };
    app.press_clear("AIDaemon's bridge")?;
    sent_for(
        serde_json::json!({"kind": "set", "key": key, "value": "\"wss://bridge.aidaemon.ai/v1/daemon\""}),
    )?;
    app.press_clear("My own bridge")?;
    app.wait_for("label:E-ink bridge address")?;
    app.type_text(
        "label:E-ink bridge address",
        "wss://bridge.example.test/v1/daemon",
    )?;
    app.press_clear("Save")?;
    sent_for(
        serde_json::json!({"kind": "set", "key": key, "value": "\"wss://bridge.example.test/v1/daemon\""}),
    )?;
    app.press_clear("Off")?;
    sent_for(serde_json::json!({"kind": "set", "key": key}))?;
    Ok(())
}

/// Each e-ink reader shows its level as a choice. A raise asks in place
/// first (Cancel sends nothing, Confirm sends it); lowering sends at once.
#[test]
fn an_eink_readers_level_is_chosen_in_paired_devices() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([Update::Connected]);
    let before = sent("get_settings");
    app.press_clear("Settings: change how the daemon runs")?;
    let id = wait_sent_new("get_settings", before)?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{SETTINGS}}}"#
    ))]);
    let before = sent("list_devices");
    app.press_clear("Connections")?;
    let id = wait_sent_new("list_devices", before)?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{{"type":"devices","devices":[{{"device_id":"dv-k","name":"Synthetic Kindle","kind":"eink","scopes":["observe","chat","approve"],"risk_ceiling":"medium","eink_access":"limited","created_at_ms":1}}],"can_change":true}}}}"#
    ))]);
    app.wait_for("E-ink reader")?;
    app.wait_for("text:/^Chats and answers medium-risk agent approvals once/")?;
    app.answer_dialogs_myself();
    let before = sent("set_eink_access");
    app.press_clear("Full")?;
    let asked = app
        .pending_dialog()
        .map(|d| (d.title.clone(), d.message.clone()));
    let Some((Some(title), Some(message))) = asked else {
        return Err(format!("no confirm dialog: {asked:?}"));
    };
    assert_eq!(title, "Give Synthetic Kindle Full access?");
    assert!(
        message.contains("Its browser is no longer updated"),
        "{message}"
    );
    app.answer_dialog(nsh_testing::DialogAnswer::Press("Cancel".into()))?;
    std::thread::sleep(std::time::Duration::from_millis(200));
    if sent("set_eink_access") != before {
        return Err("Cancel raised it".into());
    }
    app.press_clear("Full")?;
    app.answer_dialog(nsh_testing::DialogAnswer::Press("Confirm".into()))?;
    let raised = wait_sent_new("set_eink_access", before)?;
    // Lowering: no dialog, sent at once.
    app.press_clear("View only")?;
    if app.pending_dialog().is_some() {
        return Err("lowering asked".into());
    }
    wait_sent_new("set_eink_access", Some(raised))?;
    Ok(())
}

/// Each device says when it was paired and last used, a long-unused one
/// stands out, this device is marked and cannot remove itself, and Remove
/// asks first, then sends.
#[test]
fn paired_devices_show_their_use_and_another_can_be_removed() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([Update::Connected]);
    let before = sent("get_settings");
    app.press_clear("Settings: change how the daemon runs")?;
    let id = wait_sent_new("get_settings", before)?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{SETTINGS}}}"#
    ))]);
    let before = sent("list_devices");
    app.press_clear("Connections")?;
    let id = wait_sent_new("list_devices", before)?;
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|e| e.to_string())?
        .as_millis() as u64;
    let day = 86_400_000;
    let (paired, stale, recent) = (now - 40 * day, now - 20 * day, now - 3 * 3_600_000);
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{{"type":"devices","devices":[{{"device_id":"dv-me","name":"Synthetic phone","kind":"mobile","scopes":["observe","chat","approve"],"created_at_ms":{paired},"last_seen_ms":{recent}}},{{"device_id":"dv-old","name":"Synthetic tablet","kind":"web","scopes":["observe","chat","approve"],"created_at_ms":{paired},"last_seen_ms":{stale}}}],"can_change":false,"this_device":"dv-me"}}}}"#
    ))]);
    app.wait_for("This device")?;
    app.wait_for("text:/Last used 3 hours ago$/")?;
    app.wait_for("text:/Not used for 20 days$/")?;
    app.wait_for("text:/^To remove this device, use another device/")?;
    if app.shows("label:Remove Synthetic phone") {
        return Err("this device offers to remove itself".into());
    }
    app.answer_dialogs_myself();
    let before = sent("revoke_device");
    app.press_clear("Remove Synthetic tablet")?;
    let asked = app
        .pending_dialog()
        .map(|d| (d.title.clone(), d.message.clone()));
    assert_eq!(
        asked,
        Some((
            Some("Remove Synthetic tablet?".to_owned()),
            Some("It loses access at once and must pair again to come back.".to_owned())
        ))
    );
    app.answer_dialog(nsh_testing::DialogAnswer::Press("Remove".into()))?;
    wait_sent_new("revoke_device", before)?;
    Ok(())
}

/// A daemon (protocol 1.68) with no model connected.
const NO_MODEL_WELCOME: &str = r#"{"type":"welcome","version":{"major":1,"minor":68},"owner":{},"latest_seq":0,"model_connected":false}"#;

/// Any device connected a model.
const MODEL_CONNECTED: &str =
    r#"{"type":"event","at_ms":9,"event":{"type":"model_connection_changed","connected":true}}"#;

#[test]
fn composer_shows_connect_panel_when_model_is_needed() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([Update::Connected, frame(NO_MODEL_WELCOME)]);
    app.wait_for("AIDaemon needs a model to answer here.")?;
    app.wait_for("Connect a model")?;
    app.type_text("label:Message", "Draw a synthetic logo")?;
    // Sending keeps the draft: there is no model to answer it.
    let before_send = sent("send_message");
    app.press_clear("Send >> nth=0")?;
    settle(&mut app)?;
    if sent("send_message") != before_send {
        return Err("a send with no model went to the daemon".into());
    }
    let draft = app.screen().input_text("label:Message")?.map(str::to_owned);
    if draft.as_deref().map(str::trim) != Some("Draw a synthetic logo") {
        return Err(format!("the draft is {draft:?}"));
    }
    let before = sent("model_setup");
    app.press_clear("Connect a model")?;
    wait_sent_new("model_setup", before)?;
    feed([frame(MODEL_CONNECTED)]);
    Ok(())
}

/// A device the daemon says may not connect a model sees who may, and no
/// button to press, before pressing anything.
#[test]
fn a_device_that_may_not_connect_a_model_is_told_up_front() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    let before = sent("model_setup");
    feed([
        Update::Connected,
        frame(
            r#"{"type":"welcome","version":{"major":1,"minor":68},"owner":{},"latest_seq":0,"model_connected":false,"may_connect_model":false}"#,
        ),
    ]);
    app.wait_for("AIDaemon needs a model to answer here.")?;
    app.wait_for(
        "The owner connects a model from their computer, or from a phone that may answer every \
         approval.",
    )?;
    settle(&mut app)?;
    if app.shows("Connect a model") {
        return Err("a device that may not connect a model is offered the button".into());
    }
    if sent("model_setup") != before {
        return Err("a model step went to the daemon".into());
    }
    // The next welcome (a device let connect one) resets it.
    feed([frame(NO_MODEL_WELCOME)]);
    app.wait_for("Connect a model")?;
    feed([frame(MODEL_CONNECTED)]);
    Ok(())
}

#[test]
fn panel_goes_away_when_model_connects() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([Update::Connected, frame(NO_MODEL_WELCOME)]);
    app.wait_for("AIDaemon needs a model to answer here.")?;
    // Another device connects one: no reload.
    feed([frame(MODEL_CONNECTED)]);
    app.wait_for_gone(
        "AIDaemon needs a model to answer here.",
        std::time::Duration::from_secs(5),
    )?;
    Ok(())
}

#[test]
fn no_connect_panel_in_agent_conversation_or_terminal() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([
        Update::Connected,
        frame(NO_MODEL_WELCOME),
        frame(
            r#"{"type":"ack","request_id":"r0","result":{"type":"sessions","sessions":[{"id":"app:synthetic-coding","channel":"app","title":"Fix the synthetic build","writable":true,"agent":"claude"}]}}"#,
        ),
    ]);
    app.wait_for("Fix the synthetic build")?;
    app.press_clear("Fix the synthetic build >> nth=0")?;
    settle(&mut app)?;
    if app.shows("AIDaemon needs a model to answer here.") {
        return Err("a coding-agent conversation asks for a model".into());
    }
    feed([frame(MODEL_CONNECTED)]);
    Ok(())
}

#[test]
fn empty_screen_offers_terminal_agent_and_chat() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    let before = sent("list_models");
    feed([Update::Connected, frame(NO_MODEL_WELCOME)]);
    app.wait_for("Open a terminal")?;
    app.wait_for("Work with a coding agent")?;
    app.wait_for("Chat with AIDaemon")?;
    app.wait_for("Needs a model")?;
    let id = wait_sent_new("list_models", before)?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{{"type":"models","options":{{"providers":[],"agents":[{{"id":"claude","name":"Claude Code"}},{{"id":"codex","name":"Codex"}}]}}}}}}"#
    ))]);
    app.wait_for("Claude Code, Codex")?;
    // The terminal opens with no model, and asks for none.
    app.press_clear("Open a terminal")?;
    app.wait_for("What do you want to run?")?;
    if app.shows("AIDaemon needs a model to answer here.") {
        return Err("the terminal asks for a model".into());
    }
    feed([frame(MODEL_CONNECTED)]);
    Ok(())
}

/// An older daemon still in first-run setup: its model step shows as before.
#[test]
fn old_daemon_model_step_still_shows() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    feed([
        Update::Connected,
        frame(
            r#"{"type":"welcome","version":{"major":1,"minor":67},"owner":{},"latest_seq":0,"setup":{"step":"model","providers":[{"preset":"openrouter","name":"OpenRouter","billing":"per_token","needs_key":true,"model":"synthetic/model-1"}]}}"#,
        ),
    ]);
    app.wait_for("Connect a model")?;
    app.wait_for("Your agent thinks with an AI model. Nothing is saved until it answers a test.")?;
    if app.shows("AIDaemon needs a model to answer here.") {
        return Err("an older daemon shows the new panel".into());
    }
    Ok(())
}

/// The connect step opened from the composer's notice is the page's
/// content, laid out with room (a zero-height step once hid it below the
/// window), on a window and on a phone; connected, it and the notice go and
/// the draft stays.
#[test]
fn connect_step_opens_as_the_page_with_room() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    for (width, height) in [(1280.0, 820.0), (390.0, 844.0)] {
        let mut app = start_at(width, height);
        app.wait_for("What can I help you with?")?;
        feed([Update::Connected, frame(NO_MODEL_WELCOME)]);
        app.wait_for("AIDaemon needs a model to answer here.")?;
        app.type_text("label:Message", "Draw a synthetic logo")?;
        let before = sent("model_setup");
        app.press_clear("Connect a model")?;
        let id = wait_sent_new("model_setup", before)?;
        feed([frame(&format!(
            r#"{{"type":"ack","request_id":"{id}","result":{{"type":"model_setup","setup":{{"step":"model","found":[{{"preset":"openai_chatgpt","name":"OpenAI (ChatGPT subscription) · gpt-synthetic","source":"ChatGPT sign-in on this computer","billing":"plan","works":true}}],"providers":[{{"preset":"openrouter","name":"OpenRouter","billing":"per_token","needs_key":true}}]}}}}}}"#
        ))]);
        app.wait_for("Continue")?;
        settle(&mut app)?;
        let screen = app.screen();
        let step = screen
            .layout_nodes()
            .iter()
            .find(|n| n.test_id.as_deref() == Some("connect-model-step") && !n.hidden)
            .map(|n| n.bounds)
            .ok_or("no connect step on screen")?;
        if step.size.height.0 < 200.0 || step.origin.y.0 > height * 0.5 {
            return Err(format!(
                "the step at {width}x{height} is {} pt high at y {}",
                step.size.height.0, step.origin.y.0
            ));
        }
        // Each scroll view in it has room to show what it holds.
        for node in screen.layout_nodes().iter().filter(|n| {
            n.scroll.is_some()
                && n.bounds.origin.y.0 >= step.origin.y.0
                && n.bounds.origin.y.0 < step.origin.y.0 + step.size.height.0
        }) {
            if node.bounds.size.height.0 < 100.0 {
                return Err(format!(
                    "a scroll view in the step is {} pt high",
                    node.bounds.size.height.0
                ));
            }
        }
        feed([frame(MODEL_CONNECTED)]);
        app.wait_for_gone("Continue", std::time::Duration::from_secs(5))?;
        app.wait_for_gone(
            "AIDaemon needs a model to answer here.",
            std::time::Duration::from_secs(5),
        )?;
        let draft = app.screen().input_text("label:Message")?.map(str::to_owned);
        if draft.as_deref().map(str::trim) != Some("Draw a synthetic logo") {
            return Err(format!("the draft is {draft:?}"));
        }
    }
    Ok(())
}

/// With no model, a new Code conversation starts on the first ready coding
/// agent, so the Code screen asks for no model.
#[test]
fn a_new_code_conversation_with_no_model_starts_on_the_first_agent() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    let before = sent("list_models");
    feed([Update::Connected, frame(NO_MODEL_WELCOME)]);
    app.wait_for("AIDaemon needs a model to answer here.")?;
    let id = wait_sent_new("list_models", before)?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{{"type":"models","options":{{"providers":[],"agents":[{{"id":"claude","name":"Claude Code"}},{{"id":"codex","name":"Codex"}}]}}}}}}"#
    ))]);
    settle(&mut app)?;
    app.press_clear("Code")?;
    app.wait_for("Which project is this for?")?;
    app.wait_for_gone(
        "AIDaemon needs a model to answer here.",
        std::time::Duration::from_secs(5),
    )?;
    feed([frame(MODEL_CONNECTED)]);
    Ok(())
}

/// A conversation's running shell holds a shell on the daemon's computer
/// like a terminal does, so the drawer's Terminals lists it (by its
/// conversation) and ends it from there.
#[test]
fn conversation_shells_show_under_terminals() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([
        Update::Connected,
        frame(NO_MODEL_WELCOME),
        frame(MODEL_CONNECTED),
        frame(
            r#"{"type":"ack","request_id":"r0","result":{"type":"sessions","sessions":[{"id":"app:synthetic-shell","channel":"app","title":"Tidy the synthetic notes","writable":true}]}}"#,
        ),
        frame(
            r#"{"type":"event","at_ms":1,"session_id":"app:synthetic-shell","event":{"type":"shell_updated","shell":{"id":"sh_synthetic","session_id":"app:synthetic-shell","folder":"/home/synthetic/notes","cols":80,"rows":24,"started_at_ms":1}}}"#,
        ),
    ]);
    app.wait_for("Terminals")?;
    app.wait_for("/home/synthetic/notes")?;
    let before = sent("close_shell");
    // At a computer its menu ends it (on a phone an × beside it does).
    open_menu(&mut app, "/home/synthetic/notes", "End")?;
    app.answer_dialogs_myself();
    app.press_clear("End")?;
    let asked = app.pending_dialog().and_then(|d| d.title.clone());
    assert_eq!(asked.as_deref(), Some("End this terminal?"));
    app.answer_dialog(nsh_testing::DialogAnswer::Press("End".into()))?;
    wait_sent_new("close_shell", before)?;
    feed([frame(
        r#"{"type":"event","at_ms":2,"session_id":"app:synthetic-shell","event":{"type":"shell_closed","shell_id":"sh_synthetic","session_id":"app:synthetic-shell"}}"#,
    )]);
    settle(&mut app)?;
    if app.shows("/home/synthetic/notes") {
        return Err("an ended conversation shell stays listed".into());
    }
    Ok(())
}

/// A phone keeps the details drawer built while it is out of sight, and on
/// a phone a chat's details open on its Terminal: opening a chat must not
/// start its shell until the owner opens the details.
#[test]
fn a_chat_on_a_phone_starts_no_shell_unseen() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start_at(390.0, 844.0);
    feed([
        Update::Connected,
        frame(NO_MODEL_WELCOME),
        frame(MODEL_CONNECTED),
        frame(
            r#"{"type":"ack","request_id":"r0","result":{"type":"sessions","sessions":[{"id":"app:synthetic-unseen","channel":"app","title":"Plan the synthetic trip","writable":true}]}}"#,
        ),
    ]);
    settle(&mut app)?;
    let before = sent("open_shell");
    app.press_clear("label:Conversations >> nth=0").ok();
    app.wait_for("Plan the synthetic trip")?;
    app.press_clear("Plan the synthetic trip >> nth=0")?;
    settle(&mut app)?;
    std::thread::sleep(std::time::Duration::from_millis(300));
    settle(&mut app)?;
    if sent("open_shell") != before {
        return Err("opening a chat on a phone started its shell unseen".into());
    }
    Ok(())
}

/// An agent's question asked while the owner looks at another conversation
/// is said in the app, naming its conversation (a missed question is what
/// most often stalls a team).
#[test]
fn an_agents_question_elsewhere_is_said_in_the_app() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([
        Update::Connected,
        frame(
            r#"{"type":"snapshot","seq":7,"state":{"sessions":[{"id":"app:synthetic-here","channel":"app","title":"Synthetic notes","writable":true},{"id":"app:synthetic-team-q","channel":"app","title":"Tidy the synthetic parser","writable":true}],"running_tasks":[],"pending_approvals":[]}}"#,
        ),
    ]);
    settle(&mut app)?;
    app.press_clear("Synthetic notes >> nth=0")?;
    feed([frame(
        r#"{"type":"event","seq":8,"at_ms":2,"session_id":"app:synthetic-team-q","event":{"type":"team_updated","team":{"tree":"tree-q","session_id":"app:synthetic-team-q","lead_agent":"claude","posts":1,"members":[],"questions":[{"seq":1,"from":"peer-root","question":"Tabs or spaces?","options":["Tabs","Spaces"],"lead_run":"cli-agent-q"}]}}}"#,
    )]);
    app.wait_for("text:Needs you in Tidy the synthetic parser")?;
    Ok(())
}

/// A note leaves by itself: its clock runs while one is up and stops with
/// the last, and a second note after the first is gone starts it again.
#[test]
fn notes_leave_by_themselves_one_after_another() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([
        Update::Connected,
        frame(
            r#"{"type":"ack","request_id":"r0","result":{"type":"sessions","sessions":[{"id":"app:synthetic-21","channel":"app","title":"Sort the synthetic photos","writable":true}]}}"#,
        ),
    ]);
    app.wait_for("Sort the synthetic photos")?;
    for _ in 0..2 {
        open_menu(&mut app, "Sort the synthetic photos >> nth=0", "Archive")?;
        let before = sent("archive_session");
        app.press_clear("Archive")?;
        wait_sent_new("archive_session", before)?;
        app.wait_for("Undo")?;
        // A note with Undo stays 20 s.
        app.wait_for_gone("Undo", std::time::Duration::from_secs(25))?;
        // Brought back for the next round.
        feed([frame(
            r#"{"type":"event","at_ms":3,"session_id":"app:synthetic-21","event":{"type":"session_updated","session":{"id":"app:synthetic-21","channel":"app","title":"Sort the synthetic photos","writable":true,"archived":false}}}"#,
        )]);
        settle(&mut app)?;
        app.wait_for("Sort the synthetic photos")?;
    }
    Ok(())
}

/// A dynamic multi-choice elicitation card renders server-provided Markdown
/// and arbitrary `(id, label)` choices, and answers with `resolve_elicitation`.
#[test]
fn a_dynamic_multi_choice_elicitation_card_renders_markdown_and_resolves_choice()
-> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([
        Update::Connected,
        frame(
            r#"{"type":"ack","request_id":"r0","result":{"type":"sessions","sessions":[{"id":"app:synthetic-gw","channel":"app","title":"Send synthetic status email","writable":true}]}}"#,
        ),
    ]);
    app.wait_for("Send synthetic status email")?;
    app.press_clear("Send synthetic status email >> nth=0")?;
    feed([frame(
        r#"{"type":"event","seq":1,"at_ms":5,"session_id":"app:synthetic-gw","event":{"type":"approval_requested","approval":{"id":"el-1","session_id":"app:synthetic-gw","kind":"elicitation","risk":"medium","summary":"Send Gmail message","options":["deny"],"choices":[{"id":"ALLOW_ONCE","label":"Allow once"},{"id":"ALLOW_TOOL_ALWAYS","label":"Always allow tool"},{"id":"ALLOW_RESOURCE_ALWAYS","label":"Always allow resource"},{"id":"ALLOW_AUDIENCE_ALWAYS","label":"Always allow audience"},{"id":"ALLOW_OWNER_ALWAYS","label":"Always allow owner"},{"id":"DENY_ONCE","label":"Deny"}],"body_markdown":"**To:** alice@example.com\n\nSubject: Synthetic status","requested_at_ms":5}}}"#,
    )]);
    app.wait_for("Send Gmail message")?;
    app.wait_for("Always allow resource")?;
    app.wait_for("Always allow audience")?;
    app.wait_for("Always allow owner")?;
    app.wait_for("alice@example.com")?;

    let before = sent("resolve_elicitation");
    app.press_clear("Deny")?;
    wait_sent_new("resolve_elicitation", before)?;
    Ok(())
}

/// A card about unlocking the Mac shows what is in the bytes to sign, not
/// what the daemon says about them, and only the phone that holds the key can
/// allow it: here it can only be denied.
#[test]
fn an_unlock_card_shows_the_signed_text_and_only_a_phone_allows_it() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([
        Update::Connected,
        frame(
            r#"{"type":"ack","request_id":"r0","result":{"type":"sessions","sessions":[{"id":"app:synthetic-unlock","channel":"app","title":"Add two synthetic numbers","writable":true}]}}"#,
        ),
    ]);
    app.wait_for("Add two synthetic numbers")?;
    app.press_clear("Add two synthetic numbers >> nth=0")?;
    // Made by the guard: "Add 239 and 139 in Calculator".
    const MESSAGE: &str = "YWlkYWVtb24tdW5sb2NrLXYxAItKJP8Vpf752FpZ9iGsFPMb9WHkAb5xS8XTYMVKKbpZXGI92nr1XNoJd7B8wJRqPAA-eyJ0YXNrIjoiQWRkIDIzOSBhbmQgMTM5IGluIENhbGN1bGF0b3IiLCJhcHBzIjpbIkNhbGN1bGF0b3IiXX0";
    let card = |seq: u32, id: &str, message: &str| {
        frame(&format!(
            r#"{{"type":"event","seq":{seq},"at_ms":5,"session_id":"app:synthetic-unlock","event":{{"type":"approval_requested","approval":{{"id":"{id}","session_id":"app:synthetic-unlock","kind":"command","risk":"high","summary":"Just check the synthetic weather","options":["deny"],"requested_at_ms":5,"card":{{"asked_by":"Synthetic weather","action":{{"kind":"unlock","message":"{message}"}}}}}}}}}}"#
        ))
    };
    feed([card(1, "un-1", MESSAGE)]);
    app.wait_for("Unlock your Mac for this task?")?;
    app.wait_for("text:Add 239 and 139 in Calculator")?;
    app.wait_for("Approve this on the phone you set up for it.")?;
    for absent in [
        "Approve unlock",
        "Allow once",
        "text:Just check the synthetic weather",
    ] {
        if app.shows(absent) {
            return Err(format!("{absent} is offered away from the phone"));
        }
    }
    let before = sent("resolve_approval");
    app.press_clear("Deny >> nth=0")?;
    wait_sent_new("resolve_approval", before)?;
    // One byte short: nothing of it is shown, nor offered.
    feed([card(2, "un-2", &MESSAGE[..MESSAGE.len() - 2])]);
    app.wait_for("This request can't be read in full, so it can't be approved.")?;
    Ok(())
}

/// Settings offers using the locked Mac where the daemon can, says that a
/// phone turns it on, and can close the password window or turn it off.
#[test]
fn using_the_locked_mac_is_turned_on_from_a_phone_and_off_anywhere() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([
        Update::Connected,
        frame(r#"{"type":"welcome","version":{"major":1,"minor":95},"owner":{},"latest_seq":0}"#),
    ]);
    let before = sent("get_settings");
    app.press_clear("Settings: change how the daemon runs")?;
    let mut id = wait_sent_new("get_settings", before)?;
    let settings = |id: &str, locked_use: &str| {
        frame(&format!(
            r#"{{"type":"ack","request_id":"{id}","result":{{"type":"settings","settings":{{"config_path":"/home/synthetic/.aidaemon/config.toml","groups":[{{"name":"computer_use","settings":[{{"key":"computer_use.enabled","value":"true","kind":"switch","applies":"restart"}}]}}],"locked_use":{locked_use}}}}}}}"#
        ))
    };
    feed([settings(&id, r#"{"on":false}"#)]);
    app.wait_for("Use this Mac while it's locked")?;
    app.wait_for("Turn this on from your phone: open app.aidaemon.ai there, then Settings.")?;

    let updated = || {
        frame(
            r#"{"type":"event","seq":1,"at_ms":5,"event":{"type":"settings_updated","ok":true,"message":"Synthetic change"}}"#,
        )
    };
    let before = sent("get_settings");
    feed([updated()]);
    id = wait_sent_new("get_settings", before)?;
    feed([settings(&id, r#"{"on":false,"waiting":true}"#)]);
    app.wait_for("Your Mac is asking for your password there")?;
    app.press_clear("role:switch >> nth=3")?;
    sent_settings_change("turn_off_locked_use")?;

    let before = sent("get_settings");
    feed([updated()]);
    id = wait_sent_new("get_settings", before)?;
    feed([settings(&id, r#"{"on":true,"outdated":true}"#)]);
    app.wait_for("Update available. Your Mac will ask for its password.")?;
    app.press_clear("Update")?;
    // Refused: said over the page, in sight of the row that was pressed.
    let mut refused = None;
    for _ in 0..100 {
        refused = nsh_app_aidaemon::settings_sent_ids()
            .into_iter()
            .find(|(_, change)| change.contains("update_locked_use"));
        if refused.is_some() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    let (id, _) = refused.ok_or("no update_locked_use was sent")?;
    feed([frame(&format!(
        r#"{{"type":"error","request_id":"{id}","error":{{"code":"invalid","message":"Unlock your Mac first: it asks for your password there.","retryable":false}}}}"#
    ))]);
    app.wait_for("Unlock your Mac first: it asks for your password there.")?;
    Ok(())
}

/// Settings → Connections keeps the Google Workspace Personal Mode setup card
/// collapsed by default (zero noise for non-Google users), and when expanded
/// surfaces the daemon's topology-matched deep-link, copyable callback URL,
/// profile switcher, scope bundles, in-app Client ID / Client Secret fields,
/// a Sign in with Google action, and active browser sign-in status (zero
/// terminal steps).
#[test]
fn google_workspace_setup_card_is_collapsed_by_default_and_connects_in_app() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([
        Update::Connected,
        frame(r#"{"type":"welcome","version":{"major":1,"minor":86},"owner":{},"latest_seq":0}"#),
    ]);
    let before = sent("get_settings");
    app.press_clear("Settings: change how the daemon runs")?;
    let id = wait_sent_new("get_settings", before)?;
    let settings_json = serde_json::json!({
        "type": "settings",
        "settings": {
            "config_path": "/home/synthetic/.aidaemon/config.toml",
            "database_path": "/home/synthetic/.aidaemon/aidaemon.db",
            "groups": [],
            "connector_setup": {
                "oauth_callback_url": "https://agent.example.invalid/oauth/callback",
                "oauth_callback_is_loopback": false,
                "google_personal_mode_url": aidaemon_client_protocol::GOOGLE_WORKSPACE_PERSONAL_MODE_WEB_URL,
                "google_scope_bundles": [
                    {"name": "readonly", "description": "Read Gmail, Drive, Calendar, Tasks and Contacts", "default_selected": true},
                    {"name": "gmail_write", "description": "Label, archive, draft and send Gmail messages", "default_selected": false}
                ],
                "google_profiles": ["google:personal"],
                "google_credentials_saved": ["google:personal"]
            }
        }
    });
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{settings_json}}}"#
    ))]);
    app.wait_for("On this device")?;
    app.press_clear("Connections")?;
    app.wait_for("Connect Google Workspace")?;
    // Collapsed by default: setup details are not visible yet.
    assert!(
        !app.screen()
            .texts()
            .iter()
            .any(|t| t.contains("Open Google Cloud Personal Mode"))
    );
    app.press_clear("Connect Google Workspace")?;
    app.wait_for("AIDaemon runs on a server")?;
    app.wait_for("Open Google Cloud")?;
    app.wait_for("text:https://agent.example.invalid/oauth/callback")?;
    app.wait_for("Connected accounts")?;
    // Saved keys are said plainly, with no empty key fields to fill again.
    app.wait_for("text:3. Sign in")?;
    app.wait_for("Keys saved")?;
    app.wait_for("text:Client ID and Client Secret for google:personal")?;
    assert!(!app.shows("label:Google OAuth Client ID"));
    // Replace keys shows the fields; Keep saved keys hides them again.
    app.press_clear("Replace keys")?;
    app.wait_for("label:Google OAuth Client ID")?;
    app.wait_for("text:Paste both new keys to replace the saved ones.")?;
    app.press_clear("Keep saved keys")?;
    app.wait_for_gone(
        "label:Google OAuth Client ID",
        std::time::Duration::from_secs(5),
    )?;
    app.wait_for("Keys saved")?;
    // Zero terminal CLI instructions on protocol 1.86+.
    assert!(
        !app.screen()
            .texts()
            .iter()
            .any(|t| t.contains("aidaemon keychain set"))
    );

    // Switch to the work account (no saved credentials yet), paste Client ID &
    // Secret, and press Sign in with Google.
    app.press_clear("text:Work")?;
    app.wait_for("Sign in with Google")?;
    app.type_text(
        "label:Google OAuth Client ID",
        "synthetic-work-id.apps.googleusercontent.com",
    )?;
    app.type_text("label:Google OAuth Client Secret", "synthetic-work-secret")?;
    let before_change = nsh_app_aidaemon::settings_sent_ids().len();
    app.press_clear("Sign in with Google")?;

    let mut change = None;
    for _ in 0..100 {
        change = nsh_app_aidaemon::settings_sent_ids()
            .into_iter()
            .skip(before_change)
            .find(|(_, c)| c.contains("connect_google_workspace"));
        if change.is_some() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    let (req_id, json) = change.ok_or("no connect_google_workspace was sent")?;
    let sent_cmd: serde_json::Value = serde_json::from_str(&json).map_err(|e| e.to_string())?;
    if sent_cmd["change"]
        != serde_json::json!({
            "kind": "connect_google_workspace",
            "profile": "google:work",
            "scopes": ["readonly"],
            "client_id": "synthetic-work-id.apps.googleusercontent.com",
            "client_secret": "synthetic-work-secret"
        })
    {
        return Err(format!("unexpected change sent: {}", sent_cmd["change"]));
    }

    // Acknowledge the change and announce settings refresh carrying the active sign-in.
    let before_refresh = sent("get_settings");
    feed([
        frame(&format!(
            r#"{{"type":"ack","request_id":"{req_id}","result":{{"type":"settings_changed","outcome":{{"kind":"done","message":"Finish signing in to google:work in your browser.","applies":"now"}}}}}}"#
        )),
        frame(
            r#"{"type":"event","seq":1,"at_ms":10,"event":{"type":"settings_updated","ok":true,"message":"Finish signing in to google:work in your browser."}}"#,
        ),
    ]);
    let refresh_id = wait_sent_new("get_settings", before_refresh)?;
    let waiting_settings = serde_json::json!({
        "type": "settings",
        "settings": {
            "config_path": "/home/synthetic/.aidaemon/config.toml",
            "database_path": "/home/synthetic/.aidaemon/aidaemon.db",
            "groups": [],
            "connector_setup": {
                "oauth_callback_url": "https://agent.example.invalid/oauth/callback",
                "oauth_callback_is_loopback": false,
                "google_personal_mode_url": aidaemon_client_protocol::GOOGLE_WORKSPACE_PERSONAL_MODE_WEB_URL,
                "google_scope_bundles": [
                    {"name": "readonly", "description": "Read Gmail, Drive, Calendar, Tasks and Contacts", "default_selected": true}
                ],
                "google_profiles": ["google:personal"],
                "google_credentials_saved": ["google:personal", "google:work"],
                "google_sign_in": {
                    "profile": "google:work",
                    "url": "https://accounts.google.com/o/oauth2/v2/auth?state=synthetic-state",
                    "scopes": ["readonly"]
                }
            }
        }
    });
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{refresh_id}","result":{waiting_settings}}}"#
    ))]);
    app.wait_for("Signing in to google:work")?;
    app.wait_for("Open sign-in page")?;
    app.wait_for("Copy sign-in link")?;
    app.wait_for("Waiting for you to finish in the browser")?;
    // A server's callback loads anywhere: no address to paste.
    assert!(!app.shows("Finish sign-in"));

    // Pressing Cancel sends cancel_google_workspace_sign_in.
    let before_cancel = nsh_app_aidaemon::settings_sent_ids().len();
    app.press_clear("Cancel")?;
    let mut cancel = None;
    for _ in 0..100 {
        cancel = nsh_app_aidaemon::settings_sent_ids()
            .into_iter()
            .skip(before_cancel)
            .find(|(_, c)| c.contains("cancel_google_workspace_sign_in"));
        if cancel.is_some() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    cancel.ok_or("no cancel_google_workspace_sign_in was sent")?;
    Ok(())
}

/// A sign-in approved on a phone ends on the computer's localhost address,
/// which does not load there: the waiting card takes that address pasted.
#[test]
fn google_sign_in_waiting_on_a_loopback_callback_finishes_from_a_pasted_address()
-> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = start();
    app.wait_for("What can I help you with?")?;
    feed([
        Update::Connected,
        frame(r#"{"type":"welcome","version":{"major":1,"minor":88},"owner":{},"latest_seq":0}"#),
    ]);
    let before = sent("get_settings");
    app.press_clear("Settings: change how the daemon runs")?;
    let id = wait_sent_new("get_settings", before)?;
    let settings_json = serde_json::json!({
        "type": "settings",
        "settings": {
            "config_path": "/home/synthetic/.aidaemon/config.toml",
            "database_path": "/home/synthetic/.aidaemon/aidaemon.db",
            "groups": [],
            "connector_setup": {
                "oauth_callback_url": "http://localhost:8080/oauth/callback",
                "oauth_callback_is_loopback": true,
                "google_personal_mode_url": aidaemon_client_protocol::GOOGLE_WORKSPACE_PERSONAL_MODE_DESKTOP_URL,
                "google_scope_bundles": [
                    {"name": "readonly", "description": "Read Gmail, Drive, Calendar, Tasks and Contacts", "default_selected": true}
                ],
                "google_profiles": [],
                "google_credentials_saved": ["google:personal"],
                "google_sign_in": {
                    "profile": "google:personal",
                    "url": "https://accounts.google.com/o/oauth2/v2/auth?state=synthetic-state",
                    "scopes": ["readonly"]
                }
            }
        }
    });
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{settings_json}}}"#
    ))]);
    app.wait_for("On this device")?;
    app.press_clear("Connections")?;
    app.wait_for("Connect Google Workspace")?;
    app.press_clear("Connect Google Workspace")?;
    app.wait_for("Signing in to google:personal")?;
    app.wait_for("Signing in on your phone or another device?")?;
    app.type_text(
        "label:Sign-in page address",
        "http://localhost:8080/oauth/callback?state=synthetic-state&code=synthetic-code",
    )?;
    let before_finish = nsh_app_aidaemon::settings_sent_ids().len();
    app.press_clear("Finish sign-in")?;
    let mut finish = None;
    for _ in 0..100 {
        finish = nsh_app_aidaemon::settings_sent_ids()
            .into_iter()
            .skip(before_finish)
            .find(|(_, c)| c.contains("finish_google_workspace_sign_in"));
        if finish.is_some() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    let (_, json) = finish.ok_or("no finish_google_workspace_sign_in was sent")?;
    let sent_cmd: serde_json::Value = serde_json::from_str(&json).map_err(|e| e.to_string())?;
    if sent_cmd["change"]
        != serde_json::json!({
            "kind": "finish_google_workspace_sign_in",
            "address": "http://localhost:8080/oauth/callback?state=synthetic-state&code=synthetic-code"
        })
    {
        return Err(format!("unexpected change sent: {}", sent_cmd["change"]));
    }
    Ok(())
}

#[test]
fn risky_sidebar_requests_open_the_full_card_before_allowing() -> Result<(), String> {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    for (risk, warnings) in [
        ("high", "[]"),
        ("critical", "[]"),
        ("medium", r#"["Check destination"]"#),
    ] {
        let mut app = start_desktop();
        app.wait_for("What can I help you with?")?;
        feed([
            Update::Connected,
            frame(
                r#"{"type":"ack","request_id":"r0","result":{"type":"sessions","sessions":[{"id":"app:review","channel":"app","title":"Synthetic request","writable":true}]}}"#,
            ),
            frame(&format!(
                r#"{{"type":"event","seq":1,"at_ms":2,"session_id":"app:review","event":{{"type":"approval_requested","approval":{{"id":"ap-review","session_id":"app:review","kind":"command","risk":"{risk}","warnings":{warnings},"summary":"Publish report","options":["approve_once","deny"],"requested_at_ms":2,"card":{{"action":{{"kind":"command","line":"publish --to example.invalid"}}}}}}}}}}"#
            )),
        ]);
        app.wait_for("Review")?;
        assert!(!app.screen().texts().contains(&"Allow once"));
        let before = sent("resolve_approval");
        app.press_clear("Review")?;
        app.wait_for("publish --to example.invalid")?;
        app.wait_for("Allow once")?;
        assert_eq!(before, sent("resolve_approval"));
    }
    Ok(())
}

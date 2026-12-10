//! AIDaemon's VR room, the part in Rust: the shared client (its link, its
//! reducer) and the room's model (`aidaemon_client_core::room`), handed to
//! the page (`web/`), which draws them with three.js and WebXR and talks
//! with the voice model.
//!
//! The page sees the room only as JSON: a scene whenever it changes, the
//! happenings since the last one, and the link's state. It acts only
//! through [`act`], with the room's own intents; the voice reaches the
//! daemon through the same calls, decided by the page from what the owner
//! did, never by the voice alone.

mod link;

use std::cell::RefCell;
use std::collections::HashMap;
use std::time::Duration;

use aidaemon_client_core::machine::Update;
use aidaemon_client_core::room::panel::{self, PanelIntent, Tab};
use aidaemon_client_core::room::{self, Acted, Intent, Layout, Scene, Watch};
use aidaemon_client_core::{Client, Connection, Context};
use aidaemon_client_protocol::{Capability, Command, CommandResult, ServerFrame};
use futures::channel::oneshot;
use serde_json::json;
use wasm_bindgen::prelude::*;

struct Inner {
    client: Client,
    layout: Layout,
    watch: Watch,
    scene: Scene,
    focused: Option<String>,
    /// The control panel's page while it is open.
    panel: Option<Tab>,
    send: Option<Box<dyn Fn(String, Command)>>,
    voice_offered: bool,
    voice_waiting: HashMap<String, oneshot::Sender<Result<String, String>>>,
    on_scene: js_sys::Function,
    on_happenings: js_sys::Function,
    on_status: js_sys::Function,
}

thread_local! {
    static ROOM: RefCell<Option<Inner>> = const { RefCell::new(None) };
}

/// What to tell the page once the room is no longer borrowed (its
/// callbacks may call back in).
#[derive(Default)]
struct Tell {
    calls: Vec<(js_sys::Function, String)>,
}

impl Tell {
    fn run(self) {
        for (f, text) in self.calls {
            let _ = f.call1(&JsValue::NULL, &JsValue::from_str(&text));
        }
    }
}

fn with<R>(f: impl FnOnce(&mut Inner, &mut Tell) -> R) -> Option<R> {
    let mut tell = Tell::default();
    let out = ROOM.with(|room| room.borrow_mut().as_mut().map(|inner| f(inner, &mut tell)));
    tell.run();
    out
}

fn status_json(connection: &Connection) -> String {
    let value = match connection {
        Connection::Connecting => json!({"state": "connecting"}),
        Connection::Online => json!({"state": "online"}),
        Connection::NeedsPairing => json!({"state": "needs_pairing"}),
        Connection::NoDaemon => json!({"state": "offline", "reason": "No daemon"}),
        Connection::Offline { reason, .. } => json!({"state": "offline", "reason": reason}),
    };
    value.to_string()
}

impl Inner {
    fn flush(&mut self) {
        let outgoing = self.client.take_outgoing();
        if let Some(send) = &self.send {
            for (id, command) in outgoing {
                send(id, command);
            }
        } else {
            // Not linked yet: keep them for when it is.
            for (_, command) in outgoing {
                self.client.send(command);
            }
        }
    }

    fn refresh(&mut self, tell: &mut Tell) {
        let scene = room::scene(&self.client, &mut self.layout, link::now());
        let happenings = self.watch.happenings(&self.client, &scene);
        if scene != self.scene {
            self.scene = scene;
            if let Ok(text) = serde_json::to_string(&self.scene) {
                tell.calls.push((self.on_scene.clone(), text));
            }
        }
        if !happenings.is_empty()
            && let Ok(text) = serde_json::to_string(&json!(
                happenings
                    .iter()
                    .map(|h| {
                        let mut v = serde_json::to_value(h).unwrap_or_default();
                        v["spoken"] = json!(h.spoken());
                        v
                    })
                    .collect::<Vec<_>>()
            ))
        {
            tell.calls.push((self.on_happenings.clone(), text));
        }
        self.flush();
    }

    fn context(&self) -> Context {
        Context {
            now_ms: link::now(),
            selected: self.focused.clone(),
            looking: false,
            changes_visible: false,
            settings_open: self.panel == Some(Tab::Settings),
        }
    }
}

struct PageHost;

impl link::Host for PageHost {
    fn update(&self, update: Update) {
        with(|inner, tell| {
            match &update {
                Update::Frame(ServerFrame::Welcome {
                    server_capabilities,
                    ..
                }) => {
                    inner.voice_offered = server_capabilities.contains(&Capability::Voice);
                }
                Update::Frame(ServerFrame::Ack {
                    request_id,
                    result: CommandResult::VoiceSession(session),
                }) => {
                    if let Some(waiting) = inner.voice_waiting.remove(request_id) {
                        let _ =
                            waiting.send(serde_json::to_string(session).map_err(|e| e.to_string()));
                    }
                }
                Update::Frame(ServerFrame::Error {
                    request_id: Some(request_id),
                    error,
                }) => {
                    if let Some(waiting) = inner.voice_waiting.remove(request_id) {
                        let _ = waiting.send(Err(error.message.clone()));
                    }
                }
                _ => {}
            }
            let status = !matches!(update, Update::Frame(_));
            let cx = inner.context();
            let _ = inner.client.update(update, &cx);
            if status {
                tell.calls.push((
                    inner.on_status.clone(),
                    status_json(&inner.client.connection),
                ));
            }
            inner.refresh(tell);
        });
    }

    fn needs_pairing(&self) {
        with(|inner, tell| {
            inner.client.needs_pairing();
            tell.calls.push((
                inner.on_status.clone(),
                status_json(&inner.client.connection),
            ));
        });
    }

    fn attach(&self, send: Box<dyn Fn(String, Command)>) {
        with(|inner, _| {
            inner.send = Some(send);
            inner.flush();
        });
    }
}

fn error(text: impl Into<String>) -> JsValue {
    JsValue::from_str(&text.into())
}

/// Start the room: `on_scene(json)` on each change of the scene,
/// `on_happenings(json)` with what happened since, `on_status(json)` when
/// the link's state changes. `layout` is the device's kept layout (JSON),
/// or empty.
#[wasm_bindgen]
pub fn start(
    on_scene: js_sys::Function,
    on_happenings: js_sys::Function,
    on_status: js_sys::Function,
    layout: &str,
) {
    let started = ROOM.with(|room| {
        let mut room = room.borrow_mut();
        if room.is_some() {
            return false;
        }
        *room = Some(Inner {
            client: {
                let mut client = Client::new();
                // The panel reads System and Automations when it opens them.
                client.pages_read_on_open = true;
                client
            },
            layout: serde_json::from_str(layout).unwrap_or_default(),
            watch: Watch::default(),
            scene: Scene {
                rooms: Vec::new(),
                asks: Vec::new(),
            },
            focused: None,
            panel: None,
            send: None,
            voice_offered: false,
            voice_waiting: HashMap::new(),
            on_scene,
            on_happenings,
            on_status,
        });
        true
    });
    if !started {
        return;
    }
    link::start(PageHost);
    // Agents that finished leave their room after a while: look again now
    // and then, not only on news.
    wasm_bindgen_futures::spawn_local(async {
        loop {
            link::timer(Duration::from_secs(5)).await;
            with(|inner, tell| inner.refresh(tell));
        }
    });
}

/// Whether the page was opened from a pairing link.
#[wasm_bindgen]
pub fn pairing_offered() -> bool {
    link::offered_pairing().is_some()
}

/// Pair this headset (as `name`) from the opening link. Resolves once the
/// owner approved it.
#[wasm_bindgen]
pub async fn pair(name: String) -> Result<(), JsValue> {
    link::pair(name).await.map_err(error)
}

/// Forget this headset's key.
#[wasm_bindgen]
pub async fn unpair() {
    link::unpair().await;
}

/// Do what the owner asked: an intent as JSON (`aidaemon_client_core::room
/// ::Intent`). Answers what was done, as JSON.
#[wasm_bindgen]
pub fn act(intent: &str) -> Result<String, JsValue> {
    let intent: Intent = serde_json::from_str(intent).map_err(|e| error(e.to_string()))?;
    with(|inner, tell| {
        let acted = room::act(&mut inner.client, &inner.scene, intent)?;
        if let Acted::Focused { room } = &acted {
            inner.focused = Some(room.clone());
            inner.client.load_history(room);
        }
        inner.refresh(tell);
        serde_json::to_string(&acted).map_err(|e| e.to_string())
    })
    .ok_or_else(|| error("The room has not started"))?
    .map_err(error)
}

/// The room the owner faces (`None`: none), whose history is read.
#[wasm_bindgen]
pub fn focus(room: Option<String>) {
    with(|inner, tell| {
        if inner.focused == room {
            return;
        }
        if let Some(id) = &room {
            inner.client.load_history(id);
        }
        inner.focused = room;
        inner.refresh(tell);
    });
}

/// The room for the voice (`room_state`), as JSON.
#[wasm_bindgen]
pub fn describe() -> String {
    with(|inner, _| room::describe(&inner.scene, inner.focused.as_deref()).to_string())
        .unwrap_or_default()
}

/// Who `name` names, exactly ([`room::find`]), as JSON; `None`: no one,
/// or more than one.
#[wasm_bindgen]
pub fn find(name: &str) -> Option<String> {
    with(|inner, _| {
        room::find(&inner.scene, name, inner.focused.as_deref())
            .and_then(|t| serde_json::to_string(&t).ok())
    })
    .flatten()
}

/// The agent `agent` of the conversation `conversation`, by exact names
/// (`room::find_agent`), and where its work stands (`room::agent_status`):
/// `{target, status}` as JSON, or nothing.
#[wasm_bindgen]
pub fn call_over(conversation: &str, agent: &str) -> Option<String> {
    with(|inner, _| {
        let target = room::find_agent(&inner.scene, conversation, agent)?;
        let status = room::agent_status(&inner.scene, &target)?;
        serde_json::to_string(&serde_json::json!({"target": target, "status": status})).ok()
    })
    .flatten()
}

/// Where an agent's work stands (`room::agent_status`), as JSON.
#[wasm_bindgen]
pub fn agent_status(room_id: &str, agent: Option<String>) -> Option<String> {
    with(|inner, _| {
        let target = room::Target {
            room: room_id.to_string(),
            agent: agent.filter(|a| a != room::LEAD),
        };
        room::agent_status(&inner.scene, &target).and_then(|v| serde_json::to_string(&v).ok())
    })
    .flatten()
}

/// Whether the daemon offers a voice model.
#[wasm_bindgen]
pub fn voice_offered() -> bool {
    with(|inner, _| inner.voice_offered).unwrap_or(false)
}

/// Ask the daemon for a voice session: its credential, socket and setup,
/// as JSON (`VoiceSession`).
#[wasm_bindgen]
pub async fn start_voice() -> Result<String, JsValue> {
    let (tx, rx) = oneshot::channel();
    with(|inner, _| {
        let id = inner.client.send(Command::StartVoice);
        inner.voice_waiting.insert(id, tx);
        inner.flush();
    })
    .ok_or_else(|| error("The room has not started"))?;
    let timeout = link::timer(Duration::from_secs(20));
    futures::pin_mut!(timeout);
    match futures::future::select(rx, timeout).await {
        futures::future::Either::Left((Ok(answer), _)) => answer.map_err(error),
        futures::future::Either::Left((Err(_), _)) => Err(error("The link closed")),
        futures::future::Either::Right(_) => Err(error("The daemon did not answer")),
    }
}

/// The layout to keep on this device, as JSON.
#[wasm_bindgen]
pub fn layout() -> String {
    with(|inner, _| serde_json::to_string(&inner.layout).unwrap_or_default()).unwrap_or_default()
}

/// Keep `room` in view whatever else goes on (or stop).
#[wasm_bindgen]
pub fn pin(room: &str, pinned: bool) {
    with(|inner, tell| {
        if pinned {
            inner.layout.pinned.insert(room.to_string());
        } else {
            inner.layout.pinned.remove(room);
        }
        inner.refresh(tell);
    });
}

fn tab(name: &str) -> Result<Tab, JsValue> {
    serde_json::from_value(json!(name)).map_err(|_| error(format!("No panel page {name}")))
}

/// Open the control panel at `tab` (`memory`, `automations`, `settings`,
/// `system`), or read it again; `None`: close it.
#[wasm_bindgen]
pub fn panel_open(tab_name: Option<String>) -> Result<(), JsValue> {
    let opened = tab_name.as_deref().map(tab).transpose()?;
    with(|inner, _| {
        inner.panel = opened;
        if let Some(tab) = opened {
            panel::open(&mut inner.client, tab);
        }
        inner.flush();
    })
    .ok_or_else(|| error("The room has not started"))
}

/// A page of the control panel as it is now, as JSON (`room::panel::Page`).
#[wasm_bindgen]
pub fn panel_page(tab_name: &str) -> Result<String, JsValue> {
    let tab = tab(tab_name)?;
    with(|inner, _| serde_json::to_string(&panel::page(&inner.client, tab, link::now())))
        .ok_or_else(|| error("The room has not started"))?
        .map_err(|e| error(e.to_string()))
}

/// Do what the owner's hand asked on the panel (`room::panel::PanelIntent`
/// as JSON); a few words of what was done.
#[wasm_bindgen]
pub fn panel_act(intent: &str) -> Result<String, JsValue> {
    let intent: PanelIntent = serde_json::from_str(intent).map_err(|e| error(e.to_string()))?;
    with(|inner, _| {
        let done = panel::act(&mut inner.client, intent);
        inner.flush();
        done
    })
    .ok_or_else(|| error("The room has not started"))?
    .map_err(error)
}

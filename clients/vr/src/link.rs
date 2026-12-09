//! The headset's link to its daemon: the shared [`LinkMachine`] over the
//! page's WebSocket, signed in with the device key the page keeps
//! (WebCrypto, non-extractable), as the web app's (`clients/app/src/link/
//! web.rs`) does with the same `browser.js`. The VR site is a site of its
//! own, so the daemon is reached by key over iroh through a relay, its
//! requests carried by the service worker (`sw.js`); served by a gateway
//! itself (tests, a self-hosted daemon) it is the page's own origin.

use std::time::Duration;

use aidaemon_client_core::machine::{ClientIdentity, DropKind, LinkMachine, Tick, Update};
use aidaemon_client_core::signin::{
    self, GrantCache, Http, HttpReply, PairRequest, SignInError, Signer,
};
use aidaemon_client_protocol::{Capability, ClientKind, Command};
use futures::StreamExt;
use futures::channel::mpsc;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;

// The app's own browser module, served beside this one (build.sh copies
// it): the device key, the pairing link and the iroh carriage are the
// app's, never a copy of its logic.
#[wasm_bindgen(raw_module = "../browser.js")]
extern "C" {
    fn origin() -> String;
    #[wasm_bindgen(js_name = deviceId)]
    fn device_id() -> js_sys::Promise;
    #[wasm_bindgen(js_name = newKey)]
    fn new_key() -> js_sys::Promise;
    #[wasm_bindgen(js_name = keepKey)]
    fn keep_key(id: &str) -> js_sys::Promise;
    fn sign(message: &str) -> js_sys::Promise;
    fn forget() -> js_sys::Promise;
    #[wasm_bindgen(js_name = pairingLink)]
    fn pairing_link() -> Vec<String>;
    #[wasm_bindgen(js_name = forgetPairingLink)]
    fn forget_pairing_link();
    #[wasm_bindgen(js_name = remoteAddress)]
    fn remote_address() -> String;
    #[wasm_bindgen(js_name = keepRemoteGateway)]
    fn keep_remote_gateway(url: &str);
    #[wasm_bindgen(js_name = daemonBase)]
    fn daemon_base() -> String;
    #[wasm_bindgen(js_name = remoteReady)]
    fn remote_ready() -> js_sys::Promise;
    #[wasm_bindgen(js_name = remoteEndpoint)]
    fn remote_endpoint() -> js_sys::Promise;
    #[wasm_bindgen(js_name = resetRemote)]
    fn reset_remote() -> js_sys::Promise;
    #[wasm_bindgen(js_name = pageVisible)]
    fn page_visible() -> bool;
    #[wasm_bindgen(js_name = onWake)]
    fn on_wake(wake: &Closure<dyn FnMut()>);

    type Socket;
    #[wasm_bindgen(constructor)]
    fn new(
        url: &str,
        token: &str,
        sign_in: &str,
        event: &Closure<dyn FnMut(String, String)>,
    ) -> Socket;
    #[wasm_bindgen(method)]
    fn send(this: &Socket, text: &str);
    #[wasm_bindgen(method)]
    fn close(this: &Socket);
}

#[wasm_bindgen(module = "/js/page.js")]
extern "C" {
    fn http(method: &str, url: &str, body: Option<String>) -> js_sys::Promise;
    #[wasm_bindgen(js_name = sleep)]
    fn sleep_js(ms: f64) -> js_sys::Promise;
}

/// Where the link stands, as the page shows it.
pub trait Host: 'static {
    fn update(&self, update: Update);
    fn needs_pairing(&self);
    /// Hand the link its way to send commands.
    fn attach(&self, send: Box<dyn Fn(String, Command)>);
}

pub fn now() -> u64 {
    js_sys::Date::now() as u64
}

pub async fn timer(duration: Duration) {
    let _ = JsFuture::from(sleep_js(duration.as_millis() as f64)).await;
}

fn over_iroh() -> bool {
    aidaemon_client_core::machine::transport_of(&remote_address())
        == aidaemon_client_core::machine::Transport::PeerToPeer
}

fn base() -> String {
    if over_iroh() { daemon_base() } else { origin() }
}

async fn ready() -> Result<(), String> {
    if !over_iroh() {
        return Ok(());
    }
    JsFuture::from(remote_ready())
        .await
        .map(|_| ())
        .map_err(|e| e.as_string().unwrap_or_else(|| format!("{e:?}")))
}

async fn text_of(promise: js_sys::Promise) -> Result<String, String> {
    JsFuture::from(promise)
        .await
        .map(|v| v.as_string().unwrap_or_default())
        .map_err(|e| e.as_string().unwrap_or_else(|| format!("{e:?}")))
}

struct PageHttp;

impl PageHttp {
    async fn call(
        &self,
        method: &str,
        url: &str,
        body: Option<String>,
    ) -> Result<HttpReply, SignInError> {
        let reply = JsFuture::from(http(method, url, body)).await.map_err(|e| {
            SignInError::Unreachable(e.as_string().unwrap_or_else(|| format!("{e:?}")))
        })?;
        let parts = js_sys::Array::from(&reply);
        Ok(HttpReply {
            status: parts.get(0).as_f64().unwrap_or(0.0) as u16,
            body: parts.get(1).as_string().unwrap_or_default(),
        })
    }
}

impl Http for PageHttp {
    async fn post_json(&self, url: &str, body: String) -> Result<HttpReply, SignInError> {
        self.call("POST", url, Some(body)).await
    }

    async fn get(&self, url: &str) -> Result<HttpReply, SignInError> {
        self.call("GET", url, None).await
    }

    async fn sleep(&self, duration: Duration) {
        timer(duration).await;
    }

    fn audience(&self, gateway: &str) -> Option<String> {
        if over_iroh() {
            aidaemon_client_protocol::sign_in_audience(&remote_address())
        } else {
            aidaemon_client_protocol::sign_in_audience(gateway)
        }
    }
}

struct PageKey;

impl Signer for PageKey {
    async fn sign(&self, message: &str) -> Result<String, SignInError> {
        text_of(sign(message)).await.map_err(SignInError::Refused)
    }
}

/// The pairing offer the opening link carried: offer, code, fingerprint.
pub fn offered_pairing() -> Option<(String, String, Option<String>)> {
    let parts = pairing_link();
    let (offer, code, fp) = (
        parts.first().cloned().unwrap_or_default(),
        parts.get(1).cloned().unwrap_or_default(),
        parts.get(2).cloned().unwrap_or_default(),
    );
    (!offer.is_empty()).then(|| (offer, code, (!fp.is_empty()).then_some(fp)))
}

/// Pair this headset from the opening link; the owner approves it on a
/// device they already use. The link picks the key up once kept.
pub async fn pair(name: String) -> Result<(), String> {
    let (offer, code, fingerprint) =
        offered_pairing().ok_or_else(|| "Open a pairing link from AIDaemon first".to_string())?;
    ready().await?;
    let remote = over_iroh().then(remote_address);
    let request = PairRequest {
        gateway: base(),
        offer_id: offer,
        code,
        device_name: name,
        device_kind: ClientKind::Headset,
        fingerprint,
    };
    let public = text_of(new_key()).await?;
    let id = signin::redeem_and_wait(&PageHttp, &request, public, Duration::from_millis(1500))
        .await
        .map_err(|e| e.to_string())?;
    if let Some(remote) = &remote {
        keep_remote_gateway(remote);
    }
    text_of(keep_key(&id)).await?;
    forget_pairing_link();
    Ok(())
}

pub async fn unpair() {
    let _ = text_of(forget()).await;
}

enum Heard {
    Open,
    Message(String),
    Close(String),
    Refused(String),
}

async fn paired_device(host: &dyn Host) -> String {
    let mut told = false;
    loop {
        let device = text_of(device_id()).await.unwrap_or_default();
        if !device.is_empty() {
            return device;
        }
        if !told {
            host.needs_pairing();
            told = true;
        }
        timer(Duration::from_secs(1)).await;
    }
}

/// Run the link for the page's whole life.
pub fn start(host: impl Host) {
    wasm_bindgen_futures::spawn_local(async move {
        let host: &dyn Host = &host;
        let mut device = paired_device(host).await;
        let mut machine = LinkMachine::new(
            ClientIdentity {
                kind: ClientKind::Headset,
                name: "aidaemon-vr".into(),
                version: Some(env!("CARGO_PKG_VERSION").into()),
            },
            None,
            vec![Capability::Voice],
        );
        let (commands_tx, mut commands) = mpsc::unbounded::<(String, Command)>();
        host.attach(Box::new(move |id, command| {
            let _ = commands_tx.unbounded_send((id, command));
        }));
        let (wake_tx, mut wakes) = mpsc::unbounded::<()>();
        let wake = Closure::<dyn FnMut()>::new(move || {
            let _ = wake_tx.unbounded_send(());
        });
        on_wake(&wake);
        wake.forget();
        let mut grant = GrantCache::default();
        let mut by_challenge = false;
        loop {
            let base = base();
            let iroh = over_iroh();
            let url = if iroh {
                aidaemon_client_core::machine::socket_url_at(&base)
            } else {
                aidaemon_client_core::machine::socket_url(&base)
            };
            machine.set_seen(page_visible());
            host.update(Update::Connecting);
            if let Err(why) = ready().await {
                let d = machine.failed(DropKind::DaemonNotRunning, why);
                let wait = d.retry_in;
                host.update(Update::Disconnected(d));
                wait_or_wake(&mut machine, wait, &mut wakes).await;
                continue;
            }
            let sign_in = if iroh && !by_challenge {
                socket_sign_in(&device).await
            } else {
                None
            };
            let token = if sign_in.is_some() {
                Ok(String::new())
            } else {
                grant_token(&mut grant, &base, &device).await
            };
            let token = match token {
                Ok(token) => token,
                Err((DropKind::Unauthorized, _)) if offered_pairing().is_some() => {
                    unpair().await;
                    grant.drop_grant();
                    device = paired_device(host).await;
                    continue;
                }
                Err((kind, why)) => {
                    let d = machine.failed(kind, why);
                    let wait = d.retry_in;
                    if kind == DropKind::Unauthorized {
                        grant.drop_grant();
                    }
                    host.update(Update::Disconnected(d));
                    wait_or_wake(&mut machine, wait, &mut wakes).await;
                    continue;
                }
            };
            let (events_tx, mut events) = mpsc::unbounded::<Heard>();
            let on_event =
                Closure::<dyn FnMut(String, String)>::new(move |kind: String, text: String| {
                    // The kinds `Socket` in browser.js sends (a machine format
                    // of our own).
                    let heard = match kind.as_str() {
                        "open" => Heard::Open,
                        "message" => Heard::Message(text),
                        "refused" => Heard::Refused(text),
                        _ => Heard::Close(text),
                    };
                    let _ = events_tx.unbounded_send(heard);
                });
            let socket = Socket::new(
                &url,
                if iroh { &token } else { "" },
                sign_in.as_deref().unwrap_or_default(),
                &on_event,
            );
            let mut opened = false;
            let mut redial = false;
            let send = |frame: &aidaemon_client_protocol::ClientFrame| {
                if let Ok(text) = serde_json::to_string(frame) {
                    socket.send(&text);
                }
            };
            let disconnect = loop {
                let mut tick = Box::pin(timer(machine.next_tick(now())));
                let event = futures::select! {
                    heard = events.next() => Some(heard),
                    _ = wakes.next() => {
                        if iroh && !opened {
                            redial = true;
                            break machine.failed(
                                DropKind::DaemonNotRunning,
                                "woke while dialing".to_owned(),
                            );
                        }
                        if let Some(frame) = machine.woke(now()) {
                            send(&frame);
                        }
                        None
                    }
                    command = commands.next() => {
                        if let Some((id, command)) = command
                            && let Some(frame) = machine.command(id, command)
                        {
                            send(&frame);
                        }
                        None
                    }
                    _ = futures::FutureExt::fuse(&mut tick) => {
                        machine.set_seen(page_visible());
                        match machine.tick(now()) {
                            Tick::Ping(frame) => send(&frame),
                            Tick::Dead(d) => break d,
                            Tick::Wait => {}
                        }
                        None
                    }
                };
                match event {
                    Some(Some(Heard::Open)) => {
                        opened = true;
                        let opening = if iroh {
                            machine.opened(now())
                        } else {
                            machine.opened_with_token(now(), Some(token.clone()))
                        };
                        for frame in opening {
                            send(&frame);
                        }
                        host.update(Update::Connected);
                    }
                    Some(Some(Heard::Message(text))) => {
                        if let Some(frame) = machine.received(&text, now()) {
                            let welcome = matches!(
                                frame,
                                aidaemon_client_protocol::ServerFrame::Welcome { .. }
                            );
                            if welcome && iroh {
                                keep_remote_gateway(&remote_address());
                            }
                            if welcome && offered_pairing().is_some() {
                                forget_pairing_link();
                            }
                            host.update(Update::Frame(frame));
                        }
                    }
                    Some(Some(Heard::Refused(why))) => {
                        break machine.failed(DropKind::Unauthorized, why);
                    }
                    Some(heard @ (Some(Heard::Close(_)) | None)) => {
                        let why = match heard {
                            Some(Heard::Close(why)) => why,
                            _ => "the socket ended".to_owned(),
                        };
                        machine.set_seen(page_visible());
                        break if machine.is_open() {
                            machine.closed(why)
                        } else {
                            machine.failed(DropKind::DaemonNotRunning, why)
                        };
                    }
                    None => {}
                }
            };
            socket.close();
            drop(on_event);
            if iroh && disconnect.kind != DropKind::Unauthorized {
                let _ = JsFuture::from(reset_remote()).await;
            }
            if redial {
                machine.woke(now());
                while wakes.try_recv().is_ok() {}
                continue;
            }
            if sign_in.is_some() && !opened && disconnect.kind == DropKind::Unauthorized {
                by_challenge = true;
                continue;
            }
            if disconnect.kind == DropKind::Unauthorized {
                grant.drop_grant();
                if offered_pairing().is_some() {
                    unpair().await;
                    device = paired_device(host).await;
                    continue;
                }
            }
            let wait = disconnect.retry_in;
            host.update(Update::Disconnected(disconnect));
            wait_or_wake(&mut machine, wait, &mut wakes).await;
        }
    });
}

async fn wait_or_wake(
    machine: &mut LinkMachine,
    wait: Duration,
    wakes: &mut mpsc::UnboundedReceiver<()>,
) {
    let mut wait = Box::pin(futures::FutureExt::fuse(timer(wait)));
    futures::select! {
        _ = wait => {}
        _ = wakes.next() => {
            machine.woke(now());
        }
    }
}

async fn socket_sign_in(device: &str) -> Option<String> {
    let endpoint = text_of(remote_endpoint()).await.ok()?;
    signin::socket_sign_in(&remote_address(), &endpoint, device, now(), &PageKey)
        .await
        .ok()
}

async fn grant_token(
    grant: &mut GrantCache,
    base: &str,
    device: &str,
) -> Result<String, (DropKind, String)> {
    let stored = aidaemon_client_core::StoredDevice {
        gateway: base.to_owned(),
        device_id: device.to_owned(),
        secret_key: String::new(),
    };
    grant
        .token_signed(&PageHttp, &stored, &PageKey, now())
        .await
        .map_err(|error| match error {
            SignInError::Unreachable(why) => (DropKind::DaemonNotRunning, why),
            SignInError::Refused(why) => (DropKind::Unauthorized, why),
            SignInError::Failed(why) => (DropKind::Dropped, why),
        })
}

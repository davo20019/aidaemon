//! Using the Mac while it is locked, one task at a time.
//!
//! Off until the owner turns it on in Settings, which installs
//! `macos/locked-use` with their phone's key. A call that finds the Mac locked asks the owner's phone through
//! the kernel's card; the root guard judges the phone's signature. Then the
//! cover goes up, macOS unlocks behind it, and the task may use the apps the
//! phone was shown and no others. Its helpers share the unlock: one card names
//! the apps they were all started for, and any other is asked about as ever. The end of the last of them locks the Mac again,
//! and so does the cover by itself when anything is not as expected.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use aidaemon_client_gateway::unlock::{REQUEST_LASTS, UnlockGuard, UnlockText};
use aidaemon_core::{ApprovalCard, ApprovalRisk, CardAction, OwnerApprovalRequest};
use aidaemon_tools::semantics::ApprovalResponse;
use async_trait::async_trait;
use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::{Mutex, mpsc, watch};

use super::policy::is_prohibited_while_locked;
use crate::authority::RequestDesk;
use crate::tools::unlocked_screen::{Unlocked, UnlockedScreen};

/// The most of the owner's words a phone is shown.
const TASK_CHARS: usize = 400;

/// Why a task that left a command running gets no unlock.
const RUNNING_COMMAND: &str = "The Mac is locked and nothing was done. A terminal command this task \
    started is still running and could use the screen past the apps the owner allows. Stop it, or \
    wait until it ends, then make the call again to ask the owner's phone. If it was started \
    detached (nohup, &), this task cannot unlock the Mac: tell the owner.";

/// An app a call names: as the owner reads it, and as calls name it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NamedApp {
    /// What the call said.
    pub requested: String,
    /// The running app it means: its name and bundle id.
    pub running: Option<(String, String)>,
}

impl NamedApp {
    /// As the phone shows it: an app not made by Apple with its bundle id,
    /// since any app may carry any name.
    fn label(&self) -> String {
        match &self.running {
            Some((name, bundle)) if bundle.starts_with("com.apple.") => name.clone(),
            Some((name, bundle)) => format!("{name} ({bundle})"),
            None => self.requested.trim().to_string(),
        }
    }

    /// Whether a call that says `app` means this one, for certain.
    fn is_named(&self, app: &str) -> bool {
        let app = app.trim();
        match &self.running {
            Some((name, bundle)) => {
                name.eq_ignore_ascii_case(app) || bundle.eq_ignore_ascii_case(app)
            }
            None => self.requested.trim().eq_ignore_ascii_case(app),
        }
    }

    fn covers(&self, bundle_id: Option<&str>, requested: &str) -> bool {
        match (&self.running, bundle_id) {
            (Some((_, own)), Some(bundle)) => own.eq_ignore_ascii_case(bundle),
            // Approved, or asked about, before it ran: by the name.
            _ => self.requested.trim().eq_ignore_ascii_case(requested.trim()),
        }
    }
}

/// The task a call belongs to, and which call of it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Caller {
    pub task_id: String,
    /// The chat the work is for: a helper's is the one that started it.
    pub chat: String,
    /// It runs for another task, in a session of its own.
    pub helper: bool,
    /// The call's exact arguments.
    pub call: String,
}

/// The request a call works for, as its card tells it.
#[derive(Debug, Clone, Default)]
pub struct Request<'a> {
    /// The owner's own words.
    pub words: &'a str,
    /// The apps its helpers were started for, asked about together.
    pub planned: Vec<NamedApp>,
    pub desk: Option<RequestDesk>,
}

/// What a call needs before the usual approvals are judged.
pub enum Need {
    /// The Mac is not locked, or not in use while locked: judge as usual.
    Nothing,
    /// The call's app is one the phone allowed for this task.
    Covered,
    Ask(OwnerApprovalRequest),
    /// The call cannot run, and says why when it does.
    Blocked,
}

/// Why a call that finds the Mac locked does not run. Nothing was done.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NotRun {
    /// Settled for this task: making the call again changes nothing.
    Refused(String),
    /// The same call may run later in this task.
    NotYet(String),
    /// The phone was not asked about this call.
    NotAsked,
}

impl NotRun {
    /// What the model reads. `why`: what is wrong with a call the phone was
    /// not asked about.
    pub fn message(self, why: Option<String>) -> String {
        match (self, why) {
            (Self::Refused(message) | Self::NotYet(message), _) => message,
            (Self::NotAsked, Some(why)) => format!(
                // Not that the Mac is locked: a model that reads it gives up.
                "Nothing was done: this call cannot run as written. {why} You can still do this \
                 task: correct the call and make it now."
            ),
            (Self::NotAsked, None) => "The Mac is locked and nothing was done. If it locked \
                during this task, make the call again to ask the owner's phone. Otherwise another \
                unlock request is waiting: tell the owner. Do not try another way."
                .into(),
        }
    }
}

struct Ask {
    message: String,
    expires_at_ms: u64,
    apps: Vec<NamedApp>,
    desk: Option<RequestDesk>,
}

struct Asked {
    caller: Caller,
    ask: Ask,
    allowed: bool,
}

/// Who shares one unlock: a task and the helpers that work for its chat.
/// Each app any of them uses is one the phone allowed.
struct Open {
    chat: String,
    /// The tasks that go on, and whether each is a helper's. The last one to
    /// end locks the Mac.
    tasks: HashMap<String, bool>,
    apps: Vec<NamedApp>,
    /// Locks the Mac when dropped, before commands get the screen back.
    screen: Box<dyn OpenScreen>,
    _commands: Unlocked,
}

impl Open {
    /// Whether `caller` may work in this unlock. Two tasks of one chat that
    /// are nobody's helpers have nothing to do with each other.
    fn takes(&self, caller: &Caller) -> bool {
        self.tasks.contains_key(&caller.task_id)
            || (self.chat == caller.chat
                && (caller.helper || self.tasks.values().any(|helper| *helper)))
    }
}

#[derive(Default)]
struct State {
    /// The one question a phone has now.
    asked: Option<Asked>,
    /// The work the Mac is unlocked for.
    open: Option<Open>,
    /// Tasks that get no other question, and why.
    refused: HashMap<String, Refused>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Refused {
    /// The owner said no, or touched the Mac.
    ByOwner,
    /// The owner said yes and the Mac did not unlock: asking again would
    /// only end the same way.
    DidNotUnlock,
    /// It unlocked, and the cover locked it for a reason of its own.
    LockedAgain,
}

impl State {
    /// Drops an unlock the cover ended by itself.
    fn sweep(&mut self) {
        if let Some(open) = &self.open
            && let Some(ended) = open.screen.ended()
        {
            tracing::info!(?ended, "The Mac was locked again during a task");
            let refused = match ended {
                Ended::LocalInput => Some(Refused::ByOwner),
                Ended::Idle => None,
                Ended::Fault => Some(Refused::LockedAgain),
            };
            if let Some(refused) = refused {
                for task in open.tasks.keys() {
                    self.refused.insert(task.clone(), refused);
                }
            }
            self.open = None;
        }
    }
}

/// Why an unlock ended before its task did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ended {
    /// Someone touched the Mac.
    LocalInput,
    /// The task did nothing for a while: it may ask for another unlock.
    Idle,
    /// The cover could not go on hiding the screen or keeping input out.
    /// Another unlock would only end the same way.
    Fault,
}

/// Unlocks the Mac behind the cover once the guard holds a yes.
#[async_trait]
pub trait UnlockScreen: Send + Sync {
    /// The phone has the question now, and the Mac is still locked: whatever
    /// can get ready for a yes meanwhile, without waiting here. It may never
    /// come.
    fn asked(&self) {}

    /// On an error the Mac is locked and the guard holds no yes.
    async fn open(&self, guard: &dyn UnlockGuard) -> Result<Box<dyn OpenScreen>, String>;
}

/// The Mac while it is unlocked behind the cover. Dropping it locks the Mac.
pub trait OpenScreen: Send {
    /// A desktop action happened.
    fn acted(&self);
    fn ended(&self) -> Option<Ended>;
}

/// Clones share one state.
#[derive(Clone)]
pub struct LockedUse {
    guard: Arc<dyn UnlockGuard>,
    screen: Arc<dyn UnlockScreen>,
    commands: UnlockedScreen,
    state: Arc<Mutex<State>>,
}

fn now_ms() -> u64 {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    u64::try_from(now.as_millis()).unwrap_or(u64::MAX)
}

impl LockedUse {
    pub fn new(guard: Arc<dyn UnlockGuard>, screen: Arc<dyn UnlockScreen>) -> Self {
        Self {
            guard,
            screen,
            commands: UnlockedScreen::default(),
            state: Arc::default(),
        }
    }

    /// Commands started while the Mac is unlocked run without its screen.
    pub fn with_commands(mut self, commands: UnlockedScreen) -> Self {
        self.commands = commands;
        self
    }

    /// With the cover and the unlock rule of this Mac.
    #[cfg(all(target_os = "macos", feature = "computer_use-macos"))]
    pub fn on_this_mac(guard: Arc<dyn UnlockGuard>) -> Self {
        let screen = CoverScreen {
            cover: aidaemon_client_gateway::unlock::COVER.into(),
            wake: (
                "/usr/bin/caffeinate".into(),
                vec!["-u".into(), "-t".into(), "1".into()],
            ),
            rouse: super::macos::lock_screen::rouse,
            roused: std::sync::Mutex::default(),
            prepare: super::macos::lock_screen::rest_if_blank,
            submit: super::macos::lock_screen::submit,
            is_locked: super::macos::screen_is_locked,
        };
        Self::new(guard, Arc::new(screen)).with_commands(UnlockedScreen::of_this_mac())
    }

    /// Whether a call of `task_id` that finds the Mac locked can ask the
    /// owner's phone.
    pub async fn can_ask(&self, task_id: &str) -> bool {
        !self.state.lock().await.refused.contains_key(task_id) && self.guard.ready().await
    }

    /// What `caller` needs to use `app` now, for its `request`. Asking twice
    /// about one call gives the same card.
    pub async fn need(
        &self,
        caller: &Caller,
        app: &NamedApp,
        request: Request<'_>,
        locked: bool,
    ) -> Need {
        let mut state = self.state.lock().await;
        state.sweep();
        let bundle = app.running.as_ref().map(|(_, bundle)| bundle.as_str());
        let mut apps = match &state.open {
            Some(open) if !open.takes(caller) => return Need::Blocked,
            Some(open)
                if !open.tasks.contains_key(&caller.task_id)
                    && self.commands.has_free_command(&caller.task_id) =>
            {
                return Need::Blocked;
            }
            Some(open) => {
                if open.apps.iter().any(|a| a.covers(bundle, &app.requested)) {
                    return Need::Covered;
                }
                open.apps.clone()
            }
            None if !locked => return Need::Nothing,
            None => Vec::new(),
        };
        if !self.guard.ready().await {
            return Need::Nothing;
        }
        if state.refused.contains_key(&caller.task_id)
            || bundle.is_some_and(is_prohibited_while_locked)
            // It would use the screen past the apps on the card.
            || (state.open.is_none() && self.commands.has_free_command(&caller.task_id))
        {
            return Need::Blocked;
        }
        if let Some(asked) = &state.asked {
            let live = asked.ask.expires_at_ms > now_ms();
            if live && asked.caller == *caller {
                return Need::Ask(request_for(&asked.ask));
            }
            if live {
                return Need::Blocked;
            }
        }
        for app in std::iter::once(app).chain(&request.planned) {
            let bundle = app.running.as_ref().map(|(_, bundle)| bundle.as_str());
            if !bundle.is_some_and(is_prohibited_while_locked)
                && !apps.iter().any(|a| a.covers(bundle, &app.requested))
            {
                apps.push(app.clone());
            }
        }
        let task = UnlockText::showable(request.words, TASK_CHARS);
        let text = UnlockText {
            task: if task.is_empty() {
                "A task you gave AIDaemon".into()
            } else {
                task
            },
            apps: apps
                .iter()
                .map(|app| UnlockText::showable(&app.label(), 200))
                .collect(),
        };
        let Some(text) = text.to_text() else {
            return Need::Blocked;
        };
        let Ok(message) = self.guard.request(&text).await else {
            return Need::Blocked;
        };
        let lasts = u64::try_from(REQUEST_LASTS.as_millis()).unwrap_or(0);
        let ask = Ask {
            message: URL_SAFE_NO_PAD.encode(message),
            expires_at_ms: now_ms().saturating_add(lasts),
            apps,
            desk: request.desk,
        };
        let request = request_for(&ask);
        // Not while it is open for another app: that screen is in use.
        if state.open.is_none() {
            self.screen.asked();
        }
        state.asked = Some(Asked {
            caller: caller.clone(),
            ask,
            allowed: false,
        });
        Need::Ask(request)
    }

    /// Keep the owner's answer when `caller`'s card was about unlocking.
    /// `None`: nobody answered. Returns whether it was.
    pub async fn answered(&self, caller: &Caller, response: Option<&ApprovalResponse>) -> bool {
        let mut state = self.state.lock().await;
        let Some(asked) = state.asked.as_mut().filter(|asked| asked.caller == *caller) else {
            return false;
        };
        match response {
            Some(ApprovalResponse::Deny) | None => {
                state.asked = None;
                if response.is_some() {
                    state
                        .refused
                        .insert(caller.task_id.clone(), Refused::ByOwner);
                }
                self.guard.revoke().await;
            }
            Some(_) => asked.allowed = true,
        }
        true
    }

    /// Before `caller` runs: unlock the Mac when its card was allowed.
    /// Returns whether it did. An error says why the call cannot run. `app`:
    /// as the call names it, when it is known.
    pub async fn begin(
        &self,
        caller: &Caller,
        app: Option<&str>,
        locked: bool,
    ) -> Result<bool, NotRun> {
        let fellow = self.wait_for_another_answer(caller, app).await;
        let mut state = self.state.lock().await;
        state.sweep();
        // The answer it waited for was about its work too: no second card
        // after a no or an unlock that failed.
        if state.open.is_none()
            && let Some(refused) = fellow.and_then(|task| state.refused.get(&task).copied())
        {
            state.refused.insert(caller.task_id.clone(), refused);
        }
        let asked = match &state.asked {
            Some(asked) if asked.allowed && asked.caller == *caller => state.asked.take(),
            _ => None,
        };
        if let Some(open) = &mut state.open {
            if !open.takes(caller) {
                return Err(NotRun::NotYet(
                    "The Mac is unlocked for another task only. Try again when it has ended."
                        .into(),
                ));
            }
            if !open.tasks.contains_key(&caller.task_id) {
                // It would use the screen past the apps on the card.
                if self.commands.has_free_command(&caller.task_id) {
                    return Err(NotRun::NotYet(RUNNING_COMMAND.into()));
                }
                open.tasks.insert(caller.task_id.clone(), caller.helper);
            }
        }
        match asked.map(|asked| asked.ask) {
            Some(Ask { apps, desk, .. }) => {
                if let Some(open) = &mut state.open {
                    // Still unlocked: another app joins, and the yes goes unused.
                    // One allowed meanwhile stays.
                    for app in apps {
                        let bundle = app.running.as_ref().map(|(_, bundle)| bundle.as_str());
                        if !open.apps.iter().any(|a| a.covers(bundle, &app.requested)) {
                            open.apps.push(app);
                        }
                    }
                    self.guard.revoke().await;
                    return Ok(false);
                }
                if !locked {
                    self.guard.revoke().await;
                    return Ok(false);
                }
                // Taken first: nothing starts with the screen in reach from here on.
                let Some(commands) = self.commands.unlock_for(&caller.task_id) else {
                    self.guard.revoke().await;
                    return Err(NotRun::NotYet(RUNNING_COMMAND.into()));
                };
                let screen = match self.screen.open(self.guard.as_ref()).await {
                    Ok(screen) => screen,
                    Err(why) => {
                        state
                            .refused
                            .insert(caller.task_id.clone(), Refused::DidNotUnlock);
                        return Err(NotRun::Refused(format!(
                            "{why} Do not ask again or try another way in this task: tell the \
                             owner."
                        )));
                    }
                };
                let mut tasks = HashMap::from([(caller.task_id.clone(), caller.helper)]);
                // A helper unlocks for the whole request: its root task may
                // start another when this one ends. Not one whose command
                // would then have the screen in reach.
                if let Some(root) = desk.and_then(|desk| desk.root_task())
                    && !self.commands.has_free_command(&root)
                {
                    tasks.entry(root).or_insert(false);
                }
                state.open = Some(Open {
                    chat: caller.chat.clone(),
                    tasks,
                    apps,
                    screen,
                    _commands: commands,
                });
                Ok(true)
            }
            _ if state.open.is_some() || !locked => Ok(false),
            _ if !self.guard.ready().await => Ok(false),
            _ => match state.refused.get(&caller.task_id) {
            Some(refused) => Err(NotRun::Refused(match refused {
                Refused::ByOwner => {
                    "The Mac is locked, and the owner said no to unlocking it or is using it. Do \
                     not ask again or try another way in this task: tell the owner."
                }
                Refused::DidNotUnlock => {
                    "The Mac is locked: the owner approved unlocking it, but that failed. Do not \
                     ask again or try another way in this task: tell the owner."
                }
                Refused::LockedAgain => {
                    "The Mac is locked: the owner approved unlocking it, and it locked itself \
                     again because the screen could not be kept covered. Do not ask again or try \
                     another way in this task: tell the owner."
                }
            }
            .into())),
            None if self.commands.has_free_command(&caller.task_id) => Err(NotRun::NotYet(RUNNING_COMMAND.into())),
            None => Err(NotRun::NotAsked),
            },
        }
    }

    /// Whether the phone allowed the app for `task_id`; `None` when the Mac
    /// is not unlocked for that task, so the usual approvals count.
    pub async fn covers(&self, task_id: &str, bundle_id: &str, requested: &str) -> Option<bool> {
        let mut state = self.state.lock().await;
        let open = state
            .open
            .as_mut()
            .filter(|open| open.tasks.contains_key(task_id))?;
        if is_prohibited_while_locked(bundle_id) {
            return Some(false);
        }
        let app = open
            .apps
            .iter_mut()
            .find(|app| app.covers(Some(bundle_id), requested));
        // The name was allowed before the app ran: from now on it is this one.
        if let Some(app) = app {
            app.running
                .get_or_insert_with(|| (requested.to_string(), bundle_id.to_string()));
            return Some(true);
        }
        Some(false)
    }

    /// A desktop action of `task_id` happened.
    pub async fn acted(&self, task_id: &str) {
        if let Some(open) = &self.state.lock().await.open
            && open.tasks.contains_key(task_id)
        {
            open.screen.acted();
        }
    }

    /// `task_id` ended: its question goes, and the Mac locks unless a task it
    /// shares the unlock with goes on.
    pub async fn finish(&self, task_id: &str) {
        let mut state = self.state.lock().await;
        state.refused.remove(task_id);
        self.commands.forget(task_id);
        if state
            .asked
            .as_ref()
            .is_some_and(|asked| asked.caller.task_id == task_id)
        {
            state.asked = None;
            self.guard.revoke().await;
        }
        if let Some(open) = &mut state.open
            && open.tasks.remove(task_id).is_some()
            && open.tasks.is_empty()
        {
            state.open = None;
        }
    }

    /// The phone has one question at a time. A helper whose fellow's is on it
    /// waits for that answer, which may cover its own app too. Returns the
    /// fellow's task. A question about one more app holds up no call for an
    /// app already allowed.
    async fn wait_for_another_answer(&self, caller: &Caller, app: Option<&str>) -> Option<String> {
        let mut waiting = None;
        let mut fellow = None;
        loop {
            let state = self.state.lock().await;
            let allowed = state.open.as_ref().is_some_and(|open| {
                open.takes(caller)
                    && app.is_some_and(|app| open.apps.iter().any(|known| known.is_named(app)))
            });
            if allowed {
                return fellow;
            }
            let pending = state.asked.as_ref().filter(|asked| {
                // Allowed too: until its own call has unlocked, the Mac is
                // still locked for the others.
                asked.caller.task_id != caller.task_id
                    && asked.caller.chat == caller.chat
                    && (caller.helper || asked.caller.helper)
                    && asked.ask.expires_at_ms > now_ms()
            });
            let Some(pending) = pending else {
                return fellow;
            };
            fellow = Some(pending.caller.task_id.clone());
            drop(state);
            waiting
                .get_or_insert_with(aidaemon_channels::owner_wait::OwnerWaitClock::begin_waiting);
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
    }
}

fn request_for(ask: &Ask) -> OwnerApprovalRequest {
    let apps: Vec<String> = ask.apps.iter().map(NamedApp::label).collect();
    let action = CardAction::Unlock {
        message: ask.message.clone(),
        expires_at_ms: ask.expires_at_ms,
    };
    OwnerApprovalRequest {
        card: Some(Box::new(ApprovalCard::new(action))),
        ..OwnerApprovalRequest::plain(
            format!("Unlock this Mac for this task, to use {}?", apps.join(", ")),
            format!("computer_use unlock {}", ask.message),
            ApprovalRisk::High,
            Vec::new(),
        )
    }
}

/// Whether this Mac's screen is locked now.
#[cfg(all(target_os = "macos", feature = "computer_use-macos"))]
pub fn mac_is_locked() -> bool {
    super::macos::screen_is_locked()
}

/// The real screen: the cover process, and macOS made to look at its unlock
/// rule by waking the display and submitting the lock screen.
pub struct CoverScreen {
    pub cover: PathBuf,
    /// Wakes the display, as a touched key would.
    pub wake: (PathBuf, Vec<String>),
    /// Brings the lock screen up while the phone has the question, and waits
    /// until the displays are settled, so that the time goes by beside the
    /// owner's answer and not after it. Unlocks nothing.
    pub rouse: fn(),
    /// The last `rouse`, which may still run at the yes.
    pub roused: std::sync::Mutex<Option<tokio::task::JoinHandle<()>>>,
    /// Makes sure that waking the display will bring up the password box.
    /// Before the cover, which takes a display that goes for a change.
    pub prepare: fn(),
    /// Submits the lock screen, which is when macOS reads the rule. Never
    /// called before the cover is up.
    pub submit: fn() -> Result<(), String>,
    pub is_locked: fn() -> bool,
}

/// How long the cover has to hide every display, waking them included. The
/// guard's yes runs out meanwhile (`UNLOCKS_WITHIN`).
const COVERS_WITHIN: Duration = Duration::from_secs(7);
/// How long macOS has to unlock: as long as the guard's yes lasts
/// (`GRANT_MS` in `guard.c`).
const UNLOCKS_WITHIN: Duration = Duration::from_secs(10);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CoverState {
    Starting,
    Covered,
    Ended(Ended),
}

struct Covered {
    /// Bytes to the cover; closing it ends the task there.
    tell: mpsc::UnboundedSender<u8>,
    state: watch::Receiver<CoverState>,
}

impl OpenScreen for Covered {
    fn acted(&self) {
        let _ = self.tell.send(b'a');
    }

    fn ended(&self) -> Option<Ended> {
        match *self.state.borrow() {
            CoverState::Ended(ended) => Some(ended),
            _ => None,
        }
    }
}

impl CoverScreen {
    fn raise(&self) -> Result<Covered, String> {
        let mut child = tokio::process::Command::new(&self.cover)
            .arg("--agent-pid")
            .arg(std::process::id().to_string())
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .spawn()
            .map_err(|error| format!("The cover for the screen could not start: {error}."))?;
        let (Some(mut stdin), Some(stdout)) = (child.stdin.take(), child.stdout.take()) else {
            return Err("The cover for the screen could not start.".into());
        };
        let (tell, mut told) = mpsc::unbounded_channel::<u8>();
        tokio::spawn(async move {
            let mut alive = tokio::time::interval(Duration::from_secs(1));
            loop {
                let byte = tokio::select! {
                    byte = told.recv() => byte.unwrap_or(b'e'),
                    _ = alive.tick() => b'.',
                };
                if stdin.write_all(&[byte]).await.is_err() || byte == b'e' {
                    return;
                }
            }
        });
        let (now, state) = watch::channel(CoverState::Starting);
        tokio::spawn(async move {
            let mut lines = BufReader::new(stdout).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                // Lines the cover itself writes (`cover.swift`).
                match line.as_str() {
                    "covered" => {
                        let _ = now.send(CoverState::Covered);
                    }
                    "lock: local input" => {
                        let _ = now.send(CoverState::Ended(Ended::LocalInput));
                    }
                    "lock: nothing happened for a while" => {
                        tracing::info!(line, "The cover");
                        let _ = now.send(CoverState::Ended(Ended::Idle));
                    }
                    line => {
                        tracing::info!(line, "The cover");
                        if line.starts_with("lock: ") {
                            let _ = now.send(CoverState::Ended(Ended::Fault));
                        }
                    }
                }
            }
            now.send_if_modified(|state| {
                let running = !matches!(state, CoverState::Ended(_));
                if running {
                    *state = CoverState::Ended(Ended::Fault);
                }
                running
            });
            let _ = child.wait().await;
        });
        Ok(Covered { tell, state })
    }
}

#[async_trait]
impl UnlockScreen for CoverScreen {
    fn asked(&self) {
        let rousing = tokio::task::spawn_blocking(self.rouse);
        *self
            .roused
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(rousing);
    }

    async fn open(&self, guard: &dyn UnlockGuard) -> Result<Box<dyn OpenScreen>, String> {
        let roused = self
            .roused
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        // A quick yes waits for what is left of it: a display that drops off
        // as it wakes would end the task.
        if let Some(roused) = roused {
            let _ = roused.await;
        }
        // The answer took long and the screen went dark or blank again: the
        // cover then wakes it, and waits, as if nothing had been done.
        let _ = tokio::task::spawn_blocking(self.prepare).await;
        let opened = async {
            let mut covered = self.raise().map_err(|why| (None, why))?;
            let up = covered
                .state
                .wait_for(|state| *state != CoverState::Starting);
            let up = tokio::time::timeout(COVERS_WITHIN, up)
                .await
                .is_ok_and(|state| state.is_ok_and(|state| *state == CoverState::Covered));
            if !up {
                return Err((
                    Some(covered),
                    "The Mac stays locked: the screen could not be covered.".to_string(),
                ));
            }
            // The cover woke the displays and waited for them. One installed
            // before it did so leaves that to this. It lasts a second, which
            // nothing here waits for: the submit waits for the lock screen.
            let woken = tokio::process::Command::new(&self.wake.0)
                .args(&self.wake.1)
                .spawn();
            // Once: without a waiting yes it counts as a wrong password.
            let submitted = if covered.ended().is_none() && (self.is_locked)() {
                tokio::task::spawn_blocking(self.submit)
                    .await
                    .unwrap_or_else(|error| Err(error.to_string()))
            } else {
                Ok(())
            };
            let give_up = tokio::time::Instant::now()
                + if submitted.is_ok() {
                    UNLOCKS_WITHIN
                } else {
                    Duration::ZERO
                };
            while (self.is_locked)() {
                if covered.ended().is_some() || tokio::time::Instant::now() >= give_up {
                    tracing::warn!(
                        ?woken,
                        ?submitted,
                        "macOS did not unlock after the phone's approval"
                    );
                    let why = match covered.ended() {
                        Some(Ended::LocalInput) => {
                            "The phone approved, but someone used the Mac's keyboard or mouse \
                             just then, so it stayed locked."
                        }
                        Some(_) => {
                            "The phone approved, but a display was connected or disconnected \
                             just then, or could not be kept covered, so the Mac stayed locked. \
                             Sending the request again may work."
                        }
                        None => "The phone approved, but macOS did not unlock.",
                    };
                    return Err((Some(covered), why.into()));
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            Ok(covered)
        };
        match opened.await {
            Ok(covered) => Ok(Box::new(covered)),
            Err((covered, why)) => {
                // First the yes, then the cover: nothing unlocks uncovered.
                guard.revoke().await;
                drop(covered);
                Err(why)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    use aidaemon_client_gateway::unlock::{GuardError, UnlockMessage};
    use aidaemon_tools::semantics::{GrantOffer, UserRole};
    use aidaemon_tools::testing::{KernelCall, call_through_kernel};
    use serde_json::json;

    use super::super::{ComputerUseTool, mock::MockHarness, test_tool};
    use super::*;
    use crate::settings::ComputerUseConfig;
    use crate::tools::traits::{ToolCallContext, ToolSemantics};

    /// What happened, in order.
    type Log = Arc<std::sync::Mutex<Vec<String>>>;

    impl Request<'static> {
        fn of(words: &'static str) -> Self {
            Self {
                words,
                ..Default::default()
            }
        }
    }

    struct FakeGuard {
        log: Log,
        ready: AtomicBool,
    }

    #[async_trait]
    impl UnlockGuard for FakeGuard {
        async fn ready(&self) -> bool {
            self.ready.load(Ordering::SeqCst)
        }
        async fn request(&self, text: &str) -> Result<Vec<u8>, GuardError> {
            self.log.lock().unwrap().push(format!("request {text}"));
            let mut message = b"aidaemon-unlock-v1\0".to_vec();
            message.extend([7; 48]);
            message.extend(u16::try_from(text.len()).unwrap().to_be_bytes());
            message.extend(text.as_bytes());
            Ok(message)
        }
        async fn approve(&self, _: &[u8]) -> Result<(), GuardError> {
            Ok(())
        }
        async fn revoke(&self) {
            self.log.lock().unwrap().push("revoke".into());
        }
    }

    /// Unlocks the scripted Mac; dropping what it opened locks it.
    struct FakeScreen {
        asked: Arc<std::sync::atomic::AtomicUsize>,
        locked: Arc<AtomicBool>,
        ended: Arc<std::sync::Mutex<Option<Ended>>>,
        stuck: Arc<AtomicBool>,
        log: Log,
    }

    struct FakeOpen {
        locked: Arc<AtomicBool>,
        ended: Arc<std::sync::Mutex<Option<Ended>>>,
        log: Log,
    }

    #[async_trait]
    impl UnlockScreen for FakeScreen {
        fn asked(&self) {
            assert!(self.locked.load(Ordering::SeqCst), "only a locked Mac");
            self.asked.fetch_add(1, Ordering::SeqCst);
        }

        async fn open(&self, _: &dyn UnlockGuard) -> Result<Box<dyn OpenScreen>, String> {
            self.log.lock().unwrap().push("unlock".into());
            if self.stuck.load(Ordering::SeqCst) {
                return Err("macOS did not unlock.".into());
            }
            self.locked.store(false, Ordering::SeqCst);
            Ok(Box::new(FakeOpen {
                locked: self.locked.clone(),
                ended: self.ended.clone(),
                log: self.log.clone(),
            }))
        }
    }

    impl OpenScreen for FakeOpen {
        fn acted(&self) {}
        fn ended(&self) -> Option<Ended> {
            *self.ended.lock().unwrap()
        }
    }

    impl Drop for FakeOpen {
        fn drop(&mut self) {
            self.log.lock().unwrap().push("lock".into());
            self.locked.store(true, Ordering::SeqCst);
        }
    }

    struct Mac {
        /// How often the screen was told that the phone has the question.
        asked: Arc<std::sync::atomic::AtomicUsize>,
        tool: ComputerUseTool,
        guard: Arc<FakeGuard>,
        locked: Arc<AtomicBool>,
        ended: Arc<std::sync::Mutex<Option<Ended>>>,
        /// macOS does not unlock.
        stuck: Arc<AtomicBool>,
        log: Log,
        _dir: tempfile::TempDir,
    }

    /// A locked Mac whose phone may approve, with Calculator approved for
    /// `telegram:1` as it is while the Mac is not locked.
    async fn mac() -> Mac {
        let dir = tempfile::tempdir().unwrap();
        let config = ComputerUseConfig {
            enabled: true,
            always_allowed_apps: vec!["com.apple.calculator".into()],
            ..Default::default()
        };
        let mut tool = test_tool(config.clone(), dir.path().to_path_buf()).await;
        let harness = MockHarness::new(config);
        let locked = harness.locked.clone();
        locked.store(true, Ordering::SeqCst);
        tool.harness = Arc::new(harness);
        let log = Log::default();
        let guard = Arc::new(FakeGuard {
            log: log.clone(),
            ready: AtomicBool::new(true),
        });
        let ended: Arc<std::sync::Mutex<Option<Ended>>> = Arc::default();
        let stuck = Arc::new(AtomicBool::new(false));
        let asked = Arc::default();
        let screen = FakeScreen {
            asked: Arc::clone(&asked),
            stuck: stuck.clone(),
            locked: locked.clone(),
            ended: ended.clone(),
            log: log.clone(),
        };
        Mac {
            tool: tool.with_locked_use(LockedUse::new(guard.clone(), Arc::new(screen))),
            asked,
            guard,
            locked,
            ended,
            stuck,
            log,
            _dir: dir,
        }
    }

    impl Mac {
        /// `task`: unlike any other test's, since the pinned models are the
        /// process's, and a test that ends a task would end another's.
        fn facts(task: &str) -> ToolCallContext {
            ToolCallContext {
                user_role: Some(UserRole::Owner),
                user_message: Some("Add 239\nand 139".into()),
                ..super::super::tests::cu_facts(task)
            }
        }

        async fn look(&self, task: &str, answer: Option<ApprovalResponse>) -> KernelCall {
            let call = json!({"action": "get_app_state", "app": "Calculator"}).to_string();
            call_through_kernel(&self.tool, &call, Self::facts(task), answer)
                .await
                .unwrap()
        }

        fn log(&self) -> Vec<String> {
            std::mem::take(&mut *self.log.lock().unwrap())
        }
    }

    fn action(call: &KernelCall) -> Option<&CardAction> {
        call.asked.as_ref()?.card.as_ref().map(|card| &card.action)
    }

    #[tokio::test]
    async fn a_locked_mac_is_unlocked_for_one_task_and_its_app() {
        let mac = mac().await;
        // Always allowed while unlocked; locked, the phone is asked still.
        let run = mac
            .look("locked-1-task-1", Some(ApprovalResponse::AllowOnce))
            .await;
        let Some(CardAction::Unlock { message, .. }) = action(&run) else {
            panic!("asks the phone: {:?}", run.asked);
        };
        let signed = UnlockMessage::read(&URL_SAFE_NO_PAD.decode(message).unwrap()).unwrap();
        assert_eq!(signed.text.task, "Add 239 and 139");
        assert_eq!(signed.text.apps, ["Calculator"]);
        assert_eq!(mac.asked.load(Ordering::SeqCst), 1, "ready by the yes");
        assert_eq!(run.offer, Some(GrantOffer::exact_call_once()));
        assert!(run.output.contains("AXButton"), "{}", run.output);
        let log = mac.log();
        assert!(log[0].starts_with("request "), "{log:?}");
        assert_eq!(log[1..], ["unlock"], "asked for once, though judged twice");

        // The same task goes on; another one is not let in.
        let run = mac.look("locked-1-task-1", None).await;
        assert!(run.asked.is_none());
        assert!(run.output.contains("AXButton"), "{}", run.output);
        let run = mac.look("locked-1-task-2", None).await;
        assert!(run.asked.is_none());
        assert!(run.output.contains("another task"), "{}", run.output);

        // Another app is asked about again, with both on the card.
        let call = json!({"action": "launch_app", "app": "Notes"});
        let facts = Mac::facts("locked-1-task-1");
        let need = mac.tool.locked_use.as_ref().unwrap();
        let caller = ComputerUseTool::caller(&facts, &call);
        let notes = NamedApp {
            requested: "Notes".into(),
            running: None,
        };
        let Need::Ask(request) = need.need(&caller, &notes, Request::of("Add"), false).await else {
            panic!("another app needs the phone");
        };
        assert!(request.summary.contains("Calculator, Notes"));
        assert_eq!(
            need.covers("locked-1-task-1", "com.apple.Notes", "Notes")
                .await,
            Some(false)
        );
        mac.log();

        mac.tool
            .on_task_end("locked-1-task-1", "telegram:1")
            .await
            .unwrap();
        assert_eq!(mac.log(), ["revoke", "lock"]);
        assert!(mac.locked.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn a_cancelled_task_leaves_the_phone_free_for_the_next() {
        let mac = mac().await;
        let locked = mac.tool.locked_use.as_ref().unwrap();
        let app = NamedApp {
            requested: "Calculator".into(),
            running: None,
        };
        let call = json!({"action": "launch_app", "app": "Calculator"});
        let first = ComputerUseTool::caller(&Mac::facts("cancelled-task-1"), &call);
        let second = ComputerUseTool::caller(&Mac::facts("cancelled-task-2"), &call);
        let need = locked.need(&first, &app, Request::of("Add"), true).await;
        assert!(matches!(need, Need::Ask(_)));
        let need = locked.need(&second, &app, Request::of("Add"), true).await;
        assert!(matches!(need, Need::Blocked), "one question at a time");

        // A cancelled turn is dropped: no answer, and no `on_task_end`.
        mac.tool.set_run_live("cancelled-task-1", false);
        let asks = async {
            while !matches!(
                locked.need(&second, &app, Request::of("Add"), true).await,
                Need::Ask(_)
            ) {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        };
        tokio::time::timeout(Duration::from_secs(10), asks)
            .await
            .expect("the next task can ask the phone");
    }

    #[tokio::test]
    async fn helpers_share_the_unlock_until_the_last_one_ends() {
        let mac = mac().await;
        let look = |task: &'static str, answer| {
            let facts = ToolCallContext {
                session_id: format!("specialist:code:{task}"),
                grant_session: "telegram:1".into(),
                ..Mac::facts(task)
            };
            let call = json!({"action": "get_app_state", "app": "Calculator"}).to_string();
            let tool = &mac.tool;
            async move {
                call_through_kernel(tool, &call, facts, answer)
                    .await
                    .unwrap()
            }
        };
        let run = mac
            .look("sharing-task-1", Some(ApprovalResponse::AllowOnce))
            .await;
        assert!(run.output.contains("AXButton"), "{}", run.output);
        for helper in ["sharing-helper-1", "sharing-helper-2"] {
            let run = look(helper, None).await;
            assert!(run.asked.is_none(), "the phone allowed this app");
            assert!(run.output.contains("AXButton"), "{}", run.output);
        }
        mac.log();

        // Another app of a helper's is still the phone's to allow.
        let locked = mac.tool.locked_use.as_ref().unwrap();
        assert_eq!(
            locked
                .covers("sharing-helper-1", "com.apple.Notes", "Notes")
                .await,
            Some(false)
        );

        for task in ["sharing-task-1", "sharing-helper-1"] {
            mac.tool.on_task_end(task, "telegram:1").await.unwrap();
            assert!(!mac.locked.load(Ordering::SeqCst), "one still works");
        }
        mac.tool
            .on_task_end("sharing-helper-2", "telegram:1")
            .await
            .unwrap();
        assert_eq!(mac.log(), ["lock"]);
    }

    #[tokio::test]
    async fn a_helper_waits_for_the_answer_to_its_fellows_question() {
        let mac = mac().await;
        let locked = mac.tool.locked_use.as_ref().unwrap();
        let caller = |task: &str| Caller {
            task_id: task.into(),
            chat: "telegram:1".into(),
            helper: true,
            call: "{}".into(),
        };
        let app = |name: &str| NamedApp {
            requested: name.into(),
            running: None,
        };
        let (one, two) = (caller("helper-1"), caller("helper-2"));
        let Need::Ask(_) = locked
            .need(&one, &app("Notes"), Request::of("Add"), true)
            .await
        else {
            panic!("the first asks");
        };
        assert!(matches!(
            locked
                .need(&two, &app("Maps"), Request::of("Add"), true)
                .await,
            Need::Blocked
        ));
        let wait = Duration::from_millis(50);
        assert!(
            tokio::time::timeout(wait, locked.begin(&two, None, true))
                .await
                .is_err()
        );
        locked
            .answered(&one, Some(&ApprovalResponse::AllowOnce))
            .await;
        assert_eq!(locked.begin(&one, None, true).await, Ok(true));
        assert_eq!(locked.begin(&two, None, false).await, Ok(false));
        let Need::Ask(request) = locked
            .need(&two, &app("Maps"), Request::of("Add"), false)
            .await
        else {
            panic!("its own app is asked about now");
        };
        assert!(request.summary.contains("Notes, Maps"));
        // Meanwhile the other goes on in the app it was allowed.
        assert_eq!(locked.begin(&one, Some("notes"), false).await, Ok(false));
        assert!(
            tokio::time::timeout(wait, locked.begin(&one, Some("Maps"), false))
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn one_card_unlocks_for_every_helpers_app() {
        let mac = mac().await;
        let desk = crate::authority::RequestDesk::default();
        desk.plan_apps(["Calculator", "Notes", "calculator", " "]);
        let facts = |task: &str| {
            let mut facts = ToolCallContext {
                session_id: format!("specialist:executor:{task}"),
                grant_session: "telegram:1".into(),
                ..Mac::facts(task)
            };
            facts.extensions.insert(desk.clone());
            facts
        };
        let look = json!({"action": "get_app_state", "app": "Calculator"}).to_string();
        let yes = Some(ApprovalResponse::AllowOnce);
        let run = call_through_kernel(&mac.tool, &look, facts("one-card-helper-1"), yes)
            .await
            .unwrap();
        let Some(CardAction::Unlock { message, .. }) = action(&run) else {
            panic!("asks the phone: {:?}", run.asked);
        };
        let signed = UnlockMessage::read(&URL_SAFE_NO_PAD.decode(message).unwrap()).unwrap();
        assert_eq!(signed.text.apps, ["Calculator", "Notes"]);

        // The other helper's app was on that card.
        let locked = mac.tool.locked_use.as_ref().unwrap();
        let open_notes = json!({"action": "launch_app", "app": "Notes"});
        let two = ComputerUseTool::caller(&facts("one-card-helper-2"), &open_notes);
        let notes = NamedApp {
            requested: "Notes".into(),
            running: None,
        };
        assert!(matches!(
            locked.need(&two, &notes, Request::of("Add"), false).await,
            Need::Covered
        ));
        assert_eq!(locked.begin(&two, None, false).await, Ok(false));
        assert_eq!(
            locked
                .covers("one-card-helper-2", "com.apple.Notes", "Notes")
                .await,
            Some(true)
        );
    }

    /// Live 2026-12-22: one agent that went from a browser to an editor asked
    /// the owner to unlock twice.
    #[tokio::test]
    async fn one_card_names_every_app_the_agent_plans_to_use() {
        let mac = mac().await;
        let desk = crate::authority::RequestDesk::default();
        let mut facts = Mac::facts("one-agent");
        facts.extensions.insert(desk);
        let look = json!({"action": "get_app_state", "app": "Calculator",
            "other_apps": ["Notes", "calculator"]});
        let yes = Some(ApprovalResponse::AllowOnce);
        let run = call_through_kernel(&mac.tool, &look.to_string(), facts, yes)
            .await
            .unwrap();
        let Some(CardAction::Unlock { message, .. }) = action(&run) else {
            panic!("asks the phone: {:?}", run.asked);
        };
        let signed = UnlockMessage::read(&URL_SAFE_NO_PAD.decode(message).unwrap()).unwrap();
        assert_eq!(signed.text.apps, ["Calculator", "Notes"]);
        let locked = mac.tool.locked_use.as_ref().unwrap();
        for (app, bundle, covered) in [
            ("Notes", "com.apple.Notes", true),
            ("Maps", "com.apple.Maps", false),
        ] {
            assert_eq!(locked.covers("one-agent", bundle, app).await, Some(covered));
        }
    }

    #[tokio::test]
    async fn a_helpers_unlock_lasts_while_its_request_runs() {
        for running_command in [false, true] {
            let mut mac = mac().await;
            let commands = UnlockedScreen::default();
            let locked = mac.tool.locked_use.take().unwrap();
            mac.tool.locked_use = Some(locked.with_commands(commands.clone()));
            let locked = mac.tool.locked_use.as_ref().unwrap();
            let desk = crate::authority::RequestDesk::default();
            let _runs = desk.root_runs("root");
            let sleep = || aidaemon_tools::ExecutionRequest::shell("sleep 9".to_string());
            let _command = running_command.then(|| commands.start("root", sleep()));
            let caller = |task: &str| Caller {
                task_id: task.into(),
                chat: "telegram:1".into(),
                helper: true,
                call: "{}".into(),
            };
            let notes = NamedApp {
                requested: "Notes".into(),
                running: None,
            };
            let one = caller("helper-1");
            let request = Request {
                desk: Some(desk.clone()),
                ..Request::of("Add")
            };
            let Need::Ask(_) = locked.need(&one, &notes, request, true).await else {
                panic!("the first asks");
            };
            locked
                .answered(&one, Some(&ApprovalResponse::AllowOnce))
                .await;
            assert_eq!(locked.begin(&one, None, true).await, Ok(true));
            locked.finish("helper-1").await;
            assert_eq!(mac.locked.load(Ordering::SeqCst), running_command);
            if !running_command {
                // The next one needs no other card.
                let two = caller("helper-2");
                assert!(matches!(
                    locked.need(&two, &notes, Request::of("Add"), false).await,
                    Need::Covered
                ));
                assert_eq!(locked.begin(&two, None, false).await, Ok(false));
                locked.finish("helper-2").await;
                assert!(!mac.locked.load(Ordering::SeqCst));
                locked.finish("root").await;
            }
            assert!(mac.locked.load(Ordering::SeqCst));
        }
    }

    #[test]
    fn the_root_task_is_known_only_while_it_runs() {
        let desk = crate::authority::RequestDesk::default();
        let runs = desk.root_runs("root");
        assert_eq!(desk.root_task().as_deref(), Some("root"));
        drop(runs);
        assert_eq!(desk.root_task(), None);
    }

    #[tokio::test]
    async fn helpers_that_waited_go_on_only_once_the_mac_is_unlocked() {
        let mac = mac().await;
        let locked = mac.tool.locked_use.as_ref().unwrap();
        let caller = |task: &str| Caller {
            task_id: task.into(),
            chat: "telegram:1".into(),
            helper: true,
            call: "{}".into(),
        };
        let notes = NamedApp {
            requested: "Notes".into(),
            running: None,
        };
        let (one, two, three) = (caller("helper-1"), caller("helper-2"), caller("helper-3"));
        let Need::Ask(_) = locked.need(&one, &notes, Request::of("Add"), true).await else {
            panic!("the first asks");
        };
        locked
            .answered(&one, Some(&ApprovalResponse::AllowOnce))
            .await;
        // Allowed, and its call is still on its way.
        let unlocking = async {
            tokio::time::sleep(Duration::from_millis(50)).await;
            locked.begin(&one, None, true).await
        };
        let (second, third, first) = tokio::join!(
            locked.begin(&two, None, true),
            locked.begin(&three, None, true),
            unlocking
        );
        assert_eq!(first, Ok(true));
        assert_eq!((second, third), (Ok(false), Ok(false)));
    }

    #[tokio::test]
    async fn a_no_to_one_helper_is_a_no_to_the_one_that_waited() {
        for (answer, unlocks) in [
            (ApprovalResponse::Deny, false),
            (ApprovalResponse::AllowOnce, true),
        ] {
            let mac = mac().await;
            mac.stuck.store(true, Ordering::SeqCst);
            let locked = mac.tool.locked_use.as_ref().unwrap();
            let caller = |task: &str| Caller {
                task_id: task.into(),
                chat: "telegram:1".into(),
                helper: true,
                call: "{}".into(),
            };
            let (one, two) = (caller("helper-1"), caller("helper-2"));
            let notes = NamedApp {
                requested: "Notes".into(),
                running: None,
            };
            let Need::Ask(_) = locked.need(&one, &notes, Request::of("Add"), true).await else {
                panic!("the first asks");
            };
            let answered = async {
                // The other one waits by now.
                tokio::time::sleep(Duration::from_millis(50)).await;
                locked.answered(&one, Some(&answer)).await;
                locked.begin(&one, None, true).await
            };
            let (second, first) = tokio::join!(locked.begin(&two, None, true), answered);
            assert!(matches!(first, Err(NotRun::Refused(_))), "{first:?}");
            assert!(matches!(second, Err(NotRun::Refused(_))), "{second:?}");
            assert!(matches!(
                locked.need(&two, &notes, Request::of("Add"), true).await,
                Need::Blocked
            ));
            assert_eq!(mac.log().iter().any(|line| line == "unlock"), unlocks);
        }
    }

    #[tokio::test]
    async fn commands_do_not_reach_the_unlocked_screen() {
        let mut mac = mac().await;
        let commands = UnlockedScreen::default();
        mac.tool.locked_use = mac
            .tool
            .locked_use
            .take()
            .map(|locked| locked.with_commands(commands.clone()));
        let sleep = || aidaemon_tools::ExecutionRequest::shell("sleep 9".to_string());

        // One the task started before could use any app: no card meanwhile.
        let (_, running) = commands.start("locked-6-task-1", sleep());
        let run = mac
            .look("locked-6-task-1", Some(ApprovalResponse::AllowOnce))
            .await;
        assert!(run.asked.is_none());
        assert!(run.output.contains("still running"), "{}", run.output);
        drop(running);

        let run = mac
            .look("locked-6-task-1", Some(ApprovalResponse::AllowOnce))
            .await;
        assert!(run.output.contains("AXButton"), "{}", run.output);
        assert!(commands.is_unlocked());
        assert!(commands.start("locked-6-task-2", sleep()).1.is_none());

        mac.tool
            .on_task_end("locked-6-task-1", "telegram:1")
            .await
            .unwrap();
        assert!(!commands.is_unlocked());
    }

    #[tokio::test]
    async fn no_yes_leaves_the_mac_locked() {
        let mac = mac().await;
        let run = mac
            .look("locked-7-task-1", Some(ApprovalResponse::Deny))
            .await;
        assert!(run.asked.is_some());
        // A no holds for the task; another task may ask.
        let run = mac
            .look("locked-7-task-1", Some(ApprovalResponse::AllowOnce))
            .await;
        assert!(run.asked.is_none());
        assert!(run.output.contains("said no"), "{}", run.output);
        assert!(mac.look("locked-7-task-2", None).await.asked.is_some());

        // Nobody but the owner asks the phone.
        let call = json!({"action": "get_app_state", "app": "Calculator"}).to_string();
        for facts in [
            ToolCallContext {
                user_role: Some(UserRole::Guest),
                ..Mac::facts("locked-7-task-3")
            },
            ToolCallContext {
                untrusted_source: true,
                ..Mac::facts("locked-7-task-3")
            },
        ] {
            let run = call_through_kernel(&mac.tool, &call, facts, None)
                .await
                .unwrap();
            assert!(run.asked.is_none());
            assert!(run.output.contains("locked"), "{}", run.output);
        }
        assert!(!mac.log().contains(&"unlock".to_string()));
        assert!(mac.locked.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn the_list_of_apps_says_to_go_on_while_the_phone_can_be_asked() {
        let mac = mac().await;
        let list = async |facts: ToolCallContext| {
            let call = json!({"action": "list_apps"}).to_string();
            call_through_kernel(&mac.tool, &call, facts, None)
                .await
                .unwrap()
        };
        let run = list(Mac::facts("locked-8-task-1")).await;
        assert!(run.asked.is_none(), "the list itself needs no unlock");
        assert!(
            run.output.contains("you can still do this task"),
            "{}",
            run.output
        );

        // Not for a guest, after the owner's no, or with nothing installed.
        let guest = ToolCallContext {
            user_role: Some(UserRole::Guest),
            ..Mac::facts("locked-8-task-1")
        };
        mac.look("locked-8-task-2", Some(ApprovalResponse::Deny))
            .await;
        for facts in [guest, Mac::facts("locked-8-task-2")] {
            let run = list(facts).await;
            assert!(run.output.contains("SCREEN IS LOCKED"), "{}", run.output);
        }
        mac.guard.ready.store(false, Ordering::SeqCst);
        let run = list(Mac::facts("locked-8-task-3")).await;
        assert!(run.output.contains("SCREEN IS LOCKED"), "{}", run.output);
    }

    #[tokio::test]
    async fn an_unlock_that_failed_is_not_asked_about_again_in_its_task() {
        let mac = mac().await;
        mac.stuck.store(true, Ordering::SeqCst);
        let run = mac
            .look("locked-9-task-1", Some(ApprovalResponse::AllowOnce))
            .await;
        assert!(run.asked.is_some());
        assert!(run.output.contains("did not unlock"), "{}", run.output);
        let run = mac
            .look("locked-9-task-1", Some(ApprovalResponse::AllowOnce))
            .await;
        assert!(run.asked.is_none(), "one card per task");
        assert!(run.output.contains("but that failed"), "{}", run.output);
        // The owner's next message is another task.
        assert!(mac.look("locked-9-task-2", None).await.asked.is_some());
    }

    #[tokio::test]
    async fn touching_the_mac_ends_it_for_the_task() {
        let mac = mac().await;
        mac.look("locked-10-task-1", Some(ApprovalResponse::AllowOnce))
            .await;
        *mac.ended.lock().unwrap() = Some(Ended::LocalInput);
        let run = mac
            .look("locked-10-task-1", Some(ApprovalResponse::AllowOnce))
            .await;
        assert!(run.asked.is_none());
        assert!(run.output.contains("is using it"), "{}", run.output);
        assert!(mac.locked.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn a_cover_that_failed_is_not_asked_about_again_but_an_idle_task_is() {
        let mac = mac().await;
        for (ended, asks) in [(Ended::Fault, false), (Ended::Idle, true)] {
            *mac.ended.lock().unwrap() = None;
            let task = format!("{ended:?}");
            mac.look(&task, Some(ApprovalResponse::AllowOnce)).await;
            // The cover has the Mac locked before anyone hears why.
            *mac.ended.lock().unwrap() = Some(ended);
            mac.locked.store(true, Ordering::SeqCst);
            let run = mac.look(&task, None).await;
            assert_eq!(run.asked.is_some(), asks, "{ended:?}: {}", run.output);
            assert!(mac.locked.load(Ordering::SeqCst));
            mac.tool.on_task_end(&task, "telegram:1").await.unwrap();
        }
    }

    /// Live 2026-12-22: a card waited until the Mac locked itself, the next
    /// call had a key a batch does not take, and the model heard only that
    /// the Mac was locked. The same call again got that answer replayed.
    #[tokio::test]
    async fn a_call_that_cannot_run_says_why_and_may_be_made_again() {
        use aidaemon_tools::OutcomeTool as _;
        let mac = mac().await;
        let through = async |call: serde_json::Value| {
            call_through_kernel(
                &mac.tool,
                &call.to_string(),
                Mac::facts("locked-12-task-1"),
                None,
            )
            .await
            .unwrap()
        };
        let run = through(json!({"action": "batch", "app": "Calculator", "actions": [
            {"action": "press_key", "key": "Command+w"},
            {"action": "type_text", "text": "https://example.invalid/"},
        ]}))
        .await;
        assert!(run.asked.is_none());
        assert!(
            run.output.contains("cannot be in a batch"),
            "{}",
            run.output
        );

        let run = through(json!({"action": "get_app_state", "app": "Terminal"})).await;
        assert!(run.asked.is_none());
        assert!(run.output.contains("Terminal"), "{}", run.output);

        let call = json!({"action": "batch", "app": "Calculator", "actions": []}).to_string();
        let outcome = mac
            .tool
            .execute(&call, &Mac::facts("locked-12-task-1"))
            .await
            .unwrap();
        assert_eq!(
            outcome.metadata.outcome_status,
            Some(aidaemon_tools::semantics::ToolOutcomeStatus::FailedRetryable)
        );
        assert!(mac.locked.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn until_it_is_turned_on_nothing_changes() {
        let mac = mac().await;
        mac.guard.ready.store(false, Ordering::SeqCst);
        let run = mac.look("locked-13-task-2", None).await;
        assert!(run.asked.is_none());
        assert!(run.output.contains("SCREEN IS LOCKED"), "{}", run.output);
        assert_eq!(mac.log(), Vec::<String>::new());
    }

    #[test]
    fn terminals_passwords_and_aidaemon_itself_are_never_used() {
        for app in [
            "com.apple.Terminal",
            "com.apple.keychainaccess",
            "ai.aidaemon.app",
        ] {
            assert!(is_prohibited_while_locked(app), "{app}");
        }
        assert!(!is_prohibited_while_locked("com.apple.calculator"));
    }

    /// The real cover protocol, with scripts for the cover and the wake.
    #[cfg(unix)]
    #[tokio::test]
    async fn nothing_unlocks_without_the_cover() {
        use std::os::unix::fs::PermissionsExt;
        static LOCKED: AtomicBool = AtomicBool::new(true);
        static SUBMITTED: AtomicBool = AtomicBool::new(false);
        static PREPARED: AtomicBool = AtomicBool::new(false);
        static ROUSED: AtomicBool = AtomicBool::new(false);
        let dir = tempfile::tempdir().unwrap();
        let script = |name: &str, body: &str| {
            let path = dir.path().join(name);
            std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
            std::fs::set_permissions(&path, PermissionsExt::from_mode(0o755)).unwrap();
            path
        };
        let log = Log::default();
        let guard = FakeGuard {
            log: log.clone(),
            ready: AtomicBool::new(true),
        };
        let woke = dir.path().join("woke");
        let ended = dir.path().join("ended");
        let mut screen = CoverScreen {
            cover: script("none", "echo 'cannot cover: no display'"),
            wake: (
                script("wake", "touch \"$1\""),
                vec![woke.display().to_string()],
            ),
            rouse: || {
                std::thread::sleep(Duration::from_millis(200));
                assert!(!PREPARED.load(Ordering::SeqCst), "a yes waits for it");
                ROUSED.store(true, Ordering::SeqCst);
            },
            roused: std::sync::Mutex::default(),
            prepare: || {
                assert!(!SUBMITTED.load(Ordering::SeqCst));
                PREPARED.store(true, Ordering::SeqCst);
            },
            submit: || {
                SUBMITTED.store(true, Ordering::SeqCst);
                LOCKED.store(false, Ordering::SeqCst);
                Ok(())
            },
            is_locked: || LOCKED.load(Ordering::SeqCst),
        };
        screen.asked();
        let why = screen.open(&guard).await.err().unwrap();
        assert!(ROUSED.load(Ordering::SeqCst));
        assert!(why.contains("could not be covered"), "{why}");
        assert!(!woke.exists(), "macOS is never asked");
        assert!(!SUBMITTED.load(Ordering::SeqCst));
        assert_eq!(*log.lock().unwrap(), ["revoke"]);

        // Up, then its pipe closes with the task's end.
        screen.cover = script(
            "cover",
            &format!("echo covered\ncat > '{}'", ended.display()),
        );
        let open = screen.open(&guard).await.unwrap();
        assert!(PREPARED.load(Ordering::SeqCst));
        assert!(SUBMITTED.load(Ordering::SeqCst));
        for _ in 0..200 {
            if woke.exists() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        assert!(woke.exists());
        assert_eq!(open.ended(), None);
        open.acted();
        drop(open);
        for _ in 0..200 {
            if std::fs::read(&ended).is_ok_and(|bytes| bytes.ends_with(b"e")) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        let told = std::fs::read(&ended).unwrap();
        assert!(told.contains(&b'a') && told.ends_with(b"e"), "{told:?}");
    }
}

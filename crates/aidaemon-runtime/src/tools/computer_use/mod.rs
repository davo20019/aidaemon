#![allow(clippy::items_after_test_module)]

use std::path::PathBuf;
use std::sync::Arc;

use async_trait::async_trait;
use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::settings::{ComputerUseConfig, VisionConfig};
use crate::tools::traits::{
    Tool, ToolCallContext, ToolCallMetadata, ToolCallOutcome, ToolCallSemantics, ToolCapabilities,
    ToolMutationEffects, ToolRole, ToolTargetHintKind,
};
use aidaemon_channels::attachments::save_tool_observation_image;
use aidaemon_channels::hub::{MediaKind, MediaMessage};
use aidaemon_events::{Event, EventStore, EventType};
use aidaemon_providers::routing::ProviderKind;
use aidaemon_tools::semantics::ApprovalResponse;

mod approvals;
mod batch;
pub mod cache;
pub mod capability;
#[allow(clippy::too_many_arguments)]
pub mod harness;
#[cfg(all(target_os = "macos", feature = "computer_use-macos"))]
pub mod live_desktop;
pub mod locked_use;
#[cfg(all(target_os = "macos", feature = "computer_use-macos"))]
pub mod macos;
mod mock;
pub mod pin_registry;
mod policy;
mod seats;
mod sequence;
mod telemetry;
pub mod types;
pub mod words;

#[cfg(test)]
mod tests;

use approvals::ApprovalState;
use cache::SnapshotCache;
use capability::pick_capable_model;
use harness::{ComputerHarness, HarnessRequestContext};
use locked_use::{Caller, LockedUse, NamedApp, Need, NotRun, Request};
use pin_registry::ComputerUsePinRegistry;
use policy::{ActionClass, ComputerActionKind, classify_target, is_prohibited_bundle};
use telemetry::{ActionLog, ActionRecord, ElementTarget, MutationBudget, SessionTelemetry};
use types::{
    AppSnapshot, ElementBounds, IndexedElement, format_condensed_refresh, format_full_tree,
};

const TOOL_NAME: &str = "computer_use";

/// A computer_use call's card, and what the owner's approval of it covers.
struct CuApprovalNeed {
    request: aidaemon_core::OwnerApprovalRequest,
    /// The per-app approval asked for: its one-call subject and, when the
    /// app is already running, its bundle id (which a session approval
    /// covers).
    app: Option<(String, Option<String>)>,
    /// The one-call subject of the consequential action asked for.
    consequential: Option<String>,
}

impl CuApprovalNeed {
    /// What the owner may grant on this card, from the need's typed parts
    /// (never its warning text): a consequential action, or an app not yet
    /// running (no bundle id to grant), covers this call once; operating a
    /// running app may be allowed for the session, for that app.
    fn grant_offer(&self) -> aidaemon_tools::semantics::GrantOffer {
        use aidaemon_tools::semantics::{GrantOffer, GrantScope};
        if self.consequential.is_some() {
            return GrantOffer::exact_call_once();
        }
        match &self.app {
            Some((_, Some(bundle_id))) => GrantOffer::session(GrantScope::AppTarget {
                app: bundle_id.clone(),
            }),
            _ => GrantOffer::exact_call_once(),
        }
    }
}

/// What a call's target means for the owner's card.
enum TargetClass {
    /// The call fails before any approval (a missing argument, a stale or
    /// prohibited target), so nothing is asked.
    NoAsk,
    /// A consequential action, with the label the owner sees.
    Consequential(String),
    /// Anything else: at most the per-app approval.
    Other,
}

/// The running app `app` names: an exact name or bundle id, else the first
/// name containing it.
fn match_app<'a>(apps: &'a [types::AppInfo], app: &str) -> Option<&'a types::AppInfo> {
    let needle = app.trim();
    // One copy of several, by the pid `list_apps` shows.
    if let Ok(pid) = needle.parse::<i32>() {
        return apps.iter().find(|a| a.pid == pid);
    }
    apps.iter()
        .find(|a| a.bundle_id.eq_ignore_ascii_case(needle) || a.name.eq_ignore_ascii_case(needle))
        .or_else(|| {
            apps.iter().find(|a| {
                a.name
                    .to_ascii_lowercase()
                    .contains(&needle.to_ascii_lowercase())
            })
        })
}

/// The one-call subject of a consequential action: the app, the label the
/// owner saw, and a digest of the exact call (its target, text and value).
/// The owner's label for a click at a point: no element names its target.
fn coordinate_click_label(args: &Value) -> String {
    let x = args.get("x").and_then(Value::as_f64).unwrap_or_default();
    let y = args.get("y").and_then(Value::as_f64).unwrap_or_default();
    format!("Click at ({x}, {y}), where the app under the point cannot be identified")
}

fn consequential_subject(bundle_id: &str, label: &str, args: &Value) -> String {
    use sha2::{Digest, Sha256};
    let exact: Vec<Value> = [
        "action",
        "app",
        "snapshot_generation",
        "element_index",
        "element_title",
        "element_role",
        "occurrence",
        "x",
        "y",
        "text",
        "key",
        "value",
    ]
    .iter()
    .map(|field| args.get(*field).cloned().unwrap_or(Value::Null))
    .collect();
    let digest = hex::encode(Sha256::digest(Value::Array(exact).to_string().as_bytes()));
    format!(
        "computer_use consequential {bundle_id}: {label} [call {}]",
        &digest[..16]
    )
}

#[derive(Default)]
struct PendingActionMeta {
    mutation_budget: Option<MutationBudget>,
    element_target: ElementTarget,
    click_method: Option<String>,
}

pub struct ComputerUseTool {
    config: ComputerUseConfig,
    vision: VisionConfig,
    inbox_dir: PathBuf,
    harness: Arc<dyn ComputerHarness>,
    /// What each agent sees and does, apart.
    seats: seats::Seats,
    /// The owner's approvals the agent kernel delivered (`record_owner_answer`).
    approval_state: ApprovalState,
    /// How many calls may have sent input, whatever became of them.
    made: std::sync::atomic::AtomicU64,
    pins: ComputerUsePinRegistry,
    media_tx: mpsc::Sender<MediaMessage>,
    session_telemetry: SessionTelemetry,
    /// Per-task signature of the last element-targeted mutation, to flag an
    /// immediate exact repeat (e.g. clicking a Like/toggle twice) that could
    /// undo the first action. Cleared by any other action (observation included).
    last_mutation_sig: tokio::sync::Mutex<std::collections::HashMap<String, String>>,
    /// Optional events store: when present, every action is also persisted as a
    /// structured event so the full trajectory (incl. click_method/outcome/
    /// timing) is auditable from the DB, not only from stdout logs.
    events: Option<Arc<EventStore>>,
    /// Unlocking the Mac from the owner's phone, when it is on.
    locked_use: Option<LockedUse>,
}

const DUPLICATE_MUTATION_CAUTION: &str = "\n[NOTE] This repeats your previous action on the same \
target with no get_app_state in between. If the first one already worked, doing it again may UNDO \
it (e.g. toggle a Like off). Call get_app_state to check the current state before repeating.";

const NO_VISIBLE_CHANGE_NOTICE: &str = "\n[VERIFY] The accessibility state did not change after \
this click — it may NOT have taken effect (e.g. the click hit the wrong sub-element, the control \
needs a hover/second step, or the page had not updated). Do NOT assume success: re-read with \
get_app_state (or a screenshot) and confirm the intended change before reporting done.";

const COORDINATE_UNVERIFIED_NOTICE: &str = "\n[UNVERIFIED] This was a COORDINATE click at a raw \
point — there is no element identity, so the harness CANNOT tell whether it hit the target or \
empty space. It is NOT confirmed. Before reporting done, take a fresh screenshot and confirm the \
intended visual change actually happened (e.g. the Like heart is now filled/red, the count went \
up). If the target has a stable element_title (check get_app_state), prefer clicking by title \
instead — those clicks ARE auto-verified.";

/// Whether two element bounds denote the same on-screen control — their centers
/// fall within a small tolerance. Used to re-identify a clicked element after a
/// re-render, where indices change but on-screen position does not. `None` bounds
/// on either side conservatively match: prefer flagging a possible no-op over
/// silently missing one (a missed no-op lets the model claim false success).
fn bounds_match(a: Option<ElementBounds>, b: Option<ElementBounds>) -> bool {
    const TOLERANCE: f64 = 24.0;
    match (a, b) {
        (Some(a), Some(b)) => {
            let acx = a.x + a.width / 2.0;
            let acy = a.y + a.height / 2.0;
            let bcx = b.x + b.width / 2.0;
            let bcy = b.y + b.height / 2.0;
            (acx - bcx).abs() <= TOLERANCE && (acy - bcy).abs() <= TOLERANCE
        }
        _ => true,
    }
}

/// What an action that went through did: input the app took, and the app
/// state read back after it, so a planned check is proven by the same call.
/// A coordinate click proves no look: it needs its own.
fn input_receipt(unverified: bool) -> ToolCallSemantics {
    let effects = ToolMutationEffects::UNSPECIFIED.union(ToolMutationEffects::DESKTOP_INPUT);
    if unverified {
        ToolCallSemantics::mutation_with(effects)
    } else {
        ToolCallSemantics::observation_and_mutation_with(effects)
    }
}

/// Default guidance for results without a verified batch readback. The
/// observed derailment was the model *narrating* its next click as a code
/// comment via edit_file (and grepping saved result files) instead of emitting
/// the actual call — this reminds it that only a computer_use call does anything.
const GUI_TASK_ANCHOR: &str = "\n[NEXT] If this fresh observation verifies the requested result, \
report it now. A coordinate click still needs a separate visual check. If more GUI work is needed, \
make a computer_use call: keys and text in one batch (to open a new chat or document and write in it: Command+n, type_text, \
then Return only to send), with reply (your final answer, and expect for a display) when it \
finishes the request; click by the exact element_title and occurrence when available. Never use \
files, shell commands or comments to perform GUI actions or inspect saved results.";

/// Which desktop a [`ComputerUseTool`] drives. The caller picks it; no
/// cargo feature swaps one for the other.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Desktop {
    /// The real desktop where this build can drive one (macOS with the
    /// `computer_use-macos` feature); a scripted one elsewhere.
    Real,
    /// A scripted Calculator that never touches the screen, for tests.
    Scripted,
}

impl Desktop {
    /// The harness this choice drives.
    pub fn harness(self, config: &ComputerUseConfig) -> Arc<dyn ComputerHarness> {
        match self {
            #[cfg(all(target_os = "macos", feature = "computer_use-macos"))]
            Desktop::Real => Arc::new(macos::MacOsHarness::new(config.clone())),
            #[cfg(not(all(target_os = "macos", feature = "computer_use-macos")))]
            Desktop::Real => Arc::new(mock::MockHarness::new(config.clone())),
            Desktop::Scripted => Arc::new(mock::MockHarness::new(config.clone())),
        }
    }
}

impl ComputerUseTool {
    pub fn new(
        config: ComputerUseConfig,
        vision: VisionConfig,
        inbox_dir: PathBuf,
        media_tx: mpsc::Sender<MediaMessage>,
        events: Option<Arc<EventStore>>,
        desktop: Desktop,
    ) -> Self {
        let harness = desktop.harness(&config);

        Self {
            config,
            vision,
            inbox_dir,
            harness,
            seats: Default::default(),
            approval_state: ApprovalState::new(),
            made: Default::default(),
            pins: ComputerUsePinRegistry::shared(),
            media_tx,
            session_telemetry: SessionTelemetry::default(),
            last_mutation_sig: tokio::sync::Mutex::new(std::collections::HashMap::new()),
            events,
            locked_use: None,
        }
    }

    /// Ask the owner's phone to unlock the Mac when a call finds it locked.
    pub fn with_locked_use(mut self, locked_use: LockedUse) -> Self {
        self.locked_use = Some(locked_use);
        self
    }

    /// Locked use, for a call it can be used for: anything but the list of
    /// apps, which can be read while the Mac is locked.
    fn locked_use_for(&self, args: &Value) -> Option<&LockedUse> {
        let list = ComputerActionKind::ListApps;
        let action = args.get("action").and_then(Value::as_str)?;
        (ComputerActionKind::parse(action).ok()? != list)
            .then_some(self.locked_use.as_ref())
            .flatten()
    }

    /// Only the owner's own work may ask their phone.
    fn may_ask_phone(facts: &ToolCallContext) -> bool {
        facts.user_role == Some(aidaemon_tools::semantics::UserRole::Owner)
            && !facts.untrusted_source
    }

    /// What is wrong with a call `owner_approval_need` had no card for, so
    /// that the model corrects it instead of hearing only of the lock.
    async fn why_not_asked(&self, args: &Value, facts: &ToolCallContext) -> Option<String> {
        let action = args.get("action").and_then(Value::as_str)?;
        let action = match ComputerActionKind::parse(action) {
            Ok(action) => action,
            Err(why) => return Some(why),
        };
        if action == ComputerActionKind::Batch
            && let Err(why) = batch::mutation_count(args)
        {
            return Some(why);
        }
        if let Err(why) = self.image_model(facts, args, action) {
            return Some(why);
        }
        let app = match self.sticky_app(args).await {
            Ok(app) => app,
            Err(why) => return Some(why),
        };
        let apps = self.harness.list_apps().await.ok()?;
        let Some(running) = match_app(&apps, &app) else {
            return Some(policy::no_running_app_message(&app));
        };
        if policy::is_prohibited_while_locked(&running.bundle_id) {
            return Some(format!(
                "{} may not be used while the Mac is locked: tell the owner.",
                running.name
            ));
        }
        let ctx = Self::parse_context(facts).ok()?;
        matches!(
            self.target_class(action, args, &ctx, running).await,
            TargetClass::NoAsk
        )
        .then(|| {
            "Its target is missing, out of date or not allowed. Call get_app_state first and \
             use its snapshot_generation."
                .to_string()
        })
    }

    fn caller(facts: &ToolCallContext, args: &Value) -> Caller {
        Caller {
            // As `parse_context` has it.
            task_id: facts.task_id.clone().unwrap_or_else(|| "default".into()),
            chat: facts.grants_session().to_string(),
            helper: facts.grants_session() != facts.session_id,
            call: batch::alone(args).as_ref().unwrap_or(args).to_string(),
        }
    }

    /// Persist one action as a structured DecisionPoint event (decision_type
    /// "computer_use_action") so the full trajectory — including click_method,
    /// outcome and timing that stdout-only `log_action` carries — is queryable
    /// from the events store. No-op when no events store is wired in (tests).
    #[allow(clippy::too_many_arguments)]
    async fn record_action_event(
        &self,
        session_id: &str,
        task_id: &str,
        action: &str,
        app: &str,
        success: bool,
        error: Option<&str>,
        click_method: Option<&str>,
        duration_ms: u64,
        is_mutation: bool,
        target: &ElementTarget,
    ) {
        let Some(events) = &self.events else {
            return;
        };
        if session_id.is_empty() {
            return;
        }
        let data = json!({
            "decision_type": "computer_use_action",
            "name": TOOL_NAME,
            "task_id": task_id,
            "action": action,
            "app": app,
            "outcome": if success { "ok" } else { "error" },
            "error": error,
            "click_method": click_method,
            "duration_ms": duration_ms,
            "is_mutation": is_mutation,
            "target": {
                "index": target.index,
                "title": target.title,
                "role": target.role,
            },
        });
        if let Err(e) = events
            .append(Event::new(session_id, EventType::DecisionPoint, data))
            .await
        {
            tracing::warn!(error = %e, "failed to persist computer_use action event");
        }
    }

    /// Flag (don't block) an exact repeat of an element-targeted mutation with no
    /// observation in between — the pattern that can silently undo a toggle. Any
    /// other action (or an observation) resets the streak for the task.
    async fn duplicate_mutation_caution(
        &self,
        task_id: &str,
        is_mutation: bool,
        element_target: &ElementTarget,
        args: &Value,
    ) -> bool {
        let mut last = self.last_mutation_sig.lock().await;
        // Only element-targeted mutations are toggle-prone; everything else
        // (observations, press_key, page scrolls) resets the streak.
        if !is_mutation || element_target.index.is_none() {
            last.remove(task_id);
            return false;
        }
        let action = args.get("action").and_then(|v| v.as_str()).unwrap_or("");
        let value = args.get("value").and_then(|v| v.as_str()).unwrap_or("");
        let text = args.get("text").and_then(|v| v.as_str()).unwrap_or("");
        let sig = format!(
            "{action}|{:?}|{}|{value}|{text}",
            element_target.index,
            element_target.title.as_deref().unwrap_or("")
        );
        let repeat = last.get(task_id) == Some(&sig);
        last.insert(task_id.to_string(), sig);
        repeat
    }

    /// The running call's seat.
    fn seat(&self) -> Arc<seats::Seat> {
        seats::current().unwrap_or_default()
    }

    async fn clear_pending_meta(&self) {
        *self.seat().pending.lock().await = PendingActionMeta::default();
    }

    async fn set_element_target(&self, element: Option<&IndexedElement>, index: Option<u32>) {
        let seat = self.seat();
        let mut meta = seat.pending.lock().await;
        meta.element_target = element_target_from(element, index);
    }

    async fn set_click_method(&self, method: &'static str) {
        self.seat().pending.lock().await.click_method = Some(method.to_string());
    }

    async fn take_pending_meta(&self) -> PendingActionMeta {
        std::mem::take(&mut *self.seat().pending.lock().await)
    }

    fn parse_provider_kind(facts: &ToolCallContext) -> ProviderKind {
        facts
            .provider_kind
            .as_deref()
            .and_then(|raw| match raw {
                "OpenaiCompatible" => Some(ProviderKind::OpenaiCompatible),
                "Anthropic" => Some(ProviderKind::Anthropic),
                "OpenaiChatgpt" => Some(ProviderKind::OpenaiChatgpt),
                "None" => Some(ProviderKind::None),
                "GoogleGenai" => Some(ProviderKind::GoogleGenai),
                "XaiNative" => Some(ProviderKind::XaiNative),
                _ => None,
            })
            .unwrap_or(ProviderKind::OpenaiCompatible)
    }

    /// Observations are negotiated per call. Only images need a vision model.
    /// Plain accessibility works with any provider that can issue a tool call.
    fn image_model(
        &self,
        facts: &ToolCallContext,
        args: &Value,
        action: ComputerActionKind,
    ) -> Result<Option<String>, String> {
        let visual = action == ComputerActionKind::Screenshot
            || (action == ComputerActionKind::Click
                && (args.get("x").is_some_and(Value::is_number)
                    || args.get("y").is_some_and(Value::is_number)));
        let requested = args
            .get("observe")
            .and_then(Value::as_str)
            .unwrap_or("auto");
        match requested {
            "changes"
                if matches!(
                    action,
                    ComputerActionKind::GetAppState | ComputerActionKind::Batch
                ) =>
            {
                required_generation(args)?;
                return Ok(None);
            }
            // Only those two compare with an earlier state; any other step
            // shows the state it left.
            "changes" if !visual => return Ok(None),
            "tree" if visual => {
                return Err(
                    "Screenshots and coordinate clicks require a visual observation".into(),
                );
            }
            "tree" => return Ok(None),
            "auto" | "image" | "changes" => (),
            _ => {
                return Err("Use auto, tree, changes or image".into());
            }
        }
        // The SDK encodes the result for the model that made this call. A
        // vision-capable fallback cannot see a text model's current frame.
        let chain = facts.model.as_slice();
        let model = pick_capable_model(chain, &self.vision, Self::parse_provider_kind(facts));
        match model {
            Ok(model) => Ok(Some(model)),
            // A screenshot still goes to the owner.
            Err(_)
                if requested == "auto"
                    && (!visual || action == ComputerActionKind::Screenshot) =>
            {
                Ok(None)
            }
            Err(_) => Err("This action needs image support. Use get_app_state with observe=tree and target accessible elements.".into())
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn ensure_action_approvals(
        &self,
        ctx: &HarnessRequestContext,
        args: &Value,
        requested_app: &str,
        action: ComputerActionKind,
        bundle_id: Option<&str>,
        app_name: Option<&str>,
        action_class: ActionClass,
        summary: Option<&str>,
    ) -> Result<(), String> {
        let observation = matches!(
            action,
            ComputerActionKind::GetAppState
                | ComputerActionKind::ListApps
                | ComputerActionKind::Screenshot
        );
        // One combined per-app approval (inspect + control) — the user is asked
        // once per app, not once per scope or per session.
        if let (Some(bundle_id), Some(app_name)) = (bundle_id, app_name) {
            if is_prohibited_bundle(bundle_id) {
                return Err(format!(
                    "App '{app_name}' ({bundle_id}) is blocked by policy"
                ));
            }
            let phone_allowed = match &self.locked_use {
                Some(locked) => locked.covers(&ctx.task_id, bundle_id, requested_app).await,
                None => None,
            };
            match phone_allowed {
                Some(true) => {}
                Some(false) => {
                    return Err(format!(
                        "The Mac is unlocked for this task only to use the apps the owner's \
                         phone approved, and '{app_name}' is not one of them"
                    ));
                }
                None if sequence::allowed(bundle_id) => {}
                None => {
                    self.approval_state
                        .ensure_app(
                            &self.config,
                            &ctx.session_id,
                            bundle_id,
                            app_name,
                            requested_app,
                        )
                        .await?;
                    sequence::allow(bundle_id);
                }
            }
        }

        if action_class == ActionClass::Consequential {
            let label = summary.unwrap_or("consequential desktop action");
            let subject = consequential_subject(bundle_id.unwrap_or(""), label, args);
            self.approval_state
                .ensure_consequential(&ctx.session_id, &subject)?;
        }

        if !observation {
            let amount = if action == ComputerActionKind::Batch {
                // Counted when its input begins (`dispatch_batch`).
                batch::mutation_count(args)?
            } else {
                self.input_begins();
                1
            };
            let budget = self
                .approval_state
                .reserve_mutations(&ctx.task_id, &self.config, amount)
                .await?;
            self.seat().pending.lock().await.mutation_budget = Some(budget);
        }
        Ok(())
    }

    fn parse_context(facts: &ToolCallContext) -> Result<HarnessRequestContext, String> {
        let session_id = facts.session_id.clone();
        if session_id.is_empty() {
            return Err("computer_use actions require a session id".to_string());
        }
        let task_id = facts
            .task_id
            .clone()
            .unwrap_or_else(|| "default".to_string());
        Ok(HarnessRequestContext {
            task_id,
            session_id,
            capture_image: false,
            image_required: false,
            target: None,
        })
    }

    /// Stamp the screen-lock state onto an observation result. Reads and
    /// screenshots succeed while locked, so without this banner the model
    /// builds a picture of a working session and only hits the lock when its
    /// first click bounces — then tends to route around the error instead of
    /// telling the user (live 2026-07-12).
    fn apply_lock_banner(text: String, locked: bool) -> String {
        if !locked {
            return text;
        }
        format!(
            "⚠ SCREEN IS LOCKED: macOS routes all keyboard/mouse input to the lock \
             screen, so clicks and typing CANNOT work in any app until the user \
             unlocks the Mac. Do not attempt input actions and do not try to work \
             around the lock with other tools (AppleScript/System Events is equally \
             blocked). Stop and tell the user to unlock, then retry.\n\n{text}"
        )
    }

    async fn build_outcome(
        &self,
        text: String,
        snapshot: AppSnapshot,
        ctx: &HarnessRequestContext,
        deliver: bool,
    ) -> Result<ToolCallOutcome, String> {
        self.observation_outcome(text, snapshot, ctx, deliver, GUI_TASK_ANCHOR)
            .await
    }

    async fn observation_outcome(
        &self,
        text: String,
        snapshot: AppSnapshot,
        ctx: &HarnessRequestContext,
        deliver: bool,
        guidance: &'static str,
    ) -> Result<ToolCallOutcome, String> {
        use aidaemon_events::conversation::{AttachmentProvenance, MessageAttachment};
        let locked = self.harness.screen_is_locked();
        let text = Self::apply_lock_banner(text, locked);
        let guidance = if locked { GUI_TASK_ANCHOR } else { guidance };
        let mut metadata = ToolCallMetadata::default();
        // The page that was read, so a check of that page is proven by it.
        if let Some(page) = snapshot.page.as_deref() {
            metadata.semantics = std::mem::take(&mut metadata.semantics)
                .with_target_hint(ToolTargetHintKind::Url, page);
        }
        if !snapshot.png.is_empty() {
            if deliver || self.config.mirror_screenshots_to_channel {
                let _ = self
                    .media_tx
                    .send(MediaMessage {
                        session_id: ctx.session_id.clone(),
                        kind: MediaKind::Photo {
                            data: snapshot.png.clone(),
                        },
                        caption: format!("Screenshot of {}", snapshot.app_name),
                        result_tx: None,
                    })
                    .await;
            }
            let attachment = if deliver || ctx.task_id == "default" {
                save_tool_observation_image(
                    &self.inbox_dir,
                    &snapshot.png,
                    "screenshot.png",
                    "image/png",
                    TOOL_NAME,
                )
                .map_err(|e| format!("Screenshot captured but failed to save: {e}"))?
            } else {
                let size_bytes = snapshot.png.len() as u64;
                let resource_id = self
                    .pins
                    .stage_frame(&ctx.task_id, &ctx.session_id, snapshot.png)
                    .await?;
                MessageAttachment {
                    resource_id: Some(resource_id),
                    filename: "screenshot.png".into(),
                    mime_type: "image/png".into(),
                    provenance: AttachmentProvenance::ToolObservation,
                    source_tool: Some(TOOL_NAME.into()),
                    size_bytes,
                    ..Default::default()
                }
            };
            metadata.attachments.push(attachment);
        }
        Ok(ToolCallOutcome {
            output: format!("{text}{guidance}"),
            metadata,
            finish: None,
        })
    }

    async fn dispatch(
        &self,
        args: &Value,
        facts: &ToolCallContext,
    ) -> Result<ToolCallOutcome, String> {
        let action_raw = args
            .get("action")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "Missing required parameter: action".to_string())?;
        let action = ComputerActionKind::parse(action_raw)?;

        if action == ComputerActionKind::ListApps {
            self.harness.check_permissions()?;
            let apps = self.harness.list_apps().await?;
            let mut lines = String::from("Running apps:\n");
            for app in apps {
                lines.push_str(&format!(
                    "- {} ({}) pid={}\n",
                    app.name, app.bundle_id, app.pid
                ));
            }
            let locked = self.harness.screen_is_locked();
            // The list is often a task's first look: it must not send the
            // model away from a Mac the owner's phone can unlock.
            if locked
                && Self::may_ask_phone(facts)
                && let Some(phone) = &self.locked_use
                && phone
                    .can_ask(facts.task_id.as_deref().unwrap_or("default"))
                    .await
            {
                return Ok(ToolCallOutcome::from_output(format!(
                    "The screen is locked, and you can still do this task: make the call for the \
                     app you need now, get_app_state or launch_app. It asks the owner's phone to \
                     unlock the Mac for this task and goes on once they approve. Do not tell the \
                     owner to unlock it, and do not work without the app.\n\n{lines}"
                )));
            }
            return Ok(ToolCallOutcome::from_output(Self::apply_lock_banner(
                lines, locked,
            )));
        }

        let mut ctx = Self::parse_context(facts)?;
        self.approval_state
            .bind_grant_session(&ctx.session_id, facts.grants_session());
        self.harness.check_permissions()?;
        if let Some(model) = self.image_model(facts, args, action)? {
            self.harness.check_capture_permission()?;
            self.pins.pin(ctx.task_id.clone(), model).await;
            ctx.capture_image = true;
            ctx.image_required = action == ComputerActionKind::Screenshot
                || args.get("observe").and_then(Value::as_str) == Some("image");
        } else if action == ComputerActionKind::Screenshot {
            self.harness.check_capture_permission()?;
        }

        let seat = self.seats.of(&ctx.session_id);
        match action {
            ComputerActionKind::Batch => match self.dispatch_sequence(args, facts).await {
                Some(result) => result,
                None => self.dispatch_batch(args, &ctx).await,
            },
            ComputerActionKind::GetAppState => {
                let app = self.sticky_app(args).await?;
                let resolved = self.resolve_app(&app).await?;
                ctx.target = Some(resolved.clone());
                self.ensure_action_approvals(
                    &ctx,
                    args,
                    &app,
                    action,
                    Some(&resolved.bundle_id),
                    Some(&resolved.name),
                    ActionClass::Observation,
                    None,
                )
                .await?;
                let mut cache = seat.cache.lock().await;
                let before = if args["observe"] == "changes" {
                    let key = self.snapshot_key(&resolved.bundle_id, &ctx);
                    let generation = required_generation(args)?;
                    if cache.current_generation(&key) != Some(generation) {
                        return Err("Changes require the exact latest snapshot_generation. Use observe=tree to refresh.".into());
                    }
                    cache.invalidate(&key)
                } else {
                    None
                };
                let snapshot = self.harness.get_app_state(&app, &ctx, &mut cache).await?;
                let text = match before {
                    Some(before) => types::format_changes(&before, &snapshot),
                    None => format_full_tree(&snapshot),
                };
                // A deliberate post-click observation: the model re-read the
                // screen, so any outstanding unverified coordinate click is now
                // its to confirm from this fresh state.
                if !snapshot.png.is_empty() {
                    self.pins
                        .clear_unverified_coordinate_click(&ctx.task_id)
                        .await;
                }
                self.build_outcome(text, snapshot, &ctx, false).await
            }
            ComputerActionKind::Screenshot => {
                // A screenshot is a pure observation: capture the image only and
                // deliver it to the chat (and attach it for the model). It must
                // NOT advance the element generation, and it reports the current
                // cached snapshot_generation so the model keeps using the right
                // value — silently bumping it here used to make every
                // post-screenshot mutation fail as stale.
                let app = self.sticky_app(args).await?;
                let resolved = self.resolve_app(&app).await?;
                ctx.target = Some(resolved.clone());
                self.ensure_action_approvals(
                    &ctx,
                    args,
                    &app,
                    action,
                    Some(&resolved.bundle_id),
                    Some(&resolved.name),
                    ActionClass::Observation,
                    None,
                )
                .await?;
                let snapshot = self.harness.capture_screenshot(&resolved).await?;
                let generation_hint = {
                    let cache = seat.cache.lock().await;
                    let key = self.snapshot_key(&resolved.bundle_id, &ctx);
                    match cache.current_generation(&key) {
                        Some(g) => format!(
                            " Current snapshot_generation={g} — reuse it for your next click/type \
                             (a screenshot does not change it); call get_app_state only if the UI \
                             has changed."
                        ),
                        None => " No snapshot captured yet — call get_app_state to get element \
                                 indices before any click/type."
                            .to_string(),
                    }
                };
                let text = format!(
                    "Screenshot of {} ({}), window \"{}\", captured and sent to the chat.{}{}",
                    snapshot.app_name,
                    snapshot.bundle_id,
                    snapshot.window_title,
                    if ctx.capture_image {
                        ""
                    } else {
                        " The owner has it; this model cannot see images, so read the app with \
                         get_app_state before you say what it shows."
                    },
                    generation_hint
                );
                // A deliberate re-look after a click: the model now has fresh
                // pixels to confirm the intended change; clear the unverified
                // coordinate-click flag.
                if ctx.capture_image && !snapshot.png.is_empty() {
                    self.pins
                        .clear_unverified_coordinate_click(&ctx.task_id)
                        .await;
                }
                self.build_outcome(text, snapshot, &ctx, true).await
            }
            ComputerActionKind::ActivateApp => {
                let app = self.sticky_app(args).await?;
                // Optional: activation has no element target, and it is often
                // the first action on an app — before any get_app_state. Some
                // model adapters materialize omitted numeric fields as 0; zero
                // is not a real cache generation, so treat it as omitted.
                let generation = optional_generation(args);
                // "Activate this app" naturally means "open it" when it isn't
                // running yet — fall back to launching so the model doesn't dead
                // end on a not-running error.
                let resolved = match self.resolve_app(&app).await {
                    Ok(found) => found,
                    Err(_) => self.harness.launch_app(&app).await?,
                };
                ctx.target = Some(resolved.clone());
                let _turn = self.app_turn(&seat, &resolved, &ctx).await?;
                self.ensure_action_approvals(
                    &ctx,
                    args,
                    &app,
                    action,
                    Some(&resolved.bundle_id),
                    Some(&resolved.name),
                    ActionClass::LocalMutation,
                    None,
                )
                .await?;
                let mut cache = seat.cache.lock().await;
                let snapshot = self
                    .harness
                    .activate_app(&app, generation, &ctx, &mut cache)
                    .await?;
                let text = format_condensed_refresh(&snapshot, None);
                self.build_outcome(text, snapshot, &ctx, false).await
            }
            ComputerActionKind::Click => {
                let app = self.sticky_app(args).await?;
                let x = optional_f64(args, "x");
                let y = optional_f64(args, "y");
                // A pure coordinate click (x/y, no element target) needs no
                // accessibility snapshot, so it does not require a generation —
                // this is the fallback when the AX tree is empty (web content).
                let is_coordinate_click = x.is_some()
                    && y.is_some()
                    && optional_u32(args, "element_index").is_none()
                    && args.get("element_title").and_then(|v| v.as_str()).is_none()
                    && args.get("element_role").and_then(|v| v.as_str()).is_none();
                let generation = if is_coordinate_click {
                    args.get("snapshot_generation")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0)
                } else {
                    required_generation(args)?
                };
                let resolved = self.resolve_app(&app).await?;
                ctx.target = Some(resolved.clone());
                let _turn = self.app_turn(&seat, &resolved, &ctx).await?;
                let bundle_id = resolved.bundle_id.clone();
                let mut cache = seat.cache.lock().await;
                let key = self.snapshot_key(&bundle_id, &ctx);
                let element_index = resolve_target_index(args, &cache, &key, generation)?;
                let mut action_class = ActionClass::LocalMutation;
                let mut summary = None;
                // Capture the targeted element's identity so we can verify the
                // click actually changed *it* (a whole-snapshot diff is useless on
                // a live page where unrelated content churns every frame).
                let mut before_target: Option<(String, String, Option<ElementBounds>)> = None;
                if let Some(index) = element_index {
                    let element = cache.element_by_index(&key, generation, index)?.clone();
                    before_target =
                        Some((element.role.clone(), element.title.clone(), element.bounds));
                    self.set_element_target(Some(&element), Some(index)).await;
                    action_class = classify_target(action, Some(&element));
                    if action_class == ActionClass::Prohibited {
                        return Err("Target element is prohibited".to_string());
                    }
                    if action_class == ActionClass::Consequential {
                        summary = Some(format!("Click '{}'", element.title));
                    }
                } else if is_coordinate_click {
                    // Judged by what lies under the point, read again here
                    // just before the click.
                    (action_class, summary) = self.point_click(&bundle_id, args).await;
                    if action_class == ActionClass::Prohibited {
                        return Err("Target element is prohibited".to_string());
                    }
                }
                self.ensure_action_approvals(
                    &ctx,
                    args,
                    &app,
                    action,
                    Some(&bundle_id),
                    Some(&resolved.name),
                    action_class,
                    summary.as_deref(),
                )
                .await?;
                let (snapshot, focus, click_method) = self
                    .harness
                    .click(&app, generation, element_index, x, y, &ctx, &mut cache)
                    .await?;
                self.set_click_method(click_method).await;
                drop(cache);
                // Element-specific verification: if the targeted element is still
                // present unchanged (same role + title) after the click, the click
                // had no effect on it — flag it instead of implying success.
                // Re-identify the clicked element by role + title + on-screen
                // position, NOT by index: indices renumber on every re-render, so
                // an index match would fail to find the (still unchanged) element
                // and wrongly imply the click worked. If the same control with the
                // same title is still at the same spot, the click had no effect on
                // it — e.g. a Like button still labeled "...no reaction" after a
                // click that didn't register.
                let target_unchanged =
                    before_target.as_ref().is_some_and(|(role, title, bounds)| {
                        snapshot.elements.iter().any(|e| {
                            &e.role == role && &e.title == title && bounds_match(e.bounds, *bounds)
                        })
                    });
                // Diagnostics: when target_unchanged comes out false, tell apart
                // "title changed" (same_role_title==0, the click DID do something)
                // from "feed reflowed so bounds drifted past tolerance"
                // (same_role_title>0 but nearest center is far). Grep `cu_verify`.
                if let Some((role, title, bounds)) = before_target.as_ref() {
                    let same_rt: Vec<&IndexedElement> = snapshot
                        .elements
                        .iter()
                        .filter(|e| &e.role == role && &e.title == title)
                        .collect();
                    let nearest = same_rt
                        .iter()
                        .filter_map(|e| match (e.bounds, *bounds) {
                            (Some(a), Some(b)) => Some(
                                ((a.x + a.width / 2.0) - (b.x + b.width / 2.0))
                                    .hypot((a.y + a.height / 2.0) - (b.y + b.height / 2.0)),
                            ),
                            _ => None,
                        })
                        .fold(f64::INFINITY, f64::min);
                    tracing::info!(
                        target: "cu_verify",
                        title = %title,
                        role = %role,
                        before_bounds = ?bounds,
                        target_unchanged,
                        same_role_title_count = same_rt.len(),
                        nearest_same_rt_center_dist = nearest,
                        post_click_elements = snapshot.elements.len(),
                        "post-click no-op verification diagnostics"
                    );
                }
                let mut text = format_condensed_refresh(&snapshot, focus);
                if target_unchanged {
                    text.push_str(NO_VISIBLE_CHANGE_NOTICE);
                }
                // Coordinate clicks have no element identity to auto-verify, so
                // flag the result as unverified and record an outstanding
                // unverified mutation on the task — the completion gate blocks a
                // success claim until a deliberate follow-up observation clears
                // it (2026-07-12 false-Like incident).
                if click_method == "coordinate" {
                    text.push_str(COORDINATE_UNVERIFIED_NOTICE);
                    self.pins
                        .mark_unverified_coordinate_click(&ctx.task_id)
                        .await;
                }
                self.build_outcome(text, snapshot, &ctx, false).await
            }
            ComputerActionKind::TypeText => {
                let app = self.sticky_app(args).await?;
                let generation = required_generation(args)?;
                let text = required_str(args, "text")?;
                let resolved = self.resolve_app(&app).await?;
                ctx.target = Some(resolved.clone());
                let _turn = self.app_turn(&seat, &resolved, &ctx).await?;
                let class = classify_target(action, None);
                if class == ActionClass::Prohibited {
                    return Err("Typed content is prohibited".to_string());
                }
                self.ensure_action_approvals(
                    &ctx,
                    args,
                    &app,
                    action,
                    Some(&resolved.bundle_id),
                    Some(&resolved.name),
                    class,
                    Some(&format!("Type text into {}", resolved.name)),
                )
                .await?;
                let mut cache = seat.cache.lock().await;
                let key = self.snapshot_key(&resolved.bundle_id, &ctx);
                let element_index = resolve_target_index(args, &cache, &key, generation)?;
                if let Some(index) = element_index {
                    let element = cache.element_by_index(&key, generation, index)?;
                    if classify_target(action, Some(element)) == ActionClass::Prohibited {
                        return Err("Target element is prohibited".into());
                    }
                    self.set_element_target(Some(element), Some(index)).await;
                }
                let snapshot = self
                    .harness
                    .type_text(&app, generation, element_index, &text, &ctx, &mut cache)
                    .await?;
                let body = format_condensed_refresh(&snapshot, None);
                self.build_outcome(body, snapshot, &ctx, false).await
            }
            ComputerActionKind::PressKey => {
                let app = self.sticky_app(args).await?;
                let seen = match opens_a_place(args) {
                    true => optional_generation(args),
                    false => Some(required_generation(args)?),
                };
                let key = required_str(args, "key")?;
                let resolved = self.resolve_app(&app).await?;
                ctx.target = Some(resolved.clone());
                let _turn = self.app_turn(&seat, &resolved, &ctx).await?;
                self.ensure_action_approvals(
                    &ctx,
                    args,
                    &app,
                    action,
                    Some(&resolved.bundle_id),
                    Some(&resolved.name),
                    ActionClass::LocalMutation,
                    Some(&format!("Press key {key} in {}", resolved.name)),
                )
                .await?;
                let mut cache = seat.cache.lock().await;
                let generation = match seen {
                    Some(generation) => generation,
                    None => {
                        let mut look = ctx.clone();
                        look.capture_image = false;
                        look.image_required = false;
                        self.harness
                            .get_app_state(&app, &look, &mut cache)
                            .await?
                            .generation
                    }
                };
                let snapshot = self
                    .harness
                    .press_key(&app, generation, &key, &ctx, &mut cache)
                    .await?;
                let body = format_condensed_refresh(&snapshot, None);
                self.build_outcome(body, snapshot, &ctx, false).await
            }
            ComputerActionKind::Scroll => {
                let app = self.sticky_app(args).await?;
                let generation = required_generation(args)?;
                let direction = required_str(args, "direction")?;
                let pages = args.get("pages").and_then(|v| v.as_f64()).unwrap_or(1.0);
                let resolved = self.resolve_app(&app).await?;
                ctx.target = Some(resolved.clone());
                let _turn = self.app_turn(&seat, &resolved, &ctx).await?;
                // Element target is optional: with no element, scroll the focused
                // window/page — the common "scroll the feed" case.
                let element = {
                    let cache = seat.cache.lock().await;
                    let key = self.snapshot_key(&resolved.bundle_id, &ctx);
                    match resolve_target_index(args, &cache, &key, generation)? {
                        Some(index) => Some((
                            index,
                            cache.element_by_index(&key, generation, index)?.clone(),
                        )),
                        None => None,
                    }
                };
                let element_index = element.as_ref().map(|(i, _)| *i);
                if let Some((index, el)) = &element {
                    self.set_element_target(Some(el), Some(*index)).await;
                }
                self.ensure_action_approvals(
                    &ctx,
                    args,
                    &app,
                    action,
                    Some(&resolved.bundle_id),
                    Some(&resolved.name),
                    ActionClass::LocalMutation,
                    None,
                )
                .await?;
                let mut cache = seat.cache.lock().await;
                let (snapshot, focus) = self
                    .harness
                    .scroll(
                        &app,
                        generation,
                        element_index,
                        &direction,
                        pages,
                        &ctx,
                        &mut cache,
                    )
                    .await?;
                let body = format_condensed_refresh(&snapshot, focus);
                self.build_outcome(body, snapshot, &ctx, false).await
            }
            ComputerActionKind::SetValue => {
                let app = self.sticky_app(args).await?;
                let generation = required_generation(args)?;
                let value = required_str(args, "value")?;
                let resolved = self.resolve_app(&app).await?;
                ctx.target = Some(resolved.clone());
                let _turn = self.app_turn(&seat, &resolved, &ctx).await?;
                let bundle_id = resolved.bundle_id.clone();
                let mut cache = seat.cache.lock().await;
                let key = self.snapshot_key(&bundle_id, &ctx);
                let element_index = resolve_target_index(args, &cache, &key, generation)?
                    .ok_or_else(|| {
                        "set_value requires element_index or element_title/element_role".to_string()
                    })?;
                let element = cache
                    .element_by_index(&key, generation, element_index)?
                    .clone();
                self.set_element_target(Some(&element), Some(element_index))
                    .await;
                let class = classify_target(action, Some(&element));
                if class == ActionClass::Prohibited {
                    return Err("Target element or value is prohibited".to_string());
                }
                self.ensure_action_approvals(
                    &ctx,
                    args,
                    &app,
                    action,
                    Some(&bundle_id),
                    Some(&resolved.name),
                    class,
                    Some(&format!("Set value on '{}'", element.title)),
                )
                .await?;
                let (snapshot, focus) = self
                    .harness
                    .set_value(&app, generation, element_index, &value, &ctx, &mut cache)
                    .await?;
                let body = format_condensed_refresh(&snapshot, Some(focus));
                self.build_outcome(body, snapshot, &ctx, false).await
            }
            ComputerActionKind::LaunchApp => {
                let app = self.sticky_app(args).await?;
                let file = file_to_open(args)?;
                // Launch first (this only starts the process — no screenshot),
                // then run the per-app approval before any get_app_state captures
                // the window, preserving "approve before we look at it".
                let resolved = self.harness.launch_app(&app).await?;
                ctx.target = Some(resolved.clone());
                self.ensure_action_approvals(
                    &ctx,
                    args,
                    &app,
                    action,
                    Some(&resolved.bundle_id),
                    Some(&resolved.name),
                    ActionClass::LocalMutation,
                    None,
                )
                .await?;
                // Only now: the app is one the owner allows, and not one that
                // would run what it is given.
                if let Some(file) = &file {
                    self.harness.open_file(&resolved, file).await?;
                }
                let mut cache = seat.cache.lock().await;
                let snapshot = self
                    .harness
                    .get_app_state(&resolved.name, &ctx, &mut cache)
                    .await?;
                let mut text = format_full_tree(&snapshot);
                if let Some(file) = &file
                    && !shows_file(&snapshot.window_title, snapshot.document.as_deref(), file)
                {
                    text.push_str(&format!(
                        "\n[NOT CONFIRMED] The app was given {}, but its window's title does not \
                         name it. Look with get_app_state observe=image: a question in the app \
                         may be waiting, or it is still loading. If it did not open, make this \
                         same launch_app call again; do not go through another app.",
                        file.display()
                    ));
                }
                self.build_outcome(text, snapshot, &ctx, false).await
            }
            ComputerActionKind::ListApps => {
                unreachable!("list_apps handled before match");
            }
        }
    }

    /// Resolve the effective `app` for an action, applying stickiness: an
    /// explicit `app` arg, else the last-focused app, else a literal-next-step
    /// error. Keeps small models from abandoning computer_use on a missing `app`.
    async fn sticky_app(&self, args: &Value) -> Result<String, String> {
        let last = self.seat().last_app.lock().await.clone();
        resolve_sticky_app(args, last.as_deref())
    }

    async fn resolve_app(&self, app: &str) -> Result<types::AppInfo, String> {
        let apps = self.harness.list_apps().await?;
        match match_app(&apps, app) {
            Some(a) => {
                // Remember the app so a later action that omits `app` resumes here.
                *self.seat().last_app.lock().await = Some(a.name.clone());
                Ok(a.clone())
            }
            None => Err(policy::no_running_app_message(app)),
        }
    }

    /// The class of a coordinate click in `app` (a bundle id) from what lies
    /// under its point, and the label the owner sees when it asks: a point
    /// in the app is covered by the app's approval unless it lands on a
    /// confirming button; a point whose app cannot be identified asks
    /// every time.
    async fn point_click(&self, app: &str, args: &Value) -> (ActionClass, Option<String>) {
        let (Some(x), Some(y)) = (optional_f64(args, "x"), optional_f64(args, "y")) else {
            return (
                ActionClass::Consequential,
                Some(coordinate_click_label(args)),
            );
        };
        let target = self.harness.point_target(app, x, y).await;
        let class = policy::classify_point_click(&target);
        let label = (class == ActionClass::Consequential).then(|| match &target {
            types::PointTarget::InApp(element) => {
                format!("Click '{}' at ({x}, {y})", element.title)
            }
            types::PointTarget::Unidentified => coordinate_click_label(args),
        });
        (class, label)
    }

    /// What a call's target means for the owner's card, read from the same
    /// snapshot cache `dispatch` reads, without changing anything.
    async fn target_class(
        &self,
        action: ComputerActionKind,
        args: &Value,
        ctx: &HarnessRequestContext,
        app: &types::AppInfo,
    ) -> TargetClass {
        let key = self.snapshot_key(&app.bundle_id, ctx);
        let seat = self.seats.of(&ctx.session_id);
        match action {
            ComputerActionKind::Click => {
                let is_coordinate_click = optional_f64(args, "x").is_some()
                    && optional_f64(args, "y").is_some()
                    && optional_u32(args, "element_index").is_none()
                    && args.get("element_title").and_then(|v| v.as_str()).is_none()
                    && args.get("element_role").and_then(|v| v.as_str()).is_none();
                let generation = if is_coordinate_click {
                    args.get("snapshot_generation")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0)
                } else {
                    match required_generation(args) {
                        Ok(generation) => generation,
                        Err(_) => return TargetClass::NoAsk,
                    }
                };
                let cache = seat.cache.lock().await;
                let index = match resolve_target_index(args, &cache, &key, generation) {
                    Ok(Some(index)) => index,
                    Ok(None) if is_coordinate_click => {
                        drop(cache);
                        return match self.point_click(&app.bundle_id, args).await {
                            (ActionClass::Prohibited, _) => TargetClass::NoAsk,
                            (ActionClass::Consequential, label) => TargetClass::Consequential(
                                label.unwrap_or_else(|| coordinate_click_label(args)),
                            ),
                            _ => TargetClass::Other,
                        };
                    }
                    Ok(None) => return TargetClass::Other,
                    Err(_) => return TargetClass::NoAsk,
                };
                let Ok(element) = cache.element_by_index(&key, generation, index) else {
                    return TargetClass::NoAsk;
                };
                match classify_target(action, Some(element)) {
                    ActionClass::Prohibited => TargetClass::NoAsk,
                    ActionClass::Consequential => {
                        TargetClass::Consequential(format!("Click '{}'", element.title))
                    }
                    _ => TargetClass::Other,
                }
            }
            ComputerActionKind::TypeText => {
                if required_generation(args).is_err() {
                    return TargetClass::NoAsk;
                }
                if required_str(args, "text").is_err() {
                    return TargetClass::NoAsk;
                }
                // Typed text is data: it never decides the class.
                TargetClass::Other
            }
            ComputerActionKind::SetValue => {
                let Ok(generation) = required_generation(args) else {
                    return TargetClass::NoAsk;
                };
                if required_str(args, "value").is_err() {
                    return TargetClass::NoAsk;
                }
                let cache = seat.cache.lock().await;
                let Ok(Some(index)) = resolve_target_index(args, &cache, &key, generation) else {
                    return TargetClass::NoAsk;
                };
                let Ok(element) = cache.element_by_index(&key, generation, index) else {
                    return TargetClass::NoAsk;
                };
                match classify_target(action, Some(element)) {
                    ActionClass::Prohibited => TargetClass::NoAsk,
                    ActionClass::Consequential => {
                        TargetClass::Consequential(format!("Set value on '{}'", element.title))
                    }
                    _ => TargetClass::Other,
                }
            }
            ComputerActionKind::PressKey => {
                if (required_generation(args).is_err() && !opens_a_place(args))
                    || required_str(args, "key").is_err()
                {
                    TargetClass::NoAsk
                } else {
                    TargetClass::Other
                }
            }
            ComputerActionKind::Scroll => {
                if required_generation(args).is_err() || required_str(args, "direction").is_err() {
                    TargetClass::NoAsk
                } else {
                    TargetClass::Other
                }
            }
            _ => TargetClass::Other,
        }
    }

    /// The owner's card a call needs, judged without side effects from the
    /// state `dispatch` will read (the running apps, the snapshot cache, the
    /// session's app approvals): a per-app approval for an app not yet
    /// approved in the session, a point-of-action approval for a
    /// consequential action, or one card for both. `None`: no card (nothing
    /// to approve, or the call fails before any approval).
    async fn owner_approval_need(
        &self,
        args: &Value,
        facts: &ToolCallContext,
    ) -> Option<CuApprovalNeed> {
        let alone = batch::alone(args);
        let args = alone.as_ref().unwrap_or(args);
        let action = ComputerActionKind::parse(args.get("action")?.as_str()?).ok()?;
        if action == ComputerActionKind::ListApps {
            return None;
        }
        if action == ComputerActionKind::Batch {
            batch::mutation_count(args).ok()?;
            required_str(args, "app").ok()?;
        }
        // A file it could not open: `dispatch` says so, with no card.
        file_to_open(args).ok()?;
        let ctx = Self::parse_context(facts).ok()?;
        self.approval_state
            .bind_grant_session(&ctx.session_id, facts.grants_session());
        // The approval step may not know the model yet. Unknown is no reason
        // to stay silent: the run would then refuse for want of an answer.
        if facts.model.is_some() {
            self.image_model(facts, args, action).ok()?;
        }
        if self.harness.check_permissions().is_err() {
            return None;
        }
        let last = self
            .seats
            .of(&facts.session_id)
            .last_app
            .lock()
            .await
            .clone();
        let app = resolve_sticky_app(args, last.as_deref()).ok()?;
        let apps = self.harness.list_apps().await.unwrap_or_default();
        let running = match_app(&apps, &app).cloned();
        if running.is_none()
            && !matches!(
                action,
                ComputerActionKind::LaunchApp | ComputerActionKind::ActivateApp
            )
            && !sequence::opens_app(args)
        {
            // `dispatch` fails to resolve the app before any approval.
            return None;
        }
        if running
            .as_ref()
            .is_some_and(|found| is_prohibited_bundle(&found.bundle_id))
        {
            return None;
        }
        let consequential_label = match &running {
            Some(found) => match self.target_class(action, args, &ctx, found).await {
                TargetClass::NoAsk => return None,
                TargetClass::Consequential(label) => Some(label),
                TargetClass::Other => None,
            },
            None => None,
        };
        let mut phone_allowed = false;
        if let Some(locked) = self
            .locked_use_for(args)
            .filter(|_| Self::may_ask_phone(facts))
        {
            let named = NamedApp {
                requested: app.clone(),
                running: running
                    .as_ref()
                    .map(|found| (found.name.clone(), found.bundle_id.clone())),
            };
            let desk = facts.extensions.get::<crate::authority::RequestDesk>();
            // The agent's own plan, as `spawn_agent` records its helpers'.
            if let (Some(desk), Some(others)) = (desk, args["other_apps"].as_array()) {
                desk.plan_apps(others.iter().filter_map(Value::as_str));
            }
            let request = Request {
                words: facts.user_message.as_deref().unwrap_or_default(),
                // By the names the starting agent gave, as its helpers will.
                planned: desk
                    .map(|desk| desk.planned_apps())
                    .unwrap_or_default()
                    .into_iter()
                    .map(|app| NamedApp {
                        running: match_app(&apps, &app)
                            .map(|found| (found.name.clone(), found.bundle_id.clone())),
                        requested: app,
                    })
                    .collect(),
                desk: desk.cloned(),
            };
            let need = locked
                .need(
                    &Self::caller(facts, args),
                    &named,
                    request,
                    self.harness.screen_is_locked(),
                )
                .await;
            match need {
                Need::Nothing => {}
                Need::Covered => phone_allowed = true,
                Need::Blocked => return None,
                Need::Ask(request) => {
                    return Some(CuApprovalNeed {
                        request,
                        app: None,
                        consequential: None,
                    });
                }
            }
        }
        let app_needs = !phone_allowed
            && self
                .approval_state
                .app_needs_approval(
                    &self.config,
                    &ctx.session_id,
                    running.as_ref().map(|found| found.bundle_id.as_str()),
                    &app,
                )
                .await;
        let app_label = match &running {
            Some(found) => format!("'{}' ({})", found.name, found.bundle_id),
            None => format!("'{}'", app.trim()),
        };
        let app_ask = app_needs.then(|| match &running {
            Some(found) => (
                approvals::app_subject(&found.bundle_id),
                Some(found.bundle_id.clone()),
            ),
            None => (approvals::requested_app_subject(&app), None),
        });
        let mut warnings: Vec<String> = Vec::new();
        if app_ask.is_some() {
            warnings.extend(approvals::APP_WARNINGS.iter().map(|w| w.to_string()));
            if let Ok(Some(file)) = file_to_open(args) {
                warnings.push(format!("Opens {} in it.", file.display()));
            }
        }
        let request = match &consequential_label {
            Some(label) => {
                warnings.push(approvals::CONSEQUENTIAL_WARNING.to_string());
                warnings.push(approvals::ONE_TIME_WARNING.to_string());
                let bundle_id = running
                    .as_ref()
                    .map(|found| found.bundle_id.as_str())
                    .unwrap_or("");
                let summary = if app_ask.is_some() {
                    format!(
                        "{label} (this also lets aidaemon inspect and control {app_label} for                          this action)"
                    )
                } else {
                    label.clone()
                };
                aidaemon_core::OwnerApprovalRequest::plain(
                    summary,
                    consequential_subject(bundle_id, label, args),
                    aidaemon_core::ApprovalRisk::Critical,
                    warnings,
                )
            }
            None => {
                let (subject, _) = app_ask.as_ref()?;
                aidaemon_core::OwnerApprovalRequest::plain(
                    format!("Allow aidaemon to inspect and control {app_label}?"),
                    subject.clone(),
                    aidaemon_core::ApprovalRisk::High,
                    warnings,
                )
            }
        };
        let consequential = consequential_label
            .is_some()
            .then(|| request.subject.clone());
        Some(CuApprovalNeed {
            request,
            app: app_ask,
            consequential,
        })
    }

    /// Something may be done in an app from here on: a call allowed before
    /// is no longer the same one ([`words`]).
    fn input_begins(&self) {
        self.made.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.seat()
            .acted
            .store(true, std::sync::atomic::Ordering::SeqCst);
    }

    async fn run(
        &self,
        arguments: &str,
        facts: &crate::tools::traits::ToolCallContext,
    ) -> anyhow::Result<crate::tools::traits::ToolCallOutcome> {
        let facts = facts.clone();

        let args: Value = serde_json::from_str(arguments)?;
        let args = batch::alone(&args).unwrap_or(args);
        // While the owner drives the desktop from a paired app, the agent's
        // own desktop actions wait for them.
        #[cfg(all(target_os = "macos", feature = "computer_use-macos"))]
        live_desktop::wait_for_owner().await;
        self.clear_pending_meta().await;
        let started = std::time::Instant::now();
        // Nothing was done, and the same call may run later: its receipt must
        // not answer the next one.
        let mut not_started = false;
        let result = match self.locked_use_for(&args) {
            Some(locked) => {
                let caller = Self::caller(&facts, &args);
                let app = self.sticky_app(&args).await.ok();
                let is_locked = self.harness.screen_is_locked();
                match locked.begin(&caller, app.as_deref(), is_locked).await {
                    Ok(unlocked) => {
                        locked.acted(&caller.task_id).await;
                        let result = self.dispatch(&args, &facts).await;
                        locked.acted(&caller.task_id).await;
                        // The phone was asked about the unlock, and nothing
                        // else this call may need the owner for.
                        result.map_err(|error| match unlocked {
                            true => format!(
                                "The Mac is unlocked for this task now, but this call did not \
                                 finish: {error}. Make the call again if it is still needed."
                            ),
                            false => error,
                        })
                    }
                    Err(error) => {
                        not_started = !matches!(error, NotRun::Refused(_));
                        let why = match error {
                            NotRun::NotAsked => self.why_not_asked(&args, &facts).await,
                            _ => None,
                        };
                        Err(error.message(why))
                    }
                }
            }
            None => self.dispatch(&args, &facts).await,
        };
        let pending = self.take_pending_meta().await;
        let duration_ms = started.elapsed().as_millis() as u64;

        let action = args.get("action").and_then(|v| v.as_str()).unwrap_or("?");
        let app = args.get("app").and_then(|v| v.as_str()).unwrap_or("");
        let generation = args.get("snapshot_generation").and_then(|v| v.as_u64());
        let task_id = facts.task_id.as_deref().unwrap_or("default");
        let session_id = facts.session_id.as_str();
        let is_mutation = !matches!(action, "list_apps" | "get_app_state" | "screenshot");

        let mut element_target = pending.element_target;
        if element_target.index.is_none()
            && let Some(index) = optional_u32(&args, "element_index")
        {
            element_target.index = Some(index);
        }
        let click_method = pending.click_method.as_deref();
        let mut budget = pending.mutation_budget;
        if is_mutation && budget.is_none() {
            let used = self.approval_state.mutations_used(task_id).await;
            budget = Some(ApprovalState::mutation_budget(&self.config, used));
        }

        match result {
            Ok(outcome) => {
                let screenshot_bytes: usize = outcome
                    .metadata
                    .attachments
                    .iter()
                    .map(|a| a.size_bytes as usize)
                    .sum();
                let screenshot_path = outcome
                    .metadata
                    .attachments
                    .first()
                    .map(|a| a.local_path.as_str())
                    .filter(|p| !p.is_empty());
                let truncated = outcome.output.contains("TRUNCATED");
                telemetry::log_action(&ActionLog {
                    task_id,
                    action,
                    app,
                    generation,
                    target: Some(&element_target),
                    click_method,
                    duration_ms,
                    success: true,
                    error: None,
                    screenshot_bytes,
                    screenshot_path,
                    truncated,
                    budget,
                    is_mutation,
                });
                self.session_telemetry
                    .record_action(&ActionRecord {
                        task_id,
                        action,
                        app,
                        is_mutation,
                        success: true,
                        budget,
                        target: Some(&element_target),
                    })
                    .await;
                self.record_action_event(
                    session_id,
                    task_id,
                    action,
                    app,
                    true,
                    None,
                    click_method,
                    duration_ms,
                    is_mutation,
                    &element_target,
                )
                .await;
                let mut outcome = outcome;
                if is_mutation && !self.harness.screen_is_locked() {
                    let page = std::mem::take(&mut outcome.metadata.semantics.target_hints);
                    outcome.metadata.semantics = input_receipt(click_method == Some("coordinate"));
                    outcome.metadata.semantics.target_hints = page;
                }
                if self
                    .duplicate_mutation_caution(task_id, is_mutation, &element_target, &args)
                    .await
                {
                    outcome.output.push_str(DUPLICATE_MUTATION_CAUTION);
                }
                Ok(outcome)
            }
            Err(err) => {
                telemetry::log_action(&ActionLog {
                    task_id,
                    action,
                    app,
                    generation,
                    target: Some(&element_target),
                    click_method,
                    duration_ms,
                    success: false,
                    error: Some(&err),
                    screenshot_bytes: 0,
                    screenshot_path: None,
                    truncated: false,
                    budget,
                    is_mutation,
                });
                self.session_telemetry
                    .record_action(&ActionRecord {
                        task_id,
                        action,
                        app,
                        is_mutation,
                        success: false,
                        budget,
                        target: Some(&element_target),
                    })
                    .await;
                self.record_action_event(
                    session_id,
                    task_id,
                    action,
                    app,
                    false,
                    Some(&err),
                    click_method,
                    duration_ms,
                    is_mutation,
                    &element_target,
                )
                .await;
                // A failed action didn't take effect — reset so a later retry
                // isn't wrongly flagged as a no-op repeat.
                self.last_mutation_sig.lock().await.remove(task_id);
                let mut outcome = ToolCallOutcome::from_output(format!("Error: {err}"));
                if not_started {
                    outcome.metadata.outcome_status =
                        Some(aidaemon_tools::semantics::ToolOutcomeStatus::FailedRetryable);
                    outcome.metadata.invocation_stage =
                        aidaemon_tools::semantics::ToolInvocationStage::RejectedBeforeIo;
                }
                Ok(outcome)
            }
        }
    }

    /// This agent's turn in `app`, acting on the state it last read there.
    async fn app_turn(
        &self,
        seat: &Arc<seats::Seat>,
        app: &types::AppInfo,
        ctx: &HarnessRequestContext,
    ) -> Result<seats::Turn, String> {
        let key = self.snapshot_key(&app.bundle_id, ctx);
        let seen = seat.cache.lock().await.current_generation(&key);
        self.seats.turn(seat, &app.bundle_id, seen).await
    }

    fn snapshot_key(&self, bundle_id: &str, ctx: &HarnessRequestContext) -> cache::SnapshotKey {
        cache::SnapshotKey {
            task_id: ctx.task_id.clone(),
            session_id: ctx.session_id.clone(),
            bundle_id: bundle_id.to_string(),
        }
    }
}

fn required_str(args: &Value, key: &str) -> Result<String, String> {
    args.get(key)
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .ok_or_else(|| format!("Missing required parameter: {key}"))
}

// Resolve the effective `app` for an action: the explicit `app` arg when present
// and non-empty, else the last-focused app (sticky), else a literal-next-step
// error. Stickiness stops small models from derailing when they omit `app` on a
// follow-up action — the app is already known from the prior get_app_state, so a
// missing arg should resume on it rather than dead-end into a validation error.
// Small models recover from validation errors far more reliably when the message
// states the literal next step instead of just naming the gap.
fn resolve_sticky_app(args: &Value, last_app: Option<&str>) -> Result<String, String> {
    if let Some(app) = args
        .get("app")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
    {
        return Ok(app.to_string());
    }
    if let Some(last) = last_app.filter(|s| !s.trim().is_empty()) {
        return Ok(last.to_string());
    }
    Err(
        "Missing required parameter: app — repeat the same call with app set to the \
         application you are controlling (use the name from your last get_app_state or \
         list_apps result)"
            .to_string(),
    )
}

#[cfg(test)]
mod match_app_tests {
    use super::{match_app, types::AppInfo};

    #[test]
    fn an_app_is_found_by_name_bundle_or_pid() {
        let app = |pid| AppInfo {
            name: "Browser".into(),
            bundle_id: "com.example.browser".into(),
            pid,
        };
        let apps = [app(7), app(8)];
        let pid = |needle: &str| match_app(&apps, needle).map(|app| app.pid);
        assert_eq!(pid("browser"), Some(7));
        assert_eq!(pid("com.example.browser"), Some(7));
        assert_eq!(pid("8"), Some(8));
        assert_eq!(pid("9"), None);
    }
}

#[cfg(test)]
mod sticky_app_tests {
    use super::resolve_sticky_app;
    use serde_json::json;

    #[test]
    fn explicit_app_wins_then_sticky_then_error() {
        let with = json!({"app": "Google Chrome"});
        assert_eq!(resolve_sticky_app(&with, None).unwrap(), "Google Chrome");
        // An explicit arg beats the sticky last-app.
        assert_eq!(
            resolve_sticky_app(&with, Some("Safari")).unwrap(),
            "Google Chrome"
        );
        // Missing `app` falls back to the last-focused app — no derail.
        let without = json!({"action": "click"});
        assert_eq!(
            resolve_sticky_app(&without, Some("Google Chrome")).unwrap(),
            "Google Chrome"
        );
        // Empty/whitespace `app` also falls back.
        let blank = json!({"app": "  "});
        assert_eq!(
            resolve_sticky_app(&blank, Some("Chrome")).unwrap(),
            "Chrome"
        );
        // Nothing known -> literal-next-step error (preserves the old guidance).
        let err = resolve_sticky_app(&without, None).unwrap_err();
        assert!(err.contains("Missing required parameter: app"));
    }
}

/// Whether a window shows `file`: its title names it, and it is not another
/// file of the same name.
fn shows_file(title: &str, document: Option<&std::path::Path>, file: &std::path::Path) -> bool {
    let real = |path: &std::path::Path| path.canonicalize().unwrap_or_else(|_| path.into());
    let namesake = document
        .is_some_and(|open| open.file_name() == file.file_name() && real(open) != real(file));
    title_names(title, file) && !namesake
}

/// Whether a window's title names this file, with its ending or without (an
/// app or the Finder's settings may hide it).
fn title_names(title: &str, file: &std::path::Path) -> bool {
    let names = |name: Option<&std::ffi::OsStr>| {
        name.and_then(|name| name.to_str()).is_some_and(|name| {
            title.match_indices(name).any(|(at, _)| {
                let edge = |c: Option<char>| !c.is_some_and(|c| c.is_alphanumeric() || c == '-');
                edge(title[..at].chars().next_back())
                    && edge(title[at + name.len()..].chars().next())
            })
        })
    };
    names(file.file_name()) || names(file.file_stem())
}

/// The file `launch_app` should open, as it lies on disk. A program or a
/// script is refused: some apps run what they are given.
fn file_to_open(args: &Value) -> Result<Option<std::path::PathBuf>, String> {
    let Some(file) = args.get("file").filter(|file| !file.is_null()) else {
        return Ok(None);
    };
    let named = file.as_str().ok_or("file must be a path")?;
    let path = match named.strip_prefix("~/") {
        Some(rest) => dirs::home_dir().ok_or("No home folder")?.join(rest),
        None => std::path::PathBuf::from(named),
    };
    if !path.is_absolute() {
        return Err("file must be an absolute path".into());
    }
    let path = path
        .canonicalize()
        .map_err(|_| format!("There is no file at {named}"))?;
    let runs = if path.is_dir() {
        path.join("Contents/MacOS").exists()
    } else {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            path.metadata()
                .is_ok_and(|facts| facts.permissions().mode() & 0o111 != 0)
        }
        #[cfg(not(unix))]
        false
    };
    if runs {
        return Err(format!("{named} is a program, not a document"));
    }
    Ok(Some(path))
}

fn required_generation(args: &Value) -> Result<u64, String> {
    args.get("snapshot_generation")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| {
            "Missing required parameter: snapshot_generation — call get_app_state for this app \
             and copy the snapshot_generation value from its result into this call"
                .to_string()
        })
}

/// A key that only opens a place to work in (an item, a tab, a search, the
/// address field) changes nothing that is there, so nobody has to have
/// looked at the window first. Exact key names of the tool's own protocol.
fn opens_a_place(args: &Value) -> bool {
    args["key"].as_str().is_some_and(|key| {
        ["Command+n", "Command+t", "Command+f", "Command+l"]
            .iter()
            .any(|opener| opener.eq_ignore_ascii_case(key.trim()))
    })
}

fn optional_generation(args: &Value) -> Option<u64> {
    args.get("snapshot_generation")
        .and_then(|v| v.as_u64())
        .filter(|generation| *generation > 0)
}

fn element_target_from(element: Option<&IndexedElement>, index: Option<u32>) -> ElementTarget {
    match element {
        Some(el) => ElementTarget {
            index: Some(el.index),
            title: if el.title.is_empty() {
                None
            } else {
                Some(el.title.clone())
            },
            role: if el.role.is_empty() {
                None
            } else {
                Some(el.role.clone())
            },
        },
        None => ElementTarget {
            index,
            ..Default::default()
        },
    }
}

fn optional_u32(args: &Value, key: &str) -> Option<u32> {
    args.get(key)
        .and_then(|v| v.as_u64())
        .and_then(|v| u32::try_from(v).ok())
}

/// Resolve the target element index for an action. An explicit `element_index`
/// wins; otherwise a descriptor (`element_title` and/or `element_role`, with an
/// optional 1-based `occurrence`) is resolved against the current snapshot, so
/// the model can target a control by its stable label rather than a positional
/// index that renumbers across re-renders. Returns `Ok(None)` when neither an
/// index nor a descriptor was supplied (e.g. a coordinate click).
fn resolve_target_index(
    args: &Value,
    snapshot_cache: &SnapshotCache,
    key: &cache::SnapshotKey,
    generation: u64,
) -> Result<Option<u32>, String> {
    if let Some(index) = optional_u32(args, "element_index") {
        return Ok(Some(index));
    }
    let role = args.get("element_role").and_then(|v| v.as_str());
    let title = args.get("element_title").and_then(|v| v.as_str());
    if role.is_none() && title.is_none() {
        return Ok(None);
    }
    let occurrence = args
        .get("occurrence")
        .and_then(|v| v.as_u64())
        .map(|n| n.max(1) as usize);
    let named = |title| snapshot_cache.resolve_descriptor(key, generation, role, title, occurrence);
    // The control's other name counts only where the first is not there, and
    // is matched as exactly.
    named(title)
        .or_else(|why| match args["or_title"].as_str() {
            Some(other) if title.is_some() => named(Some(other)).map_err(|_| why),
            _ => Err(why),
        })
        .map(Some)
}

fn optional_f64(args: &Value, key: &str) -> Option<f64> {
    args.get(key).and_then(|v| v.as_f64())
}

#[async_trait]
impl Tool for ComputerUseTool {
    fn name(&self) -> &str {
        TOOL_NAME
    }

    /// A consequential action's card, or one for an app not yet running,
    /// covers only that call; a running app's card may be allowed for the
    /// session (`CuApprovalNeed::grant_offer`). The runtime presents the
    /// card, and caps the answer, by this offer.
    async fn approval_grant(
        &self,
        call: &crate::tools::traits::ApprovalCall<'_>,
        facts: &ToolCallContext,
    ) -> Option<aidaemon_tools::semantics::GrantOffer> {
        self.owner_approval_need(call.arguments, facts)
            .await
            .map(|need| need.grant_offer())
    }

    /// Keep the owner's approval for the call it was asked for: a session
    /// approval of a running app covers the session; every other approval
    /// (Allow Once, an app not yet running, a consequential action) covers
    /// this call alone.
    async fn record_owner_answer(
        &self,
        call: &crate::tools::traits::ApprovalCall<'_>,
        facts: &ToolCallContext,
        response: Option<ApprovalResponse>,
    ) {
        if let Some(locked) = &self.locked_use
            && locked
                .answered(&Self::caller(facts, call.arguments), response.as_ref())
                .await
        {
            return;
        }
        let Some(response) = response else {
            return;
        };
        if matches!(response, ApprovalResponse::Deny) {
            return;
        }
        let Some(need) = self.owner_approval_need(call.arguments, facts).await else {
            return;
        };
        let session_id = facts.session_id.as_str();
        self.approval_state
            .bind_grant_session(session_id, facts.grants_session());
        if let Some(subject) = &need.consequential {
            self.approval_state.approve_once(session_id, subject);
            if let Some((app_subject, _)) = &need.app {
                self.approval_state.approve_once(session_id, app_subject);
            }
            return;
        }
        if let Some((app_subject, bundle_id)) = &need.app {
            match (response, bundle_id) {
                (
                    ApprovalResponse::AllowSession | ApprovalResponse::AllowAlways,
                    Some(bundle_id),
                ) => {
                    self.approval_state
                        .approve_app_for_session(session_id, bundle_id)
                        .await;
                }
                // Not running yet: the app that starts takes it.
                (ApprovalResponse::AllowSession | ApprovalResponse::AllowAlways, None) => {
                    let last = self
                        .seats
                        .of(&facts.session_id)
                        .last_app
                        .lock()
                        .await
                        .clone();
                    if let Ok(app) = resolve_sticky_app(call.arguments, last.as_deref()) {
                        self.approval_state
                            .approve_named_for_session(session_id, &app)
                            .await;
                    }
                }
                _ => self.approval_state.approve_once(session_id, app_subject),
            }
        }
    }

    fn description(&self) -> &str {
        "Control the apps on this Mac as the owner has them, their web browser included. Never use for filesystem, processes, system info, \
         command output, or shell fallback. Use launch_app for closed or windowless apps, and with file to open a file in an app: \
         never through the app's file picker. \
         Batch predictable inputs first, from opening the app to the result in one call. To replace a focused field, batch replace_text \
         without snapshot_generation. To send a message, batch its text and Return together. For other supported keys batch \
         without generation to focus and inspect first. Use expect for a known display result, \
         and reply to answer without another turn. Otherwise \
         get_app_state with observe=tree first and copy its exact snapshot_generation for mutations. \
         Verify returned state before reporting success. Batch includes a fresh get_app_state AFTER input. \
         Answer directly from a verified readback. Inspect again only if unclear or explicitly requested. For inaccessible \
         targets use observe=image and normalized x/y. Always verify coordinate clicks with a \
         separate visual get_app_state or screenshot. Never use shell or AppleScript for GUI input. \
         Apps are used where they are, behind the owner's windows: activate_app only if a step had no effect or the owner wants to see it. \
         Helpers can work at once, each in an app of its own."
    }

    fn schema(&self) -> Value {
        json!({
            "name": TOOL_NAME,
            "description": self.description(),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [
                            "list_apps",
                            "launch_app",
                            "get_app_state",
                            "screenshot",
                            "activate_app",
                            "click",
                            "type_text",
                            "press_key",
                            "scroll",
                            "set_value",
                            "batch"
                        ],
                        "description": "Desktop operation."
                    },
                    "actions": {
                        "type": "array", "minItems": 1, "maxItems": 8,
                        "description": "Steps in order, in one app. launch_app first opens it. A click names its control by element_title; no look is needed before it. Write every step you can foresee: the app is read again before each click, and the call stops with the state if a step does not fit. In an app you have not looked at yet it stops before typing, except in a new item. Between clicks, one of: new item: Command+n (or click what opens it) then type_text; a web address in a browser: Command+l, or Command+t for a new tab, then type_text, Return, with expect for text the page will show; a form: click a field, type_text, press_key Tab, type_text and so on, each into the next empty field; lines of a document: one text with line breaks, or type_text, Return, type_text (it stops if Return sends the text); digits and + - * / = . as one key (239+139=), then Return if needed, or navigation keys; Command+f, wait_for AXSearchField (any app's find field), type_text, and Return to search; replace_text for all focused text; wait_for AXTextField or AXTextArea then type_text to insert at selection; set_value on distinct indexed fields from one snapshot; or same-axis scrolls in the focused pane. To send or submit when the request asks for it, end with press_key Return right after the one text written: Command+n, type_text, Return starts a chat and sends in one call; type_text, Return sends in the chat you just inspected.",
                        "items": {
                            "type":"object", "additionalProperties":false, "required":["action"],
                            "properties":{
                                "action":{"type":"string","description":"Local step.","enum":["launch_app","click","press_key","wait_for","type_text","replace_text","set_value","scroll"]},
                                "key":{"type":"string","description":"Digits typed in order as one step, such as 789, or one of Return (last, or between texts), Tab (after type_text), Command+l or Command+t (first, browsers only), Command+n (first), Command+f, Up, Down, Left, Right, PageUp, PageDown, Home, End."},
                                "element_role":{"type":"string","description":"Required focus for wait_for.","enum":["AXSearchField","AXTextField","AXTextArea"]},
                                "text":{"type":"string","description":"type_text or replace_text. 1–1024 bytes; several lines only in a text area."},
                                "element_index":{"type":"integer","minimum":1,"description":"set_value, or click as the first step. Requires snapshot_generation."},
                                "element_title":{"type":"string","description":"click only. Exact label."},
                                "or_title": {
                                    "type": "string",
                                    "description": "click only. The same control's other possible label, if you have not seen which it has now (Clear / All Clear)."
                                },
                                "value":{"type":"string","description":"set_value only. Replace field with one line, 1–1024 bytes."},
                                "direction":{"type":"string","description":"One page in the focused scroll area.","enum":["up","down","left","right"]}
                            }
                        }
                    },
                    "observe": {
                        "type": "string", "enum": ["auto", "tree", "changes", "image"],
                        "description": "tree skips images. auto includes one if supported. image requires vision. changes returns a diff for get_app_state or batch with an exact generation."
                    },
                    "expect": {
                        "type": "string",
                        "description": "Exact display expected after keys, on the page an address opens, or in what Command+f searches (the value beside the text, if known). For edits, text their field will hold; omit it if it is only what you write."
                    },
                    "reply": {
                        "type": "string",
                        "description": "batch only. Your final answer, sent as is if the tool confirms the result; otherwise ignored. Set it when this batch completes the whole request and you know the answer in advance."
                    },
                    "app": {
                        "type": "string",
                        "description": "App name as the user says it, or bundle ID. Required for every action except list_apps, which is only for when a name is not found."
                    },
                    "other_apps": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "On the first call of a request that uses several apps: every other app it will use, by name. If the Mac is locked, the owner is then asked once for all of them, not once for each."
                    },
                    "file": {
                        "type": "string",
                        "description": "launch_app only. Absolute path of a file or folder to open in the app, for the owner to see or to work on there. To look at a picture yourself use read_file: it needs no app and no approval."
                    },
                    "snapshot_generation": {
                        "type": "integer",
                        "description": "Latest generation for this app. Omit it for a batch that should look first; optional for activate_app and for Command+n, t, f or l. Never guess."
                    },
                    "element_index": {
                        "type": "integer",
                        "description": "Current interactive index. Recheck after changes."
                    },
                    "element_title": {
                        "type": "string",
                        "description": "Exact label ignoring case and whitespace differences. Prefer over index."
                    },
                    "element_role": {
                        "type": "string",
                        "description": "Role such as button or AXTextArea. Can combine with title."
                    },
                    "occurrence": {
                        "type": "integer",
                        "description": "1-based match number when several controls match."
                    },
                    "x": { "type": "number", "description": "Coordinate click X, 0–1000 from left to right on observed image." },
                    "y": { "type": "number", "description": "Coordinate click Y, 0–1000 from top to bottom." },
                    "text": { "type": "string", "description": "Text to type. Specify a target to focus that field, otherwise types at current focus." },
                    "key": { "type": "string", "description": "Key combo such as Return or Command+s" },
                    "direction": {
                        "type": "string",
                        "enum": ["up", "down", "left", "right"],
                        "description": "Scroll whole window or target pane."
                    },
                    "pages": { "type": "number", "description": "Scroll amount in pages (default 1)" },
                    "value": { "type": "string", "description": "Value for set_value" }
                },
                "required": ["action"],
                "additionalProperties": false
            }
        })
    }

    async fn execute(
        &self,
        arguments: &str,
        facts: &crate::tools::traits::ToolCallContext,
    ) -> anyhow::Result<crate::tools::traits::ToolCallOutcome> {
        let seat = self.seats.of(&facts.session_id);
        seats::within(seat, self.run(arguments, facts)).await
    }
}

#[async_trait::async_trait]
impl crate::tools::traits::ToolSemantics for ComputerUseTool {
    fn dispatch_facts(&self) -> crate::tools::traits::ToolDispatchFacts {
        crate::tools::traits::ToolDispatchFacts {
            // Registration is opt-in. A new desktop turn can inspect the
            // target directly without a model round trip to load the schema.
            offering: aidaemon_tools::semantics::Offering::Core,
            same_tool_streak: crate::tools::traits::SameToolStreak::Stepwise,
            needs_live_model: true,
            carries_checklist: true,
            // App approvals are kept per session and per bundle, and
            // consequential ones per call, by the tool (`record_owner_answer`).
            keeps_own_grants: true,
            result_fit: aidaemon_tools::semantics::ResultFit {
                preserve_inline: true,
                ..Default::default()
            },
            channel_reach: aidaemon_tools::semantics::ChannelReach::DirectOnly,
            ..Default::default()
        }
    }

    /// Operating an app not yet approved in the session, or a consequential
    /// action, asks the owner; the call that runs must match the card.
    /// The app by the name its owner knows, with its identifier: either may
    /// be what the call names.
    async fn call_target(&self, arguments: &str) -> Option<String> {
        let args = serde_json::from_str::<Value>(arguments).ok()?;
        let seat = self.seats.described(None, optional_generation(&args)).await;
        let last = seat.last_app.lock().await.clone();
        let app = resolve_sticky_app(&args, last.as_deref()).ok()?;
        let apps = self.harness.list_apps().await.ok()?;
        let app = match_app(&apps, &app)?;
        let named = format!("the app {} ({})", app.name, app.bundle_id);
        let Some(words) = self.call_in_words(arguments).await else {
            return Some(named);
        };
        let focus = self
            .harness
            .focus(app)
            .map(|focus| format!("; the focus is on {}", words::kind(&focus.role)))
            .unwrap_or_default();
        let window = words
            .detail
            .as_deref()
            .and_then(|detail| detail.lines().next())
            .map(|line| format!("; {line}"))
            .unwrap_or_default();
        Some(format!(
            "{named}. In words, names as the app shows them: {}{window}{focus}",
            words.what
        ))
    }

    /// What `dispatch` would refuse before any input, found without asking
    /// the owner about a call that cannot run.
    async fn cannot_run(&self, arguments: &str, facts: &ToolCallContext) -> Option<String> {
        let args = serde_json::from_str::<Value>(arguments).ok()?;
        let alone = batch::alone(&args);
        let args = alone.as_ref().unwrap_or(&args);
        let action = match ComputerActionKind::parse(args.get("action")?.as_str()?) {
            Ok(action) => action,
            Err(reason) => return Some(reason),
        };
        if facts.model.is_some()
            && let Err(reason) = self.image_model(facts, args, action)
        {
            return Some(reason);
        }
        if action == ComputerActionKind::Batch {
            return batch::mutation_count(args).err();
        }
        if action == ComputerActionKind::LaunchApp {
            return file_to_open(args).err();
        }
        let by_element = ["element_index", "element_title", "element_role"]
            .iter()
            .any(|field| args.get(*field).is_some_and(|value| !value.is_null()));
        if !by_element
            || !matches!(
                action,
                ComputerActionKind::Click | ComputerActionKind::SetValue
            )
        {
            return None;
        }
        let generation = match required_generation(args) {
            Ok(generation) => generation,
            Err(reason) => return Some(reason),
        };
        let last = self
            .seats
            .of(&facts.session_id)
            .last_app
            .lock()
            .await
            .clone();
        let app = resolve_sticky_app(args, last.as_deref()).ok()?;
        let apps = self.harness.list_apps().await.ok()?;
        let app = match_app(&apps, &app)?;
        let ctx = Self::parse_context(facts).ok()?;
        let key = self.snapshot_key(&app.bundle_id, &ctx);
        let seat = self.seats.of(&ctx.session_id);
        let cache = seat.cache.lock().await;
        resolve_target_index(args, &cache, &key, generation)
            .and_then(|index| match index {
                Some(index) => cache.element_by_index(&key, generation, index).map(|_| ()),
                None => Ok(()),
            })
            .err()
    }

    async fn call_in_words(
        &self,
        arguments: &str,
    ) -> Option<aidaemon_tools::semantics::CallInWords> {
        let args = serde_json::from_str::<Value>(arguments).ok()?;
        let seat = self.seats.described(None, optional_generation(&args)).await;
        let last = seat.last_app.lock().await.clone();
        let app = resolve_sticky_app(&args, last.as_deref()).ok()?;
        let apps = self.harness.list_apps().await.ok()?;
        let app = match_app(&apps, &app)?;
        let focus = self.harness.focus(app);
        let cache = seat.cache.lock().await;
        // The state the call names, and no other: its numbers mean nothing
        // in a newer one.
        let seen = optional_generation(&args)
            .and_then(|generation| cache.with_generation(&app.bundle_id, generation));
        let made = self.made.load(std::sync::atomic::Ordering::SeqCst);
        words::call_in_words(&args, app, seen, focus.as_ref(), made)
    }

    async fn owner_approval_request(
        &self,
        call: &crate::tools::traits::ApprovalCall<'_>,
        facts: &ToolCallContext,
    ) -> crate::tools::traits::OwnerApprovalNeed {
        match self.owner_approval_need(call.arguments, facts).await {
            Some(need) => crate::tools::traits::OwnerApprovalNeed::Ask(need.request),
            None => crate::tools::traits::OwnerApprovalNeed::Unjudged,
        }
    }

    fn call_semantics(&self, arguments: &str) -> ToolCallSemantics {
        let Ok(args) = serde_json::from_str::<Value>(arguments) else {
            return ToolCallSemantics::default();
        };
        let action = args
            .get("action")
            .and_then(|v| v.as_str())
            .and_then(|a| ComputerActionKind::parse(a).ok());
        let observation = matches!(
            action,
            Some(
                ComputerActionKind::ListApps
                    | ComputerActionKind::GetAppState
                    | ComputerActionKind::Screenshot
            )
        );
        if observation {
            ToolCallSemantics::observation()
        } else {
            ToolCallSemantics::mutation()
        }
    }

    fn capabilities(&self) -> ToolCapabilities {
        ToolCapabilities {
            read_only: false,
            external_side_effect: true,
            needs_approval: true,
            idempotent: false,
            // Not high_impact_write: the policy tool filter strips high-impact
            // tools on low-risk turns, which would hide computer_use from the
            // model entirely (it then improvises with browser). Risk is gated by
            // the tool's own approval ladder (session → per-app → consequential),
            // matching how `browser` declares its capabilities.
            high_impact_write: false,
        }
    }

    fn tool_role(&self) -> ToolRole {
        ToolRole::Action
    }

    /// A cancelled turn is dropped and never reaches `on_task_end`. Its unlock
    /// question would hold the phone, and its unlock the Mac, until each runs
    /// out. After an ordinary end there is nothing left to finish.
    fn set_run_live(&self, task_id: &str, live: bool) {
        if !live
            && let Some(locked) = self.locked_use.clone()
            && let Ok(runtime) = tokio::runtime::Handle::try_current()
        {
            let task_id = task_id.to_string();
            runtime.spawn(async move { locked.finish(&task_id).await });
        }
    }

    async fn on_task_end(&self, task_id: &str, session_id: &str) -> anyhow::Result<()> {
        if let Some(summary) = self.session_telemetry.finish_task(task_id).await {
            telemetry::log_session_end(task_id, session_id, &summary);
        }
        if let Some(locked) = &self.locked_use {
            locked.finish(task_id).await;
        }
        self.seats
            .of(session_id)
            .cache
            .lock()
            .await
            .clear_task(task_id);
        self.pins.clear_task(task_id).await;
        self.approval_state.clear_task(task_id).await;
        self.last_mutation_sig.lock().await.remove(task_id);
        Ok(())
    }

    fn is_available(&self) -> bool {
        self.config.enabled
    }
}

#[cfg(test)]
pub async fn test_tool(config: ComputerUseConfig, inbox: PathBuf) -> ComputerUseTool {
    use crate::settings::FilesConfig;

    let files = FilesConfig {
        vision_enabled: true,
        ..Default::default()
    };
    let (media_tx, _media_rx) = mpsc::channel(1);
    let tool = ComputerUseTool::new(
        config,
        VisionConfig::from_files(&files),
        inbox,
        media_tx,
        None,
        Desktop::Scripted,
    );
    tool.approval_state
        .approve_all_for_test("telegram:1", "com.apple.calculator")
        .await;
    tool
}

#[cfg(test)]
mod benchmarks;

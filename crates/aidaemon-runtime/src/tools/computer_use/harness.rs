use async_trait::async_trait;

use super::cache::SnapshotCache;
use super::types::{AppInfo, AppSnapshot, PointTarget};

#[derive(Debug, Clone)]
pub struct HarnessRequestContext {
    pub task_id: String,
    pub session_id: String,
    /// False for accessibility-only observations. Skip capture at the source.
    pub capture_image: bool,
    /// The picture is what was asked for, not an extra: show the window for
    /// it if need be.
    pub image_required: bool,
    /// The resolved app the dispatcher will check against the owner grant.
    /// A low-level probe may instead resolve its own target.
    pub target: Option<AppInfo>,
}

/// An already validated step. No arbitrary keyboard combinations or targets.
#[derive(Debug, PartialEq, Eq)]
pub enum BatchStep {
    Find,
    /// Command+n. Always followed by `WaitNew`.
    New,
    /// A click that opens the item to write in, on the element these typed
    /// arguments name. Followed by `WaitNew`, or by plain keys, which go to
    /// the app itself and never to a text field.
    Open(serde_json::Value),
    /// Command+l, in a web browser. Always followed by `WaitAddress`.
    Address,
    /// The browser's own address field has the focus, all of it selected.
    WaitAddress,
    /// Command+t, in a web browser. Always followed by `WaitNewTab`.
    NewTab,
    /// The address field has the focus and is empty, as a new tab's is: the
    /// tab from before must not be sent elsewhere.
    WaitNewTab,
    /// The new item is in front, with an empty text field in focus. The old
    /// item's field keeps the focus for a moment after the key.
    WaitNew,
    /// Return in the field this batch just wrote. Always the last step.
    Submit,
    /// Return after a calculation, for an app that takes the keys itself.
    /// Never in a text field, where it could send. Always the last step.
    Enter,
    Key(String),
    WaitSearch,
    TypeSearch(String),
    /// Tab, out of the field this batch wrote or on from the last Tab. Always
    /// followed by `WaitMoved`.
    Tab,
    /// The focus has left where it was before the Tab.
    WaitMoved,
    /// The focus is in an empty text field.
    WaitEmpty,
    /// Pin the recipient. Never send a global select-all.
    SelectAll,
    ReplaceText(String),
    /// The role the focused field must have; `None` takes any text field.
    WaitText(Option<&'static str>),
    InsertText(String),
    /// Return in the field this batch just wrote, then more text. Only once
    /// the field shows that the key began a new line: in a chat it sends.
    AddLine(String),
    SetField {
        index: u32,
        value: String,
        /// Only into an empty field: the caller typed, it did not ask to
        /// replace a draft.
        empty: bool,
    },
    Scroll {
        horizontal: bool,
        forward: bool,
    },
}

impl BatchStep {
    pub(super) fn probe(&self) -> bool {
        matches!(
            self,
            Self::WaitSearch
                | Self::WaitText(_)
                | Self::WaitNew
                | Self::WaitMoved
                | Self::WaitAddress
                | Self::WaitNewTab
                | Self::WaitEmpty
        )
    }

    /// The text the step writes, if it writes any.
    pub(super) fn text(&self) -> Option<&str> {
        match self {
            Self::ReplaceText(text)
            | Self::InsertText(text)
            | Self::SetField { value: text, .. } => Some(text),
            _ => None,
        }
    }

    pub(super) fn writes_text(&self) -> bool {
        self.text().is_some()
    }
}

/// What became of the text a batch submitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Submission {
    /// The field still holds it.
    Held,
    /// The field let go of it, but the app does not show it.
    Taken,
    /// The field let go of it and the app shows it once more than before.
    Shown,
}

/// Held only for the life of a batch. False means a probe is not ready yet.
pub trait BatchInput: Send {
    /// Bind every indexed field before the first write. No coordinate fallback.
    fn bind_fields(&mut self, _: &[&super::types::IndexedElement]) -> Result<(), String> {
        Err("This desktop cannot bind form fields".into())
    }

    /// Bind the element an `Open` step clicks.
    fn bind_open(&mut self, _: &super::types::IndexedElement) -> Result<(), String> {
        Err("This desktop cannot click in a batch".into())
    }

    fn perform(&mut self, step: &BatchStep) -> Result<bool, String>;

    /// What a step still waits on, for the error when its time is up.
    fn waits_on(&self) -> Option<String> {
        None
    }

    /// Read the same retained controls after refresh, never an unrelated label.
    fn verify_edits(&self, _: usize) -> Result<(), String> {
        Err("This desktop cannot verify edits".into())
    }

    /// Whether a field this batch wrote holds `text`, with what was there
    /// before it.
    fn field_holds(&self, _text: &str) -> bool {
        false
    }

    /// What `after` and the submitted field say about the submitted text.
    fn submission(&self, _after: &AppSnapshot) -> Submission {
        Submission::Held
    }
}

#[async_trait]
pub trait ComputerHarness: Send + Sync {
    fn check_permissions(&self) -> Result<(), String>;

    fn check_capture_permission(&self) -> Result<(), String> {
        Ok(())
    }

    /// True when the OS session reports the screen as locked. Observations
    /// (screenshots, accessibility reads) still work while locked, so the
    /// dispatcher stamps this onto observation results — otherwise the model
    /// only discovers the lock when its first click bounces, and tends to
    /// route around the error instead of telling the user (live 2026-07-12).
    fn screen_is_locked(&self) -> bool {
        false
    }

    /// Where typing would go in `app` now; `None` when it cannot be read.
    fn focus(&self, _app: &AppInfo) -> Option<super::words::Focus> {
        None
    }

    /// Whether `app` takes input where it is, its window behind others.
    fn works_behind(&self, _app: &AppInfo) -> bool {
        false
    }

    /// `bring_forward`: the caller named the exact window state it saw, so the
    /// app may be put in front. Otherwise it must be there already, or take
    /// input where it is.
    fn begin_batch(
        &self,
        app: &AppInfo,
        snapshot: &AppSnapshot,
        bring_forward: bool,
    ) -> Result<Box<dyn BatchInput>, String>;

    async fn list_apps(&self) -> Result<Vec<AppInfo>, String>;

    /// Launch an installed app, or ask macOS to reopen it when the process is
    /// already running without a window, and wait until the process/window are
    /// ready. Returns the app's identity (no screenshot is taken — capturing is
    /// gated behind per-app approval, which the caller runs before the first
    /// `get_app_state`).
    async fn launch_app(&self, app: &str) -> Result<AppInfo, String>;

    /// Open `file` in this running app, as dropping it on the app's icon
    /// does, and wait for the app to show it. Works for apps whose own file
    /// picker says nothing to accessibility.
    async fn open_file(&self, app: &AppInfo, file: &std::path::Path) -> Result<(), String>;

    async fn get_app_state(
        &self,
        app: &str,
        ctx: &HarnessRequestContext,
        cache: &mut SnapshotCache,
    ) -> Result<AppSnapshot, String>;

    /// Capture only the app window image — no accessibility-tree walk and, by
    /// design, NO new cached snapshot. A screenshot is a pure observation: it
    /// must not advance the element generation, or every mutation issued after a
    /// screenshot would be rejected as stale (the model can't see the bumped
    /// number). The returned snapshot carries the PNG for delivery; its element
    /// list is empty and its generation field is unset (the dispatch reports the
    /// existing cached generation instead).
    async fn capture_screenshot(&self, app: &AppInfo) -> Result<AppSnapshot, String>;

    /// `generation` is optional: activation has no element target, so a stale
    /// snapshot can't misdirect it, and activating is often the first action on
    /// an app (before any get_app_state). When present it is still validated.
    async fn activate_app(
        &self,
        app: &str,
        generation: Option<u64>,
        ctx: &HarnessRequestContext,
        cache: &mut SnapshotCache,
    ) -> Result<AppSnapshot, String>;

    /// What a coordinate click at the normalized point (`x`, `y`) over the
    /// app's window would land on, read without clicking. A harness that
    /// cannot tell says [`PointTarget::Unidentified`], so the click asks the
    /// owner every time.
    async fn point_target(&self, _app: &str, _x: f64, _y: f64) -> PointTarget {
        PointTarget::Unidentified
    }

    async fn click(
        &self,
        app: &str,
        generation: u64,
        element_index: Option<u32>,
        x: Option<f64>,
        y: Option<f64>,
        ctx: &HarnessRequestContext,
        cache: &mut SnapshotCache,
    ) -> Result<(AppSnapshot, Option<u32>, &'static str), String>;

    /// Type `text`. When `element_index` is `Some`, focus that element first (so
    /// the text lands in the intended field rather than in whatever happened to
    /// hold keyboard focus); when `None`, type into the current focus.
    async fn type_text(
        &self,
        app: &str,
        generation: u64,
        element_index: Option<u32>,
        text: &str,
        ctx: &HarnessRequestContext,
        cache: &mut SnapshotCache,
    ) -> Result<AppSnapshot, String>;

    async fn press_key(
        &self,
        app: &str,
        generation: u64,
        key: &str,
        ctx: &HarnessRequestContext,
        cache: &mut SnapshotCache,
    ) -> Result<AppSnapshot, String>;

    /// Scroll `direction`. When `element_index` is `Some`, position over that
    /// element first so the right pane scrolls; when `None`, scroll the focused
    /// window/page (so "scroll the feed" works without naming an element).
    async fn scroll(
        &self,
        app: &str,
        generation: u64,
        element_index: Option<u32>,
        direction: &str,
        pages: f64,
        ctx: &HarnessRequestContext,
        cache: &mut SnapshotCache,
    ) -> Result<(AppSnapshot, Option<u32>), String>;

    async fn set_value(
        &self,
        app: &str,
        generation: u64,
        element_index: u32,
        value: &str,
        ctx: &HarnessRequestContext,
        cache: &mut SnapshotCache,
    ) -> Result<(AppSnapshot, u32), String>;
}

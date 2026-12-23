//! macOS Accessibility + screen capture backend for `computer_use`.
#![allow(dead_code, clippy::too_many_arguments)]

use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use axuielement::AXUIElement;
use axuielement::ax_action::AX_PRESS_ACTION;
use axuielement::ax_attribute::attributes::{
    AX_CANCEL_BUTTON_ATTRIBUTE, AX_DEFAULT_BUTTON_ATTRIBUTE, AX_DESCRIPTION_ATTRIBUTE,
    AX_ENABLED_ATTRIBUTE, AX_FOCUSED_ATTRIBUTE, AX_MAIN_ATTRIBUTE, AX_PARENT_ATTRIBUTE,
    AX_POSITION_ATTRIBUTE, AX_ROLE_ATTRIBUTE, AX_SIZE_ATTRIBUTE, AX_SUBROLE_ATTRIBUTE,
    AX_TITLE_ATTRIBUTE, AX_VALUE_ATTRIBUTE, AX_WINDOWS_ATTRIBUTE, AXURL_ATTRIBUTE,
};
use axuielement::{is_process_trusted, is_process_trusted_with_prompt};
use enigo::{Button, Coordinate, Direction, Enigo, Key, Keyboard, Mouse, Settings};
use xcap::Window;
use xcap::image::RgbaImage;
use xcap::image::imageops::FilterType;

use crate::settings::ComputerUseConfig;

use super::cache::{SnapshotCache, SnapshotKey};
use super::harness::{BatchInput, BatchStep, ComputerHarness, HarnessRequestContext, Submission};
use super::policy::{is_prohibited_bundle, is_secure_element, is_text_input_element};
use super::types::{
    AppInfo, AppSnapshot, AxWalkLimits, ElementBounds, IndexedElement, PointTarget, WindowFrame,
    is_browser_bundle, normalized_to_global_point,
};

const ACCESSIBILITY_HELP: &str = "Accessibility permission is required. \
Grant it in System Settings → Privacy & Security → Accessibility for aidaemon, then retry.";
const SCREEN_RECORDING_HELP: &str = "Screen Recording permission is required. \
Grant it in System Settings → Privacy & Security → Screen Recording for aidaemon. \
This permission only takes effect after the daemon is restarted.";
const NO_ACCESSIBLE_WINDOW_ERROR: &str = "No accessible window found for app";

const LOCKED_SCREEN_HELP: &str = "The Mac screen is locked — macOS routes all keyboard \
and mouse input to the lock screen, so computer_use cannot type or click in any app until \
it is unlocked. (Reading state and screenshots still work, which is why a screenshot may \
look correct.) Stop and ask the user to unlock the Mac, then retry.";

// CoreGraphics screen-capture authorization (macOS 10.15+). Preflight is a
// non-prompting probe; Request triggers the system prompt and registers the
// app in the Screen Recording pane so the user has something to toggle.
// CGSessionCopyCurrentDictionary exposes the login-session state (incl. screen
// lock); it returns NULL when there is no owning GUI session.
#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGPreflightScreenCaptureAccess() -> bool;
    fn CGRequestScreenCaptureAccess() -> bool;
    fn CGSessionCopyCurrentDictionary() -> *const std::ffi::c_void;
    fn CGEventCreate(source: *const std::ffi::c_void) -> *mut std::ffi::c_void;
    fn CGEventGetLocation(event: *const std::ffi::c_void) -> CgPoint;
    fn CGEventCreateMouseEvent(
        source: *const std::ffi::c_void,
        kind: u32,
        at: CgPoint,
        button: u32,
    ) -> *mut std::ffi::c_void;
    fn CGEventPostToPid(pid: i32, event: *mut std::ffi::c_void);
    fn CGWindowListCopyWindowInfo(options: u32, relative_to: u32) -> *const std::ffi::c_void;
}

// Minimal CoreFoundation surface for reading one boolean out of the session
// dictionary. The framework is already linked transitively; declaring just
// these four entry points avoids taking a direct core-foundation crate dep
// (two major versions are already in the tree).
#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFStringCreateWithCString(
        alloc: *const std::ffi::c_void,
        c_str: *const std::ffi::c_char,
        encoding: u32,
    ) -> *const std::ffi::c_void;
    fn CFDictionaryGetValue(
        dict: *const std::ffi::c_void,
        key: *const std::ffi::c_void,
    ) -> *const std::ffi::c_void;
    fn CFBooleanGetValue(boolean: *const std::ffi::c_void) -> u8;
    fn CFRelease(cf: *const std::ffi::c_void);
}

pub struct MacOsHarness {
    config: ComputerUseConfig,
}

impl MacOsHarness {
    pub fn new(config: ComputerUseConfig) -> Self {
        Self { config }
    }
}

#[async_trait]
impl ComputerHarness for MacOsHarness {
    fn screen_is_locked(&self) -> bool {
        screen_is_locked()
    }

    fn focus(&self, app: &AppInfo) -> Option<super::words::Focus> {
        let element = AXUIElement::from_pid(app.pid)?;
        let focused = element
            .element_attribute("AXFocusedUIElement")
            .ok()
            .flatten()?;
        Some(super::words::Focus {
            role: optional_string_attr(&focused, AX_ROLE_ATTRIBUTE)?,
            subrole: optional_string_attr(&focused, AX_SUBROLE_ATTRIBUTE),
            // Its label alone: what the field holds is not its name.
            title: structural_label(&focused),
            window: focused_or_main_window(&element)
                .ok()
                .and_then(|window| optional_string_attr(&window, AX_TITLE_ATTRIBUTE))
                .unwrap_or_default(),
        })
    }

    fn check_permissions(&self) -> Result<(), String> {
        // Accessibility — needed for the AX tree walk and AX/enigo input.
        if !is_process_trusted() {
            // On the first failed check, ask macOS to show the grant dialog —
            // this also registers aidaemon in the Accessibility pane so the user
            // can toggle it on instead of hunting for it with the "+" button.
            static AX_PROMPTED: AtomicBool = AtomicBool::new(false);
            if !AX_PROMPTED.swap(true, Ordering::SeqCst) {
                let _ = is_process_trusted_with_prompt();
            }
            return Err(ACCESSIBILITY_HELP.to_string());
        }
        Ok(())
    }

    fn check_capture_permission(&self) -> Result<(), String> {
        // Screen Recording — needed for window capture. Check it explicitly so
        // the model gets an accurate, actionable error instead of a downstream
        // "no capturable window" from the capture backend.
        // SAFETY: both are simple C predicates with no arguments.
        if !unsafe { CGPreflightScreenCaptureAccess() } {
            static SCREEN_PROMPTED: AtomicBool = AtomicBool::new(false);
            if !SCREEN_PROMPTED.swap(true, Ordering::SeqCst) {
                // Triggers the system prompt and registers aidaemon in the
                // Screen Recording pane. The grant only applies after restart.
                unsafe { CGRequestScreenCaptureAccess() };
            }
            return Err(SCREEN_RECORDING_HELP.to_string());
        }
        Ok(())
    }

    fn works_behind(&self, app: &AppInfo) -> bool {
        blocking(|| front::works_behind(app, None))
    }

    fn begin_batch(
        &self,
        app: &AppInfo,
        snapshot: &AppSnapshot,
        bring_forward: bool,
    ) -> Result<Box<dyn BatchInput>, String> {
        blocking(|| {
            verify_target(app)?;
            if !bring_forward && !front::works_behind(app, None) {
                verify_foreground(app)?;
            }
            let hands = front::Hands::on(app, None)?;
            let window = hands.window(app)?.ok_or("No focused window")?;
            if window.pid().ok() != Some(app.pid)
                || optional_string_attr(&window, AX_TITLE_ATTRIBUTE)
                    .as_deref()
                    .unwrap_or(&app.name)
                    != snapshot.window_title
            {
                return Err("Focused window changed. Inspect again.".into());
            }
            Ok(Box::new(MacBatch {
                targets: Default::default(),
                limits: walk_limits(&self.config, app),
                app: app.clone(),
                hands,
                window,
                key_target: None,
                new_item: None,
                opens: None,
                waiting: None,
                tab_from: None,
                in_focus: None,
                find_from: None,
            }) as Box<dyn BatchInput>)
        })
    }

    async fn list_apps(&self) -> Result<Vec<AppInfo>, String> {
        blocking(|| {
            self.check_permissions()?;
            list_running_apps()
        })
    }

    async fn launch_app(&self, app: &str) -> Result<AppInfo, String> {
        blocking(|| {
            self.check_permissions()?;
            // `/usr/bin/open` is deliberately called even when the process is
            // already running. A macOS app can remain in the process list after its
            // last window is closed; returning that process unchanged made
            // launch_app a no-op and the following get_app_state failed with
            // "No accessible window found for app".
            let timeout = self.config.action_timeout().max(Duration::from_secs(5));
            // It comes to the front: not in the middle of another agent's
            // input there.
            let _front = front::hold();
            let resolved = open_and_wait_for_running_app(app, timeout)?;
            if is_prohibited_bundle(&resolved.bundle_id) {
                return Err(format!(
                    "App '{}' ({}) is blocked by computer_use policy",
                    resolved.name, resolved.bundle_id
                ));
            }
            // `open` returns before the app has necessarily created its AX window.
            // Wait for window readiness so launch_app's immediate get_app_state is
            // not exposed to a launch race.
            wait_for_accessible_window(&resolved, timeout)?;
            Ok(resolved)
        })
    }

    async fn open_file(&self, app: &AppInfo, file: &std::path::Path) -> Result<(), String> {
        blocking(|| {
            self.check_permissions()?;
            if is_prohibited_bundle(&app.bundle_id) {
                return Err(format!(
                    "App '{}' ({}) is blocked by computer_use policy",
                    app.name, app.bundle_id
                ));
            }
            let shown = || {
                let window = working_window(app)?;
                let title = optional_string_attr(&window, AX_TITLE_ATTRIBUTE)?;
                Some((title, document_of(&window)))
            };
            let before = shown();
            let _front = front::hold();
            let status = Command::new("/usr/bin/open")
                .args(["-b", &app.bundle_id])
                .arg(file)
                .status()
                .map_err(|e| format!("Could not open the file: {e}"))?;
            if !status.success() {
                return Err(format!("{} did not take {}", app.name, file.display()));
            }
            // The title names the document. An app with its own event loop
            // may leave the request waiting until it gets some input (live
            // 2026-12-22: Blender sat on it for 8 s, and took it 0.2 s after
            // the pointer moved), so it is given one that does nothing.
            let began = Instant::now();
            let mut nudges = 0;
            while began.elapsed() < Duration::from_secs(5) {
                std::thread::sleep(Duration::from_millis(100));
                let now = shown();
                let settled = now != before && began.elapsed() > Duration::from_millis(1500);
                if settled
                    || now.is_some_and(|(title, document)| {
                        super::shows_file(&title, document.as_deref(), file)
                    })
                {
                    break;
                }
                if began.elapsed() > Duration::from_millis(400) * (nudges + 1) {
                    nudge(app.pid);
                    nudges += 1;
                }
            }
            Ok(())
        })
    }

    async fn get_app_state(
        &self,
        app: &str,
        ctx: &HarnessRequestContext,
        cache: &mut SnapshotCache,
    ) -> Result<AppSnapshot, String> {
        blocking(|| {
            self.check_permissions()?;
            let resolved = resolve_target(app, ctx)?;
            if is_prohibited_bundle(&resolved.bundle_id) {
                return Err(format!(
                    "App '{}' ({}) is blocked by computer_use policy",
                    resolved.name, resolved.bundle_id
                ));
            }
            let _front = show_page(&resolved, ctx.image_required)?;
            capture_app(resolved, &self.config, cache, ctx)
        })
    }

    async fn capture_screenshot(&self, app: &AppInfo) -> Result<AppSnapshot, String> {
        blocking(|| {
            self.check_permissions()?;
            let resolved = verify_target(app)?;
            if is_prohibited_bundle(&resolved.bundle_id) {
                return Err(format!(
                    "App '{}' ({}) is blocked by computer_use policy",
                    resolved.name, resolved.bundle_id
                ));
            }
            self.check_capture_permission()?;
            // Image only: no AX walk, no cache.store — so the element generation is
            // left untouched and a mutation issued after this screenshot is not stale.
            let _front = show_page(&resolved, true)?;
            let window = working_window(&resolved);
            let png = capture_window_png(&resolved, window.as_ref(), &self.config)?;
            Ok(AppSnapshot {
                generation: 0,
                bundle_id: resolved.bundle_id,
                app_name: resolved.name,
                pid: resolved.pid,
                window_id: window.as_ref().and_then(window_number).unwrap_or(1).into(),
                window_title: window
                    .as_ref()
                    .and_then(|window| optional_string_attr(window, AX_TITLE_ATTRIBUTE))
                    .unwrap_or_default(),
                document: window.as_ref().and_then(document_of),
                page: None,
                elements: Vec::new(),
                truncated: false,
                png,
            })
        })
    }

    async fn activate_app(
        &self,
        app: &str,
        generation: Option<u64>,
        ctx: &HarnessRequestContext,
        cache: &mut SnapshotCache,
    ) -> Result<AppSnapshot, String> {
        blocking(|| {
            let resolved = resolve_target(app, ctx)?;
            let key = snapshot_key(resolved.bundle_id.clone(), ctx);
            if let Some(generation) = generation {
                cache.validate_generation(&key, generation)?;
            }
            let _front = front::hold();
            activate_app(&resolved)?;
            // Setting a windowless process frontmost does not necessarily create a
            // window. Re-open it through LaunchServices when needed, then wait for
            // the new window before capturing state.
            if !accessible_window_exists(&resolved).unwrap_or(false) {
                launch_app_process(if resolved.bundle_id.is_empty() {
                    &resolved.name
                } else {
                    &resolved.bundle_id
                })?;
            }
            wait_for_accessible_window(&resolved, self.config.action_timeout())?;
            capture_app(resolved, &self.config, cache, ctx)
        })
    }

    async fn point_target(&self, app: &str, x: f64, y: f64) -> PointTarget {
        blocking(|| {
            let Ok(resolved) = resolve_app(app) else {
                return PointTarget::Unidentified;
            };
            let Ok(frame) = window_frame(&resolved) else {
                return PointTarget::Unidentified;
            };
            let (px, py) = normalized_to_global_point(x, y, frame);
            element_at_point(resolved.pid, px, py)
                .map_or(PointTarget::Unidentified, PointTarget::InApp)
        })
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
    ) -> Result<(AppSnapshot, Option<u32>, &'static str), String> {
        blocking(|| {
            let resolved = resolve_target(app, ctx)?;
            let key = snapshot_key(resolved.bundle_id.clone(), ctx);

            if let Some(index) = element_index {
                // Element targeting reads the cached snapshot, so the generation
                // must still be valid. Coordinate clicks (below) don't touch the
                // cache and skip this — they need no prior get_app_state.
                cache.validate_generation(&key, generation)?;
                let element = cache.element_by_index(&key, generation, index)?.clone();
                // An AX press moves nothing: show the owner where it is.
                if let Some(bounds) = element.bounds {
                    show_pointer(&bounds, true);
                }
                // Web content frequently accepts an AX press without firing the page's
                // JS click handler — AX reports success but nothing happens (e.g. a
                // LinkedIn Like). So for browsers, and apps drawn by one, go straight to a real synthetic
                // cursor click, which does fire web handlers. For native apps prefer
                // AX-press: it needs no foreground and doesn't move the real cursor.
                // Behind other windows there is no cursor to click with: the
                // state after shows whether the page took the press.
                let web = renders_web(&resolved);
                let behind = web && front::works_behind(&resolved, Some(ctx));
                if (!web || behind) && press_element_via_ax(&resolved, &element, &self.config)? {
                    let refreshed = capture_after_input(resolved, &self.config, cache, ctx)?;
                    return Ok((refreshed, Some(index), "ax_press"));
                }
                let _front = front::hold();
                ensure_foreground(&resolved)?;
                click_element(&element)?;
                let method = if web { "cursor_web" } else { "cursor" };
                let refreshed = capture_after_input(resolved, &self.config, cache, ctx)?;
                return Ok((refreshed, Some(index), method));
            }

            // Coordinate clicks: the model points in normalized image space
            // ([0, NORMALIZED_COORD_MAX] per axis) over the screenshot it saw. We
            // translate through the window's live frame to a global point — the
            // model never handles global desktop coordinates it can't derive from a
            // window-cropped image. Goes through the synthetic cursor (needs
            // frontmost); no accessibility snapshot required.
            let (nx, ny) = match (x, y) {
                (Some(x), Some(y)) => (x, y),
                _ => {
                    return Err(
                        "click requires either element_index/element_title, or both x and y \
                         normalized coordinates (0-1000, read off the screenshot)"
                            .to_string(),
                    );
                }
            };
            let frame = window_frame(&resolved)?;
            let (px, py) = normalized_to_global_point(nx, ny, frame);
            cursors::show(px, py, true);
            if front::works_behind(&resolved, Some(ctx)) && front::press_at(&resolved, px, py) {
                return Ok((
                    capture_after_input(resolved, &self.config, cache, ctx)?,
                    None,
                    "coordinate",
                ));
            }
            let _front = front::hold();
            ensure_foreground(&resolved)?;
            clear_at_point(&resolved, px, py)?;
            click_global_point(px, py)?;
            Ok((
                capture_after_input(resolved, &self.config, cache, ctx)?,
                None,
                "coordinate",
            ))
        })
    }

    async fn type_text(
        &self,
        app: &str,
        generation: u64,
        element_index: Option<u32>,
        text: &str,
        ctx: &HarnessRequestContext,
        cache: &mut SnapshotCache,
    ) -> Result<AppSnapshot, String> {
        blocking(|| {
            let resolved = resolve_target(app, ctx)?;
            let key = snapshot_key(resolved.bundle_id.clone(), ctx);
            cache.validate_generation(&key, generation)?;
            // A field that takes the text as a value needs neither the
            // keyboard nor the front.
            let named = match element_index {
                Some(index) => {
                    is_text_input_element(cache.element_by_index(&key, generation, index)?)
                }
                None => true,
            };
            if named && front::write_behind(&resolved, element_index, text, &self.config)? {
                return capture_after_input(resolved, &self.config, cache, ctx);
            }
            if named && front::works_behind(&resolved, Some(ctx)) {
                let field = match element_index {
                    Some(index) => live_element(&resolved, index, &self.config)?,
                    None => None,
                };
                if let Some(bounds) = field.as_ref().and_then(element_bounds) {
                    show_pointer(&bounds, true);
                }
                if field.is_some() == element_index.is_some()
                    && front::type_behind(&resolved, field.as_ref(), text)?
                {
                    return capture_after_input(resolved, &self.config, cache, ctx);
                }
            }
            let _front = front::hold();
            // If a target field was named, focus it first so the keystrokes land
            // there instead of in whatever control currently holds focus. Prefer an
            // AX press (no foreground needed); fall back to a synthetic cursor click.
            if let Some(index) = element_index {
                let element = cache.element_by_index(&key, generation, index)?.clone();
                if let Some(bounds) = element.bounds {
                    show_pointer(&bounds, true);
                }
                if !press_element_via_ax(&resolved, &element, &self.config)? {
                    ensure_foreground(&resolved)?;
                    click_element(&element)?;
                }
                // Focusing a text field places the cursor without selecting, so
                // typing would insert into any leftover content (e.g. a stale URL in
                // the address bar). Select-all first so the new text replaces it.
                if is_text_input_element(&element) {
                    ensure_foreground(&resolved)?;
                    press_key_combo("Command+a")?;
                }
            }
            ensure_foreground(&resolved)?;
            let mut enigo = Enigo::new(&Settings::default()).map_err(|e| e.to_string())?;
            enigo
                .text(text)
                .map_err(|e| format!("Failed to type text: {e}"))?;
            capture_after_input(resolved, &self.config, cache, ctx)
        })
    }

    async fn press_key(
        &self,
        app: &str,
        generation: u64,
        key: &str,
        ctx: &HarnessRequestContext,
        cache: &mut SnapshotCache,
    ) -> Result<AppSnapshot, String> {
        blocking(|| {
            let resolved = resolve_target(app, ctx)?;
            let key_id = snapshot_key(resolved.bundle_id.clone(), ctx);
            cache.validate_generation(&key_id, generation)?;
            front::Hands::on(&resolved, Some(ctx))?.press(&resolved, key)?;
            capture_after_input(resolved, &self.config, cache, ctx)
        })
    }

    async fn scroll(
        &self,
        app: &str,
        generation: u64,
        element_index: Option<u32>,
        direction: &str,
        pages: f64,
        ctx: &HarnessRequestContext,
        cache: &mut SnapshotCache,
    ) -> Result<(AppSnapshot, Option<u32>), String> {
        blocking(|| {
            let resolved = resolve_target(app, ctx)?;
            let key = snapshot_key(resolved.bundle_id.clone(), ctx);
            if let Some(index) = element_index {
                cache.element_by_index(&key, generation, index)?;
            } else {
                cache.validate_generation(&key, generation)?;
            }
            if front::works_behind(&resolved, Some(ctx)) {
                let element = match element_index {
                    Some(index) => live_element(&resolved, index, &self.config)?,
                    None => None,
                };
                if let Some(bounds) = element.as_ref().and_then(element_bounds) {
                    show_pointer(&bounds, false);
                }
                if element.is_some() == element_index.is_some()
                    && front::scroll_behind(
                        &resolved,
                        element.as_ref(),
                        direction,
                        pages,
                        &self.config,
                    )?
                {
                    // What scrolls in may load only then.
                    std::thread::sleep(Duration::from_millis(200));
                    return Ok((
                        capture_after_input(resolved, &self.config, cache, ctx)?,
                        element_index,
                    ));
                }
            }
            let _front = front::hold();
            // A named element scopes the scroll to that pane: move the cursor over it
            // so the wheel events target it. With no element, scroll the focused
            // window (the common "scroll the page/feed" case).
            match element_index {
                Some(index) => {
                    let element = cache.element_by_index(&key, generation, index)?.clone();
                    ensure_foreground(&resolved)?;
                    if let Some(bounds) = element.bounds {
                        show_pointer(&bounds, false);
                        let _ = move_cursor_to_element(&bounds);
                    }
                }
                None => {
                    cache.validate_generation(&key, generation)?;
                    ensure_foreground(&resolved)?;
                }
            }
            scroll_direction(direction, pages)?;
            Ok((
                capture_after_input(resolved, &self.config, cache, ctx)?,
                element_index,
            ))
        })
    }

    async fn set_value(
        &self,
        app: &str,
        generation: u64,
        element_index: u32,
        value: &str,
        ctx: &HarnessRequestContext,
        cache: &mut SnapshotCache,
    ) -> Result<(AppSnapshot, u32), String> {
        blocking(|| {
            let resolved = resolve_target(app, ctx)?;
            let key = snapshot_key(resolved.bundle_id.clone(), ctx);
            let element = cache
                .element_by_index(&key, generation, element_index)?
                .clone();
            if front::write_behind(&resolved, Some(element_index), value, &self.config)? {
                return Ok((
                    capture_after_input(resolved, &self.config, cache, ctx)?,
                    element_index,
                ));
            }
            if let Some(bounds) = element.bounds {
                show_pointer(&bounds, true);
            }
            if front::works_behind(&resolved, Some(ctx))
                && let Some(field) = live_element(&resolved, element_index, &self.config)?
                && front::type_behind(&resolved, Some(&field), value)?
            {
                return Ok((
                    capture_after_input(resolved, &self.config, cache, ctx)?,
                    element_index,
                ));
            }
            let _front = front::hold();
            ensure_foreground(&resolved)?;
            click_element(&element)?;
            let mut enigo = Enigo::new(&Settings::default()).map_err(|e| e.to_string())?;
            enigo.text(value).map_err(|e| e.to_string())?;
            Ok((
                capture_after_input(resolved, &self.config, cache, ctx)?,
                element_index,
            ))
        })
    }
}

/// Run a synchronous harness call (osascript, AX tree walks, window capture,
/// polling sleeps) without stalling the async worker it was called on. On a
/// current-thread runtime (unit tests) it runs inline.
fn blocking<T>(f: impl FnOnce() -> T) -> T {
    match tokio::runtime::Handle::try_current() {
        Ok(handle) if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
            tokio::task::block_in_place(f)
        }
        _ => f(),
    }
}

/// A batch never activates or reclaims a window. Keep the original AX
/// objects alive so losing focus invalidates the sequence, even in one app.
mod batch_targets;
mod cursors;
mod front;
mod instances;
mod keys;
pub(super) mod lock_screen;
mod web_content;

struct MacBatch {
    /// The same ones for all of its steps.
    hands: front::Hands,
    targets: batch_targets::Targets,
    limits: AxWalkLimits,
    app: AppInfo,
    window: AXUIElement,
    key_target: Option<AXUIElement>,
    new_item: Option<batch_targets::NewItem>,
    /// What an `Open` step clicks.
    opens: Option<IndexedElement>,
    /// Since when a text field has been awaited.
    waiting: Option<Instant>,
    /// Where the focus was when Tab was pressed.
    tab_from: Option<AXUIElement>,
    /// What had the focus when the last step looked: its role and place.
    in_focus: Option<(String, Option<ElementBounds>)>,
    /// `in_focus` when Command+f was pressed.
    find_from: Option<(String, Option<ElementBounds>)>,
}

impl BatchInput for MacBatch {
    fn waits_on(&self) -> Option<String> {
        let (role, _) = self.in_focus.as_ref()?;
        Some(format!("The focus is in an {role}"))
    }
    fn bind_fields(&mut self, fields: &[&IndexedElement]) -> Result<(), String> {
        blocking(|| self.bind_form(fields))
    }
    fn bind_open(&mut self, element: &IndexedElement) -> Result<(), String> {
        self.opens = Some(element.clone());
        Ok(())
    }
    fn verify_edits(&self, count: usize) -> Result<(), String> {
        blocking(|| self.confirm_fields(count))
    }
    fn field_holds(&self, text: &str) -> bool {
        blocking(|| self.holds(text))
    }
    fn submission(&self, after: &AppSnapshot) -> Submission {
        blocking(|| self.submitted(after))
    }
    fn perform(&mut self, step: &BatchStep) -> Result<bool, String> {
        // Only the live desktop shares control with the paired owner.
        // Check again after the AX queries, just before sending input.
        if super::live_desktop::owner_holds() {
            return Err("Owner took control".into());
        }
        blocking(|| {
            if screen_is_locked() {
                return Err(LOCKED_SCREEN_HELP.into());
            }
            self.hands.check(&self.app)?;
            // The new item may be a window of its own.
            if *step == BatchStep::WaitNew {
                return self.new_item_ready();
            }
            // Calculator reports AXFocused=false on its focused window. If
            // the control owns focus, require both the retained window and
            // the current focused window to be this application's main one.
            let focused = optional_bool_attr(&self.window, AX_FOCUSED_ATTRIBUTE) == Some(true)
                || (optional_bool_attr(&self.window, AX_MAIN_ATTRIBUTE) == Some(true)
                    && self.hands.window(&self.app)?.is_some_and(|w| {
                        w.pid().ok() == Some(self.app.pid)
                            && optional_bool_attr(&w, AX_MAIN_ATTRIBUTE) == Some(true)
                    }));
            if !focused
                || matches!(
                    optional_string_attr(&self.window, AX_SUBROLE_ATTRIBUTE).as_deref(),
                    Some("AXDialog" | "AXSystemDialog")
                )
                || self
                    .window
                    .children()
                    .map_err(|e| e.to_string())?
                    .iter()
                    .any(|e| {
                        optional_string_attr(e, AX_ROLE_ATTRIBUTE).as_deref() == Some("AXSheet")
                    })
            {
                return Err("Window changed or a dialog needs attention".into());
            }
            if matches!(step, BatchStep::New | BatchStep::Open(_)) {
                self.open_item()?;
                return Ok(true);
            }
            let focus = self.hands.focused(&self.app)?;
            let Some(focus) = focus else {
                return if step.probe() {
                    Ok(false)
                } else {
                    Err("Cannot verify focus".into())
                };
            };
            let element = IndexedElement {
                role: optional_string_attr(&focus, AX_ROLE_ATTRIBUTE).unwrap_or_default(),
                subrole: optional_string_attr(&focus, AX_SUBROLE_ATTRIBUTE),
                ..Default::default()
            };
            if focus.pid().ok() != Some(self.app.pid)
                || element.role.is_empty()
                || super::policy::is_secure_element(&element)
            {
                return Err("Cannot verify a non-secure target in this app".into());
            }
            self.in_focus = Some((element.role.clone(), element_bounds(&focus)));
            let search = (element.role == "AXSearchField"
                || element.subrole.as_deref() == Some("AXSearchField"))
                && optional_bool_attr(&focus, AX_ENABLED_ATTRIBUTE) == Some(true);
            if super::live_desktop::owner_holds() {
                return Err("Owner took control".into());
            }
            match step {
                BatchStep::WaitText(role) => {
                    let fits = match role {
                        Some(role) => element.role == *role,
                        None => super::policy::is_text_input_element(&element),
                    };
                    if !fits || optional_bool_attr(&focus, AX_ENABLED_ATTRIBUTE) == Some(false) {
                        let waited = self.waiting.get_or_insert_with(Instant::now).elapsed();
                        if waited > Duration::from_secs(1) {
                            return Err("No such text field has the focus. Write in it with \
                                        set_value and its element_index"
                                .into());
                        }
                        return Ok(false);
                    }
                    self.key_target = Some(focus);
                }
                BatchStep::Address => {
                    self.hands.check(&self.app)?;
                    self.hands.press(&self.app, "Command+l")?;
                }
                BatchStep::NewTab => {
                    self.hands.check(&self.app)?;
                    self.hands.press(&self.app, "Command+t")?;
                }
                BatchStep::WaitAddress | BatchStep::WaitNewTab => {
                    let empty = || {
                        batch_targets::blank(
                            optional_string_attr(&focus, AX_VALUE_ATTRIBUTE).as_deref(),
                        )
                    };
                    if !batch_targets::address_ready(&focus, &element)
                        || (*step == BatchStep::WaitNewTab && !empty())
                    {
                        return Ok(false);
                    }
                    self.key_target = Some(focus);
                }
                BatchStep::Tab => self.press_tab()?,
                BatchStep::WaitMoved => {
                    let from = self.tab_from.as_ref().ok_or("Tab was not pressed")?;
                    return Ok(optional_bool_attr(from, AX_FOCUSED_ATTRIBUTE) != Some(true));
                }
                BatchStep::WaitEmpty => {
                    if !super::policy::is_text_input_element(&element) {
                        return Err("Tab did not lead to a text field. Nothing was typed in \
                                    it"
                        .into());
                    }
                    if !batch_targets::blank(
                        optional_string_attr(&focus, AX_VALUE_ATTRIBUTE).as_deref(),
                    ) {
                        return Err("The next field already holds text. Nothing was typed in \
                                    it"
                        .into());
                    }
                    self.key_target = Some(focus);
                }
                BatchStep::SelectAll => self.pin_text(focus, false)?,
                BatchStep::ReplaceText(text) => self.write_text(None, text)?,
                BatchStep::InsertText(text) => {
                    let target = self.key_target.take().ok_or("Missing text focus")?;
                    self.pin_text(target, true)?;
                    self.write_text(None, text)?;
                }
                BatchStep::SetField {
                    index,
                    value,
                    empty,
                } => {
                    if *empty {
                        self.require_empty(*index)?;
                    }
                    self.write_text(Some(*index), value)?
                }
                BatchStep::Scroll {
                    horizontal,
                    forward,
                } => self.scroll_pane(focus, *horizontal, *forward)?,
                BatchStep::WaitSearch => {
                    // Many apps find with a plain text field: it is the one
                    // Command+f moved the focus to. A page the focus left
                    // may go on saying that it has it, so the control that
                    // has it now is compared with the one before.
                    let moved = || {
                        element.role == "AXTextField"
                            && optional_bool_attr(&focus, AX_ENABLED_ATTRIBUTE) == Some(true)
                            && self.find_from.is_some()
                            && self.find_from != self.in_focus
                    };
                    let found = search || moved();
                    if found {
                        self.key_target = Some(focus);
                    }
                    return Ok(found);
                }
                BatchStep::TypeSearch(text) => {
                    // Only a search field that was waited for gets here.
                    if !self
                        .key_target
                        .as_ref()
                        .is_some_and(|e| optional_bool_attr(e, AX_FOCUSED_ATTRIBUTE) == Some(true))
                    {
                        return Err("Search field lost focus".into());
                    }
                    // Write to the verified field itself. Never type into a new
                    // recipient if the user takes focus during this operation.
                    let field = self.key_target.as_ref().ok_or("Search field lost focus")?;
                    field
                        .set_string_attribute(AX_VALUE_ATTRIBUTE, text)
                        .map_err(|e| e.to_string())?;
                    if field
                        .string_attribute(AX_VALUE_ATTRIBUTE)
                        .ok()
                        .flatten()
                        .as_deref()
                        != Some(text)
                    {
                        return Err("Search field did not confirm its value".into());
                    }
                }
                BatchStep::Submit => self.submit()?,
                BatchStep::AddLine(text) => self.add_line(text)?,
                BatchStep::New | BatchStep::Open(_) | BatchStep::WaitNew => {
                    unreachable!("handled above")
                }
                BatchStep::Find => {
                    self.find_from = self.in_focus.clone();
                    self.hands.check(&self.app)?;
                    self.hands.press(&self.app, "Command+f")?;
                }
                BatchStep::Key(_) | BatchStep::Enter => {
                    let key = match step {
                        BatchStep::Key(key) => key,
                        _ => "Return",
                    };
                    // After a click the old item's field may keep the focus
                    // for a moment, and Return in a field may send it.
                    if (self.new_item.is_some() || *step == BatchStep::Enter)
                        && super::policy::is_text_input_element(&element)
                    {
                        return Err("A text field has the focus. Write in it with type_text".into());
                    }
                    // Keep the original recipient even if another control in
                    // this window acquires focus. Only a successful search
                    // probe can establish a different target.
                    let target = self.key_target.get_or_insert(focus);
                    if optional_bool_attr(target, AX_FOCUSED_ATTRIBUTE) != Some(true) {
                        return Err("Keyboard target lost focus".into());
                    }
                    self.hands.check(&self.app)?;
                    self.hands.press(&self.app, key)?;
                }
            }
            Ok(true)
        })
    }
}

fn snapshot_key(bundle_id: String, ctx: &HarnessRequestContext) -> SnapshotKey {
    SnapshotKey {
        task_id: ctx.task_id.clone(),
        session_id: ctx.session_id.clone(),
        bundle_id,
    }
}

/// Bring a covered page to the front when its picture is what was asked for:
/// it is not drawn otherwise.
fn show_page(app: &AppInfo, wanted: bool) -> Result<Option<front::Front>, String> {
    if !wanted || screen_is_locked() || !front::picture_is_old(app) {
        return Ok(None);
    }
    let front = front::hold();
    ensure_foreground(app)?;
    std::thread::sleep(Duration::from_millis(250));
    Ok(Some(front))
}

/// The state after an input. A web page handles input and publishes the result
/// a moment later (about 40 ms measured), so an immediate read shows the state
/// before it.
fn capture_after_input(
    app: AppInfo,
    config: &ComputerUseConfig,
    cache: &mut SnapshotCache,
    ctx: &HarnessRequestContext,
) -> Result<AppSnapshot, String> {
    if renders_web(&app) {
        std::thread::sleep(Duration::from_millis(150));
    }
    capture_app(app, config, cache, ctx)
}

/// Whether the app's controls are a web page's: a browser, or an app that
/// draws its window with an embedded one.
fn renders_web(app: &AppInfo) -> bool {
    is_browser_bundle(&app.bundle_id) || web_content::embeds_chromium(app.pid)
}

/// Every walk of an app must use the same limits, or an index the snapshot
/// gave is not found again.
fn walk_limits(config: &ComputerUseConfig, app: &AppInfo) -> AxWalkLimits {
    AxWalkLimits::for_app(
        config,
        &app.bundle_id,
        web_content::embeds_chromium(app.pid),
    )
}

fn capture_app(
    app: AppInfo,
    config: &ComputerUseConfig,
    cache: &mut SnapshotCache,
    ctx: &HarnessRequestContext,
) -> Result<AppSnapshot, String> {
    let app_element = AXUIElement::from_pid(app.pid)
        .ok_or_else(|| format!("No AX element for pid {}", app.pid))?;
    web_content::expose(&app, &app_element);
    let window = focused_or_main_window(&app_element).map_err(|error| {
        if error == NO_ACCESSIBLE_WINDOW_ERROR {
            no_accessible_window_message(&app)
        } else {
            error
        }
    })?;
    let window_title =
        optional_string_attr(&window, AX_TITLE_ATTRIBUTE).unwrap_or_else(|| app.name.clone());
    let limits = walk_limits(config, &app);
    let start = Instant::now();
    let WalkState {
        elements,
        truncated,
        page,
        ..
    } = walk_tree(&window, limits);
    let ax_us = start.elapsed().as_micros() as u64;
    let start = Instant::now();
    // No picture is better than the one from before.
    let png = if ctx.capture_image && (ctx.image_required || !front::picture_is_old(&app)) {
        capture_window_png(&app, Some(&window), config)?
    } else {
        Vec::new()
    };
    tracing::debug!(
        ax_us,
        image_us = start.elapsed().as_micros() as u64,
        bytes = png.len(),
        "computer_use observation"
    );
    let snapshot = AppSnapshot {
        generation: 0,
        bundle_id: app.bundle_id,
        app_name: app.name,
        pid: app.pid,
        window_id: window_number(&window).unwrap_or(1).into(),
        window_title,
        document: document_of(&window),
        page,
        elements,
        truncated,
        png,
    };
    let key = snapshot_key(snapshot.bundle_id.clone(), ctx);
    Ok(cache.store(key, snapshot))
}

/// NSWorkspace.runningApplications only updates when the main AppKit run
/// loop runs. A Tokio daemon has no such loop. Get fresh PIDs from libproc
/// and ask AppKit about each one, including apps launched since startup.
fn running_pids() -> Result<Vec<i32>, String> {
    let mut pids = vec![0i32; 2048];
    loop {
        let bytes = std::mem::size_of_val(pids.as_slice());
        let size = i32::try_from(bytes).map_err(|_| "Process list too large")?;
        // SAFETY: the buffer is writable and sized in bytes. proc_listallpids
        // returns a count of initialized pid_t entries, not a byte count.
        let n = unsafe { libc::proc_listallpids(pids.as_mut_ptr().cast(), size) };
        if n <= 0 {
            return Err(format!(
                "Cannot list apps: {}",
                std::io::Error::last_os_error()
            ));
        }
        if (n as usize) < pids.len() {
            pids.truncate(n as usize);
            return Ok(pids);
        }
        pids.resize(pids.len() * 2, 0);
    }
}

fn running_app(pid: i32) -> Option<AppInfo> {
    use objc2_app_kit::{NSApplicationActivationPolicy, NSRunningApplication};
    if pid <= 0 {
        return None;
    }
    let app = NSRunningApplication::runningApplicationWithProcessIdentifier(pid)?;
    if app.activationPolicy() != NSApplicationActivationPolicy::Regular || app.isTerminated() {
        return None;
    }
    let name = app.localizedName()?.to_string();
    let bundle_id = app.bundleIdentifier()?.to_string();
    // Never merge anonymous applications into one approval scope.
    if name.is_empty() || bundle_id.is_empty() {
        return None;
    }
    Some(AppInfo {
        name,
        bundle_id,
        pid,
    })
}

pub(super) fn list_running_apps() -> Result<Vec<AppInfo>, String> {
    let started = Instant::now();
    let pids = running_pids()?;
    let mut apps = objc2::rc::autoreleasepool(|_| {
        pids.into_iter().filter_map(running_app).collect::<Vec<_>>()
    });
    tracing::debug!(
        discovery_us = started.elapsed().as_micros() as u64,
        count = apps.len(),
        "computer_use discovery"
    );
    apps.sort_by_cached_key(|app| app.name.to_ascii_lowercase());
    // Several copies of one app: a name means the owner's own.
    for copies in apps.chunk_by_mut(|a, b| a.name.eq_ignore_ascii_case(&b.name)) {
        if copies.len() > 1 {
            copies.sort_by_cached_key(|app| instances::rank_of(app.pid));
        }
    }
    Ok(apps)
}

/// Recheck the approved PID rather than repeating a fuzzy name lookup.
fn verify_target(target: &AppInfo) -> Result<AppInfo, String> {
    // SAFETY: signal 0 is never delivered; it only asks if the process exists.
    let runs = || unsafe { libc::kill(target.pid, 0) } == 0;
    same_app(
        target,
        || objc2::rc::autoreleasepool(|_| running_app(target.pid)),
        runs,
    )
    .ok_or_else(|| "The approved application changed. Inspect it again.".to_string())
}

/// macOS may give no answer about a running app for a moment (once,
/// 2026-12-22, just after a locked Mac was unlocked). No answer is asked for
/// again while the process runs; another app's answer counts at once.
fn same_app(
    target: &AppInfo,
    look: impl Fn() -> Option<AppInfo>,
    runs: impl Fn() -> bool,
) -> Option<AppInfo> {
    const LOOKS: u32 = 6;
    for looked in 1..=LOOKS {
        if let Some(live) = look() {
            return (live.bundle_id == target.bundle_id).then_some(live);
        }
        if looked == LOOKS || !runs() {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    None
}

fn resolve_target(app: &str, ctx: &HarnessRequestContext) -> Result<AppInfo, String> {
    match &ctx.target {
        Some(target) => verify_target(target),
        None => resolve_app(app),
    }
}

fn resolve_app(app: &str) -> Result<AppInfo, String> {
    let apps = list_running_apps()?;
    super::match_app(&apps, app)
        .cloned()
        .ok_or_else(|| super::policy::no_running_app_message(app))
}

/// Start an installed app via `/usr/bin/open`. Arguments are passed without a
/// shell, so the app string can never be interpreted as code. Tries the value
/// as an application name first, then as a bundle identifier.
fn launch_app_process(app: &str) -> Result<(), String> {
    let by_name = Command::new("/usr/bin/open")
        .arg("-a")
        .arg(app)
        .output()
        .map_err(|e| format!("Failed to launch '{app}': {e}"))?;
    if by_name.status.success() {
        return Ok(());
    }
    let by_bundle = Command::new("/usr/bin/open")
        .arg("-b")
        .arg(app)
        .output()
        .map_err(|e| format!("Failed to launch '{app}': {e}"))?;
    if by_bundle.status.success() {
        return Ok(());
    }
    Err(format!(
        "Could not launch '{app}': not found as an application name or bundle id. \
         Check the exact name, or call list_apps to see what is already running. ({})",
        String::from_utf8_lossy(&by_name.stderr).trim()
    ))
}

/// Ask LaunchServices to start or reopen an app, then wait for its process.
///
/// Opening first is important even when `resolve_app` would already succeed:
/// a running macOS process can have zero windows after the user closes its last
/// one. `/usr/bin/open` sends the reopen event that lets the app create a new
/// window.
#[repr(C)]
#[derive(Clone, Copy)]
struct CgPoint {
    x: f64,
    y: f64,
}

/// Tell this app alone that the pointer moved to where it already is. The
/// owner's pointer stays where it was and no other app hears of it.
fn nudge(pid: i32) {
    const MOUSE_MOVED: u32 = 5;
    // SAFETY: plain CoreGraphics calls; each event is created here, checked
    // for null and released once.
    unsafe {
        let here = CGEventCreate(std::ptr::null());
        if here.is_null() {
            return;
        }
        let at = CGEventGetLocation(here);
        CFRelease(here);
        let moved = CGEventCreateMouseEvent(std::ptr::null(), MOUSE_MOVED, at, 0);
        if !moved.is_null() {
            CGEventPostToPid(pid, moved);
            CFRelease(moved);
        }
    }
}

fn open_and_wait_for_running_app(app: &str, timeout: Duration) -> Result<AppInfo, String> {
    open_and_wait_for_running_app_with(app, timeout, launch_app_process, wait_for_running_app)
}

fn open_and_wait_for_running_app_with<Open, Wait>(
    app: &str,
    timeout: Duration,
    open: Open,
    wait: Wait,
) -> Result<AppInfo, String>
where
    Open: FnOnce(&str) -> Result<(), String>,
    Wait: FnOnce(&str, Duration) -> Result<AppInfo, String>,
{
    open(app)?;
    wait(app, timeout)
}

/// Poll the running-app list until `app` appears or the timeout elapses.
fn wait_for_running_app(app: &str, timeout: Duration) -> Result<AppInfo, String> {
    let deadline = Instant::now() + timeout;
    loop {
        if let Ok(found) = resolve_app(app) {
            return Ok(found);
        }
        if Instant::now() >= deadline {
            return Err(format!(
                "Launched '{app}' but it did not register as running within {}s. It may still be \
                 starting — call list_apps or get_app_state again shortly.",
                timeout.as_secs()
            ));
        }
        std::thread::sleep(Duration::from_millis(250));
    }
}

fn accessible_window_exists(app: &AppInfo) -> Result<bool, String> {
    let Some(app_element) = AXUIElement::from_pid(app.pid) else {
        return Ok(false);
    };
    Ok(!windows_for_app(&app_element)?.is_empty())
}

/// Poll until LaunchServices/AX has published at least one window.
///
/// Process readiness and window readiness are separate on macOS. In
/// particular, `/usr/bin/open` may return and System Events may list the process
/// before AXWindows is populated.
fn wait_for_accessible_window(app: &AppInfo, timeout: Duration) -> Result<(), String> {
    wait_for_accessible_window_with(
        app,
        timeout,
        || accessible_window_exists(app),
        std::thread::sleep,
    )
}

fn wait_for_accessible_window_with<Probe, Sleep>(
    app: &AppInfo,
    timeout: Duration,
    mut probe: Probe,
    mut sleep: Sleep,
) -> Result<(), String>
where
    Probe: FnMut() -> Result<bool, String>,
    Sleep: FnMut(Duration),
{
    let deadline = Instant::now() + timeout;
    let mut last_error = None;
    loop {
        match probe() {
            Ok(true) => return Ok(()),
            Ok(false) => {}
            Err(error) => last_error = Some(error),
        }
        let now = Instant::now();
        if now >= deadline {
            let detail = last_error
                .map(|error| format!(" Last AX error: {error}."))
                .unwrap_or_default();
            return Err(format!(
                "Requested macOS to open or reopen '{}' (pid {}), but no accessible window \
                 appeared within {}s. The app may not create a window automatically; activate it \
                 and open a new window, or ask the user to open one before retrying.{}",
                app.name,
                app.pid,
                timeout.as_secs(),
                detail
            ));
        }
        sleep(Duration::from_millis(100).min(deadline.saturating_duration_since(now)));
    }
}

fn focused_or_main_window(app: &AXUIElement) -> Result<AXUIElement, String> {
    let windows = windows_for_app(app)?;
    for window in &windows {
        if optional_bool_attr(window, AX_FOCUSED_ATTRIBUTE).unwrap_or(false)
            || optional_bool_attr(window, AX_MAIN_ATTRIBUTE).unwrap_or(false)
        {
            return Ok(window.clone());
        }
    }
    windows
        .into_iter()
        .next()
        .ok_or_else(|| NO_ACCESSIBLE_WINDOW_ERROR.to_string())
}

fn no_accessible_window_message(app: &AppInfo) -> String {
    format!(
        "No accessible window found for app '{}' (pid {}): the app is running but has no open \
         accessibility window. Call computer_use launch_app with app=\"{}\" to reopen it, then \
         call get_app_state again.",
        app.name, app.pid, app.name
    )
}

fn windows_for_app(app: &AXUIElement) -> Result<Vec<AXUIElement>, String> {
    let value = app
        .attribute(AX_WINDOWS_ATTRIBUTE)
        .map_err(|e| e.to_string())?;
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    let Some(items) = value.as_array() else {
        return Ok(Vec::new());
    };
    Ok(items.iter().filter_map(|item| item.as_element()).collect())
}

struct WalkState {
    next_index: u32,
    nodes: u32,
    truncated: bool,
    started: Instant,
    limits: AxWalkLimits,
    elements: Vec<IndexedElement>,
    max_depth_seen: u32,
    /// The address of the first web page met.
    page: Option<String>,
    /// Bounds of the default and cancel buttons of every window and sheet
    /// walked so far. `AXUIElement` has no equality, so a walked element is
    /// identified with them by its exact on-screen rect.
    default_buttons: Vec<ElementBounds>,
    cancel_buttons: Vec<ElementBounds>,
}

fn walk_tree(root: &AXUIElement, limits: AxWalkLimits) -> WalkState {
    let mut state = WalkState {
        // Incremented before assignment, so the first interactive element is 1.
        next_index: 0,
        nodes: 0,
        truncated: false,
        started: Instant::now(),
        limits,
        elements: Vec::new(),
        max_depth_seen: 0,
        page: None,
        default_buttons: Vec::new(),
        cancel_buttons: Vec::new(),
    };
    walk_node(root, 0, Around::default(), &mut state);
    if state.truncated && state.elements.is_empty() {
        // No interactive controls before the limit. The root role distinguishes
        // the real failure modes: a degraded/no-access tree shows the app
        // recursing into itself ("AXWindow" never appears), whereas a genuinely
        // deep app needs a higher depth/node budget.
        let root_role = optional_string_attr(root, AX_ROLE_ATTRIBUTE).unwrap_or_default();
        tracing::warn!(
            nodes = state.nodes,
            max_depth_seen = state.max_depth_seen,
            root_role,
            "computer_use AX walk truncated with no elements (check Accessibility permission / app depth)"
        );
    }
    state
}

/// The address of a web page, from the page itself. Only a site's: an app
/// that draws its window with a page names a file of its own.
fn page_address(web_area: &AXUIElement) -> Option<String> {
    optional_string_attr(web_area, AXURL_ATTRIBUTE)
        .filter(|url| url.starts_with("https://") || url.starts_with("http://"))
}

/// What an element of the walk sits in.
#[derive(Clone, Copy, Default)]
struct Around {
    dialog: bool,
    web: bool,
}

fn walk_node(element: &AXUIElement, depth: u32, around: Around, state: &mut WalkState) {
    state.max_depth_seen = state.max_depth_seen.max(depth);
    if state.started.elapsed() > state.limits.max_duration
        || state.nodes >= state.limits.max_nodes
        || depth > state.limits.max_depth
    {
        state.truncated = true;
        return;
    }

    let role = optional_string_attr(element, AX_ROLE_ATTRIBUTE).unwrap_or_default();
    if role == "AXWebArea" && !around.web && state.page.is_none() {
        state.page = page_address(element);
    }
    // Each AX read crosses a process boundary. Layout-only wrappers do
    // not need bounds, labels or enabled state. Keep dialog facts intact.
    let interactive = is_interactive_role(&role);
    let visible = interactive || is_context_role(&role);
    let subrole = if visible || role == "AXWindow" {
        optional_string_attr(element, AX_SUBROLE_ATTRIBUTE)
    } else {
        None
    };
    // A window or sheet names its default and cancel buttons (typed AX
    // attributes); a sheet or a dialog window marks everything inside it.
    let container = role == "AXWindow" || role == "AXSheet";
    let in_web = around.web || role == "AXWebArea";
    let in_dialog = around.dialog
        || role == "AXSheet"
        || (role == "AXWindow"
            && matches!(subrole.as_deref(), Some("AXDialog" | "AXSystemDialog")));
    if container {
        for (attribute, found) in [
            (AX_DEFAULT_BUTTON_ATTRIBUTE, &mut state.default_buttons),
            (AX_CANCEL_BUTTON_ATTRIBUTE, &mut state.cancel_buttons),
        ] {
            if let Some(rect) = element
                .attribute(attribute)
                .ok()
                .flatten()
                .and_then(|value| value.as_element())
                .and_then(|button| element_bounds(&button))
            {
                found.push(rect);
            }
        }
    }

    let title = if visible {
        pick_label(element)
    } else {
        String::new()
    };
    if interactive || !title.is_empty() {
        let enabled = optional_bool_attr(element, AX_ENABLED_ATTRIBUTE).unwrap_or(true);
        let bounds = element_bounds(element);
        // Only interactive elements get a stable number the model can target;
        // context labels/value displays carry index 0 so they never shift the
        // button numbering when they appear/disappear (e.g. a result display).
        let index = if interactive {
            state.next_index = state.next_index.saturating_add(1);
            state.next_index
        } else {
            0
        };
        let value = field_value(element, &role, subrole.as_deref());
        state.elements.push(IndexedElement {
            index,
            role,
            title,
            value,
            enabled,
            bounds,
            subrole,
            interactive,
            default_button: bounds.is_some_and(|b| state.default_buttons.contains(&b)),
            cancel_button: bounds.is_some_and(|b| state.cancel_buttons.contains(&b)),
            in_dialog,
            in_web,
        });
        state.nodes = state.nodes.saturating_add(1);
    }

    let children = match web_content::children(element) {
        Ok(children) => collapse_passthrough(element, children),
        Err(_) => return,
    };
    let around = Around {
        dialog: in_dialog,
        web: in_web,
    };
    for child in children {
        walk_node(&child, depth.saturating_add(1), around, state);
        if state.truncated {
            return;
        }
    }
}

/// How many ancestors of a hit-tested element are read, looking for the
/// interactive element it belongs to and the window or sheet around it.
const POINT_ANCESTRY_LIMIT: usize = 24;

/// The element of the app `pid` at the global point (`x`, `y`), from its own
/// accessibility hit test: the nearest interactive element at
/// or above the hit (else the hit itself), with whether it is its window's
/// or sheet's default or cancel button and whether it sits in a sheet or
/// dialog. `None` when nothing can be read there or it belongs to another
/// process.
fn element_at_point(pid: i32, x: f64, y: f64) -> Option<IndexedElement> {
    // Asked of the app itself: other windows, an agent's pointer among them,
    // may lie over it.
    let hit = AXUIElement::from_pid(pid)?
        .element_at_position(x as f32, y as f32)
        .ok()??;
    if hit.pid().ok()? != pid {
        return None;
    }
    let mut chain = vec![hit];
    while chain.len() < POINT_ANCESTRY_LIMIT {
        let Some(parent) = chain
            .last()
            .and_then(|element| element.attribute(AX_PARENT_ATTRIBUTE).ok().flatten())
            .and_then(|value| value.as_element())
        else {
            break;
        };
        chain.push(parent);
    }
    let roles: Vec<String> = chain
        .iter()
        .map(|element| optional_string_attr(element, AX_ROLE_ATTRIBUTE).unwrap_or_default())
        .collect();
    let target = roles
        .iter()
        .position(|role| is_interactive_role(role))
        .unwrap_or(0);
    let element = &chain[target];
    let bounds = element_bounds(element);
    // The nearest window or sheet above the target names its default and
    // cancel buttons; any sheet or dialog window above it marks it in one.
    let mut in_dialog = false;
    let mut default_button = false;
    let mut cancel_button = false;
    let mut container_seen = false;
    for (ancestor, role) in chain.iter().zip(&roles).skip(target + 1) {
        if role != "AXWindow" && role != "AXSheet" {
            continue;
        }
        let subrole = optional_string_attr(ancestor, AX_SUBROLE_ATTRIBUTE);
        in_dialog |=
            role == "AXSheet" || matches!(subrole.as_deref(), Some("AXDialog" | "AXSystemDialog"));
        if !container_seen {
            container_seen = true;
            let button_bounds = |attribute: &str| {
                ancestor
                    .attribute(attribute)
                    .ok()
                    .flatten()
                    .and_then(|value| value.as_element())
                    .and_then(|button| element_bounds(&button))
            };
            default_button =
                bounds.is_some() && button_bounds(AX_DEFAULT_BUTTON_ATTRIBUTE) == bounds;
            cancel_button = bounds.is_some() && button_bounds(AX_CANCEL_BUTTON_ATTRIBUTE) == bounds;
        }
    }
    let role = roles[target].clone();
    Some(IndexedElement {
        value: None,
        index: 0,
        interactive: is_interactive_role(&role),
        role,
        title: pick_label(element),
        enabled: optional_bool_attr(element, AX_ENABLED_ATTRIBUTE).unwrap_or(true),
        bounds,
        subrole: optional_string_attr(element, AX_SUBROLE_ATTRIBUTE),
        default_button,
        cancel_button,
        in_dialog,
        in_web: roles.iter().any(|role| role == "AXWebArea"),
    })
}

/// Skip an unlabelled group's only child when that child lists nothing itself.
/// A lone control or text inside a group is content: a chat message is one.
fn collapse_passthrough(parent: &AXUIElement, children: Vec<AXUIElement>) -> Vec<AXUIElement> {
    let [only] = children.as_slice() else {
        return children;
    };
    let role = optional_string_attr(parent, AX_ROLE_ATTRIBUTE).unwrap_or_default();
    if !role.contains("Group") {
        return children;
    }
    // Use the *structural* label (title/description only, NOT AXValue): a wrapper
    // group that merely carries a value is still structurally empty and should be
    // collapsed, otherwise value-bearing groups exhaust the depth budget before
    // the real controls are reached.
    if structural_label(parent).is_empty()
        && !lists_itself(&optional_string_attr(only, AX_ROLE_ATTRIBUTE).unwrap_or_default())
        && let Ok(grandchildren) = only.children()
    {
        return collapse_passthrough(only, grandchildren);
    }
    children
}

/// Roles the walk records, or reads dialog facts from.
fn lists_itself(role: &str) -> bool {
    is_interactive_role(role) || is_context_role(role) || matches!(role, "AXWindow" | "AXSheet")
}

fn is_interactive_role(role: &str) -> bool {
    matches!(
        role,
        "AXButton"
            | "AXCheckBox"
            | "AXRadioButton"
            | "AXPopUpButton"
            | "AXMenuItem"
            | "AXTextField"
            | "AXTextArea"
            | "AXSlider"
            | "AXIncrementor"
            | "AXLink"
            | "AXComboBox"
            | "AXCell"
    ) || role.ends_with("Button")
}

fn is_context_role(role: &str) -> bool {
    role.contains("StaticText") || role.contains("Heading") || role.contains("Label")
}

fn pick_label(element: &AXUIElement) -> String {
    // Fall back to AXValue last so value-bearing displays (e.g. a calculator's
    // result field, a read-only text label) surface their content — these often
    // have an empty title/description but a meaningful value the model needs to
    // read back the outcome of an action.
    if let Some(label) = structural_label_opt(element) {
        return label;
    }
    optional_string_attr(element, AX_VALUE_ATTRIBUTE).unwrap_or_default()
}

/// Title/description label only (no AXValue). Used where a value must not count
/// as a meaningful label — notably passthrough-group collapsing.
fn structural_label(element: &AXUIElement) -> String {
    structural_label_opt(element).unwrap_or_default()
}

fn structural_label_opt(element: &AXUIElement) -> Option<String> {
    for attr in [AX_TITLE_ATTRIBUTE, AX_DESCRIPTION_ATTRIBUTE] {
        if let Some(value) = optional_string_attr(element, attr)
            && !value.is_empty()
        {
            return Some(value);
        }
    }
    None
}

/// What a text field holds, when its label is something else. An unlabelled
/// field already shows its value as its title. Secure fields are never read.
fn field_value(element: &AXUIElement, role: &str, subrole: Option<&str>) -> Option<String> {
    const MAX_CHARS: usize = 200;
    let field = IndexedElement {
        role: role.to_owned(),
        subrole: subrole.map(str::to_owned),
        ..Default::default()
    };
    if !is_text_input_element(&field)
        || is_secure_element(&field)
        || structural_label_opt(element).is_none()
    {
        return None;
    }
    let value = optional_string_attr(element, AX_VALUE_ATTRIBUTE)?;
    let value = value.trim();
    let mut shown: String = value.chars().take(MAX_CHARS).collect();
    if shown.len() < value.len() {
        shown.push('…');
    }
    Some(shown)
}

fn optional_string_attr(element: &AXUIElement, name: &str) -> Option<String> {
    element.attribute(name).ok()?.and_then(|v| v.as_string())
}

fn optional_bool_attr(element: &AXUIElement, name: &str) -> Option<bool> {
    element.attribute(name).ok()?.and_then(|v| v.as_bool())
}

fn element_bounds(element: &AXUIElement) -> Option<ElementBounds> {
    let pos = element
        .attribute(AX_POSITION_ATTRIBUTE)
        .ok()?
        .and_then(|v| v.as_point())?;
    let size = element
        .attribute(AX_SIZE_ATTRIBUTE)
        .ok()?
        .and_then(|v| v.as_size())?;
    Some(ElementBounds {
        x: pos.x,
        y: pos.y,
        width: size.width,
        height: size.height,
    })
}

/// The on-screen frame (global points) of the window the app works in: the
/// one pictures show, so a normalized coordinate the model read off a
/// screenshot maps back through the identical frame. Looked up fresh at click
/// time (not cached) so a moved/resized window can't misdirect the click.
fn window_frame(app: &AppInfo) -> Result<WindowFrame, String> {
    let window = shown_window(app, working_window(app).as_ref())?;
    frame_of(&window).ok_or_else(|| no_capturable_window_message(app.pid, &app.name))
}

fn working_window(app: &AppInfo) -> Option<AXUIElement> {
    focused_or_main_window(&AXUIElement::from_pid(app.pid)?).ok()
}

fn frame_of(window: &Window) -> Option<WindowFrame> {
    Some(WindowFrame {
        origin_x: window.x().ok()? as f64,
        origin_y: window.y().ok()? as f64,
        width: window.width().ok()? as f64,
        height: window.height().ok()? as f64,
    })
}

/// The picture of `window`, the one that was read. An app can have several:
/// the largest was taken before, so agents that opened their own picture were
/// shown (and sent the owner) another one left open (live 2026-12-22).
fn capture_window_png(
    app: &AppInfo,
    window: Option<&AXUIElement>,
    config: &ComputerUseConfig,
) -> Result<Vec<u8>, String> {
    let image = shown_window(app, window)?
        .capture_image()
        .map_err(|e| e.to_string())?;
    encode_png(resize_image(image, config)?, config)
}

/// `window` as the screen has it. Never another one in its place.
fn shown_window(app: &AppInfo, window: Option<&AXUIElement>) -> Result<Window, String> {
    let number = window.and_then(window_number);
    let mut shown = Window::all().map_err(|e| e.to_string())?;
    if number.is_none() {
        // An app can run more than one process, and a sibling may own the
        // window.
        shown.retain(|w| {
            w.pid().ok() == Some(app.pid as u32)
                || w.app_name()
                    .is_ok_and(|name| name.eq_ignore_ascii_case(&app.name))
        });
    }
    let facts: Vec<_> = shown
        .iter()
        .map(|w| (w.id().unwrap_or_default(), frame_of(w)))
        .collect();
    match pick_window(number, window.map(element_bounds), &facts) {
        Ok(at) => Ok(shown.swap_remove(at)),
        Err(0) => Err(no_capturable_window_message(app.pid, &app.name)),
        Err(_) => Err(format!(
            "{} has several windows and does not say which one it works in, so no picture was \
             taken. Read it with get_app_state observe=tree.",
            app.name
        )),
    }
}

/// Which of `shown` is the wanted window: by its number, else by its place
/// (`bounds`, `None` when the app names no window at all), else the only one.
/// The error is how many it could be.
fn pick_window(
    number: Option<u32>,
    bounds: Option<Option<ElementBounds>>,
    shown: &[(u32, Option<WindowFrame>)],
) -> Result<usize, usize> {
    if let Some(number) = number {
        return shown.iter().position(|(id, _)| *id == number).ok_or(0);
    }
    let near = |a: f64, b: f64| (a - b).abs() <= 2.0;
    let fits: Vec<usize> = (0..shown.len())
        .filter(|&at| match (&bounds, shown[at].1) {
            (_, None) => false,
            (Some(Some(b)), Some(f)) => {
                near(b.x, f.origin_x)
                    && near(b.y, f.origin_y)
                    && near(b.width, f.width)
                    && near(b.height, f.height)
            }
            // Slivers (menu bar items, popovers) are not what it works in.
            (_, Some(f)) => f.width >= 100.0 && f.height >= 100.0,
        })
        .collect();
    match fits[..] {
        [at] => Ok(at),
        _ => Err(fits.len()),
    }
}

/// The window server's number for an accessibility window. macOS has no
/// public call for it, so it is looked up, and may be missing.
fn window_number(window: &AXUIElement) -> Option<u32> {
    type GetWindow = unsafe extern "C" fn(*const std::ffi::c_void, *mut u32) -> i32;
    static GET: std::sync::OnceLock<Option<GetWindow>> = std::sync::OnceLock::new();
    let get = (*GET.get_or_init(|| {
        // SAFETY: the name is a C string; the symbol has this signature.
        unsafe {
            let found = libc::dlsym(libc::RTLD_DEFAULT, c"_AXUIElementGetWindow".as_ptr());
            (!found.is_null()).then(|| std::mem::transmute::<*mut libc::c_void, GetWindow>(found))
        }
    }))?;
    let mut number = 0;
    // SAFETY: AXUIElement is a transparent owner of an AXUIElementRef, which
    // is borrowed while `window` lives.
    let status = unsafe {
        let element: *const std::ffi::c_void = std::mem::transmute_copy(window);
        get(element, &mut number)
    };
    (status == 0 && number != 0).then_some(number)
}

/// The file a window shows, as its app reports it.
fn document_of(window: &AXUIElement) -> Option<std::path::PathBuf> {
    let address = optional_string_attr(window, "AXDocument")?;
    reqwest::Url::parse(&address).ok()?.to_file_path().ok()
}

/// Build an actionable error for when no on-screen window can be captured for an
/// app. `xcap` only sees windows on the *currently displayed* Space, so a window
/// living on another Mission Control Space or display is invisible here even
/// though the app is running and the accessibility tree can see it. Distinguish
/// "has windows, just not on this desktop" from "no window open at all", and
/// steer the model away from flailing into unrelated tools.
fn no_capturable_window_message(pid: i32, app_name: &str) -> String {
    let ax_window_count = AXUIElement::from_pid(pid)
        .and_then(|el| windows_for_app(&el).ok())
        .map(|w| w.len())
        .unwrap_or(0);
    if ax_window_count > 0 {
        format!(
            "Cannot capture {app_name}: it is running with {ax_window_count} window(s), but none \
             are on the desktop that is currently on screen — the window is most likely on another \
             Mission Control Space or display (or hidden/minimized). Ask the user to bring a \
             {app_name} window to the front on the active desktop, then retry. Do NOT switch to \
             terminal or other tools — computer_use cannot capture a window that is off the \
             current Space."
        )
    } else {
        format!(
            "Cannot capture {app_name}: it is running but has no open window. Ask the user to open \
             a {app_name} window (or open one yourself with a New Window shortcut after activating \
             it), then retry. Do NOT switch to terminal or other tools."
        )
    }
}

fn resize_image(image: RgbaImage, config: &ComputerUseConfig) -> Result<RgbaImage, String> {
    let (w, h) = (image.width(), image.height());
    let max_w = config.screenshot_max_width.max(1);
    let max_h = config.screenshot_max_height.max(1);
    if w <= max_w && h <= max_h {
        return Ok(image);
    }
    let scale = (max_w as f32 / w as f32).min(max_h as f32 / h as f32);
    let nw = ((w as f32 * scale).round() as u32).max(1);
    let nh = ((h as f32 * scale).round() as u32).max(1);
    Ok(xcap::image::imageops::resize(
        &image,
        nw,
        nh,
        FilterType::Triangle,
    ))
}

fn encode_png(image: RgbaImage, config: &ComputerUseConfig) -> Result<Vec<u8>, String> {
    let mut buf = Vec::new();
    let mut cursor = std::io::Cursor::new(&mut buf);
    image
        .write_to(&mut cursor, xcap::image::ImageFormat::Png)
        .map_err(|e| e.to_string())?;
    if buf.len() as u64 > config.screenshot_max_bytes {
        return Err(format!(
            "Screenshot exceeds screenshot_max_bytes ({})",
            config.screenshot_max_bytes
        ));
    }
    Ok(buf)
}

/// Ensure the target app is frontmost before sending synthetic keyboard/cursor
/// input. The OS routes synthetic events to whichever app currently has focus,
/// so if the target isn't frontmost we activate it and re-check rather than
/// dead-ending. Models rarely call `activate_app` on their own — they retry the
/// same blocked keystroke — so doing the activation here is what makes typing
/// into apps like Slack actually land instead of bouncing on "Activate first".
/// Returns true if the macOS login session reports the screen as locked. While
/// locked, loginwindow owns the foreground and synthetic input is undeliverable,
/// so this is a hard blocker we want to report distinctly rather than letting it
/// masquerade as a foreground mismatch.
pub(super) fn screen_is_locked() -> bool {
    // SAFETY: standard CoreFoundation/CoreGraphics C calls. We own the copied
    // session dictionary and the created CFString, and release both; the value
    // fetched via CFDictionaryGetValue is not owned and is not released.
    unsafe {
        let dict = CGSessionCopyCurrentDictionary();
        if dict.is_null() {
            return false;
        }
        // kCFStringEncodingUTF8 = 0x0800_0100. Trailing NUL makes this a C string.
        let key_bytes = b"CGSSessionScreenIsLocked\0";
        let key = CFStringCreateWithCString(
            std::ptr::null(),
            key_bytes.as_ptr() as *const std::ffi::c_char,
            0x0800_0100,
        );
        let mut locked = false;
        if !key.is_null() {
            let value = CFDictionaryGetValue(dict, key);
            if !value.is_null() {
                locked = CFBooleanGetValue(value) != 0;
            }
            CFRelease(key);
        }
        CFRelease(dict);
        locked
    }
}

fn ensure_foreground(app: &AppInfo) -> Result<(), String> {
    // A locked screen blocks all synthetic input no matter how often we activate
    // — surface that plainly instead of looping on "foreground mismatch".
    if screen_is_locked() {
        return Err(LOCKED_SCREEN_HELP.to_string());
    }
    if verify_foreground(app).is_ok() {
        return Ok(());
    }
    activate_app(app)?;
    verify_foreground(app)
}

fn verify_foreground(app: &AppInfo) -> Result<(), String> {
    // A headless process can read an app's AX tree but get kAXErrorCannotComplete
    // from the system-wide focus API until it connects to WindowServer. Image
    // capture normally does this implicitly. Query only the null window ID.
    static CONNECT: std::sync::Once = std::sync::Once::new();
    CONNECT.call_once(|| {
        // SAFETY: kCGWindowListOptionIncludingWindow and kCGNullWindowID are
        // integer constants. Release the owned array when the call succeeded.
        unsafe {
            let info = CGWindowListCopyWindowInfo(1 << 3, 0);
            if !info.is_null() {
                CFRelease(info);
            }
        }
    });
    let system = axuielement::system_wide()
        .ok_or_else(|| "AX system-wide element unavailable".to_string())?;
    let focused_app = system
        .focused_application()
        .map_err(|e| e.to_string())?
        .ok_or_else(|| "No focused application".to_string())?;
    let focused_pid = focused_app.pid().map_err(|e| e.to_string())?;
    if focused_pid != app.pid {
        return Err(format!(
            "Foreground target mismatch — expected {} (pid {}). Activate the app first.",
            app.name, app.pid
        ));
    }
    Ok(())
}

fn activate_app(app: &AppInfo) -> Result<(), String> {
    let started = Instant::now();
    // The attribute System Events sets, without starting a process to ask it.
    if let Some(element) = AXUIElement::from_pid(app.pid)
        && element.set_bool_attribute("AXFrontmost", true).is_ok()
    {
        while started.elapsed() < Duration::from_millis(300) {
            if verify_foreground(app).is_ok() {
                tracing::debug!(
                    activate_ms = started.elapsed().as_millis() as u64,
                    "computer_use activation"
                );
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }
    // Activate by PID, not by name: the name could legitimately contain quotes
    // or other AppleScript metacharacters, so interpolating it into a script is
    // an injection risk. A PID is an integer with no escaping concerns.
    let script = format!(
        r#"tell application "System Events" to set frontmost of (first process whose unix id is {}) to true"#,
        app.pid
    );
    let out = Command::new("/usr/bin/osascript")
        .arg("-e")
        .arg(script)
        .output()
        .map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err(format!(
            "Failed to activate app '{}': {}",
            app.name,
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    if becomes_foreground(app) {
        return Ok(());
    }
    // Right after an unlock macOS can list the app as in front while nothing
    // has the keyboard focus, and asking again changes nothing (live
    // 2026-12-22). A change of the front app should hand the focus out, so go
    // by way of another app; the log line says whether it did. Input still
    // checks the pid.
    let front = |pid| {
        AXUIElement::from_pid(pid)
            .is_some_and(|element| element.set_bool_attribute("AXFrontmost", true).is_ok())
    };
    let left = another_app(&list_running_apps().unwrap_or_default(), app)
        .is_some_and(|other| front(other.pid));
    std::thread::sleep(Duration::from_millis(150));
    let back = front(app.pid);
    let focused = becomes_foreground(app);
    let listed = Command::new("/usr/bin/lsappinfo").arg("front").output();
    tracing::info!(
        app = %app.name,
        left,
        back,
        focused,
        front = %listed.map(|out| String::from_utf8_lossy(&out.stdout).trim().to_string()).unwrap_or_default(),
        "computer_use asked for the focus by way of another app"
    );
    Ok(())
}

/// An app to pass the front through on the way to `app`: Finder, which always
/// runs, or for Finder itself any other that may be used.
fn another_app<'a>(running: &'a [AppInfo], app: &AppInfo) -> Option<&'a AppInfo> {
    let mut others = running
        .iter()
        .filter(|other| other.pid != app.pid && !is_prohibited_bundle(&other.bundle_id));
    let first = others.clone().next();
    others
        .find(|other| other.bundle_id == "com.apple.finder")
        .or(first)
}

/// Focus moves through the window server a moment after it is asked to.
fn becomes_foreground(app: &AppInfo) -> bool {
    (0..12).any(|_| {
        std::thread::sleep(Duration::from_millis(60));
        verify_foreground(app).is_ok()
    })
}

/// Try to activate the `target_index`-th interactive control via an AX press
/// (no cursor movement, no foreground requirement). Returns `Ok(true)` if the
/// control was pressed, `Ok(false)` if it can't be found or doesn't support a
/// press (caller falls back to a synthetic cursor click).
fn press_element_via_ax(
    app: &AppInfo,
    target: &IndexedElement,
    config: &ComputerUseConfig,
) -> Result<bool, String> {
    Ok(live_element(app, target.index, config)?.is_some_and(|live| front::press(&live, target)))
}

/// The control a snapshot of `app` numbered `target_index`, as it is now.
fn live_element(
    app: &AppInfo,
    target_index: u32,
    config: &ComputerUseConfig,
) -> Result<Option<AXUIElement>, String> {
    let app_element = AXUIElement::from_pid(app.pid)
        .ok_or_else(|| format!("No AX element for pid {}", app.pid))?;
    let window = focused_or_main_window(&app_element)?;
    let limits = walk_limits(config, app);
    let started = Instant::now();
    let mut counter = 0u32;
    Ok(find_live_interactive(
        &window,
        0,
        &limits,
        &started,
        &mut counter,
        target_index,
    ))
}

/// Re-resolve the live `AXUIElement` for the `target`-th interactive control,
/// numbered identically to the snapshot walk (only interactive roles counted,
/// same depth-first order and passthrough collapsing).
fn find_live_interactive(
    element: &AXUIElement,
    depth: u32,
    limits: &AxWalkLimits,
    started: &Instant,
    counter: &mut u32,
    target: u32,
) -> Option<AXUIElement> {
    if started.elapsed() > limits.max_duration || depth > limits.max_depth {
        return None;
    }
    let role = optional_string_attr(element, AX_ROLE_ATTRIBUTE).unwrap_or_default();
    if is_interactive_role(&role) {
        *counter = counter.saturating_add(1);
        if *counter == target {
            return Some(element.clone());
        }
    }
    let children = match web_content::children(element) {
        Ok(children) => collapse_passthrough(element, children),
        Err(_) => return None,
    };
    for child in children {
        if let Some(found) = find_live_interactive(
            &child,
            depth.saturating_add(1),
            limits,
            started,
            counter,
            target,
        ) {
            return Some(found);
        }
    }
    None
}

/// With the app in front, whether the real cursor would click in it: a window
/// of another app may float over the point.
fn clear_at_point(app: &AppInfo, x: f64, y: f64) -> Result<(), String> {
    let over = AXUIElement::system_wide()
        .and_then(|system| {
            system
                .element_at_position(x as f32, y as f32)
                .ok()
                .flatten()
        })
        .and_then(|element| element.pid().ok());
    match over {
        Some(pid) if pid != app.pid && !cursors::draws(pid) => {
            Err("Another app's window covers that point. Nothing was clicked".into())
        }
        _ => Ok(()),
    }
}

fn click_element(element: &IndexedElement) -> Result<(), String> {
    let bounds = element
        .bounds
        .ok_or_else(|| format!("Element {} has no bounds for click", element.index))?;
    let cx = bounds.x + bounds.width / 2.0;
    let cy = bounds.y + bounds.height / 2.0;
    click_global_point(cx, cy)
}

/// Whether to show each agent's pointer where it works. On by default; set
/// `AIDAEMON_CU_SHOW_CURSOR=0` to turn it off.
fn show_cursor_enabled() -> bool {
    std::env::var("AIDAEMON_CU_SHOW_CURSOR")
        .map(|v| {
            let v = v.trim();
            v != "0" && !v.eq_ignore_ascii_case("false") && !v.eq_ignore_ascii_case("no")
        })
        .unwrap_or(true)
}

/// Move the agent's own pointer onto what it acts on.
fn show_pointer(bounds: &ElementBounds, press: bool) {
    cursors::show(
        bounds.x + bounds.width / 2.0,
        bounds.y + bounds.height / 2.0,
        press,
    );
}

/// Move the cursor over an element's center without clicking — used to scope a
/// scroll to the element's pane (scroll-wheel events target the hovered area).
fn move_cursor_to_element(bounds: &ElementBounds) -> Result<(), String> {
    let cx = (bounds.x + bounds.width / 2.0).round() as i32;
    let cy = (bounds.y + bounds.height / 2.0).round() as i32;
    let mut enigo = Enigo::new(&Settings::default()).map_err(|e| e.to_string())?;
    enigo
        .move_mouse(cx, cy, Coordinate::Abs)
        .map_err(|e| e.to_string())
}

fn click_global_point(x: f64, y: f64) -> Result<(), String> {
    let target_x = x.round() as i32;
    let target_y = y.round() as i32;
    let mut enigo = Enigo::new(&Settings::default()).map_err(|e| e.to_string())?;
    enigo
        .move_mouse(target_x, target_y, Coordinate::Abs)
        .map_err(|e| e.to_string())?;
    if let Ok((cursor_x, cursor_y)) = read_mouse_position() {
        const CURSOR_TOLERANCE: i32 = 8;
        if (cursor_x - target_x).abs() > CURSOR_TOLERANCE
            || (cursor_y - target_y).abs() > CURSOR_TOLERANCE
        {
            return Err(
                "Cursor moved after positioning — aborting click to avoid hitting an unintended target"
                    .to_string(),
            );
        }
    }
    enigo
        .button(Button::Left, Direction::Click)
        .map_err(|e| e.to_string())?;
    Ok(())
}

fn read_mouse_position() -> Result<(i32, i32), String> {
    let output = Command::new("swift")
        .args([
            "-e",
            r#"import Cocoa
let p = NSEvent.mouseLocation
let screen = NSScreen.screens?.first?.frame.height ?? 0
print("\(Int(p.x)),\(Int(screen - p.y))")"#,
        ])
        .output()
        .map_err(|e| e.to_string())?;
    if !output.status.success() {
        return Err(String::from_utf8_lossy(&output.stderr).to_string());
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let mut parts = text.trim().split(',');
    let x: i32 = parts
        .next()
        .ok_or_else(|| "missing cursor x".to_string())?
        .trim()
        .parse()
        .map_err(|e| format!("invalid cursor x: {e}"))?;
    let y: i32 = parts
        .next()
        .ok_or_else(|| "missing cursor y".to_string())?
        .trim()
        .parse()
        .map_err(|e| format!("invalid cursor y: {e}"))?;
    Ok((x, y))
}

fn parse_key_token(part: &str) -> Result<Key, String> {
    match part.to_ascii_lowercase().as_str() {
        "return" | "enter" => Ok(Key::Return),
        "tab" => Ok(Key::Tab),
        "escape" | "esc" => Ok(Key::Escape),
        "space" | "spacebar" => Ok(Key::Space),
        "backspace" => Ok(Key::Backspace),
        "delete" | "del" => Ok(Key::Delete),
        // Navigation keys — models reach for these to scroll/move (e.g. PageDown
        // to scroll a feed), so accept the common spellings instead of erroring.
        "pagedown" | "page_down" | "pgdn" => Ok(Key::PageDown),
        "pageup" | "page_up" | "pgup" => Ok(Key::PageUp),
        "home" => Ok(Key::Home),
        "end" => Ok(Key::End),
        "up" | "uparrow" | "arrowup" => Ok(Key::UpArrow),
        "down" | "downarrow" | "arrowdown" => Ok(Key::DownArrow),
        "left" | "leftarrow" | "arrowleft" => Ok(Key::LeftArrow),
        "right" | "rightarrow" | "arrowright" => Ok(Key::RightArrow),
        "command" | "cmd" => Ok(Key::Meta),
        "shift" => Ok(Key::Shift),
        "control" | "ctrl" => Ok(Key::Control),
        "option" | "alt" => Ok(Key::Alt),
        "f1" => Ok(Key::F1),
        "f2" => Ok(Key::F2),
        "f3" => Ok(Key::F3),
        "f4" => Ok(Key::F4),
        "f5" => Ok(Key::F5),
        "f6" => Ok(Key::F6),
        "f7" => Ok(Key::F7),
        "f8" => Ok(Key::F8),
        "f9" => Ok(Key::F9),
        "f10" => Ok(Key::F10),
        "f11" => Ok(Key::F11),
        "f12" => Ok(Key::F12),
        other if other.chars().count() == 1 => Ok(Key::Unicode(other.chars().next().unwrap())),
        other => Err(format!("Unsupported key token '{other}'")),
    }
}

fn press_key_combo(raw: &str) -> Result<(), String> {
    let (held, main) = keys::split(raw)?;
    let mut modifiers = held
        .into_iter()
        .map(parse_key_token)
        .collect::<Result<Vec<_>, _>>()?;
    let main = &parse_key_token(main)?;
    if let Key::Unicode(char) = main
        && keys::needs_shift(*char)
        && !modifiers.contains(&Key::Shift)
    {
        modifiers.push(Key::Shift);
    }
    // Modifiers must stay held while the main key is pressed — clicking each
    // token independently (press+release) turns "Command+a" into a literal "a".
    let mut enigo = Enigo::new(&Settings::default()).map_err(|e| e.to_string())?;
    for m in &modifiers {
        enigo.key(*m, Direction::Press).map_err(|e| e.to_string())?;
    }
    let main_result = enigo.key(*main, Direction::Click);
    // Always release held modifiers, even if the main keypress failed, so we
    // never strand a modifier in the down state.
    for m in modifiers.iter().rev() {
        let _ = enigo.key(*m, Direction::Release);
    }
    main_result.map_err(|e| e.to_string())?;
    Ok(())
}

fn scroll_direction(direction: &str, pages: f64) -> Result<(), String> {
    let mut enigo = Enigo::new(&Settings::default()).map_err(|e| e.to_string())?;
    let amount = (pages.abs() * 120.0).round() as i32;
    let delta = match direction.to_ascii_lowercase().as_str() {
        "up" => amount,
        "down" => -amount,
        "left" => amount,
        "right" => -amount,
        other => return Err(format!("Invalid scroll direction '{other}'")),
    };
    enigo
        .scroll(delta, enigo::Axis::Vertical)
        .map_err(|e| e.to_string())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn is_modifier_key(key: &Key) -> bool {
        matches!(key, Key::Meta | Key::Shift | Key::Control | Key::Alt)
    }

    fn parse_combo(raw: &str) -> Vec<Key> {
        raw.split('+')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|p| parse_key_token(p).unwrap())
            .collect()
    }

    #[test]
    fn a_picture_is_of_the_window_that_was_read_or_of_none() {
        let frame = |x: f64, width: f64| {
            Some(WindowFrame {
                origin_x: x,
                origin_y: 30.0,
                width,
                height: 400.0,
            })
        };
        let bounds = |x: f64, width: f64| {
            Some(Some(ElementBounds {
                x,
                y: 30.0,
                width,
                height: 400.0,
            }))
        };
        // The larger window is another one left open.
        let shown = [(7, frame(0.0, 900.0)), (8, frame(50.0, 320.0))];
        assert_eq!(pick_window(Some(8), bounds(50.0, 320.0), &shown), Ok(1));
        assert_eq!(pick_window(Some(9), bounds(50.0, 320.0), &shown), Err(0));
        assert_eq!(pick_window(None, bounds(50.0, 320.0), &shown), Ok(1));
        assert_eq!(pick_window(None, bounds(300.0, 320.0), &shown), Err(0));
        assert_eq!(pick_window(None, Some(None), &shown), Err(2));
        assert_eq!(pick_window(None, None, &shown), Err(2));
        let with_a_sliver = [(7, frame(0.0, 900.0)), (8, frame(50.0, 20.0))];
        assert_eq!(pick_window(None, None, &with_a_sliver), Ok(0));
    }

    #[test]
    fn only_no_answer_about_a_running_app_is_asked_again() {
        let app = |bundle: &str| AppInfo {
            name: "Notes".into(),
            bundle_id: bundle.into(),
            pid: 42,
        };
        let target = app("com.example.notes");
        let looks = std::cell::Cell::new(0);
        let after = |misses: u32, answer: Option<AppInfo>, runs: bool| {
            looks.set(0);
            let look = || {
                looks.set(looks.get() + 1);
                answer.clone().filter(|_| looks.get() > misses)
            };
            (same_app(&target, look, || runs).is_some(), looks.get())
        };
        assert_eq!(after(0, Some(target.clone()), true), (true, 1));
        assert_eq!(after(2, Some(target.clone()), true), (true, 3));
        assert_eq!(after(0, Some(app("com.example.other")), true), (false, 1));
        assert_eq!(after(0, None, false), (false, 1));
        assert_eq!(after(0, None, true), (false, 6));
    }

    #[test]
    fn the_front_passes_through_an_app_other_than_the_target() {
        let app = |pid, bundle_id: &str| AppInfo {
            name: bundle_id.into(),
            bundle_id: bundle_id.into(),
            pid,
        };
        let finder = app(1, "com.apple.finder");
        let terminal = app(2, "com.apple.Terminal");
        let notes = app(3, "com.example.notes");
        let running = [terminal.clone(), notes.clone(), finder.clone()];
        assert_eq!(another_app(&running, &notes), Some(&finder));
        assert_eq!(another_app(&running, &finder), Some(&notes));
        assert_eq!(another_app(&[terminal, finder.clone()], &finder), None);
    }

    /// The walk skips a group's lone child only when it is layout.
    #[test]
    fn a_lone_control_or_text_in_a_group_is_content() {
        for role in [
            "AXStaticText",
            "AXHeading",
            "AXButton",
            "AXTextArea",
            "AXSheet",
        ] {
            assert!(lists_itself(role), "{role}");
        }
        for role in ["AXGroup", "AXScrollArea", "AXWebArea", "AXSplitGroup", ""] {
            assert!(!lists_itself(role), "{role}");
        }
    }

    #[test]
    fn modifier_combo_separates_held_modifier_from_main_key() {
        // "Command+a" must hold Meta while clicking 'a' — not click each
        // independently (which would type a literal "a").
        let keys = parse_combo("Command+a");
        let (main, modifiers) = keys.split_last().unwrap();
        assert_eq!(modifiers.len(), 1);
        assert!(
            is_modifier_key(&modifiers[0]),
            "Command should be a modifier"
        );
        assert!(
            !is_modifier_key(main),
            "'a' should be the main key, not a modifier"
        );
    }

    #[test]
    fn single_key_has_no_modifiers() {
        let keys = parse_combo("Return");
        let (main, modifiers) = keys.split_last().unwrap();
        assert!(modifiers.is_empty());
        assert!(!is_modifier_key(main));
    }

    #[test]
    fn navigation_keys_are_supported() {
        for token in [
            "page_down",
            "PageDown",
            "pgdn",
            "down",
            "home",
            "space",
            "backspace",
        ] {
            assert!(
                parse_key_token(token).is_ok(),
                "expected '{token}' to be a supported key token"
            );
        }
        assert!(parse_key_token("definitely_not_a_key").is_err());
    }

    #[test]
    fn launch_reopens_an_already_running_process() {
        // Regression for the live Calculator failure (2026-07-30): process
        // resolution succeeded even though AXWindows was empty, and launch_app
        // returned early without sending a reopen event.
        let opened = Cell::new(false);
        let app = AppInfo {
            name: "Calculator".into(),
            bundle_id: "com.apple.calculator".into(),
            pid: 751,
        };
        let resolved = open_and_wait_for_running_app_with(
            "Calculator",
            Duration::from_secs(10),
            |_| {
                opened.set(true);
                Ok(())
            },
            |_, _| Ok(app.clone()),
        )
        .unwrap();
        assert!(opened.get(), "launch must send the reopen event first");
        assert_eq!(resolved.pid, app.pid);
    }

    #[test]
    fn window_readiness_retries_until_ax_window_appears() {
        let app = AppInfo {
            name: "Calculator".into(),
            bundle_id: "com.apple.calculator".into(),
            pid: 751,
        };
        let probes = Cell::new(0);
        wait_for_accessible_window_with(
            &app,
            Duration::from_secs(1),
            || {
                let next = probes.get() + 1;
                probes.set(next);
                Ok(next == 3)
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(probes.get(), 3);
    }
}

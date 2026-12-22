//! The Mac has one front window, one keyboard and one pointer, and the owner
//! uses them. An app with its own idea of what has the focus in it is worked
//! in where it is ([`Hands::Behind`]): keys go to its process, controls are
//! pressed through accessibility. The rest (an app that draws its own
//! controls, a picture of a page that is not drawn while covered) needs the
//! front, one agent at a time.

use std::ffi::{CStr, c_void};
use std::sync::{Condvar, Mutex, PoisonError};

use super::*;

static TAKEN: Mutex<bool> = Mutex::new(false);
static FREED: Condvar = Condvar::new();

/// The front window, keyboard and pointer, until it drops.
pub(super) struct Front(());

pub(super) fn hold() -> Front {
    let mut taken = TAKEN.lock().unwrap_or_else(PoisonError::into_inner);
    while *taken {
        taken = FREED.wait(taken).unwrap_or_else(PoisonError::into_inner);
    }
    *taken = true;
    Front(())
}

impl Drop for Front {
    fn drop(&mut self) {
        *TAKEN.lock().unwrap_or_else(PoisonError::into_inner) = false;
        FREED.notify_one();
    }
}

/// How input reaches an app.
pub(super) enum Hands {
    /// In its window behind others, by its process alone.
    Behind,
    /// With the real keyboard and pointer, which are held until this drops.
    Front(#[allow(dead_code)] Front),
}

impl Hands {
    /// The hands for `app`, brought to the front only when it needs that.
    pub fn on(app: &AppInfo, ctx: Option<&HarnessRequestContext>) -> Result<Self, String> {
        if works_behind(app, ctx) {
            return Ok(Self::Behind);
        }
        let front = hold();
        ensure_foreground(app)?;
        Ok(Self::Front(front))
    }

    /// Right before input: it still goes to `app`.
    pub fn check(&self, app: &AppInfo) -> Result<(), String> {
        match self {
            Self::Behind if screen_is_locked() => Err(LOCKED_SCREEN_HELP.into()),
            Self::Behind => Ok(()),
            Self::Front(_) => verify_foreground(app),
        }
    }

    pub fn press(&self, app: &AppInfo, combo: &str) -> Result<(), String> {
        match self {
            Self::Behind => keys::press(app.pid, combo),
            Self::Front(_) => press_key_combo(combo),
        }
    }

    /// What has the focus: in the app itself, or on the whole Mac.
    pub fn focused(&self, app: &AppInfo) -> Result<Option<AXUIElement>, String> {
        match self {
            Self::Behind => own(app, "AXFocusedUIElement"),
            Self::Front(_) => axuielement::system_wide()
                .ok_or("Accessibility unavailable")?
                .focused_ui_element()
                .map_err(|e| e.to_string()),
        }
    }

    pub fn window(&self, app: &AppInfo) -> Result<Option<AXUIElement>, String> {
        match self {
            Self::Behind => own(app, "AXFocusedWindow"),
            Self::Front(_) => axuielement::system_wide()
                .ok_or("Accessibility unavailable")?
                .focused_window()
                .map_err(|e| e.to_string()),
        }
    }
}

pub(super) fn own(app: &AppInfo, attribute: &str) -> Result<Option<AXUIElement>, String> {
    AXUIElement::from_pid(app.pid)
        .ok_or("Accessibility unavailable")?
        .element_attribute(attribute)
        .map_err(|e| e.to_string())
}

/// Whether `app` takes input where it is. One already in front is worked in
/// there, and a locked Mac takes input only there.
pub(super) fn works_behind(app: &AppInfo, ctx: Option<&HarnessRequestContext>) -> bool {
    !screen_is_locked()
        && verify_foreground(app).is_err()
        && own(app, "AXFocusedWindow").is_ok_and(|window| window.is_some())
        && own(app, "AXFocusedUIElement").is_ok_and(|focus| focus.is_some())
        && !(ctx.is_some_and(|ctx| ctx.image_required) && picture_is_old(app))
}

/// A page is not drawn while other windows cover all of it, so its picture
/// is the one from before.
pub(super) fn picture_is_old(app: &AppInfo) -> bool {
    if !renders_web(app) {
        return false;
    }
    let windows = ordinary_windows();
    let Some(at) = windows.iter().position(|(pid, _)| *pid == app.pid) else {
        return false;
    };
    let above: Vec<_> = windows[..at].iter().map(|(_, area)| *area).collect();
    covered(windows[at].1, &above)
}

/// The windows of apps on the screen, front to back. What floats over them
/// all (the cover while the Mac is locked, an agent's pointer) is see-through
/// to macOS, and pages go on being drawn under it.
fn ordinary_windows() -> Vec<(i32, WindowFrame)> {
    const ON_SCREEN: u32 = 1;
    let mut windows = Vec::new();
    // SAFETY: the list is null or owned here and released once; what is read
    // from it is borrowed only while it lives.
    unsafe {
        let list = CGWindowListCopyWindowInfo(ON_SCREEN, 0);
        if list.is_null() {
            return windows;
        }
        for index in 0..CFArrayGetCount(list) {
            let info = CFArrayGetValueAtIndex(list, index);
            let number = |of, key| dictionary_number(of, key);
            let (Some(layer), Some(alpha), Some(pid)) = (
                number(info, c"kCGWindowLayer"),
                number(info, c"kCGWindowAlpha"),
                number(info, c"kCGWindowOwnerPID"),
            ) else {
                continue;
            };
            let bounds = dictionary_value(info, c"kCGWindowBounds");
            if layer != 0.0 || alpha < 1.0 || bounds.is_null() {
                continue;
            }
            if let (Some(origin_x), Some(origin_y), Some(width), Some(height)) = (
                number(bounds, c"X"),
                number(bounds, c"Y"),
                number(bounds, c"Width"),
                number(bounds, c"Height"),
            ) {
                let area = WindowFrame {
                    origin_x,
                    origin_y,
                    width,
                    height,
                };
                windows.push((pid as i32, area));
            }
        }
        CFRelease(list);
    }
    windows
}

/// # Safety
/// `dictionary` is a live CFDictionary keyed by strings.
unsafe fn dictionary_value(dictionary: *const c_void, key: &CStr) -> *const c_void {
    const UTF8: u32 = 0x0800_0100;
    // SAFETY: the key is made and released here; the value is borrowed.
    unsafe {
        let key = CFStringCreateWithCString(std::ptr::null(), key.as_ptr(), UTF8);
        if key.is_null() {
            return key;
        }
        let value = CFDictionaryGetValue(dictionary, key);
        CFRelease(key);
        value
    }
}

/// # Safety
/// As [`dictionary_value`], and the value, if any, is a CFNumber.
unsafe fn dictionary_number(dictionary: *const c_void, key: &CStr) -> Option<f64> {
    const DOUBLE: isize = 13;
    let mut number = 0.0;
    // SAFETY: the value is null or a CFNumber, read as a double.
    unsafe {
        let value = dictionary_value(dictionary, key);
        (!value.is_null() && CFNumberGetValue(value, DOUBLE, &mut number) != 0).then_some(number)
    }
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFArrayGetCount(array: *const c_void) -> isize;
    fn CFArrayGetValueAtIndex(array: *const c_void, index: isize) -> *const c_void;
    fn CFNumberGetValue(number: *const c_void, kind: isize, into: *mut f64) -> u8;
}

fn covered(window: WindowFrame, above: &[WindowFrame]) -> bool {
    const PARTS: u32 = 16;
    let at = |start: f64, size: f64, part: u32| start + size * (f64::from(part) + 0.5) / 16.0;
    (0..PARTS).all(|row| {
        (0..PARTS).all(|column| {
            let x = at(window.origin_x, window.width, column);
            let y = at(window.origin_y, window.height, row);
            above.iter().any(|over| {
                (over.origin_x..over.origin_x + over.width).contains(&x)
                    && (over.origin_y..over.origin_y + over.height).contains(&y)
            })
        })
    })
}

/// Give a field the focus inside its app.
pub(super) fn focus_field(field: &AXUIElement) -> bool {
    let focused = || optional_bool_attr(field, AX_FOCUSED_ATTRIBUTE) == Some(true);
    if focused() {
        return true;
    }
    if field
        .set_bool_attribute(AX_FOCUSED_ATTRIBUTE, true)
        .is_err()
    {
        let _ = field.perform_action(AX_PRESS_ACTION);
    }
    (0..10).any(|_| {
        std::thread::sleep(Duration::from_millis(30));
        focused()
    })
}

/// Type in an app that stays where it is: over all of `field`, or where its
/// caret is. `Ok(false)`: nothing arrived, and the front can be tried.
pub(super) fn type_behind(
    app: &AppInfo,
    field: Option<&AXUIElement>,
    text: &str,
) -> Result<bool, String> {
    if field.is_some_and(|field| !focus_field(field)) {
        return Ok(false);
    }
    let Some(target) = own(app, "AXFocusedUIElement")? else {
        return Ok(false);
    };
    let value = || optional_string_attr(&target, AX_VALUE_ATTRIBUTE);
    let before = value();
    if field.is_some() && before.as_deref().is_some_and(|value| !value.is_empty()) {
        keys::press(app.pid, "Command+a")?;
        std::thread::sleep(Duration::from_millis(30));
    }
    keys::write(app.pid, text)?;
    // One that does not tell its value cannot be checked: the state read
    // after this shows what came of it.
    let Some(before) = before else {
        return Ok(true);
    };
    for _ in 0..12 {
        std::thread::sleep(Duration::from_millis(50));
        if before == text || value().as_ref() != Some(&before) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Press the control of `app` at a global point, by accessibility.
/// `Ok(false)`: there is none there that can be pressed so.
pub(super) fn press_at(app: &AppInfo, x: f64, y: f64) -> bool {
    let mut current = AXUIElement::from_pid(app.pid)
        .and_then(|app| app.element_at_position(x as f32, y as f32).ok().flatten());
    for _ in 0..POINT_ANCESTRY_LIMIT {
        let Some(element) = current else {
            return false;
        };
        let kind = IndexedElement {
            role: optional_string_attr(&element, AX_ROLE_ATTRIBUTE).unwrap_or_default(),
            subrole: optional_string_attr(&element, AX_SUBROLE_ATTRIBUTE),
            ..Default::default()
        };
        if is_interactive_role(&kind.role) {
            return press(&element, &kind);
        }
        current = element
            .element_attribute(AX_PARENT_ATTRIBUTE)
            .ok()
            .flatten();
    }
    false
}

/// Clicking a text field gives it the focus; anything else is pressed.
pub(super) fn press(element: &AXUIElement, kind: &IndexedElement) -> bool {
    if is_text_input_element(kind) {
        focus_field(element)
    } else {
        element.perform_action(AX_PRESS_ACTION).is_ok()
    }
}

/// Scroll `app` where it is: the pane around `element` or the focus, or a
/// page to a control that far on. `Ok(false)`: it cannot be done so.
pub(super) fn scroll_behind(
    app: &AppInfo,
    element: Option<&AXUIElement>,
    direction: &str,
    pages: f64,
    config: &ComputerUseConfig,
) -> Result<bool, String> {
    let (horizontal, forward) = match direction.to_ascii_lowercase().as_str() {
        "up" => (false, false),
        "down" => (false, true),
        "left" => (true, false),
        "right" => (true, true),
        other => return Err(format!("Invalid scroll direction '{other}'")),
    };
    let pages = pages.abs();
    if renders_web(app) {
        return Ok(element.is_none() && !horizontal && scroll_page(app, forward, pages, config));
    }
    let start = match element {
        Some(element) => Some(element.clone()),
        None => own(app, "AXFocusedUIElement")?,
    };
    Ok(start
        .and_then(|start| batch_targets::pane_around(app, &start))
        .is_some_and(|pane| {
            batch_targets::move_pane(&pane, horizontal, forward, pages, || Ok(())).is_ok()
        }))
}

fn scroll_page(app: &AppInfo, forward: bool, pages: f64, config: &ComputerUseConfig) -> bool {
    let Some(window) =
        AXUIElement::from_pid(app.pid).and_then(|app| focused_or_main_window(&app).ok())
    else {
        return false;
    };
    let Some(view) = element_bounds(&window) else {
        return false;
    };
    let elements = walk_tree(&window, walk_limits(config, app)).elements;
    let Some(index) = page_target(&elements, view, forward, pages) else {
        return false;
    };
    live_element(app, index, config)
        .ok()
        .flatten()
        .is_some_and(|element| element.perform_action("AXScrollToVisible").is_ok())
}

/// The control nearest to `pages` beyond the view. None: the page ends here,
/// or says nothing of what is beyond.
fn page_target(
    elements: &[IndexedElement],
    view: ElementBounds,
    forward: bool,
    pages: f64,
) -> Option<u32> {
    let far = view.height * pages;
    elements
        .iter()
        .filter(|element| element.interactive)
        .filter_map(|element| {
            let bounds = element.bounds.filter(|bounds| bounds.height > 0.0)?;
            let beyond = if forward {
                bounds.y + bounds.height - (view.y + view.height)
            } else {
                view.y - bounds.y
            };
            (beyond > 0.0).then_some((element.index, (beyond - far).abs()))
        })
        .min_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(index, _)| index)
}

/// Whether `text` went into a field as asked: the whole of it when it
/// replaces, else in it, where there was something different before.
fn written(before: &str, after: &str, text: &str, replace: bool) -> Option<bool> {
    if replace && after == text {
        return Some(true);
    }
    if after == before {
        return None;
    }
    Some(!replace && after.contains(text))
}

/// Write `text` in a native app's own text field without the keyboard, so
/// its window may stay behind. `field` replaces what that field holds; with
/// none, it goes where the app's caret is. `Ok(false)`: nothing changed, and
/// the caller types instead.
pub(super) fn write_behind(
    app: &AppInfo,
    field: Option<u32>,
    text: &str,
    config: &ComputerUseConfig,
) -> Result<bool, String> {
    // A page's own handlers hear keys, not a value set from outside.
    if screen_is_locked() || renders_web(app) || verify_foreground(app).is_ok() {
        return Ok(false);
    }
    let root = AXUIElement::from_pid(app.pid)
        .ok_or_else(|| format!("No AX element for pid {}", app.pid))?;
    let target = match field {
        Some(index) => live_element(app, index, config)?,
        None => root.element_attribute("AXFocusedUIElement").ok().flatten(),
    };
    let Some(target) = target else {
        return Ok(false);
    };
    let kind = IndexedElement {
        role: optional_string_attr(&target, AX_ROLE_ATTRIBUTE).unwrap_or_default(),
        subrole: optional_string_attr(&target, AX_SUBROLE_ATTRIBUTE),
        ..Default::default()
    };
    if is_secure_element(&kind)
        || !is_text_input_element(&kind)
        || optional_bool_attr(&target, AX_ENABLED_ATTRIBUTE) == Some(false)
    {
        return Ok(false);
    }
    let value = || optional_string_attr(&target, AX_VALUE_ATTRIBUTE);
    let Some(before) = value() else {
        return Ok(false);
    };
    if let Some(bounds) = element_bounds(&target) {
        show_pointer(&bounds, false);
    }
    let attribute = if field.is_some() {
        let _ = target.set_bool_attribute(AX_FOCUSED_ATTRIBUTE, true);
        AX_VALUE_ATTRIBUTE
    } else {
        "AXSelectedText"
    };
    if target.set_string_attribute(attribute, text).is_err() {
        return Ok(false);
    }
    for _ in 0..10 {
        match written(&before, &value().unwrap_or_default(), text, field.is_some()) {
            Some(true) => return Ok(true),
            // Typing now could write it twice.
            Some(false) => {
                return Err(
                    "The field changed, but not to the text given. Look at it with \
                            get_app_state before writing again"
                        .into(),
                );
            }
            None => std::thread::sleep(Duration::from_millis(50)),
        }
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_field_is_typed_in_only_when_nothing_changed() {
        assert_eq!(written("a", "new", "new", true), Some(true));
        assert_eq!(written("new", "new", "new", true), Some(true));
        assert_eq!(written("a", "a", "new", true), None);
        assert_eq!(written("a", "ne", "new", true), Some(false));
        assert_eq!(written("say ", "say hi", "hi", false), Some(true));
        assert_eq!(written("hi", "hi", "hi", false), None);
    }

    #[test]
    fn a_page_scrolls_to_what_lies_that_far_on() {
        let at = |index, y| IndexedElement {
            index,
            interactive: true,
            bounds: Some(ElementBounds {
                x: 0.0,
                y,
                width: 10.0,
                height: 10.0,
            }),
            ..Default::default()
        };
        let view = ElementBounds {
            x: 0.0,
            y: 100.0,
            width: 400.0,
            height: 500.0,
        };
        let page = [at(1, -300.0), at(2, 300.0), at(3, 700.0), at(4, 1100.0)];
        assert_eq!(page_target(&page, view, true, 1.0), Some(4));
        assert_eq!(page_target(&page, view, true, 0.2), Some(3));
        assert_eq!(page_target(&page, view, false, 1.0), Some(1));
        assert_eq!(page_target(&page[1..2], view, true, 1.0), None);
    }

    #[test]
    fn a_window_is_covered_by_all_above_it_together() {
        let at = |origin_x: f64, width: f64| WindowFrame {
            origin_x,
            origin_y: 0.0,
            width,
            height: 100.0,
        };
        let (left, right) = (at(0.0, 60.0), at(50.0, 60.0));
        assert!(!covered(at(0.0, 100.0), &[left]));
        assert!(covered(at(0.0, 100.0), &[left, right]));
        assert!(!covered(at(0.0, 100.0), &[]));
    }

    #[test]
    fn the_front_is_held_by_one_at_a_time() {
        use std::sync::atomic::AtomicUsize;
        static IN: AtomicUsize = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for _ in 0..20 {
                        let _front = hold();
                        assert_eq!(IN.fetch_add(1, Ordering::SeqCst), 0);
                        std::thread::yield_now();
                        IN.fetch_sub(1, Ordering::SeqCst);
                    }
                });
            }
        });
    }
}

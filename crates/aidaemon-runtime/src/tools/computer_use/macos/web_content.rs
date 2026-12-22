//! Apps that draw their window with Chromium (Electron and its forks) publish
//! only the window's own buttons until a client asks for the rest. Until then
//! macOS also reports no focused application while one is in front, so keyboard
//! input is refused too.
use super::*;
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Mutex, PoisonError};

/// Chromium builds the tree about two seconds after it is asked.
const BUILD_TIME: Duration = Duration::from_secs(3);
/// Another client may turn the tree off again, so ask again after this long.
const ASK_AGAIN: Duration = Duration::from_secs(30);
const SEARCH_NODES: usize = 400;
/// How far above a point in a page its document is looked for.
const PAGE_ANCESTRY: usize = 64;

/// Every Chromium framework carries its ICU data file, whatever the app named
/// the framework.
fn bundle_embeds_chromium(bundle: &Path) -> bool {
    std::fs::read_dir(bundle.join("Contents/Frameworks")).is_ok_and(|entries| {
        entries
            .flatten()
            .any(|entry| entry.path().join("Resources/icudtl.dat").exists())
    })
}

pub(super) fn embeds_chromium(pid: i32) -> bool {
    objc2::rc::autoreleasepool(|_| {
        objc2_app_kit::NSRunningApplication::runningApplicationWithProcessIdentifier(pid)
            .and_then(|app| app.bundleURL())
            .and_then(|url| url.path())
            .is_some_and(|path| bundle_embeds_chromium(Path::new(&path.to_string())))
    })
}

/// Whether these elements hold a web page, or so much that the tree is there.
fn holds_page(mut pending: Vec<AXUIElement>) -> bool {
    for _ in 0..SEARCH_NODES {
        let Some(element) = pending.pop() else {
            return false;
        };
        if is_page(&element) {
            return true;
        }
        pending.extend(element.children().unwrap_or_default());
    }
    // More than a bare window: the tree is there.
    true
}

fn is_page(element: &AXUIElement) -> bool {
    optional_string_attr(element, AX_ROLE_ATTRIBUTE).as_deref() == Some("AXWebArea")
}

fn has_web_area(app: &AXUIElement) -> bool {
    let windows = windows_for_app(app).unwrap_or_default();
    windows.iter().any(|window| unlisted_page(window).is_some()) || holds_page(windows)
}

/// What `element` holds, for every walk of a window (they must agree, or an
/// index the snapshot gave is not found again). While a browser's find bar
/// has the focus, its window lists that bar alone (Chrome, 2026-12-22); the
/// page is still there and is added after it.
pub(super) fn children(element: &AXUIElement) -> Result<Vec<AXUIElement>, axuielement::AXError> {
    let mut children = element.children()?;
    if optional_string_attr(element, AX_ROLE_ATTRIBUTE).as_deref() == Some("AXWindow") {
        children.extend(unlisted_page(element));
    }
    Ok(children)
}

/// The web page a Chromium window shows but does not list.
fn unlisted_page(window: &AXUIElement) -> Option<AXUIElement> {
    let pid = window.pid().ok()?;
    let standard = optional_string_attr(window, AX_SUBROLE_ATTRIBUTE)?;
    if standard != "AXStandardWindow"
        || !embeds_chromium(pid)
        || holds_page(window.children().ok()?)
    {
        return None;
    }
    let area = element_bounds(window)?;
    let app = AXUIElement::from_pid(pid)?;
    // The bar may lie over one of the points in a small window.
    [(0.5, 0.5), (0.25, 0.75), (0.5, 0.9)]
        .into_iter()
        .find_map(|(across, down)| {
            let (x, y) = (area.x + area.width * across, area.y + area.height * down);
            page_around(app.element_at_position(x as f32, y as f32).ok()??, area)
        })
}

/// The outermost page around `hit`, if the window at `area` is the one it is
/// in: another window of the app may lie over it.
fn page_around(hit: AXUIElement, area: ElementBounds) -> Option<AXUIElement> {
    let mut page = None;
    let mut current = Some(hit);
    for _ in 0..PAGE_ANCESTRY {
        let Some(element) = current else { break };
        current = element
            .element_attribute(AX_PARENT_ATTRIBUTE)
            .ok()
            .flatten();
        if is_page(&element) {
            page = Some(element);
        }
    }
    page.filter(|page: &AXUIElement| {
        page.element_attribute("AXWindow")
            .ok()
            .flatten()
            .is_some_and(|window| element_bounds(&window) == Some(area))
    })
}

/// Ask a Chromium app for its whole tree and wait for it the first time.
/// Best effort: the walk reports whatever the app publishes.
pub(super) fn expose(app: &AppInfo, element: &AXUIElement) {
    static ASKED: Mutex<Option<HashMap<i32, Instant>>> = Mutex::new(None);
    if !embeds_chromium(app.pid) || has_web_area(element) {
        return;
    }
    let asked = {
        let mut asked = ASKED.lock().unwrap_or_else(PoisonError::into_inner);
        let asked = asked.get_or_insert_default();
        asked.retain(|_, at| at.elapsed() < ASK_AGAIN);
        *asked.entry(app.pid).or_insert_with(|| {
            // Electron's own switch, which has no effect on window managers.
            // Forks may refuse it and take only the one VoiceOver sets. That
            // one can answer with an error and still work, so what counts is
            // whether the tree appears.
            if element
                .set_bool_attribute("AXManualAccessibility", true)
                .is_err()
            {
                let _ = element.set_bool_attribute("AXEnhancedUserInterface", true);
            }
            Instant::now()
        })
    };
    while asked.elapsed() < BUILD_TIME {
        std::thread::sleep(Duration::from_millis(50));
        if has_web_area(element) {
            tracing::info!(
                app = %app.bundle_id,
                waited_ms = asked.elapsed().as_millis() as u64,
                "computer_use web content exposed"
            );
            return;
        }
    }
    tracing::warn!(app = %app.bundle_id, "computer_use: app did not publish its web content");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chromium_is_recognized_by_its_data_file_not_the_framework_name() {
        let dir = tempfile::tempdir().unwrap();
        let frameworks = dir.path().join("Contents/Frameworks");
        std::fs::create_dir_all(frameworks.join("Updater.framework/Resources")).unwrap();
        assert!(!bundle_embeds_chromium(dir.path()));
        let resources = frameworks.join("Renamed Framework.framework/Resources");
        std::fs::create_dir_all(&resources).unwrap();
        std::fs::write(resources.join("icudtl.dat"), b"").unwrap();
        assert!(bundle_embeds_chromium(dir.path()));
    }
}

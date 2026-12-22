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

fn has_web_area(app: &AXUIElement) -> bool {
    let mut pending = windows_for_app(app).unwrap_or_default();
    for _ in 0..SEARCH_NODES {
        let Some(element) = pending.pop() else {
            return false;
        };
        if optional_string_attr(&element, AX_ROLE_ATTRIBUTE).as_deref() == Some("AXWebArea") {
            return true;
        }
        pending.extend(element.children().unwrap_or_default());
    }
    // More than a bare window: the tree is there.
    true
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
            tracing::debug!(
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

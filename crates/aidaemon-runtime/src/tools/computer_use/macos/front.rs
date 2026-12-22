//! The Mac has one front window, one keyboard and one pointer. Input that
//! needs them runs under [`hold`], one agent at a time; whatever can be done
//! in a window behind ([`write_behind`], an accessibility press) does not,
//! and leaves the owner's window and pointer alone.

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

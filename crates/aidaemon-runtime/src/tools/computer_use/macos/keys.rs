//! Keys and text for one process. They reach the app wherever its window is,
//! and no other app: the owner goes on typing in their own.

use std::ffi::c_void;
use std::time::Duration;

const PRIVATE_STATE: i32 = -1;
const SHIFT: u64 = 0x2_0000;
const CONTROL: u64 = 0x4_0000;
const OPTION: u64 = 0x8_0000;
const COMMAND: u64 = 0x10_0000;
/// What one event may carry.
const TEXT_UNITS: usize = 20;

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGEventSourceCreate(state: i32) -> *mut c_void;
    fn CGEventCreateKeyboardEvent(source: *const c_void, code: u16, down: bool) -> *mut c_void;
    fn CGEventGetFlags(event: *const c_void) -> u64;
    fn CGEventSetFlags(event: *mut c_void, flags: u64);
    fn CGEventKeyboardSetUnicodeString(event: *mut c_void, length: usize, text: *const u16);
    fn CGEventPostToPid(pid: i32, event: *mut c_void);
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFRelease(value: *const c_void);
    fn CFDataGetBytePtr(data: *const c_void) -> *const u8;
}

/// What a key shows, held or not.
const KEY_DISPLAY: u16 = 3;
/// `kUCKeyTranslateNoDeadKeysMask`: an accent key gives its accent.
const NO_DEAD_KEYS: u32 = 1;

#[link(name = "Carbon", kind = "framework")]
unsafe extern "C" {
    static kTISPropertyUnicodeKeyLayoutData: *const c_void;
    fn TISCopyCurrentKeyboardLayoutInputSource() -> *mut c_void;
    fn TISCopyCurrentASCIICapableKeyboardLayoutInputSource() -> *mut c_void;
    fn TISGetInputSourceProperty(source: *const c_void, key: *const c_void) -> *const c_void;
    fn LMGetKbdType() -> u8;
    fn UCKeyTranslate(
        layout: *const u8,
        code: u16,
        action: u16,
        modifiers: u32,
        keyboard: u32,
        options: u32,
        dead: *mut u32,
        max: usize,
        length: *mut usize,
        text: *mut u16,
    ) -> i32;
}

/// A CoreFoundation object made here, released once.
struct Owned(*mut c_void);

impl Drop for Owned {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: created by a CoreGraphics `Create` call, not released
            // anywhere else.
            unsafe { CFRelease(self.0) }
        }
    }
}

/// `source`'s own state: keys the owner holds down do not mix in.
fn event(source: &Owned, code: u16, down: bool) -> Result<Owned, String> {
    // SAFETY: a null source is allowed; the result is checked below.
    let event = Owned(unsafe { CGEventCreateKeyboardEvent(source.0, code, down) });
    if event.0.is_null() {
        return Err("The keyboard is unavailable".into());
    }
    Ok(event)
}

fn source() -> Owned {
    // SAFETY: a plain constructor.
    Owned(unsafe { CGEventSourceCreate(PRIVATE_STATE) })
}

/// Text Services answers one thread at a time.
static LAYOUT: std::sync::Mutex<()> = std::sync::Mutex::new(());
/// What `UCKeyTranslate` calls the shift key.
const SHIFTED: u32 = 2;

/// The key that types `wanted` on the owner's keyboard layout, and whether
/// shift is held for it.
fn code_of(wanted: char) -> Option<(u16, bool)> {
    let wanted = wanted.to_lowercase().next()?;
    let _one = LAYOUT.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: plain constructors; null is checked before use. A layout with
    // no letters of its own (Japanese, Chinese) falls back to the Latin one
    // its shortcuts use.
    let sources = unsafe {
        [
            Owned(TISCopyCurrentKeyboardLayoutInputSource()),
            Owned(TISCopyCurrentASCIICapableKeyboardLayoutInputSource()),
        ]
    };
    sources
        .iter()
        .filter(|source| !source.0.is_null())
        .find_map(|source| {
            // SAFETY: a live source; the data belongs to it and is used
            // while it lives.
            let layout = unsafe {
                let data = TISGetInputSourceProperty(source.0, kTISPropertyUnicodeKeyLayoutData);
                if data.is_null() {
                    return None;
                }
                CFDataGetBytePtr(data)
            };
            (0..128).find_map(|code| {
                [false, true]
                    .into_iter()
                    .find(|shift| typed(layout, code, *shift) == Some(wanted))
                    .map(|shift| (code, shift))
            })
        })
}

/// The one character a key types.
fn typed(layout: *const u8, code: u16, shift: bool) -> Option<char> {
    let (mut dead, mut length, mut text) = (0, 0, [0u16; 4]);
    // SAFETY: `layout` is a keyboard layout's data, and the buffer holds the
    // maximum given.
    let status = unsafe {
        UCKeyTranslate(
            layout,
            code,
            KEY_DISPLAY,
            if shift { SHIFTED } else { 0 },
            u32::from(LMGetKbdType()),
            NO_DEAD_KEYS,
            &mut dead,
            text.len(),
            &mut length,
            text.as_mut_ptr(),
        )
    };
    let mut chars = char::decode_utf16(text.into_iter().take(length));
    match (status, chars.next(), chars.next()) {
        (0, Some(Ok(char)), None) => Some(char),
        _ => None,
    }
}

/// Whether `char` is typed with shift held.
pub(super) fn needs_shift(char: char) -> bool {
    code_of(char).is_some_and(|(_, shift)| shift)
}

fn flag_of(token: &str) -> Option<u64> {
    Some(match token {
        "command" | "cmd" => COMMAND,
        "shift" => SHIFT,
        "control" | "ctrl" => CONTROL,
        "option" | "alt" => OPTION,
        _ => return None,
    })
}

fn named(token: &str) -> Option<u16> {
    Some(match token {
        "return" | "enter" => 36,
        "tab" => 48,
        "space" | "spacebar" => 49,
        "backspace" => 51,
        "escape" | "esc" => 53,
        "delete" | "del" => 117,
        "home" => 115,
        "end" => 119,
        "pageup" | "page_up" | "pgup" => 116,
        "pagedown" | "page_down" | "pgdn" => 121,
        "left" | "leftarrow" | "arrowleft" => 123,
        "right" | "rightarrow" | "arrowright" => 124,
        "down" | "downarrow" | "arrowdown" => 125,
        "up" | "uparrow" | "arrowup" => 126,
        "f1" => 122,
        "f2" => 120,
        "f3" => 99,
        "f4" => 118,
        "f5" => 96,
        "f6" => 97,
        "f7" => 98,
        "f8" => 100,
        "f9" => 101,
        "f10" => 109,
        "f11" => 103,
        "f12" => 111,
        _ => return None,
    })
}

/// The keys held and the key pressed in a combo such as `Command+n`. A plus
/// with nothing after it is the plus key: `+`, `Command++`.
pub(super) fn split(combo: &str) -> Result<(Vec<&str>, &str), String> {
    let combo = combo.trim();
    let (held, key) = match combo.strip_suffix('+') {
        Some(held) if held.is_empty() || held.trim_end().ends_with('+') => (held, "+"),
        _ => combo
            .trim_end_matches('+')
            .rsplit_once('+')
            .unwrap_or(("", combo)),
    };
    let key = if key == "+" {
        key
    } else {
        key.trim_matches(['+', ' '])
    };
    if key.is_empty() {
        return Err("empty key combo".into());
    }
    let held = held.split('+').map(str::trim);
    Ok((held.filter(|token| !token.is_empty()).collect(), key))
}

/// A key with the modifiers held with it, such as `Command+n`.
fn parse(combo: &str) -> Result<(u16, u64), String> {
    let (held, key) = split(combo)?;
    let key = &key.to_ascii_lowercase();
    let mut flags = 0;
    for token in held {
        flags |= flag_of(&token.to_ascii_lowercase())
            .ok_or_else(|| format!("Unsupported key token '{token}'"))?;
    }
    let mut chars = key.chars();
    let code = match (named(key), chars.next(), chars.next()) {
        (Some(code), ..) => Some(code),
        (None, Some(only), None) => code_of(only).map(|(code, shift)| {
            if shift {
                flags |= SHIFT;
            }
            code
        }),
        _ => None,
    };
    Ok((
        code.ok_or_else(|| format!("Unsupported key token '{key}'"))?,
        flags,
    ))
}

pub(super) fn press(pid: i32, combo: &str) -> Result<(), String> {
    let (code, flags) = parse(combo)?;
    let source = source();
    for down in [true, false] {
        let event = event(&source, code, down)?;
        // SAFETY: a live event, checked for null when made.
        unsafe {
            CGEventSetFlags(event.0, CGEventGetFlags(event.0) | flags);
            CGEventPostToPid(pid, event.0);
        }
        std::thread::sleep(Duration::from_millis(8));
    }
    Ok(())
}

/// Where to cut `text` into events, never inside a character.
fn chunks(text: &str) -> Vec<Vec<u16>> {
    let mut chunks: Vec<Vec<u16>> = Vec::new();
    for char in text.chars() {
        let mut units = [0; 2];
        let units = char.encode_utf16(&mut units);
        match chunks.last_mut() {
            Some(last) if last.len() + units.len() <= TEXT_UNITS => last.extend_from_slice(units),
            _ => chunks.push(units.to_vec()),
        }
    }
    chunks
}

pub(super) fn write(pid: i32, text: &str) -> Result<(), String> {
    let source = source();
    for chunk in chunks(text) {
        for down in [true, false] {
            let event = event(&source, 0, down)?;
            // SAFETY: a live event, and a buffer of the length given.
            unsafe {
                CGEventSetFlags(event.0, 0);
                CGEventKeyboardSetUnicodeString(event.0, chunk.len(), chunk.as_ptr());
                CGEventPostToPid(pid, event.0);
            }
        }
        std::thread::sleep(Duration::from_millis(4));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_combo_is_one_key_with_what_is_held() {
        assert_eq!(parse("Return").unwrap(), (36, 0));
        assert_eq!(parse("cmd + shift + Up").unwrap(), (126, COMMAND | SHIFT));
        assert!(parse("").is_err());
        assert_eq!(split("+").unwrap(), (vec![], "+"));
        assert_eq!(split("Command++").unwrap(), (vec!["Command"], "+"));
        assert_eq!(
            split("cmd + Shift + 4").unwrap(),
            (vec!["cmd", "Shift"], "4")
        );
        assert!(parse("Return+Up").is_err());
        assert!(parse("Command+nothing").is_err());
    }

    /// Whatever the layout, a shortcut's letters and a calculation's keys
    /// are on it, each a key of its own.
    #[test]
    fn every_common_character_has_its_key() {
        let mut keys = std::collections::HashSet::new();
        for char in ('a'..='z').chain('0'..='9').chain("+-*/=.,".chars()) {
            let key = code_of(char).unwrap_or_else(|| panic!("no key types {char}"));
            assert!(keys.insert(key), "{char} shares {key:?}");
        }
        assert!(parse("Command+n").is_ok() && parse("+").is_ok());
        assert_eq!(code_of('🍏'), None);
    }

    #[test]
    fn text_is_cut_between_characters() {
        let text = "a".repeat(19) + "🍏b";
        let cut = chunks(&text);
        assert_eq!(cut.iter().map(Vec::len).collect::<Vec<_>>(), [19, 3]);
        assert_eq!(String::from_utf16(&cut.concat()).unwrap(), text);
        assert!(chunks("").is_empty());
    }
}

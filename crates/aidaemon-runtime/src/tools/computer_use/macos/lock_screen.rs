//! Makes macOS look at its unlock rule. Waking the display only shows the
//! lock screen: the rule, and so the unlock add-on, is read when a password
//! is submitted. macOS drops made-up keys there, but its accessibility tree
//! works. What is submitted is a fixed word, never a password: the add-on
//! says yes before macOS would check it, or this counts as one wrong try.
use super::*;
use axuielement::ax_attribute::attributes::AX_IDENTIFIER_ATTRIBUTE;
use axuielement::ax_attribute::roles::AX_SCROLL_AREA_ROLE;
use axuielement::ax_attribute::subroles::AX_SECURE_TEXT_FIELD_SUBROLE;

const NOT_A_PASSWORD: &str = "aidaemon-unlock";
/// How long each part of the lock screen has to appear.
const SHOWS_WITHIN: Duration = Duration::from_secs(2);
const DEPTH: u32 = 10;

// Identifiers macOS gives the parts of its lock screen; its labels are
// translated, these are not.
const LOGIN_WINDOW: &str = "com.apple.loginwindow";
const SUBMIT_BUTTON: &str = "LUIBUTTON_GO";

/// Submits the lock screen once. The caller has the screen covered.
pub fn submit() -> Result<(), String> {
    let (_, button) = filled()?;
    button
        .perform_action(AX_PRESS_ACTION)
        .map_err(|e| format!("The lock screen could not be submitted: {e}"))
}

/// The password box, holding the fixed word, and the button that submits it.
fn filled() -> Result<(AXUIElement, AXUIElement), String> {
    let (screen, field) = password_box()?;
    field
        .set_string_attribute(AX_VALUE_ATTRIBUTE, NOT_A_PASSWORD)
        .map_err(|e| format!("The lock screen's password box could not be filled: {e}"))?;
    // It is there only while the box holds something.
    let button = appears(|| {
        find(&screen, &|e| {
            identifier(e).as_deref() == Some(SUBMIT_BUTTON)
        })
    })
    .ok_or("The lock screen has no button to submit with.")?;
    Ok((field, button))
}

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGMainDisplayID() -> u32;
    fn CGDisplayIsAsleep(display: u32) -> u32;
    fn CGGetOnlineDisplayList(max: u32, displays: *mut u32, count: *mut u32) -> i32;
}

fn display_sleeps() -> bool {
    // SAFETY: plain calls that take no pointers.
    unsafe { CGDisplayIsAsleep(CGMainDisplayID()) != 0 }
}

/// A lock screen that has been awake for a while holds nothing but the
/// picture behind it, and waking an awake display does not change that (live
/// 2026-12-22). Turned off first, the wake brings the password box up. It
/// only turns the display off: the Mac stays as locked as it was.
pub fn rest_if_blank() {
    if !screen_is_locked() || display_sleeps() {
        return;
    }
    let Ok(screen) = lock_screen() else {
        return;
    };
    if field(&screen).or_else(|| users(&screen)).is_some() {
        return;
    }
    let slept = Command::new("/usr/bin/pmset")
        .arg("displaysleepnow")
        .status();
    let give_up = Instant::now() + SHOWS_WITHIN;
    while !display_sleeps() && Instant::now() < give_up {
        std::thread::sleep(Duration::from_millis(50));
    }
    tracing::info!(
        ?slept,
        asleep = display_sleeps(),
        "The lock screen was blank, so the display was turned off to wake it again"
    );
}

/// How long a lock screen brought up for a question stays lit: most answers
/// come within it. After a later one it is woken again.
const LIT_FOR: &str = "20";
/// How long the displays have to stay as they are to count as settled. A
/// monitor may drop off as it wakes: one was gone from 0.65 to 1.9 s after
/// (`whenAwake` in `cover.swift`, which waits as long for a dark screen).
const STAYS: Duration = Duration::from_millis(2100);
const SETTLES_WITHIN: Duration = Duration::from_millis(4500);

/// Brings up the lock screen while the owner's phone has the question, so
/// that a yes finds it awake and settled. The Mac stays locked.
pub fn rouse() {
    if !screen_is_locked() {
        return;
    }
    rest_if_blank();
    let dark = display_sleeps();
    match Command::new("/usr/bin/caffeinate")
        .args(["-u", "-t", LIT_FOR])
        .spawn()
    {
        Ok(mut lit) => {
            std::thread::spawn(move || lit.wait());
        }
        Err(error) => {
            tracing::warn!(%error, "The lock screen could not be woken for a question");
            return;
        }
    }
    if !dark {
        return;
    }
    let give_up = Instant::now() + SETTLES_WITHIN;
    let mut last = online_displays();
    let mut since = Instant::now();
    while since.elapsed() < STAYS && Instant::now() < give_up {
        std::thread::sleep(Duration::from_millis(50));
        let now = online_displays();
        if now != last || display_sleeps() {
            last = now;
            since = Instant::now();
        }
    }
}

fn online_displays() -> Vec<u32> {
    let mut displays = vec![0; 16];
    let mut count = 0;
    // SAFETY: at most 16 ids are written to a buffer of 16, and the count.
    let failed = unsafe { CGGetOnlineDisplayList(16, displays.as_mut_ptr(), &mut count) };
    displays.truncate(if failed == 0 { count as usize } else { 0 });
    displays
}

fn lock_screen() -> Result<AXUIElement, String> {
    let screen = objc2::rc::autoreleasepool(|_| {
        running_pids()?
            .into_iter()
            .find(|pid| is_login_window(*pid))
            .and_then(AXUIElement::from_pid)
            .ok_or_else(|| "The lock screen was not found.".to_string())
    })?;
    let _ = screen.set_timeout(2.0);
    Ok(screen)
}

fn field(screen: &AXUIElement) -> Option<AXUIElement> {
    find(screen, &|e| {
        optional_string_attr(e, AX_SUBROLE_ATTRIBUTE).as_deref()
            == Some(AX_SECURE_TEXT_FIELD_SUBROLE)
    })
}

/// The list of users. The tree is empty until the display wakes.
fn users(screen: &AXUIElement) -> Option<AXUIElement> {
    find(screen, &|e| role(e).as_deref() == Some(AX_SCROLL_AREA_ROLE))
}

/// The password box of this session's user, brought up if hidden.
fn password_box() -> Result<(AXUIElement, AXUIElement), String> {
    let screen = lock_screen()?;
    let field = || field(&screen);
    let users = || users(&screen);
    appears(|| field().or_else(users)).ok_or("The lock screen did not appear.")?;
    if let Some(field) = field() {
        return Ok((screen, field));
    }
    // Hidden: picking the user shows it. Never another account's.
    let user = format!("User: {};", full_name().ok_or("This user has no name.")?);
    let own = || {
        find(&screen, &|e| {
            identifier(e).is_some_and(|id| id.starts_with(&user))
        })
    };
    let own = match own() {
        Some(own) => own,
        None => {
            // The one button there lists the users.
            let list = users()
                .and_then(|area| find(&area, &is_button))
                .ok_or("The lock screen does not list its users.")?;
            list.perform_action(AX_PRESS_ACTION)
                .map_err(|e| format!("The lock screen did not list its users: {e}"))?;
            appears(own).ok_or("The lock screen does not list this user.")?
        }
    };
    let give_up = Instant::now() + SHOWS_WITHIN;
    // The list ignores a press while it slides in.
    loop {
        let _ = own.perform_action(AX_PRESS_ACTION);
        std::thread::sleep(Duration::from_millis(150));
        if let Some(field) = field() {
            return Ok((screen, field));
        }
        if Instant::now() >= give_up {
            return Err("The lock screen's password box did not appear.".into());
        }
    }
}

fn is_login_window(pid: i32) -> bool {
    // AppKit knows only this session's apps, so another user's lock screen
    // is never found.
    pid > 0
        && objc2_app_kit::NSRunningApplication::runningApplicationWithProcessIdentifier(pid)
            .and_then(|app| app.bundleIdentifier())
            .is_some_and(|id| id.to_string() == LOGIN_WINDOW)
}

fn full_name() -> Option<String> {
    // SAFETY: a zeroed passwd is valid to be filled in, and its strings
    // point into `buffer`, which outlives the copy made here.
    unsafe {
        let mut user: libc::passwd = std::mem::zeroed();
        let mut found = std::ptr::null_mut();
        let mut buffer = vec![0 as libc::c_char; 4096];
        let uid = libc::getuid();
        let failed = libc::getpwuid_r(
            uid,
            &mut user,
            buffer.as_mut_ptr(),
            buffer.len(),
            &mut found,
        );
        if failed != 0 || found.is_null() || user.pw_gecos.is_null() {
            return None;
        }
        let name = std::ffi::CStr::from_ptr(user.pw_gecos).to_str().ok()?;
        (!name.is_empty()).then(|| name.to_string())
    }
}

fn role(element: &AXUIElement) -> Option<String> {
    optional_string_attr(element, AX_ROLE_ATTRIBUTE)
}

fn identifier(element: &AXUIElement) -> Option<String> {
    optional_string_attr(element, AX_IDENTIFIER_ATTRIBUTE)
}

fn is_button(element: &AXUIElement) -> bool {
    role(element).as_deref() == Some("AXButton")
}

fn find(root: &AXUIElement, wanted: &dyn Fn(&AXUIElement) -> bool) -> Option<AXUIElement> {
    fn walk(
        element: AXUIElement,
        depth: u32,
        wanted: &dyn Fn(&AXUIElement) -> bool,
    ) -> Option<AXUIElement> {
        if wanted(&element) {
            return Some(element);
        }
        if depth == DEPTH {
            return None;
        }
        let children = element.children().ok()?;
        children
            .into_iter()
            .find_map(|child| walk(child, depth + 1, wanted))
    }
    walk(root.clone(), 0, wanted)
}

fn appears(look: impl Fn() -> Option<AXUIElement>) -> Option<AXUIElement> {
    let give_up = Instant::now() + SHOWS_WITHIN;
    loop {
        if let Some(found) = look() {
            return Some(found);
        }
        if Instant::now() >= give_up {
            return None;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Submits nothing. Run it on a locked Mac:
    /// `caffeinate -u -t 5 & cargo test ... the_lock_screen_can -- --ignored`
    #[test]
    #[ignore = "needs a locked Mac"]
    fn the_lock_screen_can_be_submitted() {
        assert!(screen_is_locked(), "lock the Mac first");
        let started = Instant::now();
        let filled = filled();
        println!("ready in {:?}", started.elapsed());
        let (field, _) = filled.unwrap();
        field.set_string_attribute(AX_VALUE_ATTRIBUTE, "").unwrap();
        assert!(screen_is_locked());
    }
}
#[cfg(test)]
mod live_rest {
    use super::*;
    #[test]
    #[ignore = "live"]
    fn rest_then_wake() {
        let screen = lock_screen().unwrap();
        let shown = || field(&screen).or_else(|| users(&screen)).is_some();
        println!(
            "locked={} asleep={} shown={}",
            screen_is_locked(),
            display_sleeps(),
            shown()
        );
        let t = Instant::now();
        rest_if_blank();
        println!("rest took {:?} asleep={}", t.elapsed(), display_sleeps());
        let t = Instant::now();
        let _ = Command::new("/usr/bin/caffeinate")
            .args(["-u", "-t", "1"])
            .spawn();
        while !shown() && t.elapsed() < Duration::from_secs(6) {
            std::thread::sleep(Duration::from_millis(50));
        }
        println!("shown={} after {:?}", shown(), t.elapsed());
    }
}

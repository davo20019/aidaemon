//! Where each agent is working, shown by a pointer of its own
//! (`macos/agent-cursors`), so the owner's stays theirs. Only for show: an
//! action never waits for it or fails with it.

use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{Mutex, PoisonError};

#[derive(Default)]
struct Drawn {
    program: Option<Child>,
    helpers: HashMap<String, usize>,
}

static DRAWN: Mutex<Option<Drawn>> = Mutex::new(None);

/// Beside the app's binary, where `scripts/package-macos-app.sh` puts it.
/// Absent in a bare build, which then shows no pointers.
fn program() -> Option<PathBuf> {
    let binary = std::env::current_exe().ok()?;
    let path = binary
        .parent()?
        .parent()?
        .join("Resources/aidaemon-cursors");
    path.exists().then_some(path)
}

/// What the owner sees by the pointer: the assistant itself, or which helper.
fn name(session: &str, helpers: &mut HashMap<String, usize>) -> String {
    if crate::specialists::compose::specialist_session_uuid(session).is_none() {
        return "AIDaemon".into();
    }
    let next = helpers.len() + 1;
    let number = *helpers.entry(session.to_string()).or_insert(next);
    format!("Helper {number}")
}

/// Whether `pid` is the program that draws the pointers.
pub(super) fn draws(pid: i32) -> bool {
    let drawn = DRAWN.lock().unwrap_or_else(PoisonError::into_inner);
    let program = drawn.as_ref().and_then(|drawn| drawn.program.as_ref());
    program.is_some_and(|child| child.id() as i32 == pid)
}

/// Move the running call's pointer to a global point.
pub(super) fn show(x: f64, y: f64, press: bool) {
    if !super::show_cursor_enabled() {
        return;
    }
    let Some(seat) = crate::tools::computer_use::seats::current() else {
        return;
    };
    let mut drawn = DRAWN.lock().unwrap_or_else(PoisonError::into_inner);
    let drawn = drawn.get_or_insert_with(Drawn::default);
    let name = name(&seat.session, &mut drawn.helpers);
    let line = serde_json::json!({
        "id": seat.session, "name": name, "x": x, "y": y, "press": press,
    });
    for _ in 0..2 {
        if drawn.program.is_none() {
            drawn.program = program().and_then(|path| {
                Command::new(path)
                    .stdin(Stdio::piped())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn()
                    .ok()
            });
        }
        let Some(child) = &mut drawn.program else {
            return;
        };
        let sent = child
            .stdin
            .as_mut()
            .is_some_and(|pipe| writeln!(pipe, "{line}").is_ok());
        if sent {
            return;
        }
        // It ended: start it again, once.
        if let Some(mut ended) = drawn.program.take() {
            let _ = ended.kill();
            let _ = ended.wait();
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn each_helper_keeps_its_number() {
        let mut helpers = Default::default();
        let mut named = |session: &str| super::name(session, &mut helpers);
        assert_eq!(named("app:synthetic"), "AIDaemon");
        let helper = |n: u8| format!("specialist:code:00000000-0000-4000-8000-00000000000{n}");
        assert_eq!(named(&helper(1)), "Helper 1");
        assert_eq!(named(&helper(2)), "Helper 2");
        assert_eq!(named(&helper(1)), "Helper 1");
    }
}

//! What else may touch the screen while this Mac is unlocked for one task
//! (`computer_use/locked_use.rs`). The owner's phone allowed some apps, and
//! only `computer_use` knows how to keep to them: every command started
//! meanwhile runs without the screen, other apps' windows and the calls that
//! open or script apps. A command started before keeps what it had, so its
//! task cannot have the Mac unlocked while one still runs.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use aidaemon_tools::{CommandSpec, ExecutionRequest};

/// Everything a command normally does stays allowed: files, network, the
/// keychain, building. `sandbox-exec` cannot be nested, so a command that
/// uses it fails meanwhile.
///
/// - `windowserver`: windows, screen capture, made-up input;
/// - `axserver`: reading and pressing another app's controls;
/// - `tccd`: AIDaemon's own Accessibility and Screen Recording grants, which
///   its commands inherit;
/// - Apple events, opening apps and files, and jobs of launchd, which would
///   run outside these rules.
const WITHOUT_THE_SCREEN: &str = r#"(version 1)
(allow default)
(deny mach-lookup
  (global-name "com.apple.axserver") (local-name "com.apple.axserver")
  (global-name-prefix "com.apple.windowserver")
  (global-name-prefix "com.apple.tccd")
  (global-name "com.apple.coreservices.appleevents")
  (global-name-prefix "com.apple.replayd")
  (global-name-prefix "com.apple.screencapture"))
(deny appleevent-send)
(deny lsopen)
(deny job-creation)
"#;

/// Tells the model why a command that needs the screen fails.
pub const NOTE: &str = "\n[SYSTEM] The Mac is unlocked for this task's approved apps only, so \
     commands run without the screen: they cannot capture it, open or control apps. Use \
     computer_use for that; its screenshot action sends the owner the picture.";

#[derive(Default)]
struct State {
    /// The task the Mac is unlocked for.
    task: Option<String>,
    /// Commands with the screen in reach that still run, by task.
    free: HashMap<String, usize>,
}

/// Shared by the terminal and `computer_use`.
#[derive(Clone, Default)]
pub struct UnlockedScreen(Arc<Mutex<State>>);

/// A command that runs with the screen in reach, until dropped.
#[must_use]
pub struct FreeCommand {
    screen: UnlockedScreen,
    task: String,
}

impl FreeCommand {
    /// It starts something that goes on after it: counted until its task
    /// ends ([`UnlockedScreen::forget`]).
    pub fn outlives_its_shell(self) {
        std::mem::forget(self);
    }
}

impl Drop for FreeCommand {
    fn drop(&mut self) {
        let mut state = self.screen.state();
        if let Some(count) = state.free.get_mut(&self.task) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                state.free.remove(&self.task);
            }
        }
    }
}

/// The Mac is unlocked for a task, until dropped.
#[must_use]
pub struct Unlocked(UnlockedScreen);

impl Drop for Unlocked {
    fn drop(&mut self) {
        self.0.state().task = None;
    }
}

impl UnlockedScreen {
    /// This Mac's screen, for the daemon's own tools.
    pub fn of_this_mac() -> Self {
        static SCREEN: OnceLock<UnlockedScreen> = OnceLock::new();
        SCREEN.get_or_init(Self::default).clone()
    }

    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether the Mac is unlocked for a task.
    pub fn is_unlocked(&self) -> bool {
        self.state().task.is_some()
    }

    /// `task` ended, and what it left running is not its own any more.
    pub fn forget(&self, task: &str) {
        self.state().free.remove(task);
    }

    /// Whether a command `task` started with the screen in reach still runs.
    pub fn has_free_command(&self, task: &str) -> bool {
        self.state().free.contains_key(task)
    }

    /// From now on commands run without the screen. `None` while a command
    /// of `task` still has it.
    pub fn unlock_for(&self, task: &str) -> Option<Unlocked> {
        let mut state = self.state();
        if state.free.contains_key(task) || state.task.is_some() {
            return None;
        }
        state.task = Some(task.to_string());
        drop(state);
        Some(Unlocked(self.clone()))
    }

    /// `request`, about to start for `task`: without the screen while the
    /// Mac is unlocked for any task, else as it is and counted until the
    /// returned guard goes.
    pub fn start(
        &self,
        task: &str,
        request: ExecutionRequest,
    ) -> (ExecutionRequest, Option<FreeCommand>) {
        let mut state = self.state();
        if state.task.is_some() {
            return (without_the_screen(request), None);
        }
        *state.free.entry(task.to_string()).or_default() += 1;
        drop(state);
        let free = FreeCommand {
            screen: self.clone(),
            task: task.to_string(),
        };
        (request, Some(free))
    }
}

fn without_the_screen(mut request: ExecutionRequest) -> ExecutionRequest {
    let (program, args) = match request.command {
        CommandSpec::Shell(line) => ("/bin/sh".to_string(), vec!["-c".to_string(), line]),
        CommandSpec::Argv { program, args } => (program, args),
    };
    let mut argv = vec!["-p".to_string(), WITHOUT_THE_SCREEN.to_string(), program];
    argv.extend(args);
    request.command = CommandSpec::Argv {
        program: "/usr/bin/sandbox-exec".into(),
        args: argv,
    };
    request
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commands_lose_the_screen_only_while_the_mac_is_unlocked_for_a_task() {
        let screen = UnlockedScreen::default();
        let shell = || ExecutionRequest::shell("true".to_string());
        let (request, free) = screen.start("task-1", shell());
        assert!(matches!(request.command, CommandSpec::Shell(_)));
        // What still runs with the screen keeps its task from an unlock.
        assert!(screen.has_free_command("task-1"));
        assert!(screen.unlock_for("task-1").is_none());
        drop(free);
        let unlocked = screen.unlock_for("task-1").unwrap();
        assert!(screen.is_unlocked());
        assert!(screen.unlock_for("task-2").is_none());
        for task in ["task-1", "task-2"] {
            let (request, free) = screen.start(task, shell());
            assert!(free.is_none());
            let CommandSpec::Argv { program, args } = request.command else {
                panic!("not confined");
            };
            assert_eq!(program, "/usr/bin/sandbox-exec");
            assert_eq!(args[2..], ["/bin/sh", "-c", "true"]);
        }
        drop(unlocked);
        assert!(!screen.is_unlocked());
        assert!(matches!(
            screen.start("task-1", shell()).0.command,
            CommandSpec::Shell(_)
        ));
        // What a command leaves running counts until its task ends.
        screen
            .start("task-1", shell())
            .1
            .unwrap()
            .outlives_its_shell();
        assert!(screen.has_free_command("task-1"));
        screen.forget("task-1");
        assert!(!screen.has_free_command("task-1"));
    }

    /// The rules on this Mac: work goes on, the desktop is out of reach.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_command_without_the_screen_works_but_opens_and_captures_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let picture = dir.path().join("screen.png");
        let run = |line: String| {
            let request = without_the_screen(ExecutionRequest::shell(line));
            let CommandSpec::Argv { program, args } = request.command else {
                unreachable!()
            };
            std::process::Command::new(program)
                .args(args)
                .output()
                .unwrap()
        };
        let work = run(format!(
            "echo hi > '{0}/f' && cat '{0}/f'",
            dir.path().display()
        ));
        assert_eq!(work.stdout, b"hi\n", "{work:?}");
        run(format!("screencapture -x '{}'", picture.display()));
        assert!(!picture.exists());
        assert!(
            !run(format!("open -g '{}'", dir.path().display()))
                .status
                .success()
        );
        let script = run("osascript -e 'tell application \"Finder\" to count windows'".into());
        assert!(!script.status.success(), "{script:?}");
    }
}

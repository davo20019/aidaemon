//! Using this Mac while it is locked (`macos/locked-use`): turned on and off
//! from the app's Settings.
//!
//! Turning it on needs an administrator, as it changes how the Mac unlocks.
//! macOS's own password window asks for it and runs `setup.sh`, whose text is
//! part of this program, with the programs that ship beside it. The window
//! names the code of the phone's key, which the phone shows too.

#[cfg(all(target_os = "macos", feature = "computer_use-macos"))]
pub(crate) use mac::LockedUseSetup;
#[cfg(not(all(target_os = "macos", feature = "computer_use-macos")))]
pub(crate) use other::LockedUseSetup;

/// How a setup run ended.
#[cfg(any(test, all(target_os = "macos", feature = "computer_use-macos")))]
#[derive(Debug, PartialEq, Eq)]
enum Ended {
    Done,
    /// The owner closed the password window.
    Cancelled,
    Failed(String),
}

/// Reads what `osascript` made of a run of `setup.sh`: the script's last line,
/// or osascript's own error, whose number for a closed window is -128.
#[cfg(any(test, all(target_os = "macos", feature = "computer_use-macos")))]
fn read_outcome(stdout: &str, stderr: &str) -> Ended {
    match stdout.trim().lines().last().map(str::trim) {
        Some("ok") => Ended::Done,
        Some(line) if line.starts_with("error: ") => {
            Ended::Failed(line.trim_start_matches("error: ").to_string())
        }
        _ if stderr.contains("(-128)") => Ended::Cancelled,
        _ => Ended::Failed("macOS did not run the change.".into()),
    }
}

#[cfg(all(target_os = "macos", feature = "computer_use-macos"))]
mod mac {
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Mutex, PoisonError};

    use aidaemon_client_gateway::unlock::{SocketGuard, UnlockGuard, key_bytes, key_code};
    use aidaemon_client_protocol::LockedUse;

    use super::{Ended, read_outcome};

    const SETUP: &str = include_str!("../../macos/locked-use/setup.sh");
    /// Whose signature the installed programs must carry. A build of your own
    /// names its own team.
    const TEAM: &str = match option_env!("AIDAEMON_APPLE_TEAM") {
        Some(team) => team,
        None => "G4B77BQQ58",
    };
    /// Runs its first argument as root; its second is what the window says.
    const AS_ADMINISTRATOR: &str = "on run argv\n\
        do shell script (item 1 of argv) with prompt (item 2 of argv) \
        with administrator privileges without altering line endings\n\
        end run";

    #[derive(Default)]
    struct State {
        /// The open password window: ending its task closes it.
        window: Option<tokio::task::AbortHandle>,
        /// Counts the windows, so an old one cannot speak for a new one.
        turn: u64,
        error: Option<String>,
    }

    /// Where an install keeps what it was made from (`setup.sh`).
    const INSTALLED_VERSION: &str = "/Library/Application Support/AIDaemonUnlock/version";

    /// Settings' side of locked use on this Mac.
    #[derive(Clone, Default)]
    pub(crate) struct LockedUseSetup(Arc<Mutex<State>>);

    /// The signed programs, inside this app. `None` for a build without them.
    fn programs() -> Option<PathBuf> {
        let exe = std::env::current_exe().ok()?.canonicalize().ok()?;
        let dir = exe.parent()?.parent()?.join("Resources/locked-use");
        dir.join("aidaemon-unlock-guard").exists().then_some(dir)
    }

    /// Whether the programs in `dir` are others than the installed ones, by
    /// what `build.sh` made them from. An install from before that was kept
    /// is an older one.
    fn outdated(dir: &Path, installed: &Path) -> bool {
        let read = |path: &Path| {
            std::fs::read_to_string(path)
                .ok()
                .map(|text| text.trim().to_string())
                .filter(|text| !text.is_empty())
        };
        read(&dir.join("version")).is_some_and(|ships| read(installed) != Some(ships))
    }

    /// `setup.sh` with `args`, as one line for the shell.
    fn command(args: &[&str]) -> String {
        ["/bin/bash", "-c", SETUP, "setup.sh"]
            .iter()
            .chain(args)
            .map(|word| format!("'{}'", word.replace('\'', r"'\''")))
            .collect::<Vec<_>>()
            .join(" ")
    }

    impl LockedUseSetup {
        fn state(&self) -> std::sync::MutexGuard<'_, State> {
            self.0.lock().unwrap_or_else(PoisonError::into_inner)
        }

        /// What Settings shows. `None` where it cannot be turned on or off.
        pub(crate) async fn shown(&self) -> Option<LockedUse> {
            let on = SocketGuard::installed().ready().await;
            let programs = programs();
            if !on && programs.is_none() {
                return None;
            }
            let outdated =
                on && programs.is_some_and(|dir| outdated(&dir, Path::new(INSTALLED_VERSION)));
            let state = self.state();
            Some(LockedUse {
                on,
                waiting: state.window.is_some(),
                error: state.error.clone(),
                outdated,
            })
        }

        pub(crate) fn turn_on(&self, public_key: &str) -> Result<String, String> {
            let key = key_bytes(public_key).ok_or("This is not a phone's key")?;
            let from = programs().ok_or("This AIDaemon was installed without this part.")?;
            let code = key_code(&key);
            let uid = home_owner().ok_or("Your user on this Mac could not be read.")?;
            let command = command(&[
                "on",
                &from.to_string_lossy(),
                &uid.to_string(),
                &key.iter().map(|b| format!("{b:02x}")).collect::<String>(),
                &code,
                TEAM,
            ]);
            let asks = format!(
                "AIDaemon wants to let your phone unlock this Mac for a task. Continue only if \
                 your phone shows this code: {code}"
            );
            self.ask(
                command,
                asks,
                "Your phone can now unlock this Mac for a task.",
            )?;
            Ok("Enter your password on your Mac.".into())
        }

        /// Puts this app's programs in place of the installed ones. The
        /// phone and its key stay.
        pub(crate) fn update(&self) -> Result<String, String> {
            let from = programs().ok_or("This AIDaemon was installed without this part.")?;
            self.ask(
                command(&["update", &from.to_string_lossy(), TEAM]),
                "AIDaemon wants to update the part that uses this Mac while it is locked.".into(),
                "Using this Mac while it is locked is up to date.",
            )?;
            Ok("Enter your password on your Mac.".into())
        }

        /// Takes it off, or closes the window of a change still open.
        pub(crate) fn turn_off(&self) -> Result<String, String> {
            let open = {
                let mut state = self.state();
                state.turn += 1;
                state.error = None;
                state.window.take()
            };
            if let Some(open) = open {
                open.abort();
                return Ok("Cancelled. Nothing was changed.".into());
            }
            self.ask(
                command(&["off"]),
                "AIDaemon wants to stop using this Mac while it is locked.".into(),
                "AIDaemon can no longer use this Mac while it is locked.",
            )?;
            Ok("Enter your password on your Mac.".into())
        }

        fn ask(&self, command: String, asks: String, done: &'static str) -> Result<(), String> {
            if crate::tools::computer_use::locked_use::mac_is_locked() {
                return Err("Unlock your Mac first: it asks for your password there.".into());
            }
            let mut state = self.state();
            if let Some(open) = state.window.take() {
                open.abort();
            }
            state.turn += 1;
            state.error = None;
            let (turn, this) = (state.turn, self.clone());
            let window = tokio::spawn(async move {
                let ended = tokio::process::Command::new("/usr/bin/osascript")
                    .args(["-e", AS_ADMINISTRATOR, &command, &asks])
                    .stdin(std::process::Stdio::null())
                    .kill_on_drop(true)
                    .output()
                    .await
                    .map_or_else(
                        |error| Ended::Failed(format!("The window could not open: {error}.")),
                        |out| {
                            read_outcome(
                                &String::from_utf8_lossy(&out.stdout),
                                &String::from_utf8_lossy(&out.stderr),
                            )
                        },
                    );
                this.finished(turn, ended, done);
            });
            state.window = Some(window.abort_handle());
            Ok(())
        }

        fn finished(&self, turn: u64, ended: Ended, done: &str) {
            tracing::info!(?ended, "A change to locked use ended");
            let (ok, message) = match ended {
                Ended::Done => (true, done.to_string()),
                Ended::Cancelled => (false, "Cancelled on your Mac. Nothing was changed.".into()),
                Ended::Failed(why) => (false, why),
            };
            {
                let mut state = self.state();
                if state.turn != turn {
                    return;
                }
                state.window = None;
                state.error = (!ok).then(|| message.clone());
            }
            if let Some(gateway) = crate::startup::client_gateway::running() {
                gateway.settings_updated(ok, message);
            }
        }
    }

    /// The user this daemon runs for: who owns the home folder.
    fn home_owner() -> Option<u32> {
        use std::os::unix::fs::MetadataExt;
        let home = dirs::home_dir()?;
        std::fs::metadata(Path::new(&home)).ok().map(|m| m.uid())
    }

    #[cfg(test)]
    mod tests {
        #[test]
        fn an_install_of_other_programs_is_outdated() {
            let dir = tempfile::tempdir().unwrap();
            let installed = dir.path().join("installed");
            let outdated = || super::outdated(dir.path(), &installed);
            // A build that does not say what it is offers nothing.
            assert!(!outdated());
            std::fs::write(dir.path().join("version"), "aa\n").unwrap();
            assert!(outdated());
            std::fs::write(&installed, "bb\n").unwrap();
            assert!(outdated());
            std::fs::write(&installed, "aa\n").unwrap();
            assert!(!outdated());
        }

        #[test]
        fn the_script_runs_as_it_is_written() {
            // Through the same shell and quoting as macOS's window, without
            // its rights: the script itself says it needs them.
            let command = super::command(&["off"]);
            let out = std::process::Command::new("/bin/sh")
                .args(["-c", &command])
                .output()
                .unwrap();
            assert_eq!(
                super::read_outcome(&String::from_utf8_lossy(&out.stdout), ""),
                super::Ended::Failed("This needs an administrator.".into())
            );
        }
    }
}

#[cfg(not(all(target_os = "macos", feature = "computer_use-macos")))]
mod other {
    use aidaemon_client_protocol::LockedUse;

    /// Only a Mac has this.
    #[derive(Clone, Default)]
    pub(crate) struct LockedUseSetup;

    const NO_MAC: &str = "This AIDaemon cannot use a locked computer.";

    impl LockedUseSetup {
        pub(crate) async fn shown(&self) -> Option<LockedUse> {
            None
        }
        pub(crate) fn turn_on(&self, _: &str) -> Result<String, String> {
            Err(NO_MAC.into())
        }
        pub(crate) fn update(&self) -> Result<String, String> {
            Err(NO_MAC.into())
        }
        pub(crate) fn turn_off(&self) -> Result<String, String> {
            Err(NO_MAC.into())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_how_the_password_window_ended() {
        assert_eq!(read_outcome("ok\n", ""), Ended::Done);
        assert_eq!(
            read_outcome("error: The unlock guard could not start.\n", ""),
            Ended::Failed("The unlock guard could not start.".into())
        );
        let closed = "77:180: execution error: User canceled. (-128)\n";
        assert_eq!(read_outcome("", closed), Ended::Cancelled);
        assert!(matches!(read_outcome("", "no"), Ended::Failed(_)));
    }
}

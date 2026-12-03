//! The shell an agent runs in, and its events. The shell is a terminal of
//! the daemon's shell registry (`aidaemon-shells`), so the owner's apps list
//! it among their terminals and may attach to it too; the bridge only turns
//! its output into events and passes typing, sizes and its end along.

use super::*;

use aidaemon_shells::{Launch, ShellId, ShellOutput, ShellRegistry, TerminalSpec};

pub(crate) struct ShellProcess {
    shells: ShellRegistry,
    id: ShellId,
    /// Forwards the terminal's output as [`ShellEvent::Output`].
    forward: tokio::task::JoinHandle<()>,
}

#[derive(Debug)]
pub(crate) enum ShellEvent {
    Output {
        session_id: String,
        data: String,
    },
    ReviewProgress {
        session_id: String,
        request_id: String,
        stage: String,
        message: String,
    },
    ReviewResult {
        session_id: String,
        request_id: String,
        payload: Value,
    },
    ReviewError {
        session_id: String,
        request_id: String,
        code: String,
        message: String,
    },
    ReviewStream {
        session_id: String,
        request_id: String,
        stream: String,
        data: String,
    },
}

impl ShellProcess {
    /// A new terminal running `shell` in `cwd`, named for `agent` when it
    /// will run one; its output comes to `events_tx` as `session_id`'s.
    pub(crate) async fn spawn(
        shells: &ShellRegistry,
        shell: &str,
        cwd: &Path,
        session_id: &str,
        agent: Option<&str>,
        events_tx: tokio::sync::mpsc::UnboundedSender<ShellEvent>,
    ) -> anyhow::Result<Self> {
        let spec = TerminalSpec {
            folder: cwd.to_path_buf(),
            shell: Some(shell.to_string()),
            // The bridge types the agent's command itself, once the
            // browser is ready for it.
            launch: agent.map(|agent| Launch {
                program: agent.to_string(),
                line: String::new(),
                env: Vec::new(),
            }),
            cols: PTY_DEFAULT_COLS,
            rows: PTY_DEFAULT_ROWS,
        };
        // Opening may wait on the terminal host: off the async workers.
        let opener = shells.clone();
        let info = tokio::task::spawn_blocking(move || opener.open_bridge_terminal(spec))
            .await?
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut attached = shells
            .attach(&info.id)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let session_id = session_id.to_string();
        let registry = shells.clone();
        let shell_id = info.id.clone();
        let forward = tokio::spawn(async move {
            let output = |data: String| ShellEvent::Output {
                session_id: session_id.clone(),
                data,
            };
            if !attached.backlog.is_empty()
                && events_tx
                    .send(output(std::mem::take(&mut attached.backlog)))
                    .is_err()
            {
                return;
            }
            loop {
                match attached.output.recv().await {
                    Ok(ShellOutput::Data(text)) => {
                        if events_tx.send(output(text.to_string())).is_err() {
                            return;
                        }
                    }
                    Ok(ShellOutput::Resync | ShellOutput::Resized { .. })
                    | Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {
                        let Ok(fresh) = registry.attach(&shell_id) else {
                            return;
                        };
                        attached = fresh;
                        // RIS resets the browser terminal before the complete
                        // fresh backlog; never append across missing bytes.
                        let data = format!("\x1bc{}", std::mem::take(&mut attached.backlog));
                        if events_tx.send(output(data)).is_err() {
                            return;
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => return,
                }
            }
        });
        Ok(Self {
            shells: shells.clone(),
            id: info.id,
            forward,
        })
    }

    pub(crate) async fn write_stdin(&mut self, data: &str) -> anyhow::Result<()> {
        let shells = self.shells.clone();
        let id = self.id.clone();
        let data = data.to_owned();
        tokio::task::spawn_blocking(move || shells.write(&id, &data))
            .await
            .map_err(|e| anyhow::anyhow!("Shell write task failed: {e}"))?
            .map_err(|e| anyhow::anyhow!("{e}"))
    }

    pub(crate) fn resize(&mut self, cols: u16, rows: u16) -> anyhow::Result<()> {
        if cols == 0 || rows == 0 {
            return Ok(());
        }
        self.shells
            .resize(&self.id, cols, rows)
            .map_err(|e| anyhow::anyhow!("{e}"))
    }

    pub(crate) async fn stop(&mut self) {
        let _ = self.shells.close(&self.id);
        self.forward.abort();
    }

    /// Its exit code once it ended; one closed elsewhere (an app ended it)
    /// reads as ended with -1.
    pub(crate) fn try_wait_code(&mut self) -> anyhow::Result<Option<i32>> {
        Ok(match self.shells.get(&self.id) {
            Some(info) => info
                .exit_code
                .map(|code| i32::try_from(code).unwrap_or(i32::MAX)),
            None => Some(-1),
        })
    }
}

/// A bridge that goes away takes its shells with it: the shared registry
/// would otherwise keep them running, listed and typeable.
impl Drop for ShellProcess {
    fn drop(&mut self) {
        let _ = self.shells.close(&self.id);
        self.forward.abort();
    }
}

pub(crate) fn build_child_env() -> Vec<(String, String)> {
    let keys = [
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "COLORTERM",
        "XDG_RUNTIME_DIR",
        "SSH_AUTH_SOCK",
        "GPG_AGENT_INFO",
        "EDITOR",
        "VISUAL",
    ];
    let mut out = Vec::new();
    for key in keys {
        if let Ok(v) = std::env::var(key)
            && !v.is_empty()
        {
            out.push((key.to_string(), v));
        }
    }
    // PTY sessions should always advertise terminal capabilities even when
    // aidaemon is started from a non-interactive context.
    out.push(("TERM".to_string(), "xterm-256color".to_string()));
    if !out.iter().any(|(k, _)| k == "COLORTERM") {
        out.push(("COLORTERM".to_string(), "truecolor".to_string()));
    }
    // Ensure Node.js-based tools (chalk, kleur, etc.) emit colors even when
    // their own TTY detection is overly cautious.
    out.push(("FORCE_COLOR".to_string(), "1".to_string()));
    out
}

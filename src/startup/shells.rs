//! Conversation shells in the daemon: one registry for the process. The
//! Client Gateway serves them to the owner's apps; the agent reads and
//! types into its conversation's shell.

use std::path::PathBuf;
use std::sync::OnceLock;

use aidaemon_shells::ShellRegistry;

use crate::config::AppConfig;
use crate::traits::StateStore;

static REGISTRY: OnceLock<ShellRegistry> = OnceLock::new();

/// The process's shell registry, made on first use. On Unix a terminal
/// host holds the shells (`aidaemon term-host`, started on the first one),
/// so a restart of the daemon leaves them running and the new daemon picks
/// them up; `AIDAEMON_SHELL_HOST=off` keeps them in this process (they end
/// with it), as on Windows.
pub(crate) fn registry(config: &AppConfig) -> ShellRegistry {
    REGISTRY
        .get_or_init(|| make_registry(config.shells.registry_config()))
        .clone()
}

fn make_registry(config: aidaemon_shells::ShellsConfig) -> ShellRegistry {
    #[cfg(all(unix, not(test)))]
    if config.enabled
        && std::env::var("AIDAEMON_SHELL_HOST").as_deref() != Ok("off")
        && let (Some(dir), Ok(program)) = (run_dir(), std::env::current_exe())
    {
        use aidaemon_shells::host;
        let socket = host::socket_in(&dir);
        let start = host::HostStart {
            program,
            args: vec![
                "term-host".into(),
                "--socket".into(),
                socket.display().to_string(),
                "--max-shells".into(),
                config.max_shells.to_string(),
                "--scrollback".into(),
                config.scrollback_lines.to_string(),
            ],
            log: Some(dir.join("term-host.log")),
        };
        return ShellRegistry::hosted(config, socket, Some(start));
    }
    ShellRegistry::new(config)
}

/// Where the terminal host's socket and log go: `~/.aidaemon/run`.
#[cfg(all(unix, not(test)))]
fn run_dir() -> Option<PathBuf> {
    dirs::home_dir().map(|home| home.join(".aidaemon").join("run"))
}

/// `aidaemon term-host --socket <path> [--max-shells N] [--scrollback N]`:
/// run the terminal host, which the daemon starts itself. It logs to
/// stderr (the daemon points that at its log file).
#[cfg(unix)]
pub fn run_host(args: &[String]) -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter("info")
        .init();
    let value = |flag: &str| {
        args.iter()
            .position(|a| a == flag)
            .and_then(|at| args.get(at + 1))
            .cloned()
    };
    let socket = value("--socket")
        .map(PathBuf::from)
        .ok_or_else(|| anyhow::anyhow!("term-host needs --socket <path>"))?;
    let defaults = aidaemon_shells::ShellsConfig::default();
    let config = aidaemon_shells::ShellsConfig {
        enabled: true,
        max_shells: value("--max-shells")
            .and_then(|v| v.parse().ok())
            .unwrap_or(defaults.max_shells),
        scrollback_lines: value("--scrollback")
            .and_then(|v| v.parse().ok())
            .unwrap_or(defaults.scrollback_lines),
        ..defaults
    };
    aidaemon_shells::host::serve(&socket, config)?;
    Ok(())
}

/// The folder a conversation's shell starts in: its project's, when it has
/// one with a folder that exists; `None` otherwise (the owner's home).
pub(crate) async fn session_folder(
    state: &dyn StateStore,
    session_id: &str,
) -> anyhow::Result<Option<PathBuf>> {
    let Some(project_id) = state
        .session_work_projects()
        .await?
        .into_iter()
        .find_map(|(session, project)| (session == session_id).then_some(project))
    else {
        return Ok(None);
    };
    Ok(state
        .list_work_projects()
        .await?
        .into_iter()
        .find(|project| project.id == project_id)
        .and_then(|project| project.path)
        .map(PathBuf::from)
        .filter(|folder| folder.is_dir()))
}

/// Folders a new terminal may start in: the owner's projects' folders that
/// exist, as their project list orders them.
pub(crate) async fn terminal_folders(state: &dyn StateStore) -> Vec<PathBuf> {
    match state.list_work_projects().await {
        Ok(projects) => projects
            .into_iter()
            .filter_map(|project| project.path)
            .map(PathBuf::from)
            .filter(|folder| folder.is_dir())
            .collect(),
        Err(error) => {
            tracing::warn!(%error, "Listing projects for a terminal failed");
            Vec::new()
        }
    }
}

/// What a new terminal can start: the coding agents installed and ready on
/// this computer, each as the command line that launches it, typed into
/// the terminal's shell. A launcher's `env NAME=value` words become the
/// shell's variables instead, so a key never shows on screen or in the
/// shell's history. The agent signs in as it does in the owner's own
/// terminal: the daemon passes it no key of its own. An agent whose
/// command cannot be typed safely is left out.
pub(crate) async fn terminal_programs() -> Vec<aidaemon_client_gateway::TerminalProgram> {
    use aidaemon_runtime::tools::agent_mode::{self, Readiness};
    agent_mode::ensure_checked().await;
    agent_mode::agents()
        .into_iter()
        .filter(|info| info.local)
        .filter(|info| {
            let readiness = agent_mode::readiness_of(&info.name);
            if info.agent.readiness_probe().is_some() {
                matches!(readiness, Readiness::Ready)
            } else {
                readiness.is_usable()
            }
        })
        .filter_map(|info| {
            let (env, words) = launch_words(&info.command, &info.prefix)?;
            Some(aidaemon_client_gateway::TerminalProgram {
                option: aidaemon_client_protocol::AgentOption {
                    name: info.agent.name().to_string(),
                    mark: info.agent.mark().map(str::to_string),
                    id: info.name,
                    out_of_usage: None,
                },
                line: command_line(&words)?,
                env,
            })
        })
        .collect()
}

/// Variables to set, and words to type.
type LaunchWords<'a> = (Vec<(String, String)>, Vec<&'a str>);

/// An agent's launch as variables to set and words to type. `env` with
/// only `NAME=value` words before the program is split; any other `env`
/// use (its flags) is not offered. Machine format: a command line's words.
fn launch_words<'a>(command: &'a str, prefix: &'a [String]) -> Option<LaunchWords<'a>> {
    let is_env = std::path::Path::new(command)
        .file_name()
        .and_then(|name| name.to_str())
        == Some("env");
    if !is_env {
        return Some((Vec::new(), vec![command]));
    }
    let (program, assignments) = prefix.split_last()?;
    let mut env = Vec::new();
    for word in assignments {
        let (name, value) = word.split_once('=')?;
        let valid = !name.is_empty()
            && !name.starts_with(|c: char| c.is_ascii_digit())
            && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
        if !valid {
            return None;
        }
        env.push((name.to_string(), value.to_string()));
    }
    Some((env, vec![program.as_str()]))
}

/// `words` as one command line a shell reads back as the same words;
/// `None` when one cannot be typed safely.
fn command_line(words: &[&str]) -> Option<String> {
    Some(
        words
            .iter()
            .map(|word| quote(word))
            .collect::<Option<Vec<_>>>()?
            .join(" "),
    )
}

/// One word for a shell: as it is when plain, else single-quoted (POSIX).
/// Windows' shells have no quoting that stops expansion, so a word there
/// with a quote, `%`, `!` or a line break is refused, and one with spaces
/// is double-quoted.
fn quote(word: &str) -> Option<String> {
    // Machine format: characters a POSIX shell reads literally in a word
    // (`=` only after the first, where zsh would expand it).
    let plain = !word.is_empty()
        && !word.starts_with('=')
        && word
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "-_./=:@+,".contains(c));
    if plain {
        return Some(word.to_string());
    }
    if cfg!(windows) {
        let unsafe_char = |c: char| matches!(c, '"' | '%' | '!' | '\n' | '\r');
        return (!word.is_empty() && !word.chars().any(unsafe_char)).then(|| format!("\"{word}\""));
    }
    Some(format!("'{}'", word.replace('\'', r"'\''")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_command_line_reads_back_as_its_words() {
        assert_eq!(command_line(&["claude"]).as_deref(), Some("claude"));
        if cfg!(not(windows)) {
            assert_eq!(
                command_line(&["a b", "it's", "=x", "100%"]).as_deref(),
                Some(r"'a b' 'it'\''s' '=x' '100%'")
            );
        }
    }

    #[test]
    fn a_launcher_s_variables_are_set_not_typed() {
        let prefix = vec!["SYNTHETIC_KEY=sk-test-0".to_string(), "codex".to_string()];
        let (env, words) = launch_words("/usr/bin/env", &prefix).unwrap();
        assert_eq!(
            env,
            vec![("SYNTHETIC_KEY".to_string(), "sk-test-0".to_string())]
        );
        assert_eq!(words, vec!["codex"]);
        // A flag of env's: not offered.
        let flagged = vec!["-i".to_string(), "codex".to_string()];
        assert!(launch_words("env", &flagged).is_none());
        assert_eq!(launch_words("claude", &[]).unwrap().1, vec!["claude"]);
    }
}

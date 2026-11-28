//! Conversation shells in the daemon: one registry for the process. The
//! Client Gateway serves them to the owner's apps; the agent reads and
//! types into its conversation's shell.

use std::path::PathBuf;
use std::sync::OnceLock;

use aidaemon_shells::ShellRegistry;

use crate::config::AppConfig;
use crate::traits::StateStore;

static REGISTRY: OnceLock<ShellRegistry> = OnceLock::new();

/// The process's shell registry, made on first use.
pub(crate) fn registry(config: &AppConfig) -> ShellRegistry {
    REGISTRY
        .get_or_init(|| ShellRegistry::new(config.shells.registry_config()))
        .clone()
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
/// this computer, each as the command line that launches it (its launcher
/// first, when it has one), typed into the terminal's shell. The agent
/// signs in as it does in the owner's own terminal: the daemon passes it no
/// key.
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
        .map(|info| {
            let words: Vec<&str> = std::iter::once(info.command.as_str())
                .chain(info.prefix.iter().map(String::as_str))
                .collect();
            aidaemon_client_gateway::TerminalProgram {
                option: aidaemon_client_protocol::AgentOption {
                    name: info.agent.name().to_string(),
                    mark: info.agent.mark().map(str::to_string),
                    id: info.name,
                },
                line: command_line(&words),
            }
        })
        .collect()
}

/// `words` as one command line a shell reads back as the same words.
fn command_line(words: &[&str]) -> String {
    words
        .iter()
        .map(|word| quote(word))
        .collect::<Vec<_>>()
        .join(" ")
}

/// One word for a shell: as it is when plain, else single-quoted (POSIX).
/// Windows' shells take it as it is, quoted with double quotes if spaced.
fn quote(word: &str) -> String {
    // Machine format: characters a POSIX shell reads literally in a word.
    let plain = !word.is_empty()
        && word
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "-_./=:@%+,".contains(c));
    if plain {
        word.to_string()
    } else if cfg!(windows) {
        format!("\"{word}\"")
    } else {
        format!("'{}'", word.replace('\'', r"'\''"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_command_line_reads_back_as_its_words() {
        assert_eq!(command_line(&["claude"]), "claude");
        if cfg!(not(windows)) {
            assert_eq!(
                command_line(&["env", "NAME=a b", "it's"]),
                r"env 'NAME=a b' 'it'\''s'"
            );
        }
    }
}

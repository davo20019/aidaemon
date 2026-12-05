//! AIDaemon's permission level and each coding agent's: the owner's choices,
//! kept in `config.toml` as `[authority] owner_default` and
//! `[cli_agents.permissions]`. The model the owner chose for a coding agent
//! (`[cli_agents.models]`) and the thinking level (`[cli_agents.efforts]`)
//! are kept and refreshed the same way.
//!
//! The file is their only store. A [`Permissions`] handle is their live
//! value: read from the file at start and refreshed from it whenever the
//! daemon writes one ([`save_level`], [`save_agent`], or any Settings change
//! through [`Permissions::reload`]), so a change takes effect at once and
//! nothing else keeps a copy.
//!
//! The level is the most anything AIDaemon runs may do:
//! - its own turns, and every sub-agent and specialist they start, through
//!   [`crate::authority`] (a child never gets more than its parent);
//! - the terminal: [`OwnerLevel::FullAccess`] runs every command unasked
//!   ([`Permissions::trust_all`]);
//! - each coding agent, capped at [`agent_cap`]: an agent can follow the
//!   level ("same as AIDaemon") or be stricter, never looser.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock, RwLock};

use aidaemon_coding_agents::{CodingAgent, PermissionMode, SignIn, SignInMethod};
use aidaemon_secrets::SecretStore;
use aidaemon_tools::config_file::ConfigFile;

pub use crate::authority::OwnerLevel;

/// What the owner chose for one coding agent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgentChoice {
    /// The most AIDaemon's level lets it do.
    Same,
    /// This mode, or the most the level allows when it allows less.
    Mode(PermissionMode),
}

impl AgentChoice {
    /// Its name in `config.toml`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Same => "same",
            Self::Mode(mode) => mode.as_str(),
        }
    }

    /// The choice a config value names.
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim() {
            "same" => Some(Self::Same),
            other => PermissionMode::parse(other).map(Self::Mode),
        }
    }
}

/// The most a coding agent may do under `level`: Read only lets it act
/// only through AIDaemon's own checks of every step, Standard lets it work
/// in its sandbox, Full access lets it do anything.
pub fn agent_cap(level: OwnerLevel) -> PermissionMode {
    match level {
        OwnerLevel::ReadOnly => PermissionMode::EveryCommand,
        OwnerLevel::Full => PermissionMode::Checked,
        OwnerLevel::FullAccess | OwnerLevel::Unrestricted => PermissionMode::FullAccess,
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
struct State {
    level: OwnerLevel,
    agents: HashMap<String, AgentChoice>,
    /// The model chosen per agent, by name (absent: its own default).
    models: HashMap<String, String>,
    /// The thinking level chosen per agent, by name (absent: its model's
    /// own default).
    efforts: HashMap<String, String>,
    /// How each agent signs in, by name (absent: its own sign-in).
    sign_ins: HashMap<String, SignInMethod>,
}

/// The live permission choices. Clones share one value.
#[derive(Clone, Default)]
pub struct Permissions(Arc<RwLock<State>>, Arc<OnceLock<Arc<dyn SecretStore>>>);

impl std::fmt::Debug for Permissions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let state = self.read();
        f.debug_struct("Permissions")
            .field("level", &state.level)
            .field("agents", &state.agents)
            .field("models", &state.models)
            .field("efforts", &state.efforts)
            .field("sign_ins", &state.sign_ins)
            .finish()
    }
}

/// Two handles are equal when they share one value.
impl PartialEq for Permissions {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for Permissions {}

impl Permissions {
    /// A value of its own at `level`, with no agent choices.
    pub fn new(level: OwnerLevel) -> Self {
        let permissions = Self::default();
        permissions.set_level(level);
        permissions
    }

    /// The choices a parsed `config.toml` holds.
    pub fn from_config(config: &toml::Table) -> Self {
        let permissions = Self::default();
        permissions.reload(config);
        permissions
    }

    fn read(&self) -> std::sync::RwLockReadGuard<'_, State> {
        self.0
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn write(&self) -> std::sync::RwLockWriteGuard<'_, State> {
        self.0
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Take the choices `config` (the file as written) holds.
    pub fn reload(&self, config: &toml::Table) {
        let level = config_level(config);
        let mut agents = HashMap::new();
        if let Some(table) = config
            .get("cli_agents")
            .and_then(|table| table.get("permissions"))
            .and_then(toml::Value::as_table)
        {
            for (name, value) in table {
                match value.as_str().and_then(AgentChoice::parse) {
                    Some(choice) => {
                        agents.insert(name.clone(), choice);
                    }
                    None => tracing::warn!(
                        agent = %name,
                        "[cli_agents.permissions] has a value this daemon does not know; \
                         the agent keeps its default"
                    ),
                }
            }
        }
        let models = agent_strings(config, "models");
        let efforts = agent_strings(config, "efforts");
        let sign_ins = config
            .get("cli_agents")
            .and_then(|table| table.get("sign_in"))
            .and_then(toml::Value::as_table)
            .into_iter()
            .flatten()
            .filter_map(|(name, value)| {
                let method = value.as_str().and_then(SignInMethod::parse);
                if method.is_none() {
                    tracing::warn!(
                        agent = %name,
                        "[cli_agents.sign_in] has a value this daemon does not know; \
                         the agent keeps its own sign-in"
                    );
                }
                Some((name.clone(), method?))
            })
            .collect();
        *self.write() = State {
            level,
            agents,
            models,
            efforts,
            sign_ins,
        };
    }

    /// Where the keys an agent signs in with are kept (set once, at start;
    /// until then a key the owner chose can't be read, so such an agent
    /// can't run).
    pub fn set_secrets(&self, secrets: Arc<dyn SecretStore>) {
        let _ = self.1.set(secrets);
    }

    /// How the agent named `name` signs in: the owner's explicit choice in
    /// `[cli_agents.sign_in]`, or `agent.default_sign_in()` when unset.
    pub fn sign_in_method_for(&self, name: &str, agent: &dyn CodingAgent) -> SignInMethod {
        self.read()
            .sign_ins
            .get(name)
            .copied()
            .unwrap_or_else(|| agent.default_sign_in())
    }

    /// Whether a key is saved for the agent named `name` to sign in with.
    pub fn has_sign_in_key(&self, name: &str) -> bool {
        self.1.get().is_some_and(|secrets| {
            secrets.contains(&aidaemon_secrets::names::cli_agent_sign_in_key(name))
        })
    }

    /// The sign-in `agent` (named `name`) runs with, honoring `agent.default_sign_in()`.
    pub fn sign_in_of_for(&self, name: &str, agent: &dyn CodingAgent) -> Result<SignIn, String> {
        let method = self.sign_in_method_for(name, agent);
        let defaulted_to_key = agent.default_sign_in() == SignInMethod::GeminiApiKey
            && !self.read().sign_ins.contains_key(name);
        match method {
            SignInMethod::Own => Ok(SignIn::Own),
            SignInMethod::GeminiApiKey => self
                .1
                .get()
                .and_then(|secrets| {
                    secrets
                        .get(&aidaemon_secrets::names::cli_agent_sign_in_key(name))
                        .ok()
                })
                .map(|key| SignIn::GeminiApiKey(key.expose().to_string()))
                .ok_or_else(|| {
                    if defaulted_to_key {
                        "it defaults to signing in with a Gemini API key, and none is saved. \
                         Add one in Settings (Coding agents), or explicitly switch it to its own \
                         sign-in (approved enterprise accounts only)."
                            .to_string()
                    } else {
                        "it is set to sign in with a Gemini API key, and none is saved. Add one \
                         in Settings (Coding agents), or switch it back to its own sign-in."
                            .to_string()
                    }
                }),
        }
    }

    /// The model the owner chose for the agent named `name` (`None`: the
    /// agent's own default).
    pub fn model_of(&self, name: &str) -> Option<String> {
        self.read().models.get(name).cloned()
    }

    /// The thinking level the owner chose for the agent named `name`
    /// (`None`: its model's own default). Whether the model it runs takes
    /// that level is the caller's to check.
    pub fn effort_of(&self, name: &str) -> Option<String> {
        self.read().efforts.get(name).cloned()
    }

    /// AIDaemon's level.
    pub fn level(&self) -> OwnerLevel {
        self.read().level
    }

    /// Set the level in this value only (the file is [`save_level`]'s).
    pub fn set_level(&self, level: OwnerLevel) {
        self.write().level = level;
    }

    /// Every terminal command runs unasked.
    pub fn trust_all(&self) -> bool {
        self.level() >= OwnerLevel::FullAccess
    }

    /// The owner's choice for the agent named `name` (`None`: its kind's
    /// default).
    pub fn choice(&self, name: &str) -> Option<AgentChoice> {
        self.read().agents.get(name).copied()
    }

    /// The mode the agent named `name` runs in now; `None`: it may not run
    /// delegated work (none of its modes fit under the level).
    pub fn agent_mode(&self, name: &str, agent: &dyn CodingAgent) -> Option<PermissionMode> {
        let state = self.read();
        let cap = agent_cap(state.level);
        match state.agents.get(name) {
            Some(AgentChoice::Same) => aidaemon_coding_agents::mode_within(agent, None, true, cap),
            Some(AgentChoice::Mode(mode)) => {
                aidaemon_coding_agents::mode_within(agent, Some(*mode), false, cap)
            }
            None => aidaemon_coding_agents::mode_within(agent, None, false, cap),
        }
    }

    /// Whether the owner may pick `mode` for `agent` now: one it offers,
    /// within the level. `Err`: why not, in plain words.
    pub fn may_pick(&self, agent: &dyn CodingAgent, mode: PermissionMode) -> Result<(), String> {
        if !agent.modes().contains(&mode) {
            let why = agent.note();
            return Err(if why.is_empty() {
                format!("{} can't run in that mode.", agent.name())
            } else {
                format!("{} can't run in that mode: {why}", agent.name())
            });
        }
        let level = self.level();
        if mode > agent_cap(level) {
            return Err(format!(
                "AIDaemon itself is on {}, and no coding agent may do more than AIDaemon. \
                 Raise AIDaemon's permission level first.",
                level.title()
            ));
        }
        Ok(())
    }
}

/// The level a parsed `config.toml` sets (`full` when it sets none or one
/// this daemon cannot read: the default, never wider).
fn config_level(config: &toml::Table) -> OwnerLevel {
    let Some(value) = config
        .get("authority")
        .and_then(|table| table.get("owner_default"))
    else {
        return OwnerLevel::default();
    };
    value.clone().try_into().unwrap_or_else(|error| {
        tracing::warn!(%error, "[authority] owner_default is not a level; using Standard");
        OwnerLevel::default()
    })
}

/// Change `config.toml` with `edit` (checked, backed up and written), then
/// take what the file now holds.
async fn edit_config(
    config: &ConfigFile,
    permissions: &Permissions,
    edit: impl FnOnce(&mut toml_edit::DocumentMut) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    let text = config.read().await?;
    let mut doc: toml_edit::DocumentMut = text.parse()?;
    edit(&mut doc)?;
    config.save(&doc.to_string()).await?;
    permissions.reload(&config.load_table().await?);
    Ok(())
}

/// `table` in `doc` at `path`, made (as a plain table) when missing.
fn table_at<'d>(
    doc: &'d mut toml_edit::DocumentMut,
    path: &[&str],
) -> anyhow::Result<&'d mut toml_edit::Table> {
    let mut table = doc.as_table_mut();
    for key in path {
        let item = table
            .entry(key)
            .or_insert_with(|| toml_edit::Item::Table(toml_edit::Table::new()));
        table = item
            .as_table_mut()
            .ok_or_else(|| anyhow::anyhow!("`{key}` in config.toml is not a table"))?;
    }
    Ok(table)
}

/// Save AIDaemon's level to `config.toml` and take it.
pub async fn save_level(
    config: &ConfigFile,
    permissions: &Permissions,
    level: OwnerLevel,
) -> anyhow::Result<()> {
    edit_config(config, permissions, |doc| {
        table_at(doc, &["authority"])?.insert("owner_default", toml_edit::value(level.as_str()));
        Ok(())
    })
    .await
}

/// Save the owner's choice for the agent named `name` (`None`: back to its
/// kind's default) and take it.
pub async fn save_agent(
    config: &ConfigFile,
    permissions: &Permissions,
    name: &str,
    choice: Option<AgentChoice>,
) -> anyhow::Result<()> {
    edit_config(config, permissions, |doc| {
        let table = table_at(doc, &["cli_agents", "permissions"])?;
        match choice {
            Some(choice) => {
                table.insert(name, toml_edit::value(choice.as_str()));
            }
            None => {
                table.remove(name);
            }
        }
        Ok(())
    })
    .await
}

/// Save how `agent` (named `name`) signs in and take it. When `method`
/// matches `agent.default_sign_in()`, the override key is removed from
/// `[cli_agents.sign_in]`; otherwise it is written explicitly (so opting an
/// agent like `agy` into `own` persists across restarts).
pub async fn save_agent_sign_in(
    config: &ConfigFile,
    permissions: &Permissions,
    name: &str,
    agent: &dyn CodingAgent,
    method: SignInMethod,
) -> anyhow::Result<()> {
    let default = agent.default_sign_in();
    edit_config(config, permissions, |doc| {
        let table = table_at(doc, &["cli_agents", "sign_in"])?;
        if method == default {
            table.remove(name);
        } else {
            table.insert(name, toml_edit::value(method.as_str()));
        }
        Ok(())
    })
    .await
}

/// Save the model chosen for the agent named `name` (`None`: back to its
/// own default) and take it.
pub async fn save_agent_model(
    config: &ConfigFile,
    permissions: &Permissions,
    name: &str,
    model: Option<&str>,
) -> anyhow::Result<()> {
    edit_config(config, permissions, |doc| {
        let table = table_at(doc, &["cli_agents", "models"])?;
        match model {
            Some(model) => {
                table.insert(name, toml_edit::value(model));
            }
            None => {
                table.remove(name);
            }
        }
        Ok(())
    })
    .await
}

/// Save the thinking level chosen for the agent named `name` (`None`: back
/// to its model's own default) and take it.
pub async fn save_agent_effort(
    config: &ConfigFile,
    permissions: &Permissions,
    name: &str,
    effort: Option<&str>,
) -> anyhow::Result<()> {
    edit_config(config, permissions, |doc| {
        let table = table_at(doc, &["cli_agents", "efforts"])?;
        match effort {
            Some(effort) => {
                table.insert(name, toml_edit::value(effort));
            }
            None => {
                table.remove(name);
            }
        }
        Ok(())
    })
    .await
}

/// The non-empty string per agent name in `[cli_agents.<table>]`.
fn agent_strings(config: &toml::Table, table: &str) -> HashMap<String, String> {
    config
        .get("cli_agents")
        .and_then(|agents| agents.get(table))
        .and_then(toml::Value::as_table)
        .into_iter()
        .flatten()
        .filter_map(|(name, value)| {
            let text = value.as_str()?.trim();
            (!text.is_empty()).then(|| (name.clone(), text.to_string()))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use aidaemon_coding_agents::{claude::ClaudeCode, plain::PlainAgent};

    fn config(text: &str) -> toml::Table {
        text.parse().unwrap()
    }

    #[test]
    fn the_level_and_agent_choices_come_from_the_file() {
        let permissions = Permissions::from_config(&config(
            "[authority]\nowner_default = \"full_access\"\n\
             [cli_agents.permissions]\nclaude = \"same\"\ncodex = \"every_command\"\n\
             other = \"sideways\"\n",
        ));
        assert_eq!(permissions.level(), OwnerLevel::FullAccess);
        assert!(permissions.trust_all());
        assert_eq!(permissions.choice("claude"), Some(AgentChoice::Same));
        assert_eq!(
            permissions.choice("codex"),
            Some(AgentChoice::Mode(PermissionMode::EveryCommand))
        );
        // An unknown value is no choice.
        assert_eq!(permissions.choice("other"), None);

        // Standard is the default, under either name.
        assert_eq!(
            Permissions::from_config(&config("")).level(),
            OwnerLevel::Full
        );
        let standard = config("[authority]\nowner_default = \"standard\"\n");
        assert_eq!(
            Permissions::from_config(&standard).level(),
            OwnerLevel::Full
        );
        let unknown = config("[authority]\nowner_default = \"everything\"\n");
        assert_eq!(Permissions::from_config(&unknown).level(), OwnerLevel::Full);
        assert!(!Permissions::from_config(&unknown).trust_all());
    }

    /// No coding agent runs above AIDaemon's level, whatever was picked;
    /// "same" follows the level.
    #[test]
    fn an_agent_never_runs_above_aidaemons_level() {
        let permissions = Permissions::from_config(&config(
            "[cli_agents.permissions]\nclaude = \"full_access\"\nsame = \"same\"\n",
        ));
        let claude = &ClaudeCode;
        // Standard: full access is capped to checked.
        assert_eq!(
            permissions.agent_mode("claude", claude),
            Some(PermissionMode::Checked)
        );
        assert_eq!(
            permissions.agent_mode("same", claude),
            Some(PermissionMode::Checked)
        );
        assert!(
            permissions
                .may_pick(claude, PermissionMode::FullAccess)
                .unwrap_err()
                .contains("Standard")
        );
        assert!(
            permissions
                .may_pick(claude, PermissionMode::Checked)
                .is_ok()
        );

        permissions.set_level(OwnerLevel::FullAccess);
        assert_eq!(
            permissions.agent_mode("claude", claude),
            Some(PermissionMode::FullAccess)
        );
        assert_eq!(
            permissions.agent_mode("same", claude),
            Some(PermissionMode::FullAccess)
        );
        // An agent with no choice keeps its kind's default: raising the
        // level never widens an agent nobody set.
        assert_eq!(
            permissions.agent_mode("unset", claude),
            Some(PermissionMode::Checked)
        );

        permissions.set_level(OwnerLevel::ReadOnly);
        assert_eq!(
            permissions.agent_mode("claude", claude),
            Some(PermissionMode::EveryCommand)
        );
        assert_eq!(permissions.agent_mode("unset", claude), None);
        let plain = PlainAgent::unknown("synthetic-coder");
        assert_eq!(permissions.agent_mode("synthetic-coder", &plain), None);
    }

    #[tokio::test]
    async fn saving_writes_the_file_and_takes_effect_at_once() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(
            &path,
            "# the owner's notes\n[authority]\ntrusted_roots = []\n",
        )
        .unwrap();
        let file = ConfigFile::new(
            &path,
            Arc::new(aidaemon_tools::config_file::toml_only)
                as Arc<dyn aidaemon_tools::config_file::ConfigCheck>,
        );
        let permissions = Permissions::from_config(&file.load_table().await.unwrap());
        save_level(&file, &permissions, OwnerLevel::FullAccess)
            .await
            .unwrap();
        assert!(permissions.trust_all());
        save_agent(&file, &permissions, "claude", Some(AgentChoice::Same))
            .await
            .unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("# the owner's notes"), "{text}");
        assert!(text.contains("owner_default = \"full_access\""), "{text}");
        assert!(text.contains("claude = \"same\""), "{text}");
        // A restart reads the same.
        let again = Permissions::from_config(&file.load_table().await.unwrap());
        assert_eq!(again.level(), OwnerLevel::FullAccess);
        assert_eq!(again.choice("claude"), Some(AgentChoice::Same));

        save_agent(&file, &permissions, "claude", None)
            .await
            .unwrap();
        save_level(&file, &permissions, OwnerLevel::Full)
            .await
            .unwrap();
        assert!(!permissions.trust_all());
        assert_eq!(permissions.choice("claude"), None);

        // A model chosen for an agent, then its own default again.
        save_agent_model(&file, &permissions, "agy", Some("synthetic-large-high"))
            .await
            .unwrap();
        assert_eq!(
            permissions.model_of("agy").as_deref(),
            Some("synthetic-large-high")
        );
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("agy = \"synthetic-large-high\""), "{text}");
        let again = Permissions::from_config(&file.load_table().await.unwrap());
        assert_eq!(
            again.model_of("agy").as_deref(),
            Some("synthetic-large-high")
        );
        save_agent_model(&file, &permissions, "agy", None)
            .await
            .unwrap();
        assert_eq!(permissions.model_of("agy"), None);

        // A thinking level chosen for an agent, then its default again.
        save_agent_effort(&file, &permissions, "codex", Some("xhigh"))
            .await
            .unwrap();
        assert_eq!(permissions.effort_of("codex").as_deref(), Some("xhigh"));
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("[cli_agents.efforts]"), "{text}");
        let again = Permissions::from_config(&file.load_table().await.unwrap());
        assert_eq!(again.effort_of("codex").as_deref(), Some("xhigh"));
        save_agent_effort(&file, &permissions, "codex", None)
            .await
            .unwrap();
        assert_eq!(permissions.effort_of("codex"), None);
    }

    #[test]
    fn a_sign_in_choice_reads_its_key_from_the_secret_store() {
        let agy = aidaemon_coding_agents::acp::AcpAgent::antigravity();
        let other = PlainAgent::unknown("other");
        let permissions = Permissions::from_config(&config(
            "[cli_agents.sign_in]\nagy = \"gemini_api_key\"\nother = \"unknown\"\n",
        ));
        assert_eq!(
            permissions.sign_in_method_for("agy", &agy),
            SignInMethod::GeminiApiKey
        );
        assert_eq!(
            permissions.sign_in_method_for("other", &other),
            SignInMethod::Own
        );
        assert_eq!(permissions.sign_in_of_for("other", &other), Ok(SignIn::Own));
        // Chosen, and no key saved: it can't run, and says how to fix it.
        assert!(permissions.sign_in_of_for("agy", &agy).is_err());
        assert!(!permissions.has_sign_in_key("agy"));
        let secrets = Arc::new(aidaemon_secrets::MemorySecretStore::default());
        secrets
            .set(
                &aidaemon_secrets::names::cli_agent_sign_in_key("agy"),
                "synthetic-gemini-key-0001",
            )
            .unwrap();
        permissions.set_secrets(secrets);
        assert!(permissions.has_sign_in_key("agy"));
        assert_eq!(
            permissions.sign_in_of_for("agy", &agy),
            Ok(SignIn::GeminiApiKey("synthetic-gemini-key-0001".into()))
        );
    }

    #[tokio::test]
    async fn agent_sign_in_defaults_and_overrides_persist() {
        let agy = aidaemon_coding_agents::acp::AcpAgent::antigravity();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(&path, "").unwrap();
        let file = ConfigFile::new(
            &path,
            Arc::new(aidaemon_tools::config_file::toml_only)
                as Arc<dyn aidaemon_tools::config_file::ConfigCheck>,
        );
        let permissions = Permissions::from_config(&file.load_table().await.unwrap());
        // Unset in config: agy defaults to its own sign-in.
        assert_eq!(
            permissions.sign_in_method_for("agy", &agy),
            SignInMethod::Own
        );
        assert_eq!(permissions.sign_in_of_for("agy", &agy), Ok(SignIn::Own));

        // Choosing GeminiApiKey writes `agy = "gemini_api_key"` and survives reload.
        save_agent_sign_in(&file, &permissions, "agy", &agy, SignInMethod::GeminiApiKey)
            .await
            .unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("agy = \"gemini_api_key\""), "{text}");
        let reloaded = Permissions::from_config(&file.load_table().await.unwrap());
        assert_eq!(
            reloaded.sign_in_method_for("agy", &agy),
            SignInMethod::GeminiApiKey
        );
        assert!(reloaded.sign_in_of_for("agy", &agy).is_err());

        // Switching back to its default (Own) removes the override from config.toml.
        save_agent_sign_in(&file, &permissions, "agy", &agy, SignInMethod::Own)
            .await
            .unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(!text.contains("agy ="), "{text}");
        let reloaded = Permissions::from_config(&file.load_table().await.unwrap());
        assert_eq!(reloaded.sign_in_method_for("agy", &agy), SignInMethod::Own);
    }
}
